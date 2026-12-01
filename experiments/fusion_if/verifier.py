"""
Learned target verifier: an evidence source for the arbiter that chooses between the target hypotheses of several
RIS models (hyp_select.py --verifier). Given an image, a referring expression and one candidate mask, it returns a
matching logit.

Model: CLIP ViT-B/16 (OpenAI weights, DETRIS_ROOT/pretrain/ViT-B-16.pt) on a 336-px letterbox (positional embedding
interpolated to 21x21). Vision blocks 0..S-1 are frozen and their tokens cached once per image; blocks S..11 are
fine-tuned and run once per candidate, with the candidate mask injected at block S as per-patch embeddings (each
16-px patch gets f*e_in + (1-f)*e_out, f = fraction of the patch inside the mask). The last T text blocks are
fine-tuned. Score = scale * cos(image_c + W_box box_c, text), box_c = normalised box and area of the mask.
Training uses <dataset> train only: each referring expression (one random sentence per object per epoch) is scored
against the non-crowd COCO objects annotated in its image (referred object positive; others negative, same category
first, at most K in all), listwise softmax loss. RefCOCO / RefCOCO+ / RefCOCOg train are image-disjoint from their own
val/test splits.
Subcommands:
  cache  --dataset D --split S   frozen-trunk tokens of every image of the split and every annotation's patch mask
  train  --dataset D --tag T     checkpoint in the cache dir; per-epoch monitor on val: accuracy at picking the
                                 referred object among the GT objects of the image (results_verifier/VERtrain_T.json)
  score  --dataset D --split S --tag T --maps-root R --source name=subdir:key:thr ...
                                 verifier logit of every source's binary mask, per sentence
                                 (results_verifier/VER_T_<D>_<S>.json)
"""
from __future__ import annotations
import argparse, copy, json, math, os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as maskUtils
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import ROOT
from experiments.fusion_if import detris_common as DC
import open_clip
from open_clip.openai import load_openai_model

R, P = 336, 16
G = R // P
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
CACHE = Path(os.environ.get("TCF_CACHE_DIR", str(Path.home() / "tcf_cache"))) / "verifier"
OUT = REPO_ROOT / "experiments" / "fusion_if" / "results_verifier"
WEIGHTS = os.path.join(os.environ.get("DETRIS_ROOT", str(Path.home() / "third_party" / "DETRIS-main")), "pretrain", "ViT-B-16.pt")


def letterbox(H, W):
    s = R / max(H, W); nw, nh = max(1, round(W * s)), max(1, round(H * s))
    return nw, nh, (R - nw) // 2, (R - nh) // 2


def img_tensor(path, H, W):
    nw, nh, ox, oy = letterbox(H, W)
    im = Image.open(path).convert("RGB").resize((nw, nh), Image.BICUBIC)
    x = (torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255 - MEAN) / STD
    out = torch.zeros(3, R, R); out[:, oy:oy + nh, ox:ox + nw] = x
    return out


def mask_frac(m, H, W):
    """bool [H,W] -> fraction of every 16-px patch of the letterboxed frame inside the mask, uint8 [G*G] (x255)."""
    nw, nh, ox, oy = letterbox(H, W)
    t = F.interpolate(torch.from_numpy(m.astype(np.float32))[None, None], size=(nh, nw), mode="area")[0, 0]
    c = torch.zeros(R, R); c[oy:oy + nh, ox:ox + nw] = t
    return (F.avg_pool2d(c[None, None], P)[0, 0].flatten() * 255).round().to(torch.uint8)


def box_feat(m, H, W):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros(7, np.float32)
    x1, x2, y1, y2 = xs.min() / W, (xs.max() + 1) / W, ys.min() / H, (ys.max() + 1) / H
    return np.array([x1, y1, x2, y2, x2 - x1, y2 - y1, len(xs) / (H * W)], np.float32)


def ann_mask(a, H, W):
    seg = a["segmentation"]
    rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
    m = maskUtils.decode(rle)
    return (m.sum(2) if m.ndim == 3 else m) > 0


def load_meta(dataset):
    splitby = "umd" if dataset == "refcocog" else "unc"
    refs = pickle.load(open(ROOT / dataset / f"refs({splitby}).p", "rb"))
    inst = json.load(open(ROOT / dataset / "instances.json"))
    return refs, inst


def load_clip(dev):
    return load_openai_model(WEIGHTS, precision="fp32", device="cpu").to(dev).eval()


def interp_pos(v):
    pos = v.positional_embedding.detach()
    g0 = int(round(math.sqrt(pos.shape[0] - 1)))
    grid = pos[1:].reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(G, G), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(G * G, -1)
    return torch.cat([pos[:1], grid])


class Trunk(nn.Module):
    """Frozen vision blocks 0..S-1 at the 336 frame."""

    def __init__(self, v, S):
        super().__init__()
        self.v, self.S = v, S
        self.register_buffer("pos", interp_pos(v))

    @torch.no_grad()
    def forward(self, x):
        v = self.v
        x = v.conv1(x).flatten(2).transpose(1, 2)
        x = torch.cat([v.class_embedding.view(1, 1, -1).expand(x.shape[0], 1, -1).to(x.dtype), x], 1) + self.pos.to(x.dtype)
        x = v.ln_pre(x)
        for r in v.transformer.resblocks[:self.S]:
            x = r(x)
        return x


class Head(nn.Module):
    """Trainable part: vision blocks S.. with mask injection, text blocks 12-T.., projections, box term, scale."""

    def __init__(self, clip, S, T):
        super().__init__()
        v = clip.visual; D = v.conv1.out_channels; E = v.proj.shape[1]
        self.vb = nn.ModuleList([copy.deepcopy(r) for r in v.transformer.resblocks[S:]])
        self.ln_post = copy.deepcopy(v.ln_post); self.vproj = nn.Parameter(v.proj.detach().clone())
        self.e_in = nn.Parameter(torch.zeros(D)); self.e_out = nn.Parameter(torch.zeros(D))
        self.box = nn.Linear(7, E); nn.init.zeros_(self.box.weight); nn.init.zeros_(self.box.bias)
        nt = len(clip.transformer.resblocks)
        self.tb = nn.ModuleList([copy.deepcopy(r) for r in clip.transformer.resblocks[nt - T:]])
        self.ln_final = copy.deepcopy(clip.ln_final); self.tproj = nn.Parameter(clip.text_projection.detach().clone())
        self.logit_scale = nn.Parameter(clip.logit_scale.detach().clone())
        self.new_params = [self.e_in, self.e_out, self.box.weight, self.box.bias, self.logit_scale]

    def image(self, tok, frac, box):
        """tok [N,L,D] cached trunk tokens (one row per candidate), frac [N,G*G] in [0,1], box [N,7] -> [N,E] unit."""
        f = frac.to(tok.dtype)[..., None]
        x = torch.cat([tok[:, :1], tok[:, 1:] + f * self.e_in.to(tok.dtype) + (1 - f) * self.e_out.to(tok.dtype)], 1)
        for r in self.vb:
            x = r(x)
        z = self.ln_post(x[:, 0]) @ self.vproj + self.box(box)
        return F.normalize(z.float(), dim=-1)

    def text(self, clip, ids, T):
        nt = len(clip.transformer.resblocks)
        with torch.no_grad():
            x = clip.token_embedding(ids) + clip.positional_embedding
            for r in clip.transformer.resblocks[:nt - T]:
                x = r(x, attn_mask=clip.attn_mask)
        for r in self.tb:
            x = r(x, attn_mask=clip.attn_mask)
        x = self.ln_final(x)
        z = x[torch.arange(x.shape[0], device=x.device), ids.argmax(-1)] @ self.tproj
        return F.normalize(z.float(), dim=-1)


class ImgSet(Dataset):
    def __init__(self, ims, abi):
        self.ims, self.abi = ims, abi

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        im = self.ims[i]; H, W = im["height"], im["width"]
        x = img_tensor(ROOT / "images" / "train2014" / im["file_name"], H, W)
        fr, bx, ids = [], [], []
        for a in self.abi[im["id"]]:
            m = ann_mask(a, H, W); fr.append(mask_frac(m, H, W)); bx.append(box_feat(m, H, W)); ids.append(a["id"])
        # numpy, not tensors: tensors from workers travel as file descriptors and exhaust the descriptor limit
        return i, x.numpy(), (torch.stack(fr).numpy() if fr else np.zeros((0, G * G), np.uint8)), \
            (np.stack(bx) if bx else np.zeros((0, 7), np.float32)), ids


def collate_list(b):
    return b


def check_split(args):
    if args.split not in ("train", "val") and not args.allow_test:
        raise SystemExit("test splits need --allow-test")


def cmd_cache(args):
    check_split(args)
    refs, inst = load_meta(args.dataset)
    sp = [r for r in refs if r["split"] == args.split]
    img_ids = sorted({r["image_id"] for r in sp}); imd = {im["id"]: im for im in inst["images"]}
    pos = {r["ann_id"] for r in sp}
    abi = {i: [] for i in img_ids}
    for a in inst["annotations"]:
        if a["image_id"] in abi and (not a.get("iscrowd", 0) or a["id"] in pos):
            abi[a["image_id"]].append(a)
    ims = [imd[i] for i in img_ids]
    cat = {a["id"]: a["category_id"] for a in inst["annotations"]}; area = {a["id"]: a["area"] for a in inst["annotations"]}
    CACHE.mkdir(parents=True, exist_ok=True); stem = CACHE / f"{args.dataset}_{args.split}"
    dev = torch.device("cuda"); DC.gpu_guard(args.gpu_margin_gb)
    clip = load_clip(dev); trunk = Trunk(clip.visual, args.split_at).to(dev).eval()
    D = clip.visual.conv1.out_channels
    tok = np.lib.format.open_memmap(f"{stem}_tok.npy", mode="w+", dtype=np.float16, shape=(len(ims), G * G + 1, D))
    fr_all, bx_all, aid_all, row_all = [], [], [], []
    dl = DataLoader(ImgSet(ims, abi), batch_size=32, num_workers=args.workers, collate_fn=collate_list)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.float16):
        for j, batch in enumerate(dl):
            idx = [b[0] for b in batch]; x = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
            tok[idx[0]: idx[-1] + 1] = trunk(x).half().cpu().numpy()
            for b in batch:
                fr_all.append(b[2]); bx_all.append(b[3]); aid_all += b[4]; row_all += [b[0]] * len(b[4])
            if j % 50 == 0:
                print(f"cache {args.dataset} {args.split}: {idx[-1] + 1}/{len(ims)} images ({time.time() - t0:.0f}s)", flush=True)
    tok.flush()
    np.savez(f"{stem}_ann.npz", frac=np.concatenate(fr_all), box=np.concatenate(bx_all), ann_id=np.array(aid_all),
             img_row=np.array(row_all), cat=np.array([cat[a] for a in aid_all]), area=np.array([area[a] for a in aid_all], float))
    json.dump({"dataset": args.dataset, "split": args.split, "image_id": img_ids, "split_at": args.split_at, "res": R,
               "weights": WEIGHTS}, open(f"{stem}_index.json", "w"))
    print(f"wrote {stem}_* : {len(ims)} images, {len(aid_all)} annotations ({time.time() - t0:.0f}s)", flush=True)


class Cache:
    def __init__(self, dataset, split):
        stem = CACHE / f"{dataset}_{split}"
        self.tok = np.load(f"{stem}_tok.npy", mmap_mode="r")
        a = np.load(f"{stem}_ann.npz"); self.frac, self.box, self.cat, self.area = a["frac"], a["box"], a["cat"], a["area"]
        self.ann_row = {int(x): i for i, x in enumerate(a["ann_id"])}
        ix = json.load(open(f"{stem}_index.json")); self.img_row = {int(x): i for i, x in enumerate(ix["image_id"])}
        self.split_at = ix["split_at"]
        self.by_img = {}
        for i, r in enumerate(a["img_row"]):
            self.by_img.setdefault(int(r), []).append(i)

    def candidates(self, img_id, ann_id, K):
        """Referred annotation first, then same-category objects, then the rest, each by area (largest first)."""
        p = self.ann_row[ann_id]; rows = [q for q in self.by_img[self.img_row[img_id]] if q != p]
        rows.sort(key=lambda q: (self.cat[q] != self.cat[p], -self.area[q]))
        return [p] + rows[:K - 1]


def embed_candidates(head, cache, img_rows, cand_rows, dev, frac=None, box=None):
    """img_rows [N] (cache image row per candidate), cand_rows [N] annotation rows (or explicit frac/box) -> [N,E]."""
    uniq, inv = np.unique(np.asarray(img_rows), return_inverse=True)
    tok = torch.from_numpy(np.ascontiguousarray(cache.tok[uniq])).to(dev)[torch.from_numpy(inv.reshape(-1)).to(dev)]
    if frac is None:
        frac = torch.from_numpy(cache.frac[np.asarray(cand_rows)]); box = torch.from_numpy(cache.box[np.asarray(cand_rows)])
    return head.image(tok, frac.to(dev).float() / 255.0, box.to(dev).float())


def monitor(head, clip, cache, items, tok_ids, args, dev):
    """Accuracy at ranking the referred GT object first among the image's objects (val, every sentence). Candidates
    are shuffled with a fixed seed so that ties (e.g. identical embeddings at initialisation) are not counted as hits."""
    head.eval(); hit = n = 0; hit_same = n_same = 0; rng = np.random.default_rng(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(items), 16):
            chunk = items[s:s + 16]
            perms = [rng.permutation(len(c["cands"])) for c in chunk]
            rows = [[c["cands"][j] for j in pm] for c, pm in zip(chunk, perms)]
            flat = [q for r in rows for q in r]; irow = [c["img_row"] for c, r in zip(chunk, rows) for _ in r]
            f = embed_candidates(head, cache, irow, flat, dev)
            k = 0
            for c, r, pm in zip(chunk, rows, perms):
                fc = f[k:k + len(r)]; k += len(r)
                t = head.text(clip, tok_ids[c["sent_idx"]].to(dev), args.text_blocks)
                pred = (t @ fc.T).argmax(1).cpu().numpy(); ok = pred == int(np.where(pm == 0)[0][0])
                hit += int(ok.sum()); n += len(pred)
                if len(r) > 1 and cache.cat[c["cands"][1]] == cache.cat[c["cands"][0]]:
                    hit_same += int(ok.sum()); n_same += len(pred)
    head.train()
    return {"acc": 100 * hit / max(n, 1), "n": n, "acc_with_same_category_distractor": 100 * hit_same / max(n_same, 1), "n_same": n_same}


def make_items(refs, split, cache, tokzr, K):
    items, sents = [], []
    for r in refs:
        if r["split"] != split or r["ann_id"] not in cache.ann_row:
            continue
        idx = list(range(len(sents), len(sents) + len(r["sentences"])))
        sents += [s["sent"].strip() for s in r["sentences"]]
        items.append({"img_row": cache.img_row[r["image_id"]], "cands": cache.candidates(r["image_id"], r["ann_id"], K), "sent_idx": idx})
    return items, tokzr(sents)


def cmd_train(args):
    dev = torch.device("cuda"); DC.gpu_guard(args.gpu_margin_gb)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    refs, _ = load_meta(args.dataset)
    tr, va = Cache(args.dataset, "train"), Cache(args.dataset, "val")
    assert tr.split_at == va.split_at == args.split_at
    tokzr = open_clip.get_tokenizer("ViT-B-16")
    items, tok_ids = make_items(refs, "train", tr, tokzr, args.K)
    vitems, vtok = make_items(refs, "val", va, tokzr, args.K)
    if args.max_val:
        vitems = vitems[:args.max_val]
    clip = load_clip(dev)
    for p_ in clip.parameters():
        p_.requires_grad_(False)
    head = Head(clip, args.split_at, args.text_blocks).to(dev).train()
    newp = {id(p_) for p_ in head.new_params}
    old = [p_ for p_ in head.parameters() if id(p_) not in newp]
    opt = torch.optim.AdamW([{"params": old, "lr": args.lr, "weight_decay": 0.05},
                             {"params": head.new_params, "lr": args.lr_new, "weight_decay": 0.0}])
    steps_per_epoch = len(items) // args.batch; total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda")
    log = {"args": vars(args), "n_train_items": len(items), "n_val_items": len(vitems), "epochs": []}
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"train items {len(items)}, val items {len(vitems)}, steps {total}", flush=True)
    step = 0; t0 = time.time()
    for ep in range(args.epochs):
        order = rng.permutation(len(items)); run = 0.0
        for b0 in range(0, steps_per_epoch * args.batch, args.batch):
            if step >= total:
                break
            chunk = [items[i] for i in order[b0:b0 + args.batch]]
            perm = [rng.permutation(len(c["cands"])) for c in chunk]
            rows = [[c["cands"][j] for j in pm] for c, pm in zip(chunk, perm)]
            label = torch.tensor([int(np.where(pm == 0)[0][0]) for pm in perm], device=dev)
            flat = [q for r in rows for q in r]; irow = [c["img_row"] for c, r in zip(chunk, rows) for _ in r]
            ids = tok_ids[[int(rng.choice(c["sent_idx"])) for c in chunk]].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                f = embed_candidates(head, tr, irow, flat, dev)
                t = head.text(clip, ids, args.text_blocks)
                Kb = max(len(r) for r in rows)
                logits = torch.full((len(chunk), Kb), -1e4, device=dev)
                k = 0
                for i, r in enumerate(rows):
                    logits[i, :len(r)] = head.logit_scale.exp().clamp(max=100) * (f[k:k + len(r)] @ t[i]); k += len(r)
                loss = F.cross_entropy(logits.float(), label)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            lv = float(loss.detach()); run = 0.98 * run + 0.02 * lv if step > 1 else lv
            if step % 200 == 0:
                print(f"  ep{ep + 1} step {step}/{total} loss {run:.4f} scale {float(head.logit_scale.exp()):.1f} "
                      f"|e_in| {float(head.e_in.norm()):.2f} {(time.time() - t0) / step:.3f}s/step "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        m = monitor(head, clip, va, vitems, vtok, args, dev)
        log["epochs"].append({"epoch": ep + 1, "step": step, "loss": run, **m})
        print(f"ep{ep + 1} loss {run:.4f} val GT-candidate acc {m['acc']:.2f} (same-category distractor {m['acc_with_same_category_distractor']:.2f}) "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"head": head.state_dict(), "args": vars(args)}, CACHE / f"{args.tag}.pt")
        (OUT / f"VERtrain_{args.tag}.json").write_text(json.dumps(log, indent=1))
        if step >= total:
            break
    print("wrote", CACHE / f"{args.tag}.pt", flush=True)


def cmd_score(args):
    check_split(args)
    from experiments.fusion_if.detris_eval import Refs
    dev = torch.device("cuda"); DC.gpu_guard(args.gpu_margin_gb)
    ck = torch.load(CACHE / f"{args.tag}.pt", map_location="cpu")
    a = ck["args"]; S, T = a["split_at"], a["text_blocks"]
    clip = load_clip(dev); head = Head(clip, S, T).to(dev); head.load_state_dict(ck["head"]); head.eval()
    cache = Cache(args.dataset, args.split); assert cache.split_at == S
    src = {}
    for s in args.source:
        nm, rest = s.split("=", 1); sub, key, thr = rest.split(":"); src[nm] = (Path(args.maps_root) / sub, key, float(thr))
    refs = Refs(args.dataset, args.split); tokzr = open_clip.get_tokenizer("ViT-B-16")
    out = {"ref_id": [], **{f"ver|{nm}": [] for nm in src}}
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for n_, r in enumerate(refs.refs):
            rid = int(r["ref_id"]); im = refs.img[r["image_id"]]; H, W = im["height"], im["width"]
            Q = {nm: np.load(d / f"{rid}.npz")[key] for nm, (d, key, thr) in src.items()}
            sents = [s["sent"].strip() for s in r["sentences"]]
            fr, bx = [], []
            for k in range(len(sents)):
                for nm, (_, _, thr) in src.items():
                    mk = Q[nm][k] > np.floor(thr * 255); fr.append(mask_frac(mk, H, W)); bx.append(torch.from_numpy(box_feat(mk, H, W)))
            irow = [cache.img_row[r["image_id"]]] * len(fr)
            f = embed_candidates(head, cache, irow, None, dev, torch.stack(fr), torch.stack(bx)).view(len(sents), len(src), -1)
            t = head.text(clip, tokzr(sents).to(dev), T)
            lg = (head.logit_scale.exp().clamp(max=100) * (f * t[:, None]).sum(-1)).float().cpu().numpy()
            for k in range(len(sents)):
                out["ref_id"].append(rid)
                for j, nm in enumerate(src):
                    out[f"ver|{nm}"].append(round(float(lg[k, j]), 4))
            if n_ % 500 == 0:
                print(f"score ref {n_}/{len(refs.refs)} ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (args.out_name or f"VER_{args.tag}_{args.dataset}_{args.split}.json")
    p.write_text(json.dumps({"dataset": args.dataset, "split": args.split, "ckpt": str(CACHE / f"{args.tag}.pt"), "train_args": a,
                             "maps_root": args.maps_root, "sources": args.source, "n": len(out["ref_id"]), "per_sentence": out}))
    print("wrote", p, len(out["ref_id"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train", "score"])
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--split-at", type=int, default=8)
    ap.add_argument("--text-blocks", type=int, default=4)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpu-margin-gb", type=float, default=1.5)
    ap.add_argument("--maps-root", default="")
    ap.add_argument("--source", nargs="*", default=[])
    ap.add_argument("--tag", default="verifier_refcoco_s7")
    ap.add_argument("--out-name", default="", help="score: output file name in results_verifier (default VER_<tag>_<dataset>_<split>.json)")
    args = ap.parse_args()
    {"cache": cmd_cache, "train": cmd_train, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
