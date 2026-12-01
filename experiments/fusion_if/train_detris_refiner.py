"""Train and evaluate the second-pass host refiner on top of frozen DETRIS-L."""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import roi_align

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.detris_refiner import DetrisRefiner, Rounds, square_box, mask_to_box
from experiments.fusion_if.detris_eval import Refs, PREC
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def seg_loss(logit, target):
    bce = F.binary_cross_entropy_with_logits(logit, target)
    p = torch.sigmoid(logit); inter = (p * target).sum((1, 2, 3)); union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return bce + (1 - ((2 * inter + 1) / (union + 1)).mean())
from experiments import provenance
from pycocotools import mask as maskUtils

DEV_SPLITS = {"val"}
SIZE_BINS = ((0.0, 0.05, "small"), (0.05, 0.2, "medium"), (0.2, 1.01, "large"))


class TrainRefs(Dataset):
    """One random sentence per object, re-drawn each epoch."""

    def __init__(self, refs: Refs, seed):
        self.r, self.seed, self.epoch = refs, seed, 0

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        img, m, sents, _ = self.r[i]
        return img, m, sents[random.Random(self.seed * 1000003 + self.epoch * 7919 + i).randrange(len(sents))]


class ConflictRefs(TrainRefs):
    """TrainRefs plus, for each object, another referred object of the same image (its GT mask and one sentence),
    re-drawn each epoch; (None, None) if the image has no other referred object. Used to build within-image
    counterfactuals: the host's global belief on the other object (mode G) or a box on the other object (mode B)."""

    def __init__(self, refs: Refs, seed):
        super().__init__(refs, seed)
        by_img = {}
        for j, r in enumerate(refs.refs):
            by_img.setdefault(r["image_id"], []).append(j)
        self.others = [[j for j in by_img[r["image_id"]] if j != i] for i, r in enumerate(refs.refs)]

    def mask(self, j):
        r = self.r.refs[j]; im = self.r.img[r["image_id"]]; H, W = im["height"], im["width"]
        seg = self.r.ann[r["ann_id"]]["segmentation"]
        rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
        m = maskUtils.decode(rle)
        return torch.from_numpy((m.sum(2) if m.ndim == 3 else m) > 0)

    def __getitem__(self, i):
        img, m, s = super().__getitem__(i)
        if not self.others[i]:
            return img, m, s, None, None
        rng = random.Random(self.seed * 1000003 + self.epoch * 7919 + i + 17)
        j = self.others[i][rng.randrange(len(self.others[i]))]
        sents = self.r.refs[j]["sentences"]
        return img, m, s, self.mask(j), sents[rng.randrange(len(sents))]["sent"].strip()


def jitter_box(gt, jitter, gen, scale, min_size):
    """Teacher-forcing box from frame GT masks [B,1,G,G]: centre jitter +-jitter*size, size x U(1, 1.4), squared."""
    gb = mask_to_box(gt); c = (gb[:, :2] + gb[:, 2:]) / 2; sz = gb[:, 2:] - gb[:, :2]
    c = c + (torch.rand(c.shape, device=gt.device, generator=gen) - 0.5) * (2 * jitter) * sz
    sz = sz * (1.0 + 0.4 * torch.rand(sz.shape, device=gt.device, generator=gen))
    return square_box(torch.cat([c - sz / 2, c + sz / 2], 1).clamp(0, 1), scale, min_size)


def tok_range(box, G):
    x0 = min(G - 1, max(0, int(np.floor(float(box[0]) * G)))); y0 = min(G - 1, max(0, int(np.floor(float(box[1]) * G))))
    x1 = max(x0 + 1, min(G, int(np.ceil(float(box[2]) * G)))); y1 = max(y0 + 1, min(G, int(np.ceil(float(box[3]) * G))))
    return x0, y0, x1, y1


def swap_regions(fq, sb):
    """Counterfactual global belief without changing the sentence: for rows of sb [B,8] = (box a, box b) in the frame
    (NaN = leave the row alone), the round-1 features inside a and inside b are exchanged, each resampled to the other's
    token grid, so the host's global belief moves from a to b."""
    out = fq.clone(); G = fq.shape[-1]
    for i in range(fq.shape[0]):
        if torch.isnan(sb[i]).any():
            continue
        ax0, ay0, ax1, ay1 = tok_range(sb[i, :4], G); bx0, by0, bx1, by1 = tok_range(sb[i, 4:], G)
        pa = fq[i:i + 1, :, ay0:ay1, ax0:ax1].float(); pb = fq[i:i + 1, :, by0:by1, bx0:bx1].float()
        out[i, :, by0:by1, bx0:bx1] = F.interpolate(pa, size=(by1 - by0, bx1 - bx0), mode="bilinear", align_corners=False)[0].to(fq.dtype)
        out[i, :, ay0:ay1, ax0:ax1] = F.interpolate(pb, size=(ay1 - ay0, ax1 - ax0), mode="bilinear", align_corners=False)[0].to(fq.dtype)
    return out


def frame_gt(masks, mats, size, dev):
    """Full-resolution GT masks -> soft masks in the letterbox frame [B,1,size,size]."""
    return torch.stack([DC.warp_affine(m.to(dev).float()[None], mat, (size, size), 0.0).clamp(0, 1) for m, mat in zip(masks, mats)])


def bce_dice(p, t):
    p = p.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(p, t)
    inter = (p * t).sum((1, 2, 3)); union = p.sum((1, 2, 3)) + t.sum((1, 2, 3))
    return bce + (1 - ((2 * inter + 1) / (union + 1)).mean())


def step_forward(model, R, imgs, words, policy, gt=None, tf_prob=0.0, tf_jitter=0.1, gen=None, ext=None,
                 words_global=None, box_override=None, swap=None):
    """words_global: tokens for the frozen round 1 (default: words); the module and the crop always read `words`.
    box_override: [B,4], rows without NaN replace the policy's box (counterfactual training)."""
    fq, word, state, pad, p1, mats = R.round1(imgs, words if words_global is None else words_global)
    if words_global is not None:
        diff = (words_global != words).any(1)
        if diff.any():
            idx = diff.nonzero()[:, 0]
            _, w2, s2, pd2, _, _ = R.round1([imgs[i] for i in idx.tolist()], words[idx])
            word, state, pad = word.clone(), state.clone(), pad.clone()
            word[idx], state[idx], pad[idx] = w2.to(word.dtype), s2.to(state.dtype), pd2
    if swap is not None:
        fq = swap_regions(fq, swap)
    box = R.boxes(p1, policy, gt, tf_prob, tf_jitter, gen, ext)
    if box_override is not None:
        keep = torch.isnan(box_override).any(1, keepdim=True)
        box = torch.where(keep, box, box_override)
    fz = policy == "featzoom"
    fq_c = R.crops(imgs, mats, box, words, fq_g=fq, featzoom=fz)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(fq, word, state, pad, fq_c, box)
    out.update(p1=p1, box=box, mats=mats, pbox=square_box(mask_to_box(p1, thr=DC.THRESH), R.box_scale, R.box_min))
    return out


def bn_eval(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


def box_window(box, R, sharp=0.02):
    """Soft indicator [B,1,R,R] of the boxes [B,4] in the frame (same edge as DetrisRefiner.composite)."""
    o = (torch.arange(R, device=box.device) + 0.5) / R
    xy = torch.stack(torch.meshgrid(o, o, indexing="xy"), -1)
    lo, wh = box[:, None, None, :2], (box[:, 2:] - box[:, :2])[:, None, None, :]
    return torch.sigmoid((1 - ((xy[None] - lo) / wh * 2 - 1).abs()) / sharp).prod(-1)[:, None]


def ext_frame(b, H, W, G):
    """Image-relative box [x0,y0,x1,y1] -> the same box in the letterbox frame of side G (normalised); NaN if missing."""
    if b is None:
        return [float("nan")] * 4
    mat, _ = DC.letterbox_mat(H, W, G)
    s, bx, by = mat[0, 0], mat[0, 2], mat[1, 2]
    return [(s * b[0] * W + bx) / G, (s * b[1] * H + by) / G, (s * b[2] * W + bx) / G, (s * b[3] * H + by) / G]


@torch.no_grad()
def evaluate(model, R, refs: Refs, policy, dev, max_refs=None, rows_per_batch=24, gen_seed=0, outside=None, ext=None, dump_dir=None):
    """outside: if set, probabilities outside the acquisition box are multiplied by it (0 = keep only the box);
    the round-1 map with the same window is reported as round1_boxed. ext: {(ref_id, sentence index): image-relative
    box} for policy 'ext' (missing entries fall back to the round-1 box). dump_dir: if set, one npz per object with the
    round-1 and final probability maps at the original resolution (uint8, p*255, [S,H,W])."""
    model.eval()
    gen = torch.Generator(device=dev); gen.manual_seed(gen_seed)
    n = len(refs) if not max_refs else min(max_refs, len(refs))
    keys = ["round1", "final"] + ([] if outside is None else ["round1_boxed"])
    extra = {k: [] for k in ["box", "pbox", "conf1", "conff"]}
    I = {k: [] for k in keys}; U = {k: [] for k in keys}; ref_ids, area, alpha, boxside, beta = [], [], [], [], []
    loader = DataLoader(torch.utils.data.Subset(refs, range(n)), batch_size=None, num_workers=4)
    buf = []

    def flush():
        rows = [(im, g, s, rid) for im, g, sents, rid in buf for s in sents]
        im_dev = {}
        imgs = []
        for im, g, s, rid in rows:
            k = id(im)
            if k not in im_dev:
                im_dev[k] = im.to(dev)
            imgs.append(im_dev[k])
        words = R_tok(R, [s for _, _, s, _ in rows]).to(dev)
        gt = None
        if policy == "oracle":
            mats = [DC.letterbox_mat(im.shape[1], im.shape[2], R.G)[0] for im in imgs]
            gt = frame_gt([g for _, g, _, _ in rows], mats, R.G, dev)
        eb = None
        if policy == "ext":
            ks = [k for _, _, sents, _ in buf for k in range(len(sents))]
            eb = torch.tensor([ext_frame(ext.get((int(rid), k)), g.shape[0], g.shape[1], R.G)
                               for (im, g, s, rid), k in zip(rows, ks)], dtype=torch.float32, device=dev)
        out = step_forward(model, R, imgs, words, policy, gt, gen=gen, ext=eb)
        if outside is not None:
            w = box_window(out["box"].float(), out["prob"].shape[-1])
            w = w + outside * (1 - w)
            out["prob"] = out["prob"].float() * w
            out["p1b"] = out["p1"] * w
        dumps = {}
        for j, (im, g, s, rid) in enumerate(rows):
            H, W = g.shape
            _, inv = DC.letterbox_mat(H, W, R.G)
            gg = g.to(dev)
            maps = [("round1", out["p1"][j]), ("final", out["prob"][j].float())] + \
                ([("round1_boxed", out["p1b"][j])] if outside is not None else [])
            for key, p in maps:
                pw = DC.warp_affine(p, inv, (H, W), 0.0)[0]
                m = pw > DC.THRESH
                if dump_dir is not None and key in ("round1", "final"):
                    dumps.setdefault(int(rid), {}).setdefault(key, []).append(
                        (pw.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
                I[key].append(int((m & gg).sum())); U[key].append(int((m | gg).sum()))
            ref_ids.append(rid); area.append(float(gg.float().mean()))
            extra["box"].append([round(float(v), 4) for v in out["box"][j]]); extra["pbox"].append([round(float(v), 4) for v in out["pbox"][j]])
            for ck, pm in (("conf1", out["p1"][j]), ("conff", out["prob"][j].float())):
                mm = pm > DC.THRESH
                extra[ck].append(round(float(pm[mm].mean()) if mm.any() else 0.0, 4))
            alpha.append(float(out["alpha"][j])); boxside.append(float(out["box"][j, 2] - out["box"][j, 0]))
            if "beta" in out:
                beta.append(round(float(out["beta"][j]), 4))
        for rid_, d_ in dumps.items():
            np.savez_compressed(Path(dump_dir) / f"{rid_}.npz", **{k_: np.stack(v_) for k_, v_ in d_.items()})
        buf.clear()

    for k, (img, g, sents, idx) in enumerate(loader):
        buf.append((img, g, sents, refs.refs[idx]["ref_id"]))
        if sum(len(b[2]) for b in buf) >= rows_per_batch:
            flush()
        if k % 500 == 0:
            print(f"    eval {policy} ref {k}/{n}", flush=True)
    if buf:
        flush()
    model.train(); bn_eval(model)
    res = {}
    af = np.array(area)
    for key in I:
        i, u = np.array(I[key], float), np.array(U[key], float); iou = np.where(u > 0, i / np.maximum(u, 1), 0.0)
        res[key] = {"oiou": float(i.sum() / u.sum()), "miou": float(iou.mean()), "prec_at": {str(t): float((iou >= t).mean()) for t in PREC},
                    "oiou_by_size": {nm: float(i[(af >= lo) & (af < hi)].sum() / max(u[(af >= lo) & (af < hi)].sum(), 1)) for lo, hi, nm in SIZE_BINS}}
    if beta:
        res["outside_gate_mean"] = float(np.mean(beta))
    res.update({"n_sentences": len(ref_ids), "n_refs": n, "gate_mean": float(np.mean(alpha)), "box_side_mean": float(np.mean(boxside)),
                "n_by_size": {nm: int(((af >= lo) & (af < hi)).sum()) for lo, hi, nm in SIZE_BINS}})
    return res, {"ref_id": ref_ids, **{f"I_{k}": I[k] for k in keys}, **{f"U_{k}": U[k] for k in keys}, **extra,
                 "alpha": [round(a_, 4) for a_ in alpha], **({"beta": beta} if beta else {})}


def build_model(detris, a):
    """a: the run's argument dict (also read back from a result JSON by eval_detris_refiner.py)."""
    return DetrisRefiner(detris, crop_grid=a["crop_size"] // 14, out_res=a["global_size"], gate_bias=a["gate_bias"],
                     fixed_gate=a.get("fixed_gate"), exchange=not a.get("no_exchange", False),
                     outside_gate=a.get("outside_gate", False))


def R_tok(R, sents):
    return R.tokenize(sents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", default="refcoco", choices=list(DC.CKPT))
    ap.add_argument("--fixed-gate", type=float, default=None, help="ablation: constant gate instead of the learned one")
    ap.add_argument("--no-exchange", action="store_true", help="ablation: no attention between crop and global/text tokens")
    ap.add_argument("--outside-gate", action="store_true", help="learned per-sample suppression of the global map outside the box")
    ap.add_argument("--policy", choices=["pred", "center", "random", "featzoom"], default="pred")
    ap.add_argument("--global-size", type=int, default=448)
    ap.add_argument("--crop-size", type=int, default=224)
    ap.add_argument("--box-scale", type=float, default=1.25)
    ap.add_argument("--box-min", type=float, default=0.2)
    ap.add_argument("--tf-start", type=float, default=0.8)
    ap.add_argument("--tf-end", type=float, default=0.1)
    ap.add_argument("--tf-decay", type=float, default=0.6)
    ap.add_argument("--tf-jitter", type=float, default=0.1)
    ap.add_argument("--lambda-crop", type=float, default=0.5)
    ap.add_argument("--gate-bias", type=float, default=-4.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--extra-eval-policies", default="", help="optional extra evaluation policies (e.g. oracle)")
    ap.add_argument("--monitor-refs", type=int, default=300, help="first N val objects evaluated after each epoch (logged only)")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps, evaluate on --monitor-refs only")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_detris"))
    ap.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("TCF_CACHE_DIR", str(Path.home() / "tcf_cache")), "ckpt"))
    ap.add_argument("--accum", type=int, default=1, help="split each batch into this many chunks (same optimiser step)")
    ap.add_argument("--eval-rows", type=int, default=24, help="sentences per eval batch")
    ap.add_argument("--gpu-margin-gb", type=float, default=1.5, help="cap = free GPU memory at start - margin")
    ap.add_argument("--conflict-g", type=float, default=0.0, help="share of samples whose round 1 reads another object's sentence (box on the referent)")
    ap.add_argument("--conflict-b", type=float, default=0.0, help="share of samples whose box is on another object of the image")
    ap.add_argument("--conflict-global", choices=["sentence", "swap"], default="sentence",
                    help="mode G: round 1 reads the other object's sentence, or keeps the sentence and swaps the two objects' features")
    args = ap.parse_args()
    assert args.allow_test or args.eval_split in DEV_SPLITS, "development split only"
    set_seed(args.seed)
    dev = torch.device("cuda")
    DC.gpu_guard(args.gpu_margin_gb)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    detris, tokenize, cfg, info = DC.load(args.dataset, dev)
    detris.requires_grad_(False)
    R = Rounds(detris, args.global_size, args.crop_size, args.box_scale, args.box_min); R.tokenize = tokenize
    model = build_model(detris, vars(args)).to(dev)
    model.train(); bn_eval(model)
    n_params = sum(p.numel() for p in model.parameters())
    conflict = args.conflict_g > 0 or args.conflict_b > 0
    tr = (ConflictRefs if conflict else TrainRefs)(Refs(args.dataset, "train"), args.seed)
    n_modes = {"N": 0, "G": 0, "B": 0}
    va = Refs(args.dataset, args.eval_split)
    debug = bool(args.max_steps)
    steps_per_ep = math.ceil(len(tr) / args.batch)
    total = args.max_steps or args.epochs * steps_per_ep
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    tf = (lambda s: args.tf_end + (args.tf_start - args.tf_end) * max(0.0, 1 - s / max(1, args.tf_decay * total))) \
        if args.policy in ("pred", "featzoom") else (lambda s: 0.0)
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
    crop_res = 4 * (args.crop_size // 14)
    print(f"[DETRIS-Refiner] {args.name} policy={args.policy} G={args.global_size} crop={args.crop_size} params={n_params:,} "
          f"refs={len(tr)} steps/ep={steps_per_ep} total={total}", flush=True)
    hist, step, t_start = [], 0, time.time()
    for ep in range(args.epochs):
        tr.epoch = ep
        g = torch.Generator(); g.manual_seed(args.seed * 100 + ep)
        loader = DataLoader(tr, batch_size=args.batch, shuffle=True, generator=g, num_workers=args.workers,
                            collate_fn=list, drop_last=True, persistent_workers=False, prefetch_factor=4)
        ls, t0 = [], time.time()
        for batch in loader:
            opt.zero_grad(set_to_none=True); loss_sum = 0.0
            k = math.ceil(len(batch) / args.accum)
            for c0 in range(0, len(batch), k):
                chunk = batch[c0:c0 + k]
                imgs = [it[0].to(dev, non_blocking=True) for it in chunk]
                words = tokenize([it[2] for it in chunk]).to(dev)
                mats = [DC.letterbox_mat(im.shape[1], im.shape[2], args.global_size)[0] for im in imgs]
                gt = frame_gt([it[1] for it in chunk], mats, args.global_size, dev)
                words_g, box_ov, swap = None, None, None
                if conflict:
                    u = torch.rand(len(chunk), generator=gen, device=dev).tolist()
                    modes = ["N" if it[3] is None else ("G" if x < args.conflict_g else ("B" if x < args.conflict_g + args.conflict_b else "N"))
                             for it, x in zip(chunk, u)]
                    for md in modes:
                        n_modes[md] += 1
                    box_ov = torch.full((len(chunk), 4), float("nan"), device=dev)
                    gi = [i for i, md in enumerate(modes) if md == "G"]; bi = [i for i, md in enumerate(modes) if md == "B"]
                    if gi and args.conflict_global == "swap":
                        g2 = frame_gt([chunk[i][3] for i in gi], [mats[i] for i in gi], args.global_size, dev)
                        ta, tb = mask_to_box(gt[gi]), mask_to_box(g2)
                        lo, hi = torch.maximum(ta[:, :2], tb[:, :2]), torch.minimum(ta[:, 2:], tb[:, 2:])
                        inter = (hi - lo).clamp(min=0).prod(1)
                        ov = inter / ((ta[:, 2:] - ta[:, :2]).prod(1) + (tb[:, 2:] - tb[:, :2]).prod(1) - inter).clamp(min=1e-6)
                        swap = torch.full((len(chunk), 8), float("nan"), device=dev)
                        for q, i in enumerate(gi):
                            if ov[q] > 0.2:                                  # overlapping objects: no clean swap, keep mode N
                                modes[i] = "N"; n_modes["G"] -= 1; n_modes["N"] += 1
                            else:
                                swap[i] = torch.cat([ta[q], tb[q]])
                        gi = [i for i in gi if modes[i] == "G"]
                        if gi:
                            box_ov[gi] = jitter_box(gt[gi], args.tf_jitter, gen, args.box_scale, args.box_min)
                    elif gi:
                        words_g = words.clone()
                        words_g[gi] = tokenize([chunk[i][4] for i in gi]).to(dev)
                        box_ov[gi] = jitter_box(gt[gi], args.tf_jitter, gen, args.box_scale, args.box_min)
                    if bi:
                        g2 = frame_gt([chunk[i][3] for i in bi], [mats[i] for i in bi], args.global_size, dev)
                        box_ov[bi] = jitter_box(g2, args.tf_jitter, gen, args.box_scale, args.box_min)
                out = step_forward(model, R, imgs, words, args.policy, gt, tf(step), args.tf_jitter, gen,
                                   words_global=words_g, box_override=box_ov, swap=swap)
                box = out["box"]
                rois = torch.cat([torch.arange(len(box), device=dev)[:, None].float(), box * args.global_size], 1)
                c_gt = roi_align(gt, rois, output_size=crop_res, spatial_scale=1.0, sampling_ratio=2, aligned=True)
                loss = bce_dice(out["prob"].float(), gt) + args.lambda_crop * seg_loss(out["c_logit"].float(), c_gt)
                (loss * len(chunk) / len(batch)).backward(); loss_sum += loss.item() * len(chunk) / len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            ls.append(loss_sum)
            if len(ls) % 200 == 0:
                print(f"    ep{ep + 1} step {len(ls)}/{steps_per_ep} loss={np.mean(ls[-200:]):.4f} tf={tf(step):.2f} "
                      f"gate={float(out['alpha'].detach().mean()):.3f} "
                      + (f"beta={float(out['beta'].detach().mean()):.3f} " if "beta" in out else "")
                      + f"{(time.time() - t0) / len(ls):.3f}s/step "
                      f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB" + (f" modes={n_modes}" if conflict else ""), flush=True)
            if debug and step >= total:
                break
        mon, _ = evaluate(model, R, va, args.policy if args.policy != "featzoom" else "featzoom", dev, max_refs=args.monitor_refs, rows_per_batch=args.eval_rows)
        hist.append({"epoch": ep + 1, "loss": float(np.mean(ls)), "monitor_oiou_round1": mon["round1"]["oiou"],
                     "monitor_oiou_final": mon["final"]["oiou"], "gate": mon["gate_mean"], "sec": round(time.time() - t0, 1)})
        print(f"  ep{ep + 1} loss={np.mean(ls):.4f} monitor({args.monitor_refs} refs) round1={mon['round1']['oiou']:.4f} "
              f"final={mon['final']['oiou']:.4f} gate={mon['gate_mean']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if debug:
            break
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    stem = ("debug_" if debug else "") + args.name
    torch.save({k: v for k, v in model.state_dict().items()}, Path(args.ckpt_dir) / f"{stem}.pt")
    evals, per = {}, {}
    for pol in [args.policy] + [p for p in args.extra_eval_policies.split(",") if p]:
        evals[pol], per[pol] = evaluate(model, R, va, pol, dev, max_refs=(args.monitor_refs if debug else None), rows_per_batch=args.eval_rows)
        print(f"[DETRIS-Refiner eval {args.eval_split}] {pol}: round1={evals[pol]['round1']['oiou']:.4f} "
              f"final={evals[pol]['final']['oiou']:.4f}", flush=True)
    res = {"name": args.name, "method": "DETRIS-L + second-pass refiner", "dataset": args.dataset, "eval_split": args.eval_split,
           "args": vars(args), "params_trainable": n_params, "evals": evals, "history": hist,
           "train_minutes": (time.time() - t_start) / 60, "debug": debug, "detris": info, "provenance": provenance.collect(),
           **({"conflict_modes": n_modes} if conflict else {})}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(args.out) / f"{stem}.json", "w"), indent=1)
    json.dump(per, open(Path(args.out) / f"{stem}_per_sentence.json", "w"))


if __name__ == "__main__":
    main()
