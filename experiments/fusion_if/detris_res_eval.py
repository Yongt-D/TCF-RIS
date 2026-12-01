"""
Published DETRIS-L, RefCOCO val, eval only: round 1 alone (bf16, same path as Rounds.round1) at several letterbox
input sizes. Inference-only higher-resolution host control: more pixels for the whole image, no retraining.
Writes experiments/fusion_if/analysis/detris_res_eval.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.detris_refiner import Rounds
from experiments.fusion_if.detris_eval import Refs, PREC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="refcoco", choices=list(DC.CKPT))
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true", help="final runs only: permit a confirmatory split")
    ap.add_argument("--sizes", default="448,504,588,602,616,630")
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--gpu-margin-gb", type=float, default=1.5, help="cap = free GPU memory at start - margin")
    args = ap.parse_args()
    assert args.allow_test or args.split == "val", "development split only"
    dev = torch.device("cuda")
    DC.gpu_guard(args.gpu_margin_gb)
    torch.backends.cuda.matmul.allow_tf32 = True
    detris, tokenize, cfg, info = DC.load(args.dataset, dev)
    sizes = [int(s) for s in args.sizes.split(",")]
    Rs = {G: Rounds(detris, G, 224) for G in sizes}
    refs = Refs(args.dataset, args.split)
    if args.max_refs:
        refs.refs = refs.refs[:args.max_refs]
    I = {G: [] for G in sizes}; U = {G: [] for G in sizes}
    buf = []

    def flush():
        rows = [(im, g, s) for im, g, sents in buf for s in sents]
        cache = {}
        imgs = [cache.setdefault(id(im), im.to(dev)) for im, _, _ in rows]
        words = tokenize([s for *_, s in rows]).to(dev)
        for G, R in Rs.items():
            with torch.no_grad():
                p1 = R.round1(imgs, words)[4]
            for j, (im, g, s) in enumerate(rows):
                H, W = g.shape; _, inv = DC.letterbox_mat(H, W, G); gg = g.to(dev)
                m = DC.warp_affine(p1[j], inv, (H, W), 0.0)[0] > DC.THRESH
                I[G].append(int((m & gg).sum())); U[G].append(int((m | gg).sum()))
        buf.clear()

    for k, (img, g, sents, idx) in enumerate(DataLoader(refs, batch_size=None, num_workers=4)):
        buf.append((img, g, sents))
        if sum(len(b[2]) for b in buf) >= args.rows:
            flush()
        if k % 500 == 0:
            print(f"ref {k}/{len(refs)}", flush=True)
    if buf:
        flush()
    print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    out = {"method": "published DETRIS-L round 1 alone at several input sizes, bf16", "dataset": args.dataset, "split": args.split, "n_sentences": len(I[sizes[0]]), "rows_per_batch": args.rows,
           "results": {}}
    for G in sizes:
        i, u = np.array(I[G], float), np.array(U[G], float)
        iou = i / np.maximum(u, 1)
        out["results"][str(G)] = {"oIoU": 100 * i.sum() / u.sum(), "mIoU": 100 * iou.mean(),
                                   **{f"P@{t}": 100 * float((iou > t).mean()) for t in PREC}}
        print(G, {k: round(v, 2) for k, v in out["results"][str(G)].items()}, flush=True)
    tag = "" if (args.dataset, args.split) == ("refcoco", "val") else f"_{args.dataset}_{args.split}"
    name = ("debug_" if args.max_refs else "") + f"detris_res_eval{tag}.json"
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / name
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
