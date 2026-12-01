"""
Breakdown of per-sentence results by object size: GT mask area / image area, bins by GT mask area fraction
(small < 0.05 <= medium < 0.2 <= large). Each result is name=file:prefix as in hyp_bootstrap.py. CPU only.
Writes experiments/fusion_if/analysis/hyp_size_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from pycocotools import mask as maskUtils

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_bootstrap import load

SIZE_BINS = ((0.0, 0.05, "small"), (0.05, 0.2, "medium"), (0.2, 1.01, "large"))   


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", nargs="+", required=True, help="name=file:prefix (as hyp_bootstrap.py)")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        raise SystemExit("test splits need --allow-test")
    refs = Refs(args.dataset, args.split); af = {}
    for r in refs.refs:
        im = refs.img[r["image_id"]]; H, W = im["height"], im["width"]
        seg = refs.ann[r["ann_id"]]["segmentation"]
        rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
        m = maskUtils.decode(rle); m = (m.sum(2) if m.ndim == 3 else m) > 0
        af[int(r["ref_id"])] = float(m.sum()) / (H * W)
    out = {"dataset": args.dataset, "split": args.split, "bins": SIZE_BINS, "results": {}}
    for s in args.spec:
        nm, sp = s.split("=", 1); rid, I, U = load(sp)
        a = np.array([af[int(r)] for r in rid]); iou = I / np.maximum(U, 1); res = {}
        for lo, hi, b in SIZE_BINS + ((0.0, 1.01, "all"),):
            k = (a >= lo) & (a < hi)
            res[b] = {"n": int(k.sum()), "oIoU": 100 * float(I[k].sum() / U[k].sum()), "mIoU": 100 * float(iou[k].mean()),
                      "P@0.5": 100 * float((iou[k] >= 0.5).mean()), "share_of_U_%": 100 * float(U[k].sum() / U.sum())}
        out["results"][nm] = {"spec": sp, **res}
        print(f"{nm:12s} " + "  ".join(f"{b} n={res[b]['n']} oIoU {res[b]['oIoU']:.2f} mIoU {res[b]['mIoU']:.2f} P@.5 {res[b]['P@0.5']:.2f} U% {res[b]['share_of_U_%']:.1f}"
                                     for *_, b in SIZE_BINS + ((0, 0, "all"),)))
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_size_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
