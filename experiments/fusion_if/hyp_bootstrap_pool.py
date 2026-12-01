"""
Pooled paired bootstrap over several (dataset, split) results: the per-sentence I/U of method A and method B are
concatenated across the listed splits and whole images are resampled (COCO image ids are shared by RefCOCO and
RefCOCO+, so an image that occurs in both counts as one cluster). Reports pooled oIoU and mIoU differences A - B.
Each part is dataset:split:specA:specB with spec = file|prefix as file:prefix in hyp_bootstrap.py, written with '@'
instead of ':' between file and prefix (e.g. analysis/hyp_pixel_x.json@select|weighted@2 is split at the first '@').
Writes experiments/fusion_if/analysis/hyp_bootstrap_pool_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_bootstrap import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", required=True, help="dataset:split:fileA@prefixA:fileB@prefixB")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    I_a, U_a, I_b, U_b, ims, parts = [], [], [], [], [], []
    for p in args.part:
        ds, sp, sa, sb = p.split(":", 3)
        ra, Ia, Ua = load(sa.replace("@", ":", 1)); rb, Ib, Ub = load(sb.replace("@", ":", 1))
        assert list(ra) == list(rb), f"sentence order differs: {p}"
        refs = Refs(ds, sp); img = {r["ref_id"]: r["image_id"] for r in refs.refs}
        I_a.append(Ia); U_a.append(Ua); I_b.append(Ib); U_b.append(Ub); ims += [img[int(r)] for r in ra]
        parts.append({"dataset": ds, "split": sp, "a": sa, "b": sb, "n": len(ra),
                      "diff_oIoU": 100 * float(Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum())})
    Ia, Ua, Ib, Ub = map(np.concatenate, (I_a, U_a, I_b, U_b))
    uniq, inv = np.unique(np.array(ims), return_inverse=True)
    sIa, sUa, sIb, sUb = (np.bincount(inv, w, len(uniq)) for w in (Ia, Ua, Ib, Ub))
    dS = np.bincount(inv, Ia / np.maximum(Ua, 1) - Ib / np.maximum(Ub, 1), len(uniq)); nS = np.bincount(inv, minlength=len(uniq)).astype(float)
    d0 = 100 * (Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum()); m0 = 100 * dS.sum() / nS.sum()
    rng = np.random.default_rng(0); ds_, ms_ = [], []
    for _ in range(args.draws):
        c = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        ds_.append(100 * ((c * sIa).sum() / (c * sUa).sum() - (c * sIb).sum() / (c * sUb).sum()))
        ms_.append(100 * (c * dS).sum() / (c * nS).sum())
    ds_, ms_ = np.array(ds_), np.array(ms_)
    out = {"draws": args.draws, "unit": "image (pooled across parts)", "parts": parts, "n_sentences": int(len(Ia)), "n_images": int(len(uniq)),
           "diff_oIoU": float(d0), "ci95": [float(np.percentile(ds_, 2.5)), float(np.percentile(ds_, 97.5))], "p_le_0": float((ds_ <= 0).mean()),
           "diff_mIoU": float(m0), "ci95_mIoU": [float(np.percentile(ms_, 2.5)), float(np.percentile(ms_, 97.5))], "p_le_0_mIoU": float((ms_ <= 0).mean())}
    print(f"pooled ({len(parts)} parts, {len(Ia)} sentences, {len(uniq)} images): oIoU {d0:+.2f} [{out['ci95'][0]:+.2f}, {out['ci95'][1]:+.2f}] | "
          f"mIoU {m0:+.2f} [{out['ci95_mIoU'][0]:+.2f}, {out['ci95_mIoU'][1]:+.2f}]")
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_bootstrap_pool_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
