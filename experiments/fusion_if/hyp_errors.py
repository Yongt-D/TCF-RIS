"""
Error decomposition of per-sentence results: sentences with IoU < 0.5 ("wrong target") versus the rest, and their
share of the error mass sum(U - I) that oIoU charges. Each result is name=file:prefix as in hyp_bootstrap.py. CPU only.
Writes experiments/fusion_if/analysis/hyp_errors_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.hyp_bootstrap import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", nargs="+", required=True, help="name=file:prefix")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = {"results": {}}
    for s in args.spec:
        nm, sp = s.split("=", 1); _, I, U = load(sp); iou = I / np.maximum(U, 1); w = iou < 0.5
        err = U - I
        res = {"n": int(len(I)), "oIoU": 100 * float(I.sum() / U.sum()), "wrong_target_%": 100 * float(w.mean()),
               "wrong_target_share_of_error_%": 100 * float(err[w].sum() / err.sum()),
               "mean_iou_of_correct": float(iou[~w].mean())}
        out["results"][nm] = {"spec": sp, **res}
        print(f"{nm}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()))
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_errors_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
