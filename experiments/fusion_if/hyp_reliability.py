"""
Quality of the arbiter's target reliabilities sigma(z_s) (CPU). For every candidate (expression x model), the label is
whether that model's own round-1 mask reaches IoU >= 0.5. Reports, per arbiter variant (choice files written by
hyp_select.py --save-choice, cross-validated scores score|<model>): AUROC over all candidates and over expressions on
which the models disagree (not every candidate correct and not every candidate wrong), expected calibration error
(10 equal-width bins), Brier score, and the accuracy of the top-scoring target on expressions where at least one model
is right. Also writes reliability-diagram bins for the variants listed in --diagram.
Writes experiments/fusion_if/analysis/hyp_reliability_<tag>.json and paper/data/reliability_<tag>_<variant>.dat.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.hyp_arbitrate import RES


def auroc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="file:key of the host's eval (I_round1, U_round1)")
    ap.add_argument("--expert", nargs="+", required=True, help="name=expert_json (per_sentence I, U)")
    ap.add_argument("--variant", nargs="+", required=True, help="name=choice_json")
    ap.add_argument("--diagram", nargs="*", default=[], help="variant names whose reliability-diagram bins are written")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    f, k = args.own.split(":"); o = json.load(open(RES / f))[k]
    names = ["own"]; Y = [np.array(o["I_round1"], float) / np.maximum(np.array(o["U_round1"], float), 1) >= 0.5]
    for e in args.expert:
        nm, ej = e.split("=", 1); ps = json.load(open(ej))["per_sentence"]; assert ps["ref_id"] == o["ref_id"]
        names.append(nm); Y.append(np.array(ps["I"], float) / np.maximum(np.array(ps["U"], float), 1) >= 0.5)
    Y = np.stack(Y).astype(float)                      # [m, n]
    anyc = Y.max(0) > 0; allc = Y.min(0) > 0; disagree = anyc & ~allc
    out = {"names": names, "n_expressions": int(Y.shape[1]), "disagreement_share_%": 100 * float(disagree.mean()), "variants": {}}
    datdir = REPO_ROOT / "paper" / "data"
    for v in args.variant:
        vn, cf = v.split("=", 1); ch = json.load(open(cf)); assert ch["names"] == names, (ch["names"], names)
        Z = np.stack([np.array(ch["per_sentence"][f"score|{nm}"], float) for nm in names]); P = 1 / (1 + np.exp(-Z))
        p, y = P.reshape(-1), Y.reshape(-1); dmask = np.repeat(disagree[None], len(names), 0).reshape(-1)
        bins = np.minimum((p * 10).astype(int), 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        top = Z.argmax(0); topacc = float(Y[top, np.arange(Y.shape[1])][anyc].mean())
        out["variants"][vn] = {"choice": cf, "auroc_all": auroc(p, y), "auroc_disagree": auroc(p[dmask], y[dmask]), "ece": float(ece),
                               "brier": float(((p - y) ** 2).mean()), "top_target_acc_%": 100 * topacc}
        print(f"{vn:12s} AUROC {out['variants'][vn]['auroc_all']:.3f} | AUROC(disagree) {out['variants'][vn]['auroc_disagree']:.3f} | "
              f"ECE {ece:.3f} | Brier {out['variants'][vn]['brier']:.3f} | top-target acc {100 * topacc:.2f}%")
        if vn in args.diagram:
            with open(datdir / f"reliability_{args.tag}_{vn}_hist.dat", "w") as fh:   # distribution of sigma(z) for right / wrong targets
                fh.write("center right wrong\n")
                hb = np.minimum((p * 20).astype(int), 19)
                for b in range(20):
                    fh.write(f"{(b + 0.5) / 20:.3f} {((hb == b) & (y == 1)).sum() / max((y == 1).sum(), 1):.5f} {((hb == b) & (y == 0)).sum() / max((y == 0).sum(), 1):.5f}\n")
            with open(datdir / f"reliability_{args.tag}_{vn}.dat", "w") as fh:
                fh.write("conf acc n\n")
                for b in range(10):
                    if (bins == b).sum() >= 20:
                        fh.write(f"{p[bins == b].mean():.4f} {y[bins == b].mean():.4f} {(bins == b).sum()}\n")
    pth = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_reliability_{args.tag}.json"
    pth.write_text(json.dumps(out, indent=1)); print("wrote", pth)


if __name__ == "__main__":
    main()
