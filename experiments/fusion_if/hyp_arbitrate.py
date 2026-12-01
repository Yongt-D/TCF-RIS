"""
Choose, per sentence, between the host's own second round (box from the round-1 mask) and the second round run
at an external target hypothesis (policy ext), by simple rules on CPU from stored per-sentence results.
Rules: always own; always ext; ext when the two boxes disagree (IoU < tau); ext when they disagree and the
expert is more confident than the host by more than delta. Thresholds are chosen by 2-fold cross-validation over
image ids (fit on one half, apply to the other), so no val sentence is scored by thresholds fitted on itself.
Writes experiments/fusion_if/analysis/hyp_arbitrate_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs

RES = REPO_ROOT / "experiments" / "fusion_if" / "results_detris"
TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
DELTAS = (-1.0, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2)


def box_iou(a, b):
    lo, hi = np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])
    inter = np.clip(hi - lo, 0, None).prod(1)
    ar = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / np.maximum(ar(a) + ar(b) - inter, 1e-9)


def metrics(I, U):
    iou = I / np.maximum(U, 1)
    return {"oIoU": 100 * I.sum() / U.sum(), "mIoU": 100 * iou.mean(), "P@0.5": 100 * (iou >= 0.5).mean(), "P@0.9": 100 * (iou >= 0.9).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="refiner_refcoco_s7_per_sentence.json:pred", help="file:key of the host's second round")
    ap.add_argument("--ext", required=True, help="file:key of the second round at the external box")
    ap.add_argument("--expert", required=True, help="JSON with per_sentence conf_mean of the expert (same sentence order)")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    f, k = args.own.split(":"); own = json.load(open(RES / f))[k]
    f, k = args.ext.split(":"); ext = json.load(open(RES / f))[k]
    ex = json.load(open(args.expert))["per_sentence"]
    assert own["ref_id"] == ext["ref_id"] == ex["ref_id"], "sentence order differs"
    Io, Uo = np.array(own["I_final"], float), np.array(own["U_final"], float)
    Ie, Ue = np.array(ext["I_final"], float), np.array(ext["U_final"], float)
    agree = box_iou(np.array(ext["box"]), np.array(ext["pbox"]))
    cD, cE = np.array(ext["conf1"]), np.array(ex["conf_mean"])
    refs = Refs(args.dataset, args.split)
    img = {r["ref_id"]: r["image_id"] for r in refs.refs}
    fold = np.array([img[int(r)] % 2 for r in own["ref_id"]])

    def apply(tau, delta):
        return (agree < tau) & (cE - cD > delta)

    def oiou(use, m):
        return np.where(use, Ie, Io)[m].sum() / np.where(use, Ue, Uo)[m].sum()

    out = {"own": args.own, "ext": args.ext, "expert": args.expert, "n": int(len(Io)),
           "agree_lt_0.5_%": 100 * float((agree < 0.5).mean()), "rules": {}}
    out["rules"]["own"] = metrics(Io, Uo)
    out["rules"]["always ext"] = metrics(Ie, Ue)
    for nm, grid in (("ext if disagree", [(t, -9.0) for t in TAUS]), ("ext if disagree and expert more confident", [(t, d) for t in TAUS for d in DELTAS])):
        use = np.zeros(len(Io), bool); chosen = {}
        for test_fold in (0, 1):
            fit = fold != test_fold
            best = max(grid, key=lambda td: oiou(apply(*td), fit))
            chosen[f"fold{test_fold}"] = {"tau": best[0], "delta": best[1]}
            use[fold == test_fold] = apply(*best)[fold == test_fold]
        r = metrics(np.where(use, Ie, Io), np.where(use, Ue, Uo)); r.update(chosen); r["ext_used_%"] = 100 * float(use.mean())
        out["rules"][nm + " (2-fold CV)"] = r
    pick = Ie / np.maximum(Ue, 1) > Io / np.maximum(Uo, 1)
    out["rules"]["oracle per sentence (upper bound)"] = metrics(np.where(pick, Ie, Io), np.where(pick, Ue, Uo))
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_arbitrate_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    for nm, r in out["rules"].items():
        print(f"{nm:52s} " + " ".join(f"{k} {v:.2f}" for k, v in r.items() if isinstance(v, float)))
    print("wrote", p)


if __name__ == "__main__":
    main()
