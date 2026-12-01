"""
Results by agreement pattern among the models' targets (CPU). Boxes are put into the host's 448 frame and squared
exactly as in hyp_select.py; two targets agree if their box IoU >= 0.5. Patterns for host + 2 experts:
  all_agree        every pair agrees
  host_with_one    the host agrees with exactly one expert
  experts_vs_host  the two experts agree with each other, not with the host
  all_differ       no pair agrees
(two sources: agree / differ). For each pattern: share of sentences, the host's wrong-target rate, and oIoU / mIoU /
P@0.5 of every listed method (name=file:prefix as in hyp_bootstrap.py).
Writes experiments/fusion_if/analysis/hyp_conflict_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.hyp_arbitrate import RES, box_iou
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.detris_refiner import square_box
from experiments.fusion_if.train_detris_refiner import ext_frame
from experiments.fusion_if.hyp_bootstrap import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="file:key of the host's eval (pbox)")
    ap.add_argument("--expert", nargs="+", required=True, help="name=expert_json")
    ap.add_argument("--spec", nargs="+", required=True, help="name=file:prefix")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--frame", type=int, default=448)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        raise SystemExit("test splits need --allow-test")
    f, k = args.own.split(":"); o = json.load(open(RES / f))[k]
    refs = Refs(args.dataset, args.split)
    hw = {r["ref_id"]: (refs.img[r["image_id"]]["height"], refs.img[r["image_id"]]["width"]) for r in refs.refs}
    B = [np.array(o["pbox"], float)]
    for s in args.expert:
        nm, ej = s.split("=", 1); ps = json.load(open(ej))["per_sentence"]; assert ps["ref_id"] == o["ref_id"]
        fr = torch.tensor([ext_frame(b, *hw[int(r)], args.frame) for r, b in zip(ps["ref_id"], ps["box"])])
        B.append(square_box(fr.clamp(0, 1), 1.25, 0.2).numpy())
    m = len(B); ag = {(a, b): box_iou(B[a], B[b]) >= 0.5 for a in range(m) for b in range(a + 1, m)}
    n = len(o["ref_id"])
    if m == 3:
        pat = np.where(ag[(0, 1)] & ag[(0, 2)] & ag[(1, 2)], "all_agree",
              np.where(ag[(0, 1)] ^ ag[(0, 2)], "host_with_one",
              np.where(ag[(1, 2)] & ~ag[(0, 1)] & ~ag[(0, 2)], "experts_vs_host", "all_differ")))
        # host agrees with both experts but they disagree with each other (box IoU is not transitive): count as host_with_one
        pat = np.where(ag[(0, 1)] & ag[(0, 2)] & ~ag[(1, 2)], "host_with_one", pat)
    else:
        pat = np.where(ag[(0, 1)], "agree", "differ")
    res = {}; host_iou = None
    S = {}
    for s in args.spec:
        nm, sp = s.split("=", 1); rid, I, U = load(sp); assert [int(r) for r in rid] == [int(r) for r in o["ref_id"]], nm
        S[nm] = (I, U)
    I0, U0 = S[list(S)[0]]; host_wrong = I0 / np.maximum(U0, 1) < 0.5
    for p in sorted(set(pat.tolist())):
        k_ = pat == p
        res[p] = {"share_%": 100 * float(k_.mean()), "n": int(k_.sum()), "first_spec_wrong_%": 100 * float(host_wrong[k_].mean()),
                  "share_of_first_spec_error_%": 100 * float((U0 - I0)[k_].sum() / (U0 - I0).sum()), "methods": {}}
        for nm, (I, U) in S.items():
            iou = I[k_] / np.maximum(U[k_], 1)
            res[p]["methods"][nm] = {"oIoU": 100 * float(I[k_].sum() / U[k_].sum()), "mIoU": 100 * float(iou.mean()), "P@0.5": 100 * float((iou >= 0.5).mean())}
        print(f"{p:16s} {res[p]['share_%']:5.1f}% of sentences, first spec wrong {res[p]['first_spec_wrong_%']:5.1f}%, "
              f"{res[p]['share_of_first_spec_error_%']:5.1f}% of its error | " +
              "  ".join(f"{nm} {v['oIoU']:.2f}/{v['mIoU']:.2f}/{v['P@0.5']:.1f}" for nm, v in res[p]["methods"].items()))
    out = {"dataset": args.dataset, "split": args.split, "own": args.own, "experts": args.expert, "specs": args.spec, "patterns": res}
    p_ = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_conflict_{args.tag}.json"
    p_.write_text(json.dumps(out, indent=1)); print("wrote", p_)


if __name__ == "__main__":
    main()
