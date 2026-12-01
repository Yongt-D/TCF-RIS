"""
Select-then-refine fusion of target hypotheses (CPU, from stored per-sentence I/U).
Candidates per sentence: the host's round-1 answer and each expert's answer. A logistic arbiter (the features of
hyp_fuse.py: source one-hot, confidence, #agreeing sources, mean box IoU with the others, box area, conf x #agree) is
trained to predict whether a candidate's own round-1 mask reaches IoU >= 0.5, and the highest-scoring candidate is the
chosen target. Output mask:
  - chosen target agrees with the host's box (IoU >= 0.5): the host's refined mask (second round at its own box);
  - otherwise: the chosen expert's own mask ("adopt"), or, with an expert's second-round file, the second round run
    at that expert's box ("refine-at-expert"), reported side by side.
Weights are fitted by 2-fold cross-validation over image-id parity, or (--fit-from) loaded from a JSON written by
--save-weights on another split (for the once-only test confirmation: fit on val, apply on test).
Writes experiments/fusion_if/analysis/hyp_select_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.hyp_arbitrate import RES, box_iou
from experiments.fusion_if.hyp_fuse import fit_logistic
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.detris_refiner import square_box
from experiments.fusion_if.train_detris_refiner import ext_frame


def iou(I, U):
    return I / np.maximum(U, 1)


def metrics(I, U, wrong=None):
    s = iou(I, U)
    out = {"oIoU": 100 * float(I.sum() / U.sum()), "mIoU": 100 * float(s.mean()),
           "P@0.5": 100 * float((s >= 0.5).mean()), "P@0.7": 100 * float((s >= 0.7).mean()),
           "P@0.9": 100 * float((s >= 0.9).mean())}
    if wrong is not None:
        out["fixed_%"] = 100 * float((s[wrong] >= 0.5).mean())
        out["broken_%"] = 100 * float((s[~wrong] < 0.5).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="file:key of the host's second round at its own box "
                    "(I_round1/U_round1, I_final/U_final, pbox, conf1)")
    ap.add_argument("--expert", nargs="+", required=True,
                    help="name=expert_json[=file:key of the second round at the expert's box]")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--frame", type=int, default=448)
    ap.add_argument("--fit-from", default=None, help="weights JSON from --save-weights (no cross-validation)")
    ap.add_argument("--save-weights", default=None, help="fit on all sentences of this split and save the weights")
    ap.add_argument("--refined", default=None, help="file:key whose I_final/U_final replace the host's refined mask (refiner ablation; "
                    "the target choice still uses --own)")
    ap.add_argument("--support", default=None, help="hyp_support.py JSON (source names as here, host = own): adds each "
                    "candidate's support from every source, its max mask IoU with the others and the mean support from the others")
    ap.add_argument("--verifier", default=None, help="verifier.py score JSON (source names as here, host = own): adds each "
                    "candidate's verifier logit, its margin over the best other candidate and its softmax share")
    ap.add_argument("--save-choice", default=None, help="write the per-sentence choice (for hyp_pixel.py --select)")
    ap.add_argument("--l2", type=float, default=1e-2, help="L2 penalty of the logistic arbiter")
    ap.add_argument("--agree-thr", type=float, default=0.5, help="box IoU at which two targets count as the same object")
    ap.add_argument("--drop", default="", help="comma-separated feature groups to leave out: onehot,conf,agree,area,verifier")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        raise SystemExit("test splits need --allow-test")
    f, k = args.own.split(":"); o = json.load(open(RES / f))[k]
    refs = Refs(args.dataset, args.split)
    hw = {r["ref_id"]: (refs.img[r["image_id"]]["height"], refs.img[r["image_id"]]["width"]) for r in refs.refs}
    img = {r["ref_id"]: r["image_id"] for r in refs.refs}
    n = len(o["ref_id"])
    names = ["own"]
    B = [np.array(o["pbox"], float)]
    C = [np.array(o["conf1"], float)]
    I1 = [np.array(o["I_round1"], float)]; U1 = [np.array(o["U_round1"], float)]
    if args.refined:
        fr_, kr_ = args.refined.split(":"); rf = json.load(open(RES / fr_))[kr_]
        assert rf["ref_id"] == o["ref_id"], "sentence order differs: --refined"
        I2 = [np.array(rf["I_final"], float)]; U2 = [np.array(rf["U_final"], float)]
    else:
        I2 = [np.array(o["I_final"], float)]; U2 = [np.array(o["U_final"], float)]
    have2 = [True]
    for s in args.expert:
        nm, ej, *fk = s.split("=", 2); ps = json.load(open(ej))["per_sentence"]
        assert ps["ref_id"] == o["ref_id"], f"sentence order differs: {nm}"
        fr = torch.tensor([ext_frame(b, *hw[int(r)], args.frame) for r, b in zip(ps["ref_id"], ps["box"])])
        B.append(square_box(fr.clamp(0, 1), 1.25, 0.2).numpy()); C.append(np.array(ps["conf_mean"], float))
        I1.append(np.array(ps["I"], float)); U1.append(np.array(ps["U"], float)); names.append(nm)
        if fk:
            f2, k2 = fk[0].split(":"); d = json.load(open(RES / f2))[k2]
            assert d["ref_id"] == o["ref_id"], f"sentence order differs: {s}"
            I2.append(np.array(d["I_final"], float)); U2.append(np.array(d["U_final"], float)); have2.append(True)
        else:
            I2.append(np.zeros(n)); U2.append(np.ones(n)); have2.append(False)
    m = len(names)
    A = np.zeros((m, m, n))
    for a in range(m):
        for b in range(m):
            A[a, b] = box_iou(B[a], B[b]) if a != b else 0.0
    agree = (A >= args.agree_thr).sum(1)
    meaniou = A.sum(1) / max(m - 1, 1)
    area = np.stack([(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) for b in B])
    conf = np.stack(C)
    X = np.stack([np.column_stack([np.eye(m)[[a] * n], conf[a], agree[a], meaniou[a], area[a], conf[a] * agree[a]])
                  for a in range(m)])                                                 # [m,n,F]
    feat_names = "one-hot source, confidence, #agreeing sources, mean box IoU with others, box area, conf x #agree"
    groups = [["onehot"]] * m + [["conf"], ["agree"], ["agree"], ["area"], ["conf", "agree"]]   # feature groups per column
    if args.support:
        sp = json.load(open(args.support))["per_sentence"]; assert sp["ref_id"] == [int(r) for r in o["ref_id"]], "sentence order differs: --support"
        mi = lambda a_, b_: np.array(sp[f"maskiou|{min(a_, b_)}|{max(a_, b_)}"], float)
        extra = []
        for a in range(m):
            sup = [np.array(sp[f"support|{names[a]}|{names[b]}"], float) for b in range(m)]
            others = [b for b in range(m) if b != a]
            extra.append(np.column_stack(sup + [np.max([mi(names[a], names[b]) for b in others], 0), np.mean([sup[b] for b in others], 0)]))
        X = np.concatenate([X, np.stack(extra)], 2)
        feat_names += "; support of the candidate's mask by every source, max mask IoU with others, mean support by the others"
        groups += [["support"]] * (X.shape[2] - len(groups))
    if args.verifier:
        vp = json.load(open(args.verifier))["per_sentence"]; assert vp["ref_id"] == [int(r) for r in o["ref_id"]], "sentence order differs: --verifier"
        V = np.stack([np.array(vp[f"ver|{nm}"], float) for nm in names])
        Pv = np.exp(V - V.max(0)); Pv /= Pv.sum(0)
        X = np.concatenate([X, np.stack([np.column_stack([V[a], V[a] - np.delete(V, a, 0).max(0), Pv[a]]) for a in range(m)])], 2)
        feat_names += "; verifier logit, its margin over the best other candidate, softmax share"
        groups += [["verifier"]] * 3
    drop = {g for g in args.drop.split(",") if g}
    keep = np.array([not (set(g) & drop) for g in groups]); X = X[:, :, keep]
    onehot = np.array([g == ["onehot"] for g in groups])[keep]
    if drop:
        feat_names += f"; dropped groups: {sorted(drop)}"
    I1, U1, I2, U2 = map(np.stack, (I1, U1, I2, U2))
    y = (iou(I1, U1) >= 0.5).astype(float)

    def fit(sel):
        Xf = X[:, sel].reshape(-1, X.shape[-1]); mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        sd[onehot] = 1.0; mu[onehot] = 0.0
        w = fit_logistic(np.column_stack([(Xf - mu) / sd, np.ones(len(Xf))]), y[:, sel].reshape(-1), l2=args.l2)
        return {"names": names, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}

    def score(W, sel):
        assert W["names"] == names, f"weights were fitted for sources {W['names']}"
        mu, sd, w = np.array(W["mu"]), np.array(W["sd"]), np.array(W["w"])
        return np.stack([np.column_stack([(X[a, sel] - mu) / sd, np.ones(sel.sum())]) @ w for a in range(m)])

    choice = np.zeros(n, int); weights = {}; Z = np.zeros((m, n))     # Z: arbiter logit of every candidate (held out)
    if args.fit_from:
        W = json.load(open(args.fit_from)); allm = np.ones(n, bool)
        Z[:] = score(W, allm); choice[:] = Z.argmax(0); weights["loaded"] = args.fit_from; mode = f"weights from {args.fit_from}"
    else:
        fold = np.array([img[int(r)] % 2 for r in o["ref_id"]])
        for t in (0, 1):
            W = fit(fold != t); weights[f"fold{t}"] = W
            Z[:, fold == t] = score(W, fold == t); choice[fold == t] = Z[:, fold == t].argmax(0)
        mode = "2-fold cross-validation over image-id parity"
    if args.save_weights:
        Path(args.save_weights).write_text(json.dumps(fit(np.ones(n, bool)), indent=1))
    idx = np.arange(n)
    same = np.ones(n, bool)
    for a in range(1, m):
        sel = choice == a; same[sel] = A[a, 0][sel] >= args.agree_thr
    wrong = iou(I1[0], U1[0]) < 0.5
    sw = ~same
    res = {"own_round1": metrics(I1[0], U1[0], wrong), "own_refined": metrics(I2[0], U2[0], wrong),
           "select_round1": metrics(I1[choice, idx], U1[choice, idx], wrong),
           "select_then_refine_adopt": metrics(np.where(same, I2[0], I1[choice, idx]), np.where(same, U2[0], U1[choice, idx]), wrong)}
    if all(have2[c] for c in set(choice[sw].tolist())):
        res["select_then_refine_at_expert"] = metrics(np.where(same, I2[0], I2[choice, idx]), np.where(same, U2[0], U2[choice, idx]), wrong)
    variants = {"own_round1": (I1[0], U1[0]), "own_refined": (I2[0], U2[0]), "select_round1": (I1[choice, idx], U1[choice, idx]),
                "select_then_refine_adopt": (np.where(same, I2[0], I1[choice, idx]), np.where(same, U2[0], U1[choice, idx]))}
    best = iou(I1, U1).argmax(0)
    res["oracle_round1_choice"] = metrics(I1[best, idx], U1[best, idx], wrong)
    s1 = iou(I1[choice, idx], U1[choice, idx])
    out = {"own": args.own, "refined": args.refined or args.own, "experts": args.expert, "dataset": args.dataset, "split": args.split, "n": n, "fit": mode,
           "features": feat_names, "support": args.support, "verifier": args.verifier, "l2": args.l2, "agree_thr": args.agree_thr, "drop": sorted(drop),
           "switched_%": 100 * float(sw.mean()),
           "switched_by_source_%": {nm: 100 * float((sw & (choice == a)).mean()) for a, nm in enumerate(names) if a},
           "switched_right_%": 100 * float((s1[sw] >= 0.5).mean()) if sw.any() else None,
           "switched_host_was_right_%": 100 * float((~wrong[sw]).mean()) if sw.any() else None,
           "results": res, "weights": weights}
    if args.save_choice:
        agree_c = [[int(b) for b in range(m) if b == choice[i] or A[choice[i], b, i] >= args.agree_thr] for i in range(n)]
        Path(args.save_choice).write_text(json.dumps({"names": names, "own": args.own, "experts": args.expert, "fit": mode,
            "per_sentence": {"ref_id": [int(r) for r in o["ref_id"]], "choice": choice.tolist(),
                             "agree_with_choice": agree_c, "same_as_host": same.tolist(),
                             **{f"score|{nm}": [round(float(x), 4) for x in Z[a]] for a, nm in enumerate(names)},
                             **{f"{c_}|{v_}": [int(x) for x in arr] for v_, (iv, uv) in variants.items() for c_, arr in (("I", iv), ("U", uv))}}}))
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_select_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "weights"}, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
