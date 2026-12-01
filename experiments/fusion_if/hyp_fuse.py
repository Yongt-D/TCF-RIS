"""
Learned decision-level fusion of target hypotheses (CPU). Per sentence the candidates are the host's own box and each
expert's box; each candidate is scored by the second round run at that box (stored per-sentence I/U). A logistic
model predicts, per candidate, whether its second-round mask reaches IoU >= 0.5, from: its source (one-hot), its
source's confidence (host: round-1 mask mean probability; expert: its mask mean probability), how many other
sources agree with it (box IoU >= 0.5), its mean box IoU with the other sources, and its box area. The candidate with
the highest predicted probability is chosen. Weights are fitted by 2-fold cross-validation over image ids (fit on one
half, apply to the other). With --round1 the candidates are scored by their own round-1 masks instead (the host's
round 1 and each expert's mask): the same arbiter as a plain ensemble-selection baseline without the second round.
Writes experiments/fusion_if/analysis/hyp_fuse_<tag>.json.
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


def fit_logistic(X, y, l2=1e-2, iters=300):
    """Plain L2-regularised logistic regression by Newton steps (X already standardised, bias column included)."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="file:key of the second round at the host's own box (with pbox, conf1)")
    ap.add_argument("--source", nargs="+", required=True,
                    help="name=expert_json=file:key: expert boxes/confidences and the second round run at the expert's box")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--frame", type=int, default=448)
    ap.add_argument("--round1", action="store_true", help="score candidates by their own round-1 masks (no second round)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    f, k = args.own.split(":"); o = json.load(open(RES / f))[k]
    refs = Refs(args.dataset, args.split)
    hw = {r["ref_id"]: (refs.img[r["image_id"]]["height"], refs.img[r["image_id"]]["width"]) for r in refs.refs}
    img = {r["ref_id"]: r["image_id"] for r in refs.refs}
    n = len(o["ref_id"])
    names, B, C, I, U = ["own"], [np.array(o["pbox"], float)], [np.array(o["conf1"], float)], \
        [np.array(o["I_round1" if args.round1 else "I_final"], float)], [np.array(o["U_round1" if args.round1 else "U_final"], float)]
    for s in args.source:
        nm, ej, *fk = s.split("=", 2); ps = json.load(open(ej))["per_sentence"]
        if args.round1:
            d = {"ref_id": ps["ref_id"], "I_final": ps["I"], "U_final": ps["U"]}
        else:
            f2, k2 = fk[0].split(":"); d = json.load(open(RES / f2))[k2]
        assert ps["ref_id"] == o["ref_id"] == d["ref_id"], f"sentence order differs: {nm}"
        fr = torch.tensor([ext_frame(b, *hw[int(r)], args.frame) for r, b in zip(ps["ref_id"], ps["box"])])
        B.append(square_box(fr.clamp(0, 1), 1.25, 0.2).numpy()); C.append(np.array(ps["conf_mean"], float))
        I.append(np.array(d["I_final"], float)); U.append(np.array(d["U_final"], float)); names.append(nm)
    m = len(names)
    A = np.zeros((m, m, n))
    for a in range(m):
        for b in range(m):
            A[a, b] = box_iou(B[a], B[b]) if a != b else 0.0
    agree = (A >= 0.5).sum(1)                                                       # [m,n] other sources agreeing
    meaniou = A.sum(1) / max(m - 1, 1)
    area = np.stack([(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) for b in B])
    conf = np.stack(C)
    iou = np.stack(I) / np.maximum(np.stack(U), 1)
    feats = []
    for a in range(m):
        onehot = np.zeros((n, m)); onehot[:, a] = 1
        feats.append(np.column_stack([onehot, conf[a], agree[a], meaniou[a], area[a], conf[a] * agree[a]]))
    X = np.stack(feats)                                                             # [m,n,F]
    y = (iou >= 0.5).astype(float)
    fold = np.array([img[int(r)] % 2 for r in o["ref_id"]])
    choice = np.zeros(n, int); weights = {}
    for test in (0, 1):
        fit = fold != test
        Xf = X[:, fit].reshape(-1, X.shape[-1]); mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        sd[:m] = 1.0; mu[:m] = 0.0                                                  # keep one-hot columns as they are
        Z = lambda x: np.column_stack([(x - mu) / sd, np.ones(len(x))])
        w = fit_logistic(Z(Xf), y[:, fit].reshape(-1))
        score = np.stack([Z(X[a]) @ w for a in range(m)])
        choice[fold == test] = score.argmax(0)[fold == test]
        weights[f"fold{test}"] = [round(float(v), 4) for v in w]
    idx = np.arange(n)
    Is, Us = np.stack(I)[choice, idx], np.stack(U)[choice, idx]
    met = lambda I_, U_: {"oIoU": 100 * float(I_.sum() / U_.sum()), "P@0.5": 100 * float((I_ / np.maximum(U_, 1) >= 0.5).mean()),
                          "P@0.9": 100 * float((I_ / np.maximum(U_, 1) >= 0.9).mean())}
    best = iou.argmax(0)
    out = {"own": args.own, "sources": args.source, "n": n, "scored_on": "round-1 masks" if args.round1 else "second round",
           "features": "one-hot source, confidence, #agreeing sources, mean box IoU with others, box area, conf x #agree",
           "own_only": met(I[0], U[0]), "fused_2fold_cv": met(Is, Us),
           "chosen_share_%": {nm: 100 * float((choice == a).mean()) for a, nm in enumerate(names)},
           "oracle_choice": met(np.stack(I)[best, idx], np.stack(U)[best, idx]), "weights": weights}
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_fuse_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1)); print(json.dumps({k_: v for k_, v in out.items() if k_ != "weights"}, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
