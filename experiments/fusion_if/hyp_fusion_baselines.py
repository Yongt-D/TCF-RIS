"""
Established fusion rules as baselines for TCF, computed from the dumped probability maps (CPU). They fuse the same
sources as TCF (host refined map + experts), threshold-calibrated as in hyp_pixel.py: l_s = logit p_s - logit t_s.
  static_lr      pixel-level logistic stacking: fused logit = sum_s theta_s l_s + theta_0, fitted by maximum likelihood
                 on uniformly sampled pixels of the development split (2-fold image-parity CV there; all of it for test)
  ds_discount    Dempster-Shafer combination of the calibrated probabilities sigma(l_s), each source discounted by a
                 static reliability alpha_s = its P@0.5 on the development split; foreground where m(fg) > m(bg)
  staple         STAPLE (Warfield et al., 2004) on the sources' binary masks, run per expression (EM over the 2^M
                 mask patterns, 20 iterations, prior = mean foreground fraction of the masks)
  conf_weighted  per-input weights proportional to each model's own confidence c_s (mean probability inside its mask)
  mean_logit_cal equal weights (= TCF with gamma = 0), as a consistency check against hyp_pixel.py
Writes experiments/fusion_if/analysis/hyp_fusionbase_<tag>.json (results and per-sentence I/U) and, with --fit-out,
the parameters fitted on the development split (for --fit-from on test).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from pycocotools import mask as maskUtils

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_select import metrics
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fuse import fit_logistic
from experiments.fusion_if.hyp_arbitrate import RES

NPIX = 400   # sampled pixels per expression for the stacking fit


def load_conf(spec):
    """file:key:field (second-round eval, e.g. host conff) or expert_json:field (per_sentence)."""
    parts = spec.split(":")
    if len(parts) == 3:
        f, k, fld = parts; d = json.load(open(RES / f))[k]; return d["ref_id"], d[fld]
    f, fld = parts; d = json.load(open(f))["per_sentence"]; return d["ref_id"], d[fld]


def gt_mask(refs, n):
    """Ground-truth mask of object n without loading the image (as Refs.__getitem__)."""
    r = refs.refs[n]; im = refs.img[r["image_id"]]; H, W = im["height"], im["width"]
    seg = refs.ann[r["ann_id"]]["segmentation"]
    rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
    m = maskUtils.decode(rle)
    return (m.sum(2) if m.ndim == 3 else m) > 0


def staple(D, iters=20):
    """D: [M, P] bool masks of one expression. EM over the 2^M patterns; returns bool [P]."""
    M = D.shape[0]; code = (D.astype(np.int64) * (1 << np.arange(M))[:, None]).sum(0)
    cnt = np.bincount(code, minlength=1 << M).astype(float); pat = ((np.arange(1 << M)[:, None] >> np.arange(M)) & 1).astype(bool)
    f = float(np.clip(D.mean(), 1e-4, 0.5)); p = np.full(M, 0.9); q = np.full(M, 0.99)
    for _ in range(iters):
        a = f * np.prod(np.where(pat, p, 1 - p), 1); b = (1 - f) * np.prod(np.where(pat, 1 - q, q), 1)
        W = a / np.maximum(a + b, 1e-300)
        sw, sn = (cnt * W).sum(), (cnt * (1 - W)).sum()
        p = np.clip((cnt[:, None] * W[:, None] * pat).sum(0) / max(sw, 1e-9), 1e-4, 1 - 1e-4)
        q = np.clip((cnt[:, None] * (1 - W)[:, None] * ~pat).sum(0) / max(sn, 1e-9), 1e-4, 1 - 1e-4)
    return (W > 0.5)[code]


def ds_combine(P, alpha):
    """P: [M, ...] calibrated probabilities; alpha: [M] reliabilities. Dempster's rule on {fg, bg} with discounting."""
    fg, bg, th = alpha[0] * P[0], alpha[0] * (1 - P[0]), np.full_like(P[0], 1 - alpha[0])
    for s in range(1, len(P)):
        f2, b2, t2 = alpha[s] * P[s], alpha[s] * (1 - P[s]), 1 - alpha[s]
        K = fg * b2 + bg * f2; Z = np.maximum(1 - K, 1e-12)
        fg, bg, th = (fg * f2 + fg * t2 + th * f2) / Z, (bg * b2 + bg * t2 + th * b2) / Z, th * t2 / Z
    return fg > bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--source", nargs="+", required=True, help="name=subdir:key:threshold, the fused sources (host refined first)")
    ap.add_argument("--conf", nargs="+", required=True, help="name=spec per source: file:key:field or expert_json:field")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--fit-out", default="", help="development split: write the fitted parameters here")
    ap.add_argument("--fit-from", default="", help="test split: parameters fitted on the development split")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        raise SystemExit("test splits need --allow-test")
    src = {}
    for s in args.source:
        nm, rest = s.split("=", 1); sub, key, thr = rest.split(":"); src[nm] = (Path(args.maps_root) / sub, key, float(thr))
    names = list(src); M = len(names)
    refs = Refs(args.dataset, args.split)
    conf = {}
    for s in args.conf:
        nm, spec = s.split("=", 1); rid, c = load_conf(spec); conf[nm] = (rid, np.array(c, float))
    order, imgs = [], []
    for r in refs.refs:
        order += [int(r["ref_id"])] * len(r["sentences"]); imgs += [int(r["image_id"])] * len(r["sentences"])
    for nm in names:
        assert [int(x) for x in conf[nm][0]] == order, f"sentence order differs: conf {nm}"
    par = np.array(imgs) % 2

    def sentences():
        j = 0
        for n in range(len(refs)):
            g = gt_mask(refs, n); rid = int(refs.refs[n]["ref_id"])
            Q = {nm: np.load(d / f"{rid}.npz")[key] for nm, (d, key, thr) in src.items()}
            for k in range(len(refs.refs[n]["sentences"])):
                yield j, g, {nm: Q[nm][k] for nm in names}
                j += 1

    # ---- parameters: stacking weights and DS reliabilities from the development split
    if args.fit_from:
        prm = json.load(open(args.fit_from)); assert prm["names"] == names, "fitted for other sources"
        theta = {"all": np.array(prm["theta"])}; alpha = np.array(prm["alpha"]); mode = f"parameters from {args.fit_from}"
    else:
        rng = np.random.default_rng(0); Xs, ys, ps, hits = [], [], [], np.zeros((M, len(order)))
        for j, g, Q in sentences():
            idx = rng.integers(0, g.size, NPIX)
            Xs.append(np.stack([logit_cal(Q[nm].reshape(-1)[idx], src[nm][2]) for nm in names], 1)); ys.append(g.reshape(-1)[idx]); ps.append(np.full(NPIX, par[j]))
            for a, nm in enumerate(names):
                m = Q[nm] > np.floor(src[nm][2] * 255); hits[a, j] = (m & g).sum() / max((m | g).sum(), 1) >= 0.5
        X = np.concatenate(Xs); y = np.concatenate(ys).astype(float); pp = np.concatenate(ps)
        Xb = np.column_stack([X, np.ones(len(X))])
        theta = {"all": fit_logistic(Xb, y, l2=1e-6)}
        for t in (0, 1):
            theta[t] = fit_logistic(Xb[pp != t], y[pp != t], l2=1e-6)
        alpha = hits.mean(1)
        mode = "stacking: 2-fold image-parity CV; DS reliabilities: P@0.5 of each source on this split"
        if args.fit_out:
            Path(args.fit_out).write_text(json.dumps({"names": names, "theta": theta["all"].tolist(), "alpha": alpha.tolist(),
                                                      "npix_per_expression": NPIX, "dataset": args.dataset, "split": args.split}, indent=1))
    variants = ["static_lr", "ds_discount", "staple", "conf_weighted", "mean_logit_cal"]
    I = {v: np.zeros(len(order)) for v in variants}; U = {v: np.zeros(len(order)) for v in variants}
    host_round_wrong = None
    for j, g, Q in sentences():
        L = np.stack([logit_cal(Q[nm], src[nm][2]) for nm in names]); D = np.stack([Q[nm] > np.floor(src[nm][2] * 255) for nm in names])
        th = theta["all"] if args.fit_from else theta[int(par[j])]
        out = {"static_lr": np.tensordot(th[:M], L, 1) + th[M] > 0,
               "ds_discount": ds_combine(1 / (1 + np.exp(-L)), alpha),
               "staple": staple(D.reshape(M, -1)).reshape(g.shape),
               "conf_weighted": np.tensordot(np.array([conf[nm][1][j] for nm in names]), L, 1) > 0,
               "mean_logit_cal": L.mean(0) > 0}
        for v, m in out.items():
            I[v][j] = (m & g).sum(); U[v][j] = (m | g).sum()
        if j % 2000 == 0:
            print(f"sentence {j}/{len(order)}", flush=True)
    res = {v: metrics(I[v], U[v]) for v in variants}
    p_ = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_fusionbase_{args.tag}.json"
    p_.write_text(json.dumps({"maps_root": args.maps_root, "sources": args.source, "conf": args.conf, "dataset": args.dataset, "split": args.split,
                              "mode": mode, "alpha": alpha.tolist(), "theta_all": theta["all"].tolist(), "n": len(order), "results": res,
                              "per_sentence": {"ref_id": order, **{f"I|{v}": I[v].astype(int).tolist() for v in variants},
                                               **{f"U|{v}": U[v].astype(int).tolist() for v in variants}}}))
    for v in variants:
        print(f"{v:15s} " + " ".join(f"{k} {x:.2f}" for k, x in res[v].items()))
    print("wrote", p_)


if __name__ == "__main__":
    main()
