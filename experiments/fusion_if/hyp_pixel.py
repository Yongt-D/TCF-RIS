"""
Pixel-level fusion baselines and within-target fusion, from dumped probability maps (CPU).
Maps: <maps-root>/<subdir>/<ref_id>.npz, key -> uint8 [S,H,W] (p*255) at the original resolution, written by
lavt_boxes.py / detris_boxes.py / eval_detris_refiner.py --dump-maps. Each source has its own decision threshold (DETRIS
0.35, LAVT 0.5); "calibrated" fusion first shifts every source's logit by the logit of its own threshold, so each
source's own decision boundary maps to 0, then averages and thresholds at 0.
Variants:
  mean_prob@t        mean of the probabilities of the listed sources, threshold t (several t reported)
  mean_logit_cal     mean of threshold-calibrated logits, > 0
  majority           pixel on if more than half of the sources' own binary masks are on (ties: off)
  select:<file>      per-sentence choice from hyp_select.py --save-choice: output the chosen hypothesis's mask
                     (host refined if the chosen target is the host's, else the chosen expert's own mask), and the
                     within-target fusion: calibrated mean over every source whose box agrees with the chosen one
                     (host refined map standing in for the host)
  select|weighted@g  reliability-weighted fusion: calibrated logits of all sources (host refined) weighted by
                     sigma(z_s)^g, z_s = the arbiter's held-out logit that source s's target is right (needs the
                     score|<src> columns of a --save-choice file); g = 0 is the plain calibrated mean, large g approaches
                     hard selection. select|weighted_cv picks g on one image-parity fold and applies it to the other.
Writes experiments/fusion_if/analysis/hyp_pixel_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_select import metrics


def logit_cal(q, thr):
    p = (q.astype(np.float32) + 0.5) / 256.0
    return np.log(p / (1 - p)) - np.log(thr / (1 - thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--source", nargs="+", required=True, help="name=subdir:key:threshold")
    ap.add_argument("--ensemble", nargs="+", default=[], help="comma-separated source names for the plain ensembles")
    ap.add_argument("--select", default="", help="choice JSON from hyp_select.py --save-choice")
    ap.add_argument("--refined", default="", help="source name of the host's refined map (for --select)")
    ap.add_argument("--host1", default="", help="source name of the host's round-1 map (fixed/broken reference)")
    ap.add_argument("--gammas", default="", help="comma-separated exponents g for select|weighted@g (needs --select with scores)")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        raise SystemExit("test splits need --allow-test")
    src = {}
    for s in args.source:
        nm, rest = s.split("=", 1); sub, key, thr = rest.split(":"); src[nm] = (Path(args.maps_root) / sub, key, float(thr))
    ens = [e.split(",") for e in args.ensemble]
    T = [0.3, 0.35, 0.4, 0.45, 0.5]
    variants = [f"{'+'.join(e)}|mean_prob@{t:g}" for e in ens for t in T] + [f"{'+'.join(e)}|mean_logit_cal" for e in ens] + \
               [f"{'+'.join(e)}|majority" for e in ens] + [f"{nm}|own" for nm in src]
    sel = None
    if args.select:
        sel = json.load(open(args.select)); variants += ["select|chosen", "select|within_target_cal", "select|within_target_cal_switch_only"]
    gammas = [float(x) for x in args.gammas.split(",")] if args.gammas else []
    if gammas:
        assert sel is not None and all(f"score|{nm}" in sel["per_sentence"] for nm in sel["names"]), "--gammas needs a choice file with scores"
        variants += [f"select|weighted@{g_:g}" for g_ in gammas]
    refs = Refs(args.dataset, args.split)
    if args.max_refs:
        refs.refs = refs.refs[:args.max_refs]
    I = {v: [] for v in variants}; U = {v: [] for v in variants}; rid_order = []; img_order = []
    j = 0
    for n in range(len(refs)):
        _, g, sents, _ = refs[n]; g = g.numpy(); rid = int(refs.refs[n]["ref_id"])
        Q = {nm: np.load(d / f"{rid}.npz")[key] for nm, (d, key, thr) in src.items()}
        for k in range(len(sents)):
            rid_order.append(rid); img_order.append(int(refs.refs[n]["image_id"]))
            on = {nm: Q[nm][k] > np.floor(thr * 255) for nm, (_, _, thr) in src.items()}
            cal = {}

            def c(nm):
                if nm not in cal:
                    cal[nm] = logit_cal(Q[nm][k], src[nm][2])
                return cal[nm]

            def add(v, m):
                I[v].append(int((m & g).sum())); U[v].append(int((m | g).sum()))

            for e in ens:
                tag = "+".join(e)
                mp = np.mean([Q[nm][k].astype(np.float32) / 255.0 for nm in e], 0)
                for t in T:
                    add(f"{tag}|mean_prob@{t:g}", mp > t)
                add(f"{tag}|mean_logit_cal", np.mean([c(nm) for nm in e], 0) > 0)
                add(f"{tag}|majority", np.sum([on[nm] for nm in e], 0) * 2 > len(e))
            for nm in src:
                add(f"{nm}|own", on[nm])
            if sel is not None:
                ps = sel["per_sentence"]; assert ps["ref_id"][j] == rid, "sentence order differs from the choice file"
                names = sel["names"]; ch = names[ps["choice"][j]]; agree = [names[a] for a in ps["agree_with_choice"][j]]
                same = ps["same_as_host"][j]
                chosen = args.refined if same else ch
                add("select|chosen", on[chosen])
                members = [(args.refined if a == "own" else a) for a in agree]
                fused = np.mean([c(a) for a in members], 0) > 0
                add("select|within_target_cal", fused)
                add("select|within_target_cal_switch_only", on[args.refined] if same else fused)
                if gammas:
                    pz = 1 / (1 + np.exp(-np.array([ps[f"score|{nm}"][j] for nm in names])))
                    mem = [(args.refined if nm == "own" else nm) for nm in names]
                    for g_ in gammas:
                        w = pz ** g_; w = w / w.sum()
                        add(f"select|weighted@{g_:g}", np.sum([w_ * c(m_) for w_, m_ in zip(w, mem)], 0) > 0)
            j += 1
        if n % 500 == 0:
            print(f"ref {n}/{len(refs)}", flush=True)
    wrong = None
    if args.host1:
        i1, u1 = np.array(I[f"{args.host1}|own"], float), np.array(U[f"{args.host1}|own"], float); wrong = i1 / np.maximum(u1, 1) < 0.5
    res = {v: metrics(np.array(I[v], float), np.array(U[v], float), wrong) for v in variants}
    cv = None
    if gammas:
        par = np.array(img_order) % 2; Ig = {g_: np.array(I[f"select|weighted@{g_:g}"], float) for g_ in gammas}
        Ug = {g_: np.array(U[f"select|weighted@{g_:g}"], float) for g_ in gammas}
        Icv, Ucv = np.zeros(len(par)), np.zeros(len(par)); cv = {}
        for t in (0, 1):
            tr = par != t; best = max(gammas, key=lambda g_: Ig[g_][tr].sum() / Ug[g_][tr].sum())
            Icv[~tr], Ucv[~tr] = Ig[best][~tr], Ug[best][~tr]; cv[f"fold{t}_gamma"] = best
        cv["gamma_on_all_val"] = max(gammas, key=lambda g_: Ig[g_].sum() / Ug[g_].sum())
        res["select|weighted_cv"] = metrics(Icv, Ucv, wrong); I["select|weighted_cv"], U["select|weighted_cv"] = Icv.astype(int).tolist(), Ucv.astype(int).tolist()
        variants.append("select|weighted_cv")
    out = {"maps_root": args.maps_root, "sources": args.source, "ensembles": args.ensemble, "select": args.select,
           "dataset": args.dataset, "split": args.split, "n": len(rid_order), "gammas": gammas, "gamma_cv": cv, "results": res,
           "per_sentence": {"ref_id": rid_order, **{f"I|{v}": I[v] for v in variants if v.startswith("select") or v.endswith("mean_logit_cal")},
                            **{f"U|{v}": U[v] for v in variants if v.startswith("select") or v.endswith("mean_logit_cal")}}}
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_pixel_{args.tag}.json"
    p.write_text(json.dumps(out))
    for v in variants:
        print(f"{v:45s} " + " ".join(f"{k} {x:.2f}" for k, x in res[v].items()))
    print("wrote", p)


if __name__ == "__main__":
    main()
