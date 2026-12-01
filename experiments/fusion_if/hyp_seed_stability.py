"""Multi-seed verifier training stability analysis on RefCOCO val (seeds 7, 2024, and 31337).
Writes experiments/fusion_if/analysis/hyp_verifier_seeds_refcoco_val.json.
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.detris_refiner import square_box
from experiments.fusion_if.train_detris_refiner import ext_frame
from experiments.fusion_if.hyp_arbitrate import RES, box_iou
from experiments.fusion_if.hyp_select import metrics, iou as calc_iou
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fusion_baselines import ds_combine, gt_mask
from experiments.fusion_if.hyp_reliability import auroc
from experiments.fusion_if.hyp_supplement import A, RV, CFG, paired_boot, fit_arbiter, score_arbiter, ece_10

SEEDS = [
    ("seed7", "verifier_refcoco_s7", 7),
    ("seed2024", "verifier_refcoco_s2024", 2024),
    ("seed31337", "verifier_refcoco_s31337", 31337),
]


def build_refcoco_features(ver_json_path: Path, include_ver: bool = True, frame: int = 448):
    c = CFG["refcoco"]
    f, k = c["own"].split(":")
    o = json.load(open(RES / f))[k]
    refs = Refs("refcoco", "val")
    hw = {r["ref_id"]: (refs.img[r["image_id"]]["height"], refs.img[r["image_id"]]["width"]) for r in refs.refs}
    img_map = {r["ref_id"]: r["image_id"] for r in refs.refs}
    n = len(o["ref_id"])
    names = ["own"]
    B = [np.array(o["pbox"], float)]
    C = [np.array(o["conf1"], float)]
    I1 = [np.array(o["I_round1"], float)]
    U1 = [np.array(o["U_round1"], float)]
    for nm, ej in c["experts"]:
        ps = json.load(open(ej))["per_sentence"]
        assert ps["ref_id"] == o["ref_id"]
        fr = torch.tensor([ext_frame(b, *hw[int(r)], frame) for r, b in zip(ps["ref_id"], ps["box"])])
        B.append(square_box(fr.clamp(0, 1), 1.25, 0.2).numpy())
        C.append(np.array(ps["conf_mean"], float))
        I1.append(np.array(ps["I"], float))
        U1.append(np.array(ps["U"], float))
        names.append(nm)
    m = len(names)
    A_ = np.zeros((m, m, n))
    for a in range(m):
        for b in range(m):
            A_[a, b] = box_iou(B[a], B[b]) if a != b else 0.0
    agree = (A_ >= 0.5).sum(1)
    meaniou = A_.sum(1) / max(m - 1, 1)
    area = np.stack([(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) for b in B])
    conf = np.stack(C)
    # Pairwise box disagreement (any pair box IoU < 0.5)
    box_dis = np.zeros(n, dtype=bool)
    for a in range(m):
        for b in range(a + 1, m):
            box_dis |= (A_[a, b] < 0.5)

    V = Pv = None
    if include_ver:
        vp = json.load(open(ver_json_path))["per_sentence"]
        assert vp["ref_id"] == o["ref_id"]
        V = np.stack([np.array(vp[f"ver|{nm}"], float) for nm in names])
        Pv = np.exp(V - V.max(0))
        Pv /= Pv.sum(0)

    feats = []
    for a in range(m):
        cols = [np.eye(m)[[a] * n], conf[a], agree[a], meaniou[a], area[a], conf[a] * agree[a]]
        if include_ver:
            cols += [V[a], V[a] - np.delete(V, a, 0).max(0), Pv[a]]
        feats.append(np.column_stack(cols))
    X = np.stack(feats)
    onehot = np.zeros(X.shape[-1], bool)
    onehot[:m] = True
    y = np.stack([calc_iou(I1[a], U1[a]) >= 0.5 for a in range(m)]).astype(float)
    imgs = np.array([img_map[int(r)] for r in o["ref_id"]])
    return {"X": X, "y": y, "imgs": imgs, "onehot": onehot, "box_dis": box_dis}


def cv_scores(F):
    m, n, _ = F["X"].shape
    Z = np.zeros((m, n))
    par = F["imgs"] % 2
    for fold in (0, 1):
        tr = par != fold
        ev = par == fold
        mu, sd, w = fit_arbiter(F["X"][:, tr, :], F["y"][:, tr], F["onehot"])
        Z[:, ev] = score_arbiter(F["X"][:, ev, :], mu, sd, w)
    return Z


def arbiter_stats(Z, y, box_dis):
    P = 1.0 / (1.0 + np.exp(-Z))
    anyc = y.sum(0) > 0
    allc = y.sum(0) == y.shape[0]
    mixed = anyc & (~allc)
    top_idx = P.argmax(0)
    top_ok = y[top_idx, np.arange(y.shape[1])]
    return {
        "auroc_all": float(auroc(P.reshape(-1), y.reshape(-1))),
        "auroc_mixed": float(auroc(P[:, mixed].reshape(-1), y[:, mixed].reshape(-1))),
        "auroc_box_disagree": float(auroc(P[:, box_dis].reshape(-1), y[:, box_dis].reshape(-1))),
        "ece": float(ece_10(P.reshape(-1), y.reshape(-1))),
        "top_target_acc_%": float(100.0 * top_ok[anyc].mean()),
    }


_G = {}


def _init(maps_root, P_by_key, offsets):
    _G["mroot"] = Path(maps_root) / "refcoco_val"
    _G["refs"] = Refs("refcoco", "val")
    _G["srcs"] = CFG["refcoco"]["sources"]
    _G["P_by_key"] = P_by_key
    _G["offsets"] = offsets


def _chunk(n_range):
    mroot = _G["mroot"]; refs = _G["refs"]; srcs = _G["srcs"]
    P_by_key = _G["P_by_key"]; offsets = _G["offsets"]
    rows = []
    for n in n_range:
        g = gt_mask(refs, n)
        rid = int(refs.refs[n]["ref_id"]); img_id = int(refs.refs[n]["image_id"])
        Q = {nm: np.load(mroot / sub / f"{rid}.npz")[key] for nm, sub, key, _ in srcs}
        j0 = offsets[n]
        for k_ in range(len(refs.refs[n]["sentences"])):
            j = j0 + k_
            L = np.stack([logit_cal(Q[nm][k_], thr) for nm, _, _, thr in srcs])
            Pcal = 1.0 / (1.0 + np.exp(-L))
            out = {"mean_logit_cal": L.mean(0) > 0}
            for tag, Pz in P_by_key.items():
                pz = Pz[:, j]
                if tag == "nover":
                    # nover uses gamma=1 (its CV choice in Table 5) AND gamma=2
                    w1 = pz / pz.sum()
                    w2 = (pz ** 2); w2 /= w2.sum()
                    out["nover_g1"] = np.tensordot(w1, L, 1) > 0
                    out["nover_g2"] = np.tensordot(w2, L, 1) > 0
                else:
                    w2 = (pz ** 2); w2 /= w2.sum()
                    out[f"{tag}|tcf_g2"] = np.tensordot(w2, L, 1) > 0
                    out[f"{tag}|ds_g1"] = ds_combine(Pcal, pz)
                    out[f"{tag}|lin_g2"] = np.tensordot(w2, Pcal, 1) > 0.5
            rows.append((j, img_id, {kv: (int((m_ & g).sum()), int((m_ | g).sum())) for kv, m_ in out.items()}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    F_nover = build_refcoco_features(RV / "VER_verifier_refcoco_s7_refcoco_val.json", include_ver=False)
    Z_nover = cv_scores(F_nover)
    P_by_key = {"nover": 1.0 / (1.0 + np.exp(-Z_nover))}

    seed_meta = {}
    for skey, tag, seed in SEEDS:
        vj = RV / f"VER_{tag}_refcoco_val.json"
        tj = RV / f"VERtrain_{tag}.json"
        assert vj.exists() and tj.exists(), f"Missing {vj} or {tj}"
        F = build_refcoco_features(vj, include_ver=True)
        Z = cv_scores(F)
        P_by_key[skey] = 1.0 / (1.0 + np.exp(-Z))
        tr = json.load(open(tj))
        seed_meta[skey] = {
            "seed": seed, "tag": tag,
            "ver_val_acc_%": float(tr["epochs"][-1]["acc"]),
            "arbiter": arbiter_stats(Z, F["y"], F["box_dis"]),
        }

    refs = Refs("refcoco", "val")
    offsets, cur = [], 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    n_sent = cur; n_refs = len(refs)
    step = max(1, (n_refs + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [range(i, min(i + step, n_refs)) for i in range(0, n_refs, step)]

    all_keys = ["mean_logit_cal", "nover_g1", "nover_g2"]
    for skey, _, _ in SEEDS:
        all_keys += [f"{skey}|tcf_g2", f"{skey}|ds_g1", f"{skey}|lin_g2"]

    I = {k: np.zeros(n_sent) for k in all_keys}
    U = {k: np.zeros(n_sent) for k in all_keys}
    imgs = np.zeros(n_sent, int)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.maps_root, P_by_key, offsets)) as ex:
        for chunk_rows in ex.map(_chunk, chunks):
            for j, img_id, d_ in chunk_rows:
                imgs[j] = img_id
                for kv, (iv, uv) in d_.items():
                    I[kv][j] = iv; U[kv][j] = uv
    print(f"Evaluated 3 verifier seeds on RefCOCO val ({n_sent} expr) in {time.time() - t0:.1f}s")

    # Sanity check seed7 against registered dev numbers
    s7_o = metrics(I["seed7|tcf_g2"], U["seed7|tcf_g2"])["oIoU"]
    ref_o = json.load(open(A / "hyp_pixel_weighted_ver_refcoco_val.json"))["results"]["select|weighted@2"]["oIoU"]
    assert abs(s7_o - ref_o) < 1e-3, f"Seed 7 mismatch: {s7_o} vs {ref_o}"

    out = {
        "dataset": "refcoco", "split": "val", "n_expressions": n_sent,
        "baselines": {
            "mean_logit_cal": metrics(I["mean_logit_cal"], U["mean_logit_cal"]),
            "nover_g1": metrics(I["nover_g1"], U["nover_g1"]),
            "nover_g2": metrics(I["nover_g2"], U["nover_g2"]),
            "nover_arbiter": arbiter_stats(Z_nover, F_nover["y"], F_nover["box_dis"]),
        },
        "seeds": {},
        "summary": {},
    }

    for skey, tag, seed in SEEDS:
        res = {
            "tcf_g2": metrics(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"]),
            "ds_dynamic_g1": metrics(I[f"{skey}|ds_g1"], U[f"{skey}|ds_g1"]),
            "linpool_g2": metrics(I[f"{skey}|lin_g2"], U[f"{skey}|lin_g2"]),
        }
        pairs = {
            "tcf_g2 - mean_logit_cal": paired_boot(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"], I["mean_logit_cal"], U["mean_logit_cal"], imgs),
            "tcf_g2 - nover_g1": paired_boot(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"], I["nover_g1"], U["nover_g1"], imgs),
            "tcf_g2 - nover_g2": paired_boot(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"], I["nover_g2"], U["nover_g2"], imgs),
            "tcf_g2 - ds_dynamic_g1": paired_boot(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"], I[f"{skey}|ds_g1"], U[f"{skey}|ds_g1"], imgs),
            "tcf_g2 - linpool_g2": paired_boot(I[f"{skey}|tcf_g2"], U[f"{skey}|tcf_g2"], I[f"{skey}|lin_g2"], U[f"{skey}|lin_g2"], imgs),
        }
        entry = {**seed_meta[skey], "results": res, "pairs": pairs}
        out["seeds"][skey] = entry
        print(f"  [{skey:9s}] ver_acc={entry['ver_val_acc_%']:.2f}% | "
              f"AUROC all={entry['arbiter']['auroc_all']:.3f} mix={entry['arbiter']['auroc_mixed']:.3f} box={entry['arbiter']['auroc_box_disagree']:.3f} ECE={entry['arbiter']['ece']:.3f} | "
              f"TCF={res['tcf_g2']['oIoU']:.2f}/{res['tcf_g2']['mIoU']:.2f} | "
              f"vs avg={pairs['tcf_g2 - mean_logit_cal']['diff_oIoU']:+.2f} | "
              f"vs nover={pairs['tcf_g2 - nover_g1']['diff_oIoU']:+.2f} | "
              f"vs DS_g1={pairs['tcf_g2 - ds_dynamic_g1']['diff_oIoU']:+.2f} | "
              f"vs Lin={pairs['tcf_g2 - linpool_g2']['diff_oIoU']:+.2f}")

    def agg(vals):
        arr = np.array(vals, float)
        return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)), "min": float(arr.min()), "max": float(arr.max())}

    slist = [out["seeds"][k] for k, _, _ in SEEDS]
    out["summary"] = {
        "ver_val_acc_%": agg([s["ver_val_acc_%"] for s in slist]),
        "auroc_all": agg([s["arbiter"]["auroc_all"] for s in slist]),
        "auroc_mixed": agg([s["arbiter"]["auroc_mixed"] for s in slist]),
        "auroc_box_disagree": agg([s["arbiter"]["auroc_box_disagree"] for s in slist]),
        "ece": agg([s["arbiter"]["ece"] for s in slist]),
        "tcf_oIoU": agg([s["results"]["tcf_g2"]["oIoU"] for s in slist]),
        "tcf_mIoU": agg([s["results"]["tcf_g2"]["mIoU"] for s in slist]),
        "tcf_P50": agg([s["results"]["tcf_g2"]["P@0.5"] for s in slist]),
        "ds_g1_oIoU": agg([s["results"]["ds_dynamic_g1"]["oIoU"] for s in slist]),
        "lin_g2_oIoU": agg([s["results"]["linpool_g2"]["oIoU"] for s in slist]),
        "gain_vs_pixavg_oIoU": agg([s["pairs"]["tcf_g2 - mean_logit_cal"]["diff_oIoU"] for s in slist]),
        "gain_vs_pixavg_mIoU": agg([s["pairs"]["tcf_g2 - mean_logit_cal"]["diff_mIoU"] for s in slist]),
        "gain_vs_nover_oIoU": agg([s["pairs"]["tcf_g2 - nover_g1"]["diff_oIoU"] for s in slist]),
        "gain_vs_nover_mIoU": agg([s["pairs"]["tcf_g2 - nover_g1"]["diff_mIoU"] for s in slist]),
        "gain_vs_ds_g1_oIoU": agg([s["pairs"]["tcf_g2 - ds_dynamic_g1"]["diff_oIoU"] for s in slist]),
        "gain_vs_lin_g2_oIoU": agg([s["pairs"]["tcf_g2 - linpool_g2"]["diff_oIoU"] for s in slist]),
    }
    print("  [SUMMARY 3 SEEDS]")
    for k, v in out["summary"].items():
        print(f"    {k:24s}: {v['mean']:.3f} +/- {v['sd']:.3f}  (range {v['min']:.3f}..{v['max']:.3f})")
    (A / "hyp_verifier_seeds_refcoco_val.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
