"""Development-split (val) diagnostic analyses:
  1. Dynamic reliability decoupling (dynamic DS and linear opinion pooling vs. logit pooling)
  2. Box-disagreement subset reliability evaluation
  3. Cross-dataset zero-shot arbiter transfer
  4. Compute-aware selective cascade operating curve
"""
from __future__ import annotations
import argparse, json, os, sys, time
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
from experiments.fusion_if.hyp_fuse import fit_logistic
from experiments.fusion_if.hyp_select import metrics, iou as calc_iou
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fusion_baselines import ds_combine, gt_mask
from experiments.fusion_if.hyp_reliability import auroc

A = REPO_ROOT / "experiments" / "fusion_if" / "analysis"
RD = REPO_ROOT / "experiments" / "fusion_if" / "results_detris"
RL = REPO_ROOT / "experiments" / "fusion_if" / "results_lavt"
RV = REPO_ROOT / "experiments" / "fusion_if" / "results_verifier"
DAT = REPO_ROOT / "paper" / "data"

CFG = {
    "refcoco": {
        "own": "refiner_refcoco_s7_val_per_sentence.json:pred",
        "experts": [
            ("lavt", RL / "LAVT_boxes_refcoco_val.json"),
            ("xdetris_rcp", RD / "DETRISx_boxes_refcoco+_on_refcoco_val.json"),
        ],
        "ver": RV / "VER_verifier_refcoco_s7_refcoco_val.json",
        "choice": A / "hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json",
        "pixel": A / "hyp_pixel_weighted_ver_refcoco_val.json",
        "fusionbase": A / "hyp_fusionbase_refcoco_val.json",
        "sources": [("ref", "refiner/val/pred", "final", 0.35), ("lavt", "lavt", "p", 0.5), ("xdetris_rcp", "xdetris_rcp", "p", 0.35)],
        "names": ["own", "lavt", "xdetris_rcp"],
        "flops_host1": 829.92,
        "flops_ref": 1738.48,
        "flops_tcf": 1738.48 + 829.92 + 397.98 + 89.76,
    },
    "refcoco+": {
        "own": "refiner_refcoco+_s7_val_per_sentence.json:pred",
        "experts": [
            ("lavt", RL / "LAVT_boxes_refcoco+_val.json"),
            ("xdetris_rc", RD / "DETRISx_boxes_refcoco_on_refcoco+_val.json"),
        ],
        "ver": RV / "VER_verifier_refcoco+_s7_refcoco+_val.json",
        "choice": A / "hyp_choice_tcf_refcoco+_val.json",
        "pixel": A / "hyp_pixel_tcf_refcoco+_val.json",
        "fusionbase": A / "hyp_fusionbase_refcoco+_val.json",
        "sources": [("ref", "refiner/val/pred", "final", 0.35), ("lavt", "lavt", "p", 0.5), ("xdetris_rc", "xdetris_rc", "p", 0.35)],
        "names": ["own", "lavt", "xdetris_rc"],
        "flops_host1": 829.92,
        "flops_ref": 1738.48,
        "flops_tcf": 1738.48 + 829.92 + 397.98 + 89.76,
    },
    "refcocog": {
        "own": "refiner_refcocog_s7_val_per_sentence.json:pred",
        "experts": [
            ("lavt", RL / "LAVT_boxes_refcocog_val.json"),
        ],
        "ver": RV / "VER_verifier_refcocog_s7_refcocog_val.json",
        "choice": A / "hyp_choice_tcf_refcocog_val.json",
        "pixel": A / "hyp_pixel_tcf_refcocog_val.json",
        "fusionbase": A / "hyp_fusionbase_refcocog_val.json",
        "sources": [("ref", "refiner/val/pred", "final", 0.35), ("lavt", "lavt", "p", 0.5)],
        "names": ["own", "lavt"],
        "flops_host1": 829.92,
        "flops_ref": 1738.48,
        "flops_tcf": 1738.48 + 397.98 + 73.08,
    },
}


def paired_boot(Ia, Ua, Ib, Ub, imgs, draws=2000, seed=0):
    """Paired bootstrap over images (matching hyp_bootstrap.py)."""
    uniq, inv = np.unique(imgs, return_inverse=True)
    ni = len(uniq)
    ia_i = np.bincount(inv, Ia, ni); ua_i = np.bincount(inv, Ua, ni)
    ib_i = np.bincount(inv, Ib, ni); ub_i = np.bincount(inv, Ub, ni)
    sa = calc_iou(Ia, Ua); sb = calc_iou(Ib, Ub)
    sa_i = np.bincount(inv, sa, ni); sb_i = np.bincount(inv, sb, ni); cn_i = np.bincount(inv, minlength=ni)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ni, (draws, ni))
    dO = 100 * (ia_i[idx].sum(1) / ua_i[idx].sum(1) - ib_i[idx].sum(1) / ub_i[idx].sum(1))
    dM = 100 * ((sa_i[idx].sum(1) - sb_i[idx].sum(1)) / cn_i[idx].sum(1))
    obsO = 100 * (Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum())
    obsM = 100 * (sa.mean() - sb.mean())
    return {
        "diff_oIoU": float(obsO), "ci95": [float(np.percentile(dO, 2.5)), float(np.percentile(dO, 97.5))],
        "diff_mIoU": float(obsM), "ci95_mIoU": [float(np.percentile(dM, 2.5)), float(np.percentile(dM, 97.5))],
    }


def load_features(ds, keep_experts=None, drop_onehot=False, frame=448):
    """Build exact hyp_select.py feature matrix X [m, n, F] and labels y [m, n] on val."""
    c = CFG[ds]
    f, k = c["own"].split(":")
    o = json.load(open(RES / f))[k]
    refs = Refs(ds, "val")
    hw = {r["ref_id"]: (refs.img[r["image_id"]]["height"], refs.img[r["image_id"]]["width"]) for r in refs.refs}
    img_map = {r["ref_id"]: r["image_id"] for r in refs.refs}
    n = len(o["ref_id"])
    names = ["own"]
    B = [np.array(o["pbox"], float)]
    C = [np.array(o["conf1"], float)]
    I1 = [np.array(o["I_round1"], float)]; U1 = [np.array(o["U_round1"], float)]
    exps = c["experts"] if keep_experts is None else [e for e in c["experts"] if e[0] in keep_experts]
    for nm, ej in exps:
        ps = json.load(open(ej))["per_sentence"]
        assert ps["ref_id"] == o["ref_id"]
        fr = torch.tensor([ext_frame(b, *hw[int(r)], frame) for r, b in zip(ps["ref_id"], ps["box"])])
        B.append(square_box(fr.clamp(0, 1), 1.25, 0.2).numpy())
        C.append(np.array(ps["conf_mean"], float))
        I1.append(np.array(ps["I"], float)); U1.append(np.array(ps["U"], float))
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
    vp = json.load(open(c["ver"]))["per_sentence"]
    assert vp["ref_id"] == o["ref_id"]
    V = np.stack([np.array(vp[f"ver|{nm}"], float) for nm in names])
    Pv = np.exp(V - V.max(0)); Pv /= Pv.sum(0)
    feats = []
    for a in range(m):
        cols = []
        if not drop_onehot:
            cols.append(np.eye(m)[[a] * n])
        cols += [conf[a], agree[a], meaniou[a], area[a], conf[a] * agree[a],
                 V[a], V[a] - np.delete(V, a, 0).max(0), Pv[a]]
        feats.append(np.column_stack(cols))
    X = np.stack(feats)
    onehot = np.zeros(X.shape[-1], bool)
    if not drop_onehot:
        onehot[:m] = True
    I1, U1 = np.stack(I1), np.stack(U1)
    y = (calc_iou(I1, U1) >= 0.5).astype(float)
    imgs = np.array([img_map[int(r)] for r in o["ref_id"]])
    return {
        "names": names, "X": X, "y": y, "onehot": onehot, "imgs": imgs,
        "ref_id": [int(r) for r in o["ref_id"]], "A": A_, "conf1": conf[0],
        "I1": I1, "U1": U1, "I2_host": np.array(o["I_final"], float), "U2_host": np.array(o["U_final"], float),
    }


def fit_arbiter(X, y, onehot, l2=1e-2):
    Xf = X.reshape(-1, X.shape[-1])
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    sd[onehot] = 1.0; mu[onehot] = 0.0
    w = fit_logistic(np.column_stack([(Xf - mu) / sd, np.ones(len(Xf))]), y.reshape(-1), l2=l2)
    return mu, sd, w


def score_arbiter(X, mu, sd, w):
    m, n, _ = X.shape
    return np.stack([np.column_stack([(X[a] - mu) / sd, np.ones(n)]) @ w for a in range(m)])


def ece_10(p, y):
    bins = np.minimum((p * 10).astype(int), 9)
    return float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))


_W = {}


def _init_worker(maps_root, ds, srcs, alpha_static, P_cv, P_extra, sent_offsets):
    _W["mroot"] = Path(maps_root) / f"{ds}_val"
    _W["refs"] = Refs(ds, "val")
    _W["srcs"] = srcs
    _W["alpha_static"] = alpha_static
    _W["P_cv"] = P_cv
    _W["P_extra"] = P_extra
    _W["offsets"] = sent_offsets


def _eval_chunk(n_range):
    mroot = _W["mroot"]; refs = _W["refs"]; srcs = _W["srcs"]
    alpha_static = _W["alpha_static"]; P_cv = _W["P_cv"]; P_extra = _W["P_extra"]
    offsets = _W["offsets"]
    keys = ["mean_logit_cal", "ds_static", "ds_dynamic_g1", "ds_dynamic_g2", "linpool_g2", "tcf_g2"] + list(P_extra.keys())
    rows = []
    for n in n_range:
        g = gt_mask(refs, n)
        rid = int(refs.refs[n]["ref_id"])
        img_id = int(refs.refs[n]["image_id"])
        Q = {nm: np.load(mroot / sub / f"{rid}.npz")[key] for nm, sub, key, _ in srcs}
        j0 = offsets[n]
        for k_ in range(len(refs.refs[n]["sentences"])):
            j = j0 + k_
            L = np.stack([logit_cal(Q[nm][k_], thr) for nm, _, _, thr in srcs])
            Pcal = 1.0 / (1.0 + np.exp(-L))
            pz = P_cv[:, j]
            w2 = (pz ** 2); w2 = w2 / w2.sum()
            out = {
                "mean_logit_cal": L.mean(0) > 0,
                "ds_static": ds_combine(Pcal, alpha_static),
                "ds_dynamic_g1": ds_combine(Pcal, pz),
                "ds_dynamic_g2": ds_combine(Pcal, pz ** 2),
                "linpool_g2": np.tensordot(w2, Pcal, 1) > 0.5,
                "tcf_g2": np.tensordot(w2, L, 1) > 0,
            }
            for ek, Pe in P_extra.items():
                we = Pe[:, j] ** 2; we = we / we.sum()
                out[ek] = np.tensordot(we, L, 1) > 0
            rows.append((j, img_id, {kv: (int((m_ & g).sum()), int((m_ | g).sum())) for kv, m_ in out.items()}))
    return rows


def eval_maps_with_weights(maps_root, ds, Z_dict, workers=8):
    """Parallel pass over dumped probability maps of <ds> val to compute all pixel-level rules & Z variants."""
    c = CFG[ds]
    refs = Refs(ds, "val")
    srcs = c["sources"]
    names = c["names"]
    fb = json.load(open(c["fusionbase"]))
    alpha_static = np.array(fb["alpha"], float)
    ch = json.load(open(c["choice"]))["per_sentence"]
    Z_cv = np.stack([np.array(ch[f"score|{nm}"], float) for nm in names])
    P_cv = 1.0 / (1.0 + np.exp(-Z_cv))
    P_extra = {k: 1.0 / (1.0 + np.exp(-z)) for k, z in Z_dict.items()}

    offsets = []
    cur = 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    n_sent = cur
    keys = ["mean_logit_cal", "ds_static", "ds_dynamic_g1", "ds_dynamic_g2", "linpool_g2", "tcf_g2"] + list(Z_dict.keys())
    I = {k: np.zeros(n_sent) for k in keys}
    U = {k: np.zeros(n_sent) for k in keys}
    imgs = np.zeros(n_sent, int)

    t0 = time.time()
    n_refs = len(refs)
    step = max(1, (n_refs + workers * 4 - 1) // (workers * 4))
    chunks = [range(i, min(i + step, n_refs)) for i in range(0, n_refs, step)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(maps_root, ds, srcs, alpha_static, P_cv, P_extra, offsets)) as ex:
        for chunk_rows in ex.map(_eval_chunk, chunks):
            for j, img_id, d_ in chunk_rows:
                imgs[j] = img_id
                for kv, (iv, uv) in d_.items():
                    I[kv][j] = iv; U[kv][j] = uv
    print(f"  [{ds}] scanned {n_refs} refs ({n_sent} sents) in {time.time() - t0:.1f}s", flush=True)
    return I, U, imgs


def run_boxdis_audit():
    print("=== 4. Box-disagreement vs mixed-outcome reliability audit (RefCOCO val) ===", flush=True)
    d = load_features("refcoco")
    Y = d["y"]
    anyc = Y.max(0) > 0; allc = Y.min(0) > 0
    mixed = anyc & ~allc
    A_ = d["A"]
    all_agree = (A_[0, 1] >= 0.5) & (A_[0, 2] >= 0.5) & (A_[1, 2] >= 0.5)
    box_dis = ~all_agree
    variants = {
        "confonly": A / "hyp_choice_x_confonly.json",
        "agreeonly": A / "hyp_choice_x_agreeonly.json",
        "veronly": A / "hyp_choice_x_veronly.json",
        "nover": A / "hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json",
        "full": A / "hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json",
    }
    out = {
        "dataset": "refcoco", "split": "val", "n_expressions": int(Y.shape[1]),
        "mixed_outcome_share_%": 100.0 * float(mixed.mean()),
        "box_disagree_share_%": 100.0 * float(box_dis.mean()),
        "overlap_between_definitions_%": 100.0 * float((mixed & box_dis).sum() / max((mixed | box_dis).sum(), 1)),
        "variants": {},
    }
    m_flat = np.repeat(mixed[None], 3, 0).reshape(-1)
    b_flat = np.repeat(box_dis[None], 3, 0).reshape(-1)
    y_flat = Y.reshape(-1)
    for vn, cf in variants.items():
        ch = json.load(open(cf))
        Z = np.stack([np.array(ch["per_sentence"][f"score|{nm}"], float) for nm in d["names"]])
        p_flat = (1.0 / (1.0 + np.exp(-Z))).reshape(-1)
        out["variants"][vn] = {
            "auroc_all": auroc(p_flat, y_flat),
            "auroc_mixed_outcome": auroc(p_flat[m_flat], y_flat[m_flat]),
            "auroc_box_disagree": auroc(p_flat[b_flat], y_flat[b_flat]),
            "ece": ece_10(p_flat, y_flat),
        }
        v = out["variants"][vn]
        print(f"  {vn:10s} all={v['auroc_all']:.3f}  mixed={v['auroc_mixed_outcome']:.3f}  box_dis={v['auroc_box_disagree']:.3f}  ece={v['ece']:.3f}")
    (A / "hyp_reliability_boxdis_refcoco_val.json").write_text(json.dumps(out, indent=1))
    return out


def run_cascade():
    print("=== 3. Cost-effective host-confidence cascade (RefCOCO & RefCOCO+ val) ===", flush=True)
    rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0]
    out = {}
    for ds in ("refcoco", "refcoco+"):
        d = load_features(ds)
        c = CFG[ds]
        pw = json.load(open(c["pixel"]))["per_sentence"]
        It = np.array(pw["I|select|weighted_cv"], float)
        Ut = np.array(pw["U|select|weighted_cv"], float)
        I1, U1 = d["I1"][0], d["U1"][0]
        I2, U2 = d["I2_host"], d["U2_host"]
        conf1 = d["conf1"]
        par = d["imgs"] % 2

        rows_ref, rows_host = [], []
        for q in rates:
            call = np.zeros(len(conf1), bool)
            if q >= 1.0:
                call[:] = True
            elif q > 0.0:
                for t in (0, 1):
                    thr = float(np.quantile(conf1[par != t], q))
                    call[par == t] = conf1[par == t] <= thr
            frac = float(call.mean())
            # Mode 1: fallback = host refined (1738 GFLOPs) -> +1318 GFLOPs when experts+verifier called
            mr = metrics(np.where(call, It, I2), np.where(call, Ut, U2))
            gf_r = c["flops_ref"] + frac * (c["flops_tcf"] - c["flops_ref"])
            rows_ref.append({"target_rate": q, "actual_rate": frac, "gflops": gf_r, "ratio_host": gf_r / c["flops_host1"], **mr})
            # Mode 2: fallback = host round 1 (830 GFLOPs) -> +2226 GFLOPs when refinement+experts+verifier called
            mh = metrics(np.where(call, It, I1), np.where(call, Ut, U1))
            gf_h = c["flops_host1"] + frac * (c["flops_tcf"] - c["flops_host1"])
            rows_host.append({"target_rate": q, "actual_rate": frac, "gflops": gf_h, "ratio_host": gf_h / c["flops_host1"], **mh})

        out[ds] = {"from_refined": rows_ref, "from_host": rows_host, "n": len(conf1)}
        # Write pgfplots .dat file
        tag = ds.replace("+", "p")
        with open(DAT / f"cascade_{tag}_val.dat", "w") as fh:
            fh.write("rate gflops_ref oIoU_ref mIoU_ref gflops_host oIoU_host mIoU_host\n")
            for rr, rh in zip(rows_ref, rows_host):
                fh.write(f"{100*rr['actual_rate']:.2f} {rr['gflops']:.1f} {rr['oIoU']:.3f} {rr['mIoU']:.3f} "
                         f"{rh['gflops']:.1f} {rh['oIoU']:.3f} {rh['mIoU']:.3f}\n")
        print(f"  [{ds} val] from_host: 0%={rows_host[0]['oIoU']:.2f} ({rows_host[0]['gflops']:.0f}G), "
              f"25%={rows_host[5]['oIoU']:.2f} ({rows_host[5]['gflops']:.0f}G), "
              f"50%={rows_host[8]['oIoU']:.2f} ({rows_host[8]['gflops']:.0f}G), "
              f"100%={rows_host[-1]['oIoU']:.2f} ({rows_host[-1]['gflops']:.0f}G)")
        print(f"  [{ds} val] from_ref : 0%={rows_ref[0]['oIoU']:.2f} ({rows_ref[0]['gflops']:.0f}G), "
              f"25%={rows_ref[5]['oIoU']:.2f} ({rows_ref[5]['gflops']:.0f}G), "
              f"50%={rows_ref[8]['oIoU']:.2f} ({rows_ref[8]['gflops']:.0f}G), "
              f"100%={rows_ref[-1]['oIoU']:.2f} ({rows_ref[-1]['gflops']:.0f}G)")
    (A / "hyp_cascade_val.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True)
    args = ap.parse_args()

    run_boxdis_audit()
    run_cascade()

    # Prepare cross-dataset transfer arbiter scores BEFORE single pass over maps!
    print("=== 1 & 2. Preparing cross-dataset transfer arbiters ===", flush=True)
    F3_rc = load_features("refcoco", drop_onehot=False)
    F3_rcp = load_features("refcoco+", drop_onehot=False)
    F3_rc_no = load_features("refcoco", drop_onehot=True)
    F3_rcp_no = load_features("refcoco+", drop_onehot=True)
    F2_rc = load_features("refcoco", keep_experts={"lavt"}, drop_onehot=False)
    F2_rcp = load_features("refcoco+", keep_experts={"lavt"}, drop_onehot=False)
    F2_rcg = load_features("refcocog", keep_experts={"lavt"}, drop_onehot=False)
    F2_rc_no = load_features("refcoco", keep_experts={"lavt"}, drop_onehot=True)
    F2_rcg_no = load_features("refcocog", keep_experts={"lavt"}, drop_onehot=True)

    # Fit on source datasets and score target datasets (zero-shot)
    Z_rc_extra = {
        "xfer_from_rcp": score_arbiter(F3_rc["X"], *fit_arbiter(F3_rcp["X"], F3_rcp["y"], F3_rcp["onehot"])),
        "xfer_from_rcp_noonehot": score_arbiter(F3_rc_no["X"], *fit_arbiter(F3_rcp_no["X"], F3_rcp_no["y"], F3_rcp_no["onehot"])),
    }
    Z_rcp_extra = {
        "xfer_from_rc": score_arbiter(F3_rcp["X"], *fit_arbiter(F3_rc["X"], F3_rc["y"], F3_rc["onehot"])),
        "xfer_from_rc_noonehot": score_arbiter(F3_rcp_no["X"], *fit_arbiter(F3_rc_no["X"], F3_rc_no["y"], F3_rc_no["onehot"])),
    }
    Z_rcg_extra = {
        "xfer_from_rc2": score_arbiter(F2_rcg["X"], *fit_arbiter(F2_rc["X"], F2_rc["y"], F2_rc["onehot"])),
        "xfer_from_rcp2": score_arbiter(F2_rcg["X"], *fit_arbiter(F2_rcp["X"], F2_rcp["y"], F2_rcp["onehot"])),
        "xfer_from_rc2_noonehot": score_arbiter(F2_rcg_no["X"], *fit_arbiter(F2_rc_no["X"], F2_rc_no["y"], F2_rc_no["onehot"])),
    }

    extras_by_ds = {"refcoco": (Z_rc_extra, F3_rc["y"]), "refcoco+": (Z_rcp_extra, F3_rcp["y"]), "refcocog": (Z_rcg_extra, F2_rcg["y"])}

    dyn_out = {}
    xfer_out = {}
    for ds in ("refcoco", "refcoco+", "refcocog"):
        print(f"--- Scanning dumped maps for {ds} val ---", flush=True)
        Z_ex, Y_tgt = extras_by_ds[ds]
        I, U, imgs = eval_maps_with_weights(args.maps_root, ds, Z_ex)

        # Dynamic DS decoupling results
        dyn_keys = ["mean_logit_cal", "ds_static", "ds_dynamic_g1", "ds_dynamic_g2", "linpool_g2", "tcf_g2"]
        dyn_res = {k: metrics(I[k], U[k]) for k in dyn_keys}
        dyn_pairs = {
            "tcf_g2 - ds_dynamic_g1": paired_boot(I["tcf_g2"], U["tcf_g2"], I["ds_dynamic_g1"], U["ds_dynamic_g1"], imgs),
            "tcf_g2 - ds_dynamic_g2": paired_boot(I["tcf_g2"], U["tcf_g2"], I["ds_dynamic_g2"], U["ds_dynamic_g2"], imgs),
            "tcf_g2 - linpool_g2": paired_boot(I["tcf_g2"], U["tcf_g2"], I["linpool_g2"], U["linpool_g2"], imgs),
            "ds_dynamic_g1 - ds_static": paired_boot(I["ds_dynamic_g1"], U["ds_dynamic_g1"], I["ds_static"], U["ds_static"], imgs),
            "ds_dynamic_g2 - ds_static": paired_boot(I["ds_dynamic_g2"], U["ds_dynamic_g2"], I["ds_static"], U["ds_static"], imgs),
        }
        dyn_out[ds] = {"results": dyn_res, "pairs": dyn_pairs}
        print(f"  [{ds}] mean={dyn_res['mean_logit_cal']['oIoU']:.2f}/{dyn_res['mean_logit_cal']['mIoU']:.2f} | "
              f"DS_static={dyn_res['ds_static']['oIoU']:.2f}/{dyn_res['ds_static']['mIoU']:.2f} | "
              f"DS_dyn(g1)={dyn_res['ds_dynamic_g1']['oIoU']:.2f}/{dyn_res['ds_dynamic_g1']['mIoU']:.2f} | "
              f"DS_dyn(g2)={dyn_res['ds_dynamic_g2']['oIoU']:.2f}/{dyn_res['ds_dynamic_g2']['mIoU']:.2f} | "
              f"LinPool(g2)={dyn_res['linpool_g2']['oIoU']:.2f}/{dyn_res['linpool_g2']['mIoU']:.2f} | "
              f"TCF(g2)={dyn_res['tcf_g2']['oIoU']:.2f}/{dyn_res['tcf_g2']['mIoU']:.2f}")

        # Transfer results
        xfer_ds = {
            "in_domain_tcf_g2": metrics(I["tcf_g2"], U["tcf_g2"]),
            "mean_logit_cal": metrics(I["mean_logit_cal"], U["mean_logit_cal"]),
            "transfers": {},
        }
        for ek, Z in Z_ex.items():
            P = (1.0 / (1.0 + np.exp(-Z))).reshape(-1)
            yf = Y_tgt.reshape(-1)
            m_ = metrics(I[ek], U[ek])
            m_["auroc"] = auroc(P, yf)
            m_["ece"] = ece_10(P, yf)
            m_["minus_pixavg"] = paired_boot(I[ek], U[ek], I["mean_logit_cal"], U["mean_logit_cal"], imgs)
            m_["minus_indomain"] = paired_boot(I[ek], U[ek], I["tcf_g2"], U["tcf_g2"], imgs)
            xfer_ds["transfers"][ek] = m_
            print(f"  [{ds} <- {ek}] oIoU={m_['oIoU']:.2f} (vs avg {m_['minus_pixavg']['diff_oIoU']:+.2f}, vs in-dom {m_['minus_indomain']['diff_oIoU']:+.2f}) "
                  f"mIoU={m_['mIoU']:.2f} AUROC={m_['auroc']:.3f} ECE={m_['ece']:.3f}")
        xfer_out[ds] = xfer_ds

    (A / "hyp_dynamic_ds_val.json").write_text(json.dumps(dyn_out, indent=1))
    (A / "hyp_transfer_val.json").write_text(json.dumps(xfer_out, indent=1))
    print("ALL SUPPLEMENTARY CPU ANALYSES DONE.", flush=True)


if __name__ == "__main__":
    main()
