"""Stage-wise failure bottleneck, oracle-reliability pooling controls, agreement-pattern gain attribution,
identity-vs-shape reliability diagnostic, and expression-swap semantic intervention on RefCOCO val.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from pycocotools import mask as maskUtils

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs, ROOT as DATA_ROOT
from experiments.fusion_if.hyp_select import metrics, iou as calc_iou
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fusion_baselines import gt_mask
from experiments.fusion_if.hyp_reliability import auroc
from experiments.fusion_if.hyp_supplement import A, CFG, paired_boot, load_features, fit_arbiter, score_arbiter
from experiments.fusion_if import verifier as VER
from experiments.fusion_if import detris_common as DC
import open_clip


def decode_ann(ann, H, W):
    seg = ann["segmentation"]
    rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
    m = maskUtils.decode(rle)
    return (m.sum(2) if m.ndim == 3 else m) > 0


def exact_patterns_from_A(A_mat):
    """Exact Table 10 agreement patterns from 448-letterbox squared boxes (matching hyp_conflict.py)."""
    ag01 = A_mat[0, 1] >= 0.5
    ag02 = A_mat[0, 2] >= 0.5
    ag12 = A_mat[1, 2] >= 0.5
    pat = np.where(ag01 & ag02 & ag12, "all_agree",
          np.where(ag01 ^ ag02, "host_with_one",
          np.where(ag12 & ~ag01 & ~ag02, "experts_vs_host", "all_differ")))
    pat = np.where(ag01 & ag02 & ~ag12, "host_with_one", pat)
    return pat


# =====================================================================
# Part 1: Bottleneck, Oracle-Pooling, C_g Attribution, Identity vs Shape
# =====================================================================
_G = {}


def _p1_init(maps_root, P_cv, offsets, fold_gamma):
    refs = Refs("refcoco", "val")
    by_img = defaultdict(list)
    for ann in refs.ann.values():
        if not ann.get("iscrowd", 0):
            by_img[ann["image_id"]].append(ann)
    _G["refs"] = refs
    _G["by_img"] = by_img
    _G["mroot"] = Path(maps_root) / "refcoco_val"
    _G["P_cv"] = P_cv
    _G["offsets"] = offsets
    _G["fold_gamma"] = fold_gamma


def _classify_mask(m, g, g_area, gt_cat, other_decoded):
    """Classify a candidate binary mask as: 2=right_good (IoU>=0.5), 1=right_poor (same obj, IoU<0.5), 0=wrong/non-target."""
    ih = int((m & g).sum()); uh = int((m | g).sum())
    iou_v = ih / uh if uh > 0 else 0.0
    if iou_v >= 0.5:
        return 2, ih, uh
    p_area = int(m.sum())
    if p_area == 0:
        return 0, ih, uh
    rec_gt = ih / max(g_area, 1)
    best_oiou = 0.0
    other_union_hit = 0
    # Compute overlap with other non-crowd COCO instances
    H, W = g.shape
    other_u = np.zeros((H, W), dtype=bool)
    for _, om in other_decoded:
        oi = int((m & om).sum())
        if oi > 0:
            ou = int((m | om).sum())
            val = oi / ou if ou > 0 else 0.0
            if val > best_oiou:
                best_oiou = val
            other_u |= om
    other_frac = int((m & other_u).sum()) / p_area
    if best_oiou >= 0.5:
        return 0, ih, uh
    if rec_gt < 0.2 and (best_oiou >= 0.2 or other_frac >= 0.5):
        return 0, ih, uh
    if rec_gt >= 0.2:
        return 1, ih, uh  # same object merged/spillover (>=0.5) or partial (0.2-0.5)
    return 0, ih, uh  # unannotated background


def _p1_chunk(n_range):
    refs = _G["refs"]; by_img = _G["by_img"]; mroot = _G["mroot"]
    P_cv = _G["P_cv"]; offsets = _G["offsets"]; fold_gamma = _G["fold_gamma"]
    srcs = CFG["refcoco"]["sources"]  # ref, lavt, xdetris_rcp
    rows = []
    for n in n_range:
        r = refs.refs[n]
        rid = int(r["ref_id"]); img_id = int(r["image_id"]); ann_id = int(r["ann_id"])
        im = refs.img[img_id]; H, W = im["height"], im["width"]
        g = gt_mask(refs, n); g_area = int(g.sum())
        gt_cat = int(refs.ann[ann_id]["category_id"])
        q_r1 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["round1"]
        Q = {nm: np.load(mroot / sub / f"{rid}.npz")[key] for nm, sub, key, _ in srcs}
        other_decoded = None
        j0 = offsets[n]
        gamma_f = fold_gamma[img_id % 2]
        for k_ in range(len(r["sentences"])):
            j = j0 + k_
            m_r1 = q_r1[k_] > np.floor(0.35 * 255)
            m_ref = Q["ref"][k_] > np.floor(0.35 * 255)
            m_lav = Q["lavt"][k_] > np.floor(0.50 * 255)
            m_dx = Q["xdetris_rcp"][k_] > np.floor(0.35 * 255)

            # Decode other COCO instances lazily only if any candidate has IoU < 0.5
            masks_arb = [m_r1, m_lav, m_dx]
            need_other = any(((int((mk & g).sum()) / max(int((mk | g).sum()), 1)) < 0.5) and mk.any() for mk in masks_arb)
            if need_other and other_decoded is None:
                other_decoded = [
                    (int(a["category_id"]), decode_ann(a, H, W))
                    for a in by_img[img_id] if int(a["id"]) != ann_id
                ]
            od = other_decoded if other_decoded is not None else []
            cls_arb, i_arb, u_arb = [], [], []
            for mk in masks_arb:
                c_, iv_, uv_ = _classify_mask(mk, g, g_area, gt_cat, od)
                cls_arb.append(c_); i_arb.append(iv_); u_arb.append(uv_)

            i_ref = int((m_ref & g).sum()); u_ref = int((m_ref | g).sum())
            i_fused = [i_ref, i_arb[1], i_arb[2]]
            u_fused = [u_ref, u_arb[1], u_arb[2]]

            L = np.stack([logit_cal(Q[nm][k_], thr) for nm, _, _, thr in srcs])
            pz = P_cv[:, j]
            w2 = pz ** 2; w2 /= w2.sum()
            wcv = pz ** gamma_f; wcv /= wcv.sum()

            m_avg = L.mean(0) > 0
            m_tcf2 = np.tensordot(w2, L, 1) > 0
            m_tcfcv = np.tensordot(wcv, L, 1) > 0

            # Oracle-reliability pooling controls (using ground-truth y_s on fused pool & on round1 pool)
            y_ref = np.array([1.0 if (iv / max(uv, 1)) >= 0.5 else 0.0 for iv, uv in zip(i_fused, u_fused)])
            if y_ref.sum() > 0:
                m_op_ref = np.tensordot(y_ref / y_ref.sum(), L, 1) > 0
            else:
                m_op_ref = m_avg
            y_r1 = np.array([1.0 if c_ == 2 else 0.0 for c_ in cls_arb])
            if y_r1.sum() > 0:
                m_op_r1 = np.tensordot(y_r1 / y_r1.sum(), L, 1) > 0
            else:
                m_op_r1 = m_avg

            def iu(mk):
                return int((mk & g).sum()), int((mk | g).sum())

            ia, ua = iu(m_avg)
            it2, ut2 = iu(m_tcf2)
            itcv, utcv = iu(m_tcfcv)
            iopr, uopr = iu(m_op_ref)
            iop1, uop1 = iu(m_op_r1)
            rows.append((
                j, img_id, rid, k_,
                i_arb[0], u_arb[0], i_fused[0], u_fused[0], i_arb[1], u_arb[1], i_arb[2], u_arb[2],
                cls_arb[0], cls_arb[1], cls_arb[2],
                ia, ua, it2, ut2, itcv, utcv, iopr, uopr, iop1, uop1,
            ))
    return rows


def compute_cg_breakdown(It, Ut, Ia, Ub, groups_dict):
    """Exact global oIoU (C_g = (dI_g - J_A dU_g)/U_T) and mIoU contribution attribution."""
    JA = float(Ia.sum() / Ub.sum())
    JT = float(It.sum() / Ut.sum())
    tot_o = 100.0 * (JT - JA)
    iou_a = calc_iou(Ia, Ub); iou_t = calc_iou(It, Ut)
    tot_m = 100.0 * float((iou_t - iou_a).mean())
    N = len(Ia)
    out = {"total_diff_oIoU": tot_o, "total_diff_mIoU": tot_m, "groups": {}}
    for gname, mask in groups_dict.items():
        m = np.asarray(mask, bool)
        dI = float((It[m] - Ia[m]).sum())
        dU = float((Ut[m] - Ub[m]).sum())
        Co = 100.0 * (dI - JA * dU) / float(Ut.sum())
        Cm = 100.0 * float((iou_t[m] - iou_a[m]).sum()) / N
        sub_a = 100.0 * float(Ia[m].sum() / max(Ub[m].sum(), 1))
        sub_t = 100.0 * float(It[m].sum() / max(Ut[m].sum(), 1))
        out["groups"][gname] = {
            "n": int(m.sum()),
            "share_%": 100.0 * float(m.mean()),
            "sub_avg_oIoU": sub_a,
            "sub_tcf_oIoU": sub_t,
            "sub_diff_oIoU": sub_t - sub_a,
            "C_oIoU": Co,
            "C_oIoU_share_%": 100.0 * Co / tot_o if abs(tot_o) > 1e-9 else 0.0,
            "C_mIoU": Cm,
            "C_mIoU_share_%": 100.0 * Cm / tot_m if abs(tot_m) > 1e-9 else 0.0,
            "dI_over_Ut": 100.0 * dI / float(Ut.sum()),
            "minus_JA_dU_over_Ut": 100.0 * (-JA * dU) / float(Ut.sum()),
        }
    return out


def run_part1(maps_root, workers=8):
    print("=== Part 1: Bottleneck, Oracle-Pooling, C_g Attribution & Identity-vs-Shape (RefCOCO val) ===", flush=True)
    t0 = time.time()
    refs = Refs("refcoco", "val")
    ch = json.load(open(CFG["refcoco"]["choice"]))["per_sentence"]
    Z_cv = np.stack([np.array(ch[f"score|{nm}"], float) for nm in CFG["refcoco"]["names"]])
    P_cv = 1.0 / (1.0 + np.exp(-Z_cv))
    pw_meta = json.load(open(CFG["refcoco"]["pixel"]))
    fg = pw_meta["gamma_cv"]
    fold_gamma = {0: float(fg["fold0_gamma"]), 1: float(fg["fold1_gamma"])}

    offsets, cur = [], 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    N = cur; assert N == Z_cv.shape[1]

    chunks = [range(i, min(i + 250, len(refs.refs))) for i in range(0, len(refs.refs), 250)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_p1_init, initargs=(maps_root, P_cv, offsets, fold_gamma)) as ex:
        for res in ex.map(_p1_chunk, chunks):
            all_rows.extend(res)
    all_rows.sort(key=lambda x: x[0])
    arr = np.array(all_rows, dtype=np.int64)
    assert len(arr) == N

    imgs = arr[:, 1]
    I_r1, U_r1 = arr[:, 4].astype(float), arr[:, 5].astype(float)
    I_ref, U_ref = arr[:, 6].astype(float), arr[:, 7].astype(float)
    I_lav, U_lav = arr[:, 8].astype(float), arr[:, 9].astype(float)
    I_dx, U_dx = arr[:, 10].astype(float), arr[:, 11].astype(float)
    C_arb = arr[:, 12:15].T  # [3, N]: 2=right_good, 1=right_poor, 0=wrong_non_target
    Ia, Ua = arr[:, 15].astype(float), arr[:, 16].astype(float)
    It2, Ut2 = arr[:, 17].astype(float), arr[:, 18].astype(float)
    Itcv, Utcv = arr[:, 19].astype(float), arr[:, 20].astype(float)
    Iopr, Uopr = arr[:, 21].astype(float), arr[:, 22].astype(float)
    Iop1, Uop1 = arr[:, 23].astype(float), arr[:, 24].astype(float)

    # Exact Table 10 agreement patterns from 448-letterbox squared boxes
    feat = load_features("refcoco")
    pat = exact_patterns_from_A(feat["A"])
    assert int((pat == "all_agree").sum()) == 8200
    assert int((pat == "host_with_one").sum()) == 2030
    assert int((pat == "experts_vs_host").sum()) == 283
    assert int((pat == "all_differ").sum()) == 321

    iou_r1 = calc_iou(I_r1, U_r1); iou_ref = calc_iou(I_ref, U_ref)
    iou_lav = calc_iou(I_lav, U_lav); iou_dx = calc_iou(I_dx, U_dx)
    iou_avg = calc_iou(Ia, Ua); iou_t2 = calc_iou(It2, Ut2); iou_tcv = calc_iou(Itcv, Utcv)

    # Sanity check against Table 1 & Table 4
    print(f"  8-bit Host oIoU={100*I_r1.sum()/U_r1.sum():.2f}, low-IoU n={(iou_r1<0.5).sum()}, "
          f"TCF@2={100*It2.sum()/Ut2.sum():.2f}, TCF_cv={100*Itcv.sum()/Utcv.sum():.2f}, Avg={100*Ia.sum()/Ua.sum():.2f}", flush=True)

    # Unified 8-bit repairs & breaks (matches Table 1's 1,176 & 342!)
    h_ok = iou_r1 >= 0.5; avg_ok = iou_avg >= 0.5; t2_ok = iou_t2 >= 0.5; tcv_ok = iou_tcv >= 0.5
    unified_counts = {
        "host_oIoU_8bit": float(100 * I_r1.sum() / U_r1.sum()),
        "host_low_iou_n": int((~h_ok).sum()),
        "host_low_iou_pct": float(100 * (~h_ok).mean()),
        "tcf_g2_repairs_vs_host": int(((~h_ok) & t2_ok).sum()),
        "tcf_g2_breaks_vs_host": int((h_ok & (~t2_ok)).sum()),
        "tcf_g2_repairs_vs_avg": int(((~avg_ok) & t2_ok).sum()),
        "tcf_g2_breaks_vs_avg": int((avg_ok & (~t2_ok)).sum()),
        "tcf_cv_repairs_vs_host": int(((~h_ok) & tcv_ok).sum()),
        "tcf_cv_breaks_vs_host": int((h_ok & (~tcv_ok)).sum()),
        "tcf_cv_repairs_vs_avg": int(((~avg_ok) & tcv_ok).sum()),
        "tcf_cv_breaks_vs_avg": int((avg_ok & (~tcv_ok)).sum()),
    }

    # Single-source best-of-three references
    def single_oracle(I_list, U_list):
        I_st = np.stack(I_list); U_st = np.stack(U_list)
        ious = calc_iou(I_st, U_st)
        best = np.argmax(ious, axis=0)
        idx = np.arange(N)
        return metrics(I_st[best, idx], U_st[best, idx])

    oracle_controls = {
        "single_source_best_round1_pool": single_oracle([I_r1, I_lav, I_dx], [U_r1, U_lav, U_dx]),
        "single_source_best_fused_pool": single_oracle([I_ref, I_lav, I_dx], [U_ref, U_lav, U_dx]),
        "oracle_reliability_pool_fused": metrics(Iopr, Uopr),
        "oracle_reliability_pool_round1": metrics(Iop1, Uop1),
        "tcf_g2": metrics(It2, Ut2),
        "tcf_cv": metrics(Itcv, Utcv),
        "calibrated_mean": metrics(Ia, Ua),
    }

    # Bottleneck & Recoverable opportunity decomposition (for fused pool & round1 pool)
    top_src = np.argmax(Z_cv, axis=0)
    P_sorted = np.sort(P_cv, axis=0)
    margin_top = P_sorted[2] - P_sorted[1]

    bottleneck = {}
    for label, src_ious, Iop, Uop in [
        ("fused_pool", np.stack([iou_ref, iou_lav, iou_dx]), Iopr, Uopr),
        ("round1_pool", np.stack([iou_r1, iou_lav, iou_dx]), Iop1, Uop1),
    ]:
        any_ok = (src_ious >= 0.5).any(0)
        top_ok = src_ious[top_src, np.arange(N)] >= 0.5
        op_ok = calc_iou(Iop, Uop) >= 0.5

        R_set = (~avg_ok) & any_ok
        rec = R_set & t2_ok
        uR = R_set & (~t2_ok)
        brk = avg_ok & (~t2_ok)
        t_fail = ~t2_ok

        pool_loss = t_fail & any_ok & top_ok
        arb_fail = t_fail & any_ok & (~top_ok)
        sup_fail = t_fail & (~any_ok)
        soft_rescue = t2_ok & any_ok & (~top_ok)

        bottleneck[label] = {
            "n_avg_fail": int((~avg_ok).sum()),
            "n_supply_fail_in_avg_fail": int(((~avg_ok) & (~any_ok)).sum()),
            "n_recoverable_R": int(R_set.sum()),
            "tcf_recovered_in_R": int(rec.sum()),
            "tcf_recovery_rate_%": float(100 * rec.sum() / max(R_set.sum(), 1)),
            "oracle_pool_recovered_in_R": int((R_set & op_ok).sum()),
            "oracle_pool_recovery_rate_%": float(100 * (R_set & op_ok).sum() / max(R_set.sum(), 1)),
            "tcf_extra_fixes_outside_R": int(((~avg_ok) & (~any_ok) & t2_ok).sum()),
            "tcf_breaks_in_avg_ok": int(brk.sum()),
            "tcf_break_rate_%": float(100 * brk.sum() / max(avg_ok.sum(), 1)),
            "all_tcf_failures": {
                "total": int(t_fail.sum()),
                "supply_n": int(sup_fail.sum()),
                "supply_%": float(100 * sup_fail.sum() / t_fail.sum()),
                "arbiter_n": int(arb_fail.sum()),
                "arbiter_%": float(100 * arb_fail.sum() / t_fail.sum()),
                "pooling_n": int(pool_loss.sum()),
                "pooling_%": float(100 * pool_loss.sum() / t_fail.sum()),
            },
            "unrecovered_R": {
                "total": int(uR.sum()),
                "arbiter_n": int((uR & (~top_ok)).sum()),
                "arbiter_%": float(100 * (uR & (~top_ok)).sum() / max(uR.sum(), 1)),
                "pooling_n": int((uR & top_ok).sum()),
                "pooling_%": float(100 * (uR & top_ok).sum() / max(uR.sum(), 1)),
            },
            "soft_pooling_rescues_arbiter_error_n": int(soft_rescue.sum()),
            "median_margin_pooling_loss": float(np.median(margin_top[pool_loss])) if pool_loss.any() else 0.0,
            "median_margin_recovered": float(np.median(margin_top[rec])) if rec.any() else 0.0,
        }

    # Exact C_g attribution (both TCF@2 and TCF_cv)
    conflict = pat != "all_agree"
    pat_groups = {
        "all_agree": pat == "all_agree",
        "host_with_one": pat == "host_with_one",
        "experts_vs_host": pat == "experts_vs_host",
        "all_differ": pat == "all_differ",
    }
    bidir_groups = {
        "host_right_agree": h_ok & (~conflict),
        "host_right_conflict": h_ok & conflict,
        "host_wrong_agree": (~h_ok) & (~conflict),
        "host_wrong_conflict": (~h_ok) & conflict,
    }
    avg_groups = {"avg_right": avg_ok, "avg_wrong": ~avg_ok}
    cg = {
        "tcf_g2_by_pattern": compute_cg_breakdown(It2, Ut2, Ia, Ua, pat_groups),
        "tcf_cv_by_pattern": compute_cg_breakdown(Itcv, Utcv, Ia, Ua, pat_groups),
        "tcf_g2_by_bidirectional": compute_cg_breakdown(It2, Ut2, Ia, Ua, bidir_groups),
        "tcf_g2_by_avg_outcome": compute_cg_breakdown(It2, Ut2, Ia, Ua, avg_groups),
    }

    # Conflict expression-level top-target accuracy across all 5 Table 11 arbiter variants
    src_ok_r1 = np.stack([iou_r1 >= 0.5, iou_lav >= 0.5, iou_dx >= 0.5])
    any_ok_r1 = src_ok_r1.any(0); all_ok_r1 = src_ok_r1.all(0)
    mixed = any_ok_r1 & (~all_ok_r1)
    box_dis_any = conflict & any_ok_r1
    mixed_box = mixed & conflict

    variant_files = [
        ("confonly", "hyp_choice_x_confonly.json"),
        ("agreeonly", "hyp_choice_x_agreeonly.json"),
        ("veronly", "hyp_choice_x_veronly.json"),
        ("nover", "hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json"),
        ("full", "hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json"),
    ]
    top_target_conflict = {
        "counts": {
            "all_ge1_right": int(any_ok_r1.sum()),
            "mixed_outcome": int(mixed.sum()),
            "box_disagree_ge1_right": int(box_dis_any.sum()),
            "mixed_and_box_disagree": int(mixed_box.sum()),
        },
        "variants": {},
    }
    id_vs_shape = {}
    y_id = (C_arb >= 1).astype(int)       # right object (good or poor) vs wrong/non-target
    y_good = (C_arb == 2).astype(int)     # IoU >= 0.5 vs rest
    m_right_obj = (C_arb >= 1)            # within right object: good (2) vs poor (1)

    for vkey, fn in variant_files:
        vp = json.load(open(A / fn))["per_sentence"]
        Zv = np.stack([np.array(vp[f"score|{nm}"], float) for nm in CFG["refcoco"]["names"]])
        Pv = 1.0 / (1.0 + np.exp(-Zv))
        top_v = src_ok_r1[np.argmax(Zv, axis=0), np.arange(N)]
        top_target_conflict["variants"][vkey] = {
            "all_ge1_right_%": float(100 * top_v[any_ok_r1].mean()),
            "mixed_outcome_%": float(100 * top_v[mixed].mean()),
            "box_disagree_ge1_right_%": float(100 * top_v[box_dis_any].mean()),
            "mixed_and_box_disagree_%": float(100 * top_v[mixed_box].mean()),
        }
        id_vs_shape[vkey] = {
            "auroc_overall_iou05": float(auroc(Pv.ravel(), y_good.ravel())),
            "auroc_target_identity": float(auroc(Pv.ravel(), y_id.ravel())),
            "auroc_within_right_shape": float(auroc(Pv[m_right_obj], (C_arb[m_right_obj] == 2).astype(int))),
        }

    id_vs_shape_counts = {
        "total_candidates": int(C_arb.size),
        "right_good_n": int((C_arb == 2).sum()),
        "right_poor_n": int((C_arb == 1).sum()),
        "wrong_non_target_n": int((C_arb == 0).sum()),
    }

    out = {
        "dataset": "refcoco",
        "split": "val",
        "n_expressions": N,
        "unified_8bit_counts": unified_counts,
        "oracle_controls": oracle_controls,
        "bottleneck": bottleneck,
        "cg_attribution": cg,
        "top_target_conflict": top_target_conflict,
        "identity_vs_shape_diagnostic": {"counts": id_vs_shape_counts, "variants": id_vs_shape},
    }
    p_out = A / "hyp_bottleneck_refcoco_val.json"
    p_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Wrote {p_out} in {time.time() - t0:.1f}s", flush=True)
    # Print concise summary
    b = bottleneck["fused_pool"]
    print(f"  [Fused pool] |R|={b['n_recoverable_R']}, TCF rec={b['tcf_recovered_in_R']} ({b['tcf_recovery_rate_%']:.1f}%), "
          f"Oracle-pool rec={b['oracle_pool_recovered_in_R']} ({b['oracle_pool_recovery_rate_%']:.1f}%), "
          f"Oracle-pool oIoU={oracle_controls['oracle_reliability_pool_fused']['oIoU']:.2f}, "
          f"Single-best fused={oracle_controls['single_source_best_fused_pool']['oIoU']:.2f}", flush=True)
    print(f"  [All TCF fails={b['all_tcf_failures']['total']}] Supply={b['all_tcf_failures']['supply_%']:.1f}%, "
          f"Arbiter={b['all_tcf_failures']['arbiter_%']:.1f}%, Pooling={b['all_tcf_failures']['pooling_%']:.1f}% | "
          f"Soft rescues={b['soft_pooling_rescues_arbiter_error_n']}", flush=True)
    print(f"  [C_g by exact Table 10 patterns (TCF@2)]:", flush=True)
    for k_, v_ in cg["tcf_g2_by_pattern"]["groups"].items():
        print(f"    {k_:16s}: C_oIoU={v_['C_oIoU']:+.3f} ({v_['C_oIoU_share_%']:5.1f}%), C_mIoU={v_['C_mIoU']:+.3f} ({v_['C_mIoU_share_%']:5.1f}%)", flush=True)
    print(f"  [Identity vs Shape AUROC (full)]: overall={id_vs_shape['full']['auroc_overall_iou05']:.3f}, "
          f"identity={id_vs_shape['full']['auroc_target_identity']:.3f}, within-shape={id_vs_shape['full']['auroc_within_right_shape']:.3f}", flush=True)
    return out


# =====================================================================
# Part 2: Fixed-Candidate, Expression-Swap Semantic Intervention (GPU)
# =====================================================================
def run_part2(maps_root):
    print("\n=== Part 2: Fixed-Candidate Expression-Swap Semantic Intervention (RefCOCO val) ===", flush=True)
    t0 = time.time()
    refs = Refs("refcoco", "val")
    mroot = Path(maps_root) / "refcoco_val"
    srcs = CFG["refcoco"]["sources"]  # ref, lavt, xdetris_rcp
    feat = load_features("refcoco")
    X_full = feat["X"]        # [3, N, 11]: 3 onehot + [conf, agree, meaniou, area, conf*agree, ver, ver_margin, ver_soft]
    y_full = feat["y"]        # [3, N]
    onehot = feat["onehot"]
    imgs = feat["imgs"]
    N = len(imgs)

    # Fit exact 2-fold image-parity CV arbiters (Full and No-Verifier)
    arb_full = {}; arb_nover = {}
    X_nover = X_full[:, :, :-3]
    onehot_nv = onehot[:-3]
    for fold in (0, 1):
        tr = (imgs % 2) != fold
        arb_full[fold] = fit_arbiter(X_full[:, tr], y_full[:, tr], onehot, l2=1e-2)
        arb_nover[fold] = fit_arbiter(X_nover[:, tr], y_full[:, tr], onehot_nv, l2=1e-2)

    # Also fit 2-source (no-ID) arbiter for symmetric Protocol B (same 2-fold parity)
    feat_2s = load_features("refcoco", keep_experts=["lavt"], drop_onehot=True)
    arb_2s_full = {}; arb_2s_nover = {}
    X2 = feat_2s["X"]; y2 = feat_2s["y"]; oh2 = feat_2s["onehot"]
    for fold in (0, 1):
        tr = (imgs % 2) != fold
        arb_2s_full[fold] = fit_arbiter(X2[:, tr], y2[:, tr], oh2, l2=1e-2)
        arb_2s_nover[fold] = fit_arbiter(X2[:, tr, :-3], y2[:, tr], oh2[:-3], l2=1e-2)

    # Index RefCOCO val referents by (image_id, category_id)
    offsets = []; cur = 0
    by_img_cat = defaultdict(list)
    ref_meta = {}
    for n_, r in enumerate(refs.refs):
        rid = int(r["ref_id"]); img_id = int(r["image_id"]); ann_id = int(r["ann_id"])
        cat_id = int(refs.ann[ann_id]["category_id"])
        sents = [s["sent"].strip() for s in r["sentences"]]
        offsets.append(cur)
        ref_meta[rid] = {"n": n_, "rid": rid, "img_id": img_id, "ann_id": ann_id, "cat_id": cat_id, "sents": sents, "j0": cur}
        by_img_cat[(img_id, cat_id)].append(rid)
        cur += len(sents)

    # Licence info for finding clean qualitative swap examples
    lic = {int(im["id"]): (int(im["license"]), im.get("flickr_url", "")) for im in json.load(open(DATA_ROOT / "refcoco" / "instances.json"))["images"]}
    OPEN = {4: "CC BY 2.0", 7: "no known copyright restrictions", 8: "United States Government work"}

    # Pre-load GT masks for images with >= 2 same-category RefCOCO val referents
    multi_groups = {k: v for k, v in by_img_cat.items() if len(v) >= 2}
    print(f"  Same-category referent groups in RefCOCO val: {len(multi_groups)} groups across {len({k[0] for k in multi_groups})} images", flush=True)

    # Load frozen verifier verifier_refcoco_s7.pt + cached trunk tokens on GPU
    dev = torch.device("cuda"); DC.gpu_guard(1.5)
    ck = torch.load(VER.CACHE / "verifier_refcoco_s7.pt", map_location="cpu")
    va = ck["args"]; S, T = va["split_at"], va["text_blocks"]
    clip = VER.load_clip(dev)
    head = VER.Head(clip, S, T).to(dev); head.load_state_dict(ck["head"]); head.eval()
    cache = VER.Cache("refcoco", "val"); assert cache.split_at == S
    tokzr = open_clip.get_tokenizer("ViT-B-16")
    scale = float(head.logit_scale.exp().clamp(max=100).item())

    # Cache GT masks per (img_id, ann_id) for multi-groups
    gt_cache = {}
    for (img_id, cat_id), rids in multi_groups.items():
        for rid in rids:
            m = ref_meta[rid]
            gt_cache[rid] = gt_mask(refs, m["n"])

    # ---- Protocol A: Natural 3-model conflict pools covering both A and same-cat B ----
    protoA_items = []
    for (img_id, cat_id), rids in sorted(multi_groups.items()):
        im = refs.img[img_id]; H, W = im["height"], im["width"]
        for ridA in rids:
            mA = ref_meta[ridA]
            gA = gt_cache[ridA]
            q_r1 = np.load(mroot / "refiner/val/pred" / f"{ridA}.npz")["round1"]
            Q = {nm: np.load(mroot / sub / f"{ridA}.npz")[key] for nm, sub, key, _ in srcs}
            for kA, sentA in enumerate(mA["sents"]):
                jA = mA["j0"] + kA
                # Candidate masks evaluated by arbiter/verifier: own (round1), lavt, xdetris_rcp
                ms_arb = [
                    q_r1[kA] > np.floor(0.35 * 255),
                    Q["lavt"][kA] > np.floor(0.50 * 255),
                    Q["xdetris_rcp"][kA] > np.floor(0.35 * 255),
                ]
                # Check if at least one candidate covers A (>= 0.5)
                iousA = [float((mk & gA).sum() / max((mk | gA).sum(), 1)) for mk in ms_arb]
                if max(iousA) < 0.5:
                    continue
                for ridB in rids:
                    if ridB == ridA:
                        continue
                    gB = gt_cache[ridB]
                    iousB = [float((mk & gB).sum() / max((mk | gB).sum(), 1)) for mk in ms_arb]
                    # At least one candidate covers B (>=0.5) and A-set & B-set are disjoint
                    setA = [s for s in range(3) if iousA[s] >= 0.5]
                    setB = [s for s in range(3) if iousB[s] >= 0.5]
                    if not setB or (set(setA) & set(setB)):
                        continue
                    # Qualifying natural conflict pool! Pair with B's first expression
                    sentB = ref_meta[ridB]["sents"][0]
                    L = np.stack([logit_cal(Q[nm][kA], thr) for nm, _, _, thr in srcs])
                    protoA_items.append({
                        "img_id": img_id, "cat_id": cat_id, "H": H, "W": W,
                        "ridA": ridA, "kA": kA, "jA": jA, "sentA": sentA,
                        "ridB": ridB, "sentB": sentB,
                        "setA": setA, "setB": setB,
                        "ms_arb": ms_arb, "L": L, "gA": gA, "gB": gB,
                    })

    print(f"  Protocol A qualifying natural conflict pairs: {len(protoA_items)} across {len({x['img_id'] for x in protoA_items})} images", flush=True)

    # Batch-score Protocol A with frozen verifier on GPU
    recA = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for it in protoA_items:
            H, W = it["H"], it["W"]
            irow = [cache.img_row[it["img_id"]]] * 3
            fr = torch.stack([VER.mask_frac(mk, H, W) for mk in it["ms_arb"]])
            bx = torch.stack([torch.from_numpy(VER.box_feat(mk, H, W)) for mk in it["ms_arb"]])
            f_emb = VER.embed_candidates(head, cache, irow, None, dev, fr, bx)  # [3, E]
            t_emb = head.text(clip, tokzr([it["sentA"], it["sentB"]]).to(dev), T)  # [2, E]
            V_ab = (scale * (t_emb @ f_emb.T)).float().cpu().numpy()  # [2, 3]

            jA = it["jA"]; fold = it["img_id"] % 2
            mu, sd, w_lr = arb_full[fold]

            def eval_for_V(v_vec):
                pv = np.exp(v_vec - v_vec.max()); pv /= pv.sum()
                X_mod = X_full[:, jA:jA + 1, :].copy()  # [3, 1, 11]
                for s in range(3):
                    X_mod[s, 0, -3] = v_vec[s]
                    X_mod[s, 0, -2] = v_vec[s] - np.delete(v_vec, s).max()
                    X_mod[s, 0, -1] = pv[s]
                z = score_arbiter(X_mod, mu, sd, w_lr)[:, 0]  # [3]
                p = 1.0 / (1.0 + np.exp(-z))
                w = (p ** 2); w /= w.sum()
                m_tcf = np.tensordot(w, it["L"], 1) > 0
                iA = float((m_tcf & it["gA"]).sum() / max((m_tcf | it["gA"]).sum(), 1))
                iB = float((m_tcf & it["gB"]).sum() / max((m_tcf | it["gB"]).sum(), 1))
                return z, p, w, m_tcf, iA, iB

            zA, pA, wA, _, mA_iA, mA_iB = eval_for_V(V_ab[0])
            zB, pB, wB, _, mB_iA, mB_iB = eval_for_V(V_ab[1])

            sA, sB = it["setA"], it["setB"]
            ver_topA_ok = int(np.argmax(V_ab[0]) in sA)
            ver_topB_ok = int(np.argmax(V_ab[1]) in sB)
            arb_topA_ok = int(np.argmax(zA) in sA)
            arb_topB_ok = int(np.argmax(zB) in sB)
            mask_A_ok = int(mA_iA >= 0.5)
            mask_B_ok = int(mB_iB >= 0.5)

            # Weight summed over A-candidates and B-candidates
            w_on_A_under_A = float(wA[sA].sum()); w_on_A_under_B = float(wB[sA].sum())
            w_on_B_under_A = float(wA[sB].sum()); w_on_B_under_B = float(wB[sB].sum())
            v_B_minus_A_under_A = float(V_ab[0, sB].max() - V_ab[0, sA].max())
            v_B_minus_A_under_B = float(V_ab[1, sB].max() - V_ab[1, sA].max())
            regime = "majority_on_A" if len(sA) == 2 else ("majority_on_B" if len(sB) == 2 else "balanced_1v1")

            recA.append({
                "img_id": it["img_id"], "cat_id": it["cat_id"],
                "ridA": it["ridA"], "kA": it["kA"], "ridB": it["ridB"],
                "sentA": it["sentA"], "sentB": it["sentB"],
                "regime": regime, "setA": sA, "setB": sB,
                "ver_topA_ok": ver_topA_ok, "ver_topB_ok": ver_topB_ok,
                "ver_paired_ok": int(ver_topA_ok and ver_topB_ok),
                "arb_topA_ok": arb_topA_ok, "arb_topB_ok": arb_topB_ok,
                "arb_paired_ok": int(arb_topA_ok and arb_topB_ok),
                "mask_A_ok": mask_A_ok, "mask_B_ok": mask_B_ok,
                "mask_paired_ok": int(mask_A_ok and mask_B_ok),
                "wA_under_A": w_on_A_under_A, "wA_under_B": w_on_A_under_B,
                "wB_under_A": w_on_B_under_A, "wB_under_B": w_on_B_under_B,
                "dwB": w_on_B_under_B - w_on_B_under_A,
                "dwA": w_on_A_under_B - w_on_A_under_A,
                "dv_margin_shift": v_B_minus_A_under_B - v_B_minus_A_under_A,
                "mA_iouA": mA_iA, "mB_iouB": mB_iB,
                "is_open_nonperson": bool(it["cat_id"] != 1 and lic[it["img_id"]][0] in OPEN),
                "flickr_url": lic[it["img_id"]][1],
            })

    def summarize_A(sub):
        if not sub:
            return {"n": 0}
        dwB = np.array([x["dwB"] for x in sub])
        im_arr = np.array([x["img_id"] for x in sub])
        # image-level bootstrap CI for mean dwB
        uniq, inv = np.unique(im_arr, return_inverse=True)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(uniq), (2000, len(uniq)))
        s_i = np.bincount(inv, dwB, len(uniq)); c_i = np.bincount(inv, minlength=len(uniq))
        b_dw = s_i[idx].sum(1) / c_i[idx].sum(1)
        return {
            "n": len(sub),
            "n_images": int(len(uniq)),
            "ver_A_acc_%": float(100 * np.mean([x["ver_topA_ok"] for x in sub])),
            "ver_B_acc_%": float(100 * np.mean([x["ver_topB_ok"] for x in sub])),
            "ver_paired_switch_%": float(100 * np.mean([x["ver_paired_ok"] for x in sub])),
            "ver_margin_shift_mean": float(np.mean([x["dv_margin_shift"] for x in sub])),
            "arb_A_acc_%": float(100 * np.mean([x["arb_topA_ok"] for x in sub])),
            "arb_B_acc_%": float(100 * np.mean([x["arb_topB_ok"] for x in sub])),
            "arb_paired_switch_%": float(100 * np.mean([x["arb_paired_ok"] for x in sub])),
            "mask_A_ok_%": float(100 * np.mean([x["mask_A_ok"] for x in sub])),
            "mask_B_ok_%": float(100 * np.mean([x["mask_B_ok"] for x in sub])),
            "mask_paired_switch_%": float(100 * np.mean([x["mask_paired_ok"] for x in sub])),
            "mean_wB_under_A": float(np.mean([x["wB_under_A"] for x in sub])),
            "mean_wB_under_B": float(np.mean([x["wB_under_B"] for x in sub])),
            "mean_dwB": float(dwB.mean()),
            "dwB_ci95": [float(np.percentile(b_dw, 2.5)), float(np.percentile(b_dw, 97.5))],
            "mean_dwA": float(np.mean([x["dwA"] for x in sub])),
            "nover_dwB": 0.0,
            "nover_paired_switch_%": 0.0,
        }

    # ---- Protocol B: Symmetric same-category predicted-mask pairs {m_A, m_B} ----
    protoB_res = []
    # Preload host round-1 masks & confidences for first sentence of every referent in multi_groups
    mean_conf = float(feat["conf1"].mean())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for (img_id, cat_id), rids in sorted(multi_groups.items()):
            im = refs.img[img_id]; H, W = im["height"], im["width"]
            valid = []
            for rid in rids:
                m = ref_meta[rid]; g = gt_cache[rid]
                q_r1 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["round1"][0]
                mk = q_r1 > np.floor(0.35 * 255)
                if (mk & g).sum() / max((mk | g).sum(), 1) >= 0.5:
                    valid.append((rid, m["sents"][0], mk, g, m["j0"]))
            if len(valid) < 2:
                continue
            irow = [cache.img_row[img_id]] * len(valid)
            fr = torch.stack([VER.mask_frac(v[2], H, W) for v in valid])
            bx = torch.stack([torch.from_numpy(VER.box_feat(v[2], H, W)) for v in valid])
            f_emb = VER.embed_candidates(head, cache, irow, None, dev, fr, bx)  # [K, E]
            t_emb = head.text(clip, tokzr([v[1] for v in valid]).to(dev), T)    # [K, E]
            S_mat = (scale * (t_emb @ f_emb.T)).float().cpu().numpy()           # [K, K]
            fold = img_id % 2
            mu2, sd2, w2_lr = arb_2s_full[fold]

            for a_i in range(len(valid)):
                for b_i in range(a_i + 1, len(valid)):
                    mkA, mkB = valid[a_i][2], valid[b_i][2]
                    if (mkA & mkB).sum() / max((mkA | mkB).sum(), 1) >= 0.2:
                        continue
                    # Fixed non-verifier features (symmetric conf=mean_conf, agree=0, meaniou=0, area=matched mean)
                    areaA = float(mkA.mean()); areaB = float(mkB.mean()); areaM = 0.5 * (areaA + areaB)
                    v_xA = np.array([S_mat[a_i, a_i], S_mat[a_i, b_i]])
                    v_xB = np.array([S_mat[b_i, a_i], S_mat[b_i, b_i]])

                    def eval_sym(vv):
                        pv = np.exp(vv - vv.max()); pv /= pv.sum()
                        Xm = np.zeros((2, 1, 8))
                        for s in range(2):
                            Xm[s, 0, 0] = mean_conf
                            Xm[s, 0, 1] = 0.0
                            Xm[s, 0, 2] = 0.0
                            Xm[s, 0, 3] = areaM
                            Xm[s, 0, 4] = 0.0
                            Xm[s, 0, 5] = vv[s]
                            Xm[s, 0, 6] = vv[s] - vv[1 - s]
                            Xm[s, 0, 7] = pv[s]
                        z = score_arbiter(Xm, mu2, sd2, w2_lr)[:, 0]
                        p = 1.0 / (1.0 + np.exp(-z))
                        w = (p ** 2); w /= w.sum()
                        return z, w

                    zA, wA = eval_sym(v_xA)
                    zB, wB = eval_sym(v_xB)
                    a_ok = int(zA[0] > zA[1]); b_ok = int(zB[1] > zB[0])
                    protoB_res.append({
                        "img_id": img_id, "cat_id": cat_id,
                        "a_ok": a_ok, "b_ok": b_ok, "paired_ok": int(a_ok and b_ok),
                        "dwB": float(wB[1] - wA[1]),
                        "margin_A": float(v_xA[0] - v_xA[1]),
                        "margin_B": float(v_xB[1] - v_xB[0]),
                    })

    dwB_sym = np.array([x["dwB"] for x in protoB_res])
    imB = np.array([x["img_id"] for x in protoB_res])
    uniqB, invB = np.unique(imB, return_inverse=True)
    rng = np.random.default_rng(0)
    idxB = rng.integers(0, len(uniqB), (2000, len(uniqB)))
    sB_i = np.bincount(invB, dwB_sym, len(uniqB)); cB_i = np.bincount(invB, minlength=len(uniqB))
    b_dwB = sB_i[idxB].sum(1) / cB_i[idxB].sum(1)

    protoB_summary = {
        "n_pairs": len(protoB_res),
        "n_images": int(len(uniqB)),
        "single_dir_acc_%": float(100 * 0.5 * (np.mean([x["a_ok"] for x in protoB_res]) + np.mean([x["b_ok"] for x in protoB_res]))),
        "paired_bidirectional_switch_%": float(100 * np.mean([x["paired_ok"] for x in protoB_res])),
        "mean_dw_new_target": float(dwB_sym.mean()),
        "dw_ci95": [float(np.percentile(b_dwB, 2.5)), float(np.percentile(b_dwB, 97.5))],
        "mean_correct_margin": float(0.5 * (np.mean([x["margin_A"] for x in protoB_res]) + np.mean([x["margin_B"] for x in protoB_res]))),
        "nover_dw": 0.0,
        "nover_paired_switch_%": 0.0,
    }

    # Save top open-licence non-person swap examples for optional figure inspection
    clean_examples = [
        x for x in recA
        if x["is_open_nonperson"] and x["mask_paired_ok"] == 1 and x["mA_iouA"] >= 0.75 and x["mB_iouB"] >= 0.75
    ]
    clean_examples.sort(key=lambda x: -x["dwB"])

    out = {
        "dataset": "refcoco",
        "split": "val",
        "protocol_A_natural_conflict": {
            "all": summarize_A(recA),
            "by_regime": {
                reg: summarize_A([x for x in recA if x["regime"] == reg])
                for reg in ("balanced_1v1", "majority_on_A", "majority_on_B")
            },
            "top_open_examples": clean_examples[:15],
        },
        "protocol_B_symmetric_pairs": protoB_summary,
    }
    p_out = A / "hyp_semantic_swap_refcoco_val.json"
    p_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Wrote {p_out} in {time.time() - t0:.1f}s", flush=True)
    a_all = out["protocol_A_natural_conflict"]["all"]
    a_bal = out["protocol_A_natural_conflict"]["by_regime"]["balanced_1v1"]
    a_maj = out["protocol_A_natural_conflict"]["by_regime"]["majority_on_A"]
    print(f"  [Protocol A ALL (n={a_all['n']}, {a_all['n_images']} imgs)] Ver paired={a_all['ver_paired_switch_%']:.1f}%, "
          f"Arb paired={a_all['arb_paired_switch_%']:.1f}%, Mask paired={a_all['mask_paired_switch_%']:.1f}%, "
          f"wB: {a_all['mean_wB_under_A']:.3f}->{a_all['mean_wB_under_B']:.3f} (dwB={a_all['mean_dwB']:+.3f})", flush=True)
    if a_bal["n"]:
        print(f"  [Protocol A balanced_1v1 (n={a_bal['n']})] Ver paired={a_bal['ver_paired_switch_%']:.1f}%, "
              f"Arb paired={a_bal['arb_paired_switch_%']:.1f}%, Mask paired={a_bal['mask_paired_switch_%']:.1f}%, dwB={a_bal['mean_dwB']:+.3f}", flush=True)
    if a_maj["n"]:
        print(f"  [Protocol A majority_on_A (n={a_maj['n']})] Ver paired={a_maj['ver_paired_switch_%']:.1f}%, "
              f"Arb paired={a_maj['arb_paired_switch_%']:.1f}%, Mask paired={a_maj['mask_paired_switch_%']:.1f}%, dwB={a_maj['mean_dwB']:+.3f}", flush=True)
    print(f"  [Protocol B Symmetric (n={protoB_summary['n_pairs']}, {protoB_summary['n_images']} imgs)] "
          f"Single-dir={protoB_summary['single_dir_acc_%']:.1f}%, Paired bidirectional={protoB_summary['paired_bidirectional_switch_%']:.1f}%, "
          f"dw={protoB_summary['mean_dw_new_target']:+.3f}, margin={protoB_summary['mean_correct_margin']:.2f}", flush=True)
    print(f"  Clean open-licence non-person swap examples found: {len(clean_examples)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", default=str(Path(os.environ.get("TCF_MAPS_DIR", str(Path.home() / "tcf_maps")))))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", choices=["all", "1", "2"], default="all")
    args = ap.parse_args()
    if args.part in ("all", "1"):
        run_part1(args.maps_root, args.workers)
    if args.part in ("all", "2"):
        run_part2(args.maps_root)


if __name__ == "__main__":
    main()
