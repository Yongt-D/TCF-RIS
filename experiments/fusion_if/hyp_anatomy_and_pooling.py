"""Instance-level host error anatomy (RefCOCO val), test-split dynamic pooling diagnostics, and
image-disjoint cross-dataset arbiter transfer.
"""
from __future__ import annotations
import argparse, json, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from pycocotools import mask as maskUtils

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_select import metrics, iou as calc_iou
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fusion_baselines import ds_combine, gt_mask
from experiments.fusion_if.hyp_reliability import auroc
from experiments.fusion_if.hyp_supplement import (
    A, CFG, paired_boot, load_features, fit_arbiter, score_arbiter, ece_10, eval_maps_with_weights
)

TEST_SPLITS = [
    ("refcoco", "testA"), ("refcoco", "testB"),
    ("refcoco+", "testA"), ("refcoco+", "testB"),
    ("refcocog", "test"),
]


def decode_ann(ann, H, W):
    seg = ann["segmentation"]
    rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
    m = maskUtils.decode(rle)
    return (m.sum(2) if m.ndim == 3 else m) > 0


# =====================================================================
# Part 1: Instance-level anatomy of host IoU < 0.5 on RefCOCO val
# =====================================================================
_P1 = {}


def _p1_init(maps_root, P_cv, offsets):
    refs = Refs("refcoco", "val")
    by_img = defaultdict(list)
    for ann in refs.ann.values():
        if not ann.get("iscrowd", 0):
            by_img[ann["image_id"]].append(ann)
    _P1["refs"] = refs
    _P1["by_img"] = by_img
    _P1["mroot"] = Path(maps_root) / "refcoco_val"
    _P1["P_cv"] = P_cv
    _P1["offsets"] = offsets


def _p1_chunk(n_range):
    refs = _P1["refs"]; by_img = _P1["by_img"]; mroot = _P1["mroot"]
    P_cv = _P1["P_cv"]; offsets = _P1["offsets"]
    srcs = CFG["refcoco"]["sources"]
    rows = []
    for n in n_range:
        r = refs.refs[n]
        rid = int(r["ref_id"]); img_id = int(r["image_id"]); ann_id = int(r["ann_id"])
        im = refs.img[img_id]; H, W = im["height"], im["width"]
        g = gt_mask(refs, n)
        g_area = int(g.sum())
        gt_cat = int(refs.ann[ann_id]["category_id"])
        # Load host round 1 + 3 fusion sources
        q_r1 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["round1"]
        Q = {nm: np.load(mroot / sub / f"{rid}.npz")[key] for nm, sub, key, _ in srcs}
        other_decoded = None
        j0 = offsets[n]
        for k_ in range(len(r["sentences"])):
            j = j0 + k_
            m_h = q_r1[k_] > np.floor(0.35 * 255)
            ih = int((m_h & g).sum()); uh = int((m_h | g).sum())
            iou_h = ih / uh if uh > 0 else 0.0
            L = np.stack([logit_cal(Q[nm][k_], thr) for nm, _, _, thr in srcs])
            pz = P_cv[:, j]; w2 = (pz ** 2); w2 /= w2.sum()
            m_avg = L.mean(0) > 0
            m_tcf = np.tensordot(w2, L, 1) > 0
            ia = int((m_avg & g).sum()); ua = int((m_avg | g).sum())
            it = int((m_tcf & g).sum()); ut = int((m_tcf | g).sum())

            cat = "right_target"
            if iou_h < 0.5:
                p_area = int(m_h.sum())
                if p_area == 0:
                    cat = "empty_mask"
                else:
                    if other_decoded is None:
                        other_decoded = [
                            (int(a["category_id"]), decode_ann(a, H, W))
                            for a in by_img[img_id] if int(a["id"]) != ann_id
                        ]
                    rec_gt = ih / max(g_area, 1)
                    best_oiou = 0.0; best_ocat = -1
                    other_u = np.zeros((H, W), dtype=bool)
                    for ocat, om in other_decoded:
                        oi = int((m_h & om).sum())
                        if oi > 0:
                            ou = int((m_h | om).sum())
                            val = oi / ou if ou > 0 else 0.0
                            if val > best_oiou:
                                best_oiou = val; best_ocat = ocat
                            other_u |= om
                    other_frac = int((m_h & other_u).sum()) / p_area
                    if best_oiou >= 0.5:
                        cat = "other_instance_same_cat" if best_ocat == gt_cat else "other_instance_diff_cat"
                    elif rec_gt < 0.2 and (best_oiou >= 0.2 or other_frac >= 0.5):
                        cat = "wrong_other_disjoint"
                    elif rec_gt >= 0.5:
                        cat = "merged_spillover"
                    elif rec_gt >= 0.2:
                        cat = "partial_correct_object"
                    else:
                        cat = "unannotated_background"
            rows.append((j, img_id, cat, ih, uh, ia, ua, it, ut))
    return rows


def run_wrong_target_anatomy(maps_root, workers=8):
    print("=== Part 1: Instance-level anatomy of host IoU < 0.5 (RefCOCO val) ===", flush=True)
    refs = Refs("refcoco", "val")
    ch = json.load(open(CFG["refcoco"]["choice"]))["per_sentence"]
    Z_cv = np.stack([np.array(ch[f"score|{nm}"], float) for nm in CFG["refcoco"]["names"]])
    P_cv = 1.0 / (1.0 + np.exp(-Z_cv))
    offsets, cur = [], 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    n_sent = cur
    n_refs = len(refs)
    step = max(1, (n_refs + workers * 4 - 1) // (workers * 4))
    chunks = [range(i, min(i + step, n_refs)) for i in range(0, n_refs, step)]
    cats = [""] * n_sent
    imgs = np.zeros(n_sent, int)
    Ih, Uh = np.zeros(n_sent), np.zeros(n_sent)
    Ia, Ua = np.zeros(n_sent), np.zeros(n_sent)
    It, Ut = np.zeros(n_sent), np.zeros(n_sent)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_p1_init, initargs=(maps_root, P_cv, offsets)) as ex:
        for chunk_rows in ex.map(_p1_chunk, chunks):
            for j, img_id, cat, ih, uh, ia, ua, it, ut in chunk_rows:
                imgs[j] = img_id; cats[j] = cat
                Ih[j], Uh[j] = ih, uh; Ia[j], Ua[j] = ia, ua; It[j], Ut[j] = it, ut
    print(f"  Decoded & classified {n_sent} expressions in {time.time() - t0:.1f}s", flush=True)

    cats_arr = np.array(cats)
    err_mass = Uh - Ih
    tot_err = float(err_mass.sum())
    low_mask = cats_arr != "right_target"
    n_low = int(low_mask.sum())

    groups = {
        "other_instance_same_cat": cats_arr == "other_instance_same_cat",
        "other_instance_diff_cat": cats_arr == "other_instance_diff_cat",
        "wrong_other_disjoint": cats_arr == "wrong_other_disjoint",
        "unannotated_background": cats_arr == "unannotated_background",
        "empty_mask": cats_arr == "empty_mask",
        "merged_spillover": cats_arr == "merged_spillover",
        "partial_correct_object": cats_arr == "partial_correct_object",
        "right_target": cats_arr == "right_target",
        # Super-groups
        "confirmed_other_instance_iou05": (cats_arr == "other_instance_same_cat") | (cats_arr == "other_instance_diff_cat"),
        "confirmed_wrong_object": (cats_arr == "other_instance_same_cat") | (cats_arr == "other_instance_diff_cat") | (cats_arr == "wrong_other_disjoint"),
        "non_target_total": (cats_arr == "other_instance_same_cat") | (cats_arr == "other_instance_diff_cat") | (cats_arr == "wrong_other_disjoint") | (cats_arr == "unannotated_background") | (cats_arr == "empty_mask"),
        "same_object_poor_mask": (cats_arr == "merged_spillover") | (cats_arr == "partial_correct_object"),
        "all_low_iou": low_mask,
    }
    out = {
        "dataset": "refcoco", "split": "val", "n_expressions": n_sent,
        "n_low_iou": n_low,
        "overall_check": {"host": metrics(Ih, Uh), "pixavg": metrics(Ia, Ua), "tcf_g2": metrics(It, Ut)},
        "subtypes": {},
    }
    for gname, mask in groups.items():
        cnt = int(mask.sum())
        em = float(err_mass[mask].sum())
        row = {
            "n": cnt,
            "share_of_all_%": 100.0 * cnt / n_sent,
            "share_of_low_iou_%": 100.0 * cnt / max(n_low, 1) if gname != "right_target" else 0.0,
            "share_of_total_error_mass_%": 100.0 * em / tot_err,
        }
        if cnt > 0:
            mh = metrics(Ih[mask], Uh[mask]); ma = metrics(Ia[mask], Ua[mask]); mt = metrics(It[mask], Ut[mask])
            rep_a = int((calc_iou(Ia[mask], Ua[mask]) >= 0.5).sum())
            rep_t = int((calc_iou(It[mask], Ut[mask]) >= 0.5).sum())
            row.update({
                "host": mh, "pixavg": ma, "tcf": mt,
                "pixavg_repairs": rep_a, "pixavg_repair_%": 100.0 * rep_a / cnt,
                "tcf_repairs": rep_t, "tcf_repair_%": 100.0 * rep_t / cnt,
            })
            if cnt >= 20:
                row["tcf_minus_pixavg"] = paired_boot(It[mask], Ut[mask], Ia[mask], Ua[mask], imgs[mask])
        out["subtypes"][gname] = row
        print(f"  {gname:30s} n={cnt:4d} ({row['share_of_all_%']:5.2f}% all, {row['share_of_low_iou_%']:5.1f}% low) "
              f"err_mass={row['share_of_total_error_mass_%']:5.1f}% | "
              f"oIoU H={row.get('host',{}).get('oIoU',0):5.2f} Avg={row.get('pixavg',{}).get('oIoU',0):5.2f} TCF={row.get('tcf',{}).get('oIoU',0):5.2f} | "
              f"repairs Avg={row.get('pixavg_repairs',0)} TCF={row.get('tcf_repairs',0)}")
    (A / "hyp_wrong_target_anatomy_refcoco_val.json").write_text(json.dumps(out, indent=1))
    return out


# =====================================================================
# Part 2: Dynamic DS & Dynamic Linear Pool on ALL 5 TEST SPLITS
# =====================================================================
_P2 = {}


def _p2_init(maps_root, ds, sp, srcs, alpha_static, P_test, offsets):
    _P2["mroot"] = Path(maps_root) / f"{ds}_{sp}"
    _P2["refs"] = Refs(ds, sp)
    _P2["srcs"] = srcs
    _P2["alpha_static"] = alpha_static
    _P2["P_test"] = P_test
    _P2["offsets"] = offsets


def _p2_chunk(n_range):
    mroot = _P2["mroot"]; refs = _P2["refs"]; srcs = _P2["srcs"]
    alpha_static = _P2["alpha_static"]; P_test = _P2["P_test"]; offsets = _P2["offsets"]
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
            pz = P_test[:, j]
            w2 = (pz ** 2); w2 = w2 / w2.sum()
            out = {
                "mean_logit_cal": L.mean(0) > 0,
                "ds_static": ds_combine(Pcal, alpha_static),
                "ds_dynamic_g1": ds_combine(Pcal, pz),
                "ds_dynamic_g2": ds_combine(Pcal, pz ** 2),
                "linpool_g2": np.tensordot(w2, Pcal, 1) > 0.5,
                "tcf_g2": np.tensordot(w2, L, 1) > 0,
            }
            rows.append((j, img_id, {kv: (int((m_ & g).sum()), int((m_ | g).sum())) for kv, m_ in out.items()}))
    return rows


def run_dynamic_ds_test(maps_root, workers=8):
    print("=== Part 2: Dynamic DS & Linear Pool on ALL 5 TEST SPLITS ===", flush=True)
    keys = ["mean_logit_cal", "ds_static", "ds_dynamic_g1", "ds_dynamic_g2", "linpool_g2", "tcf_g2"]
    out = {"splits": {}, "pooled_4splits": {}}
    pool_I = {k: [] for k in keys}; pool_U = {k: [] for k in keys}; pool_imgs = []

    for ds, sp in TEST_SPLITS:
        refs = Refs(ds, sp)
        names = CFG[ds]["names"]
        srcs = [(nm, sub.replace("/val/", f"/{sp}/"), key, thr) for nm, sub, key, thr in CFG[ds]["sources"]]
        fbp = json.load(open(A / f"fusionbase_params_{ds}.json"))
        alpha_static = np.array(fbp["alpha"], float)
        ch = json.load(open(A / f"hyp_choice_tcf_{ds}_{sp}.json"))["per_sentence"]
        Z_test = np.stack([np.array(ch[f"score|{nm}"], float) for nm in names])
        P_test = 1.0 / (1.0 + np.exp(-Z_test))

        offsets, cur = [], 0
        for r in refs.refs:
            offsets.append(cur); cur += len(r["sentences"])
        n_sent = cur; n_refs = len(refs)
        step = max(1, (n_refs + workers * 4 - 1) // (workers * 4))
        chunks = [range(i, min(i + step, n_refs)) for i in range(0, n_refs, step)]
        I = {k: np.zeros(n_sent) for k in keys}; U = {k: np.zeros(n_sent) for k in keys}
        imgs = np.zeros(n_sent, int)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=_p2_init,
                                 initargs=(maps_root, ds, sp, srcs, alpha_static, P_test, offsets)) as ex:
            for chunk_rows in ex.map(_p2_chunk, chunks):
                for j, img_id, d_ in chunk_rows:
                    imgs[j] = img_id
                    for kv, (iv, uv) in d_.items():
                        I[kv][j] = iv; U[kv][j] = uv

        # Cross-check exact match to registered TCF test JSON!
        reg_tcf = json.load(open(A / f"hyp_pixel_tcf_{ds}_{sp}.json"))["results"]["select|weighted@2"]["oIoU"]
        cur_tcf = metrics(I["tcf_g2"], U["tcf_g2"])["oIoU"]
        assert abs(reg_tcf - cur_tcf) < 1e-3, f"TCF mismatch on {ds} {sp}: {reg_tcf} vs {cur_tcf}"

        res = {k: metrics(I[k], U[k]) for k in keys}
        pairs = {
            "ds_dynamic_g1 - ds_static": paired_boot(I["ds_dynamic_g1"], U["ds_dynamic_g1"], I["ds_static"], U["ds_static"], imgs),
            "ds_dynamic_g1 - mean_logit_cal": paired_boot(I["ds_dynamic_g1"], U["ds_dynamic_g1"], I["mean_logit_cal"], U["mean_logit_cal"], imgs),
            "linpool_g2 - mean_logit_cal": paired_boot(I["linpool_g2"], U["linpool_g2"], I["mean_logit_cal"], U["mean_logit_cal"], imgs),
            "tcf_g2 - ds_dynamic_g1": paired_boot(I["tcf_g2"], U["tcf_g2"], I["ds_dynamic_g1"], U["ds_dynamic_g1"], imgs),
            "tcf_g2 - ds_dynamic_g2": paired_boot(I["tcf_g2"], U["tcf_g2"], I["ds_dynamic_g2"], U["ds_dynamic_g2"], imgs),
            "tcf_g2 - linpool_g2": paired_boot(I["tcf_g2"], U["tcf_g2"], I["linpool_g2"], U["linpool_g2"], imgs),
        }
        out["splits"][f"{ds} {sp}"] = {"n": n_sent, "results": res, "pairs": pairs}
        print(f"  [{ds} {sp:5s}] ({time.time()-t0:.1f}s) avg={res['mean_logit_cal']['oIoU']:.2f}/{res['mean_logit_cal']['mIoU']:.2f} | "
              f"DS_st={res['ds_static']['oIoU']:.2f}/{res['ds_static']['mIoU']:.2f} | "
              f"DS_g1={res['ds_dynamic_g1']['oIoU']:.2f}/{res['ds_dynamic_g1']['mIoU']:.2f} | "
              f"DS_g2={res['ds_dynamic_g2']['oIoU']:.2f}/{res['ds_dynamic_g2']['mIoU']:.2f} | "
              f"Lin={res['linpool_g2']['oIoU']:.2f}/{res['linpool_g2']['mIoU']:.2f} | "
              f"TCF={res['tcf_g2']['oIoU']:.2f}/{res['tcf_g2']['mIoU']:.2f}")
        print(f"      TCF - DS_g1: oIoU {pairs['tcf_g2 - ds_dynamic_g1']['diff_oIoU']:+.2f} {pairs['tcf_g2 - ds_dynamic_g1']['ci95']} | "
              f"TCF - Lin: oIoU {pairs['tcf_g2 - linpool_g2']['diff_oIoU']:+.2f} {pairs['tcf_g2 - linpool_g2']['ci95']}")
        if ds != "refcocog":
            for k in keys:
                pool_I[k].append(I[k]); pool_U[k].append(U[k])
            pool_imgs.append(imgs)

    # Pooled 4 RefCOCO/+ test splits (image-level paired bootstrap)
    PI = {k: np.concatenate(pool_I[k]) for k in keys}
    PU = {k: np.concatenate(pool_U[k]) for k in keys}
    Pimgs = np.concatenate(pool_imgs)
    out["pooled_4splits"] = {
        "n_expressions": int(len(Pimgs)),
        "n_unique_images": int(len(np.unique(Pimgs))),
        "results": {k: metrics(PI[k], PU[k]) for k in keys},
        "pairs": {
            "ds_dynamic_g1 - ds_static": paired_boot(PI["ds_dynamic_g1"], PU["ds_dynamic_g1"], PI["ds_static"], PU["ds_static"], Pimgs),
            "ds_dynamic_g1 - mean_logit_cal": paired_boot(PI["ds_dynamic_g1"], PU["ds_dynamic_g1"], PI["mean_logit_cal"], PU["mean_logit_cal"], Pimgs),
            "ds_dynamic_g2 - mean_logit_cal": paired_boot(PI["ds_dynamic_g2"], PU["ds_dynamic_g2"], PI["mean_logit_cal"], PU["mean_logit_cal"], Pimgs),
            "linpool_g2 - mean_logit_cal": paired_boot(PI["linpool_g2"], PU["linpool_g2"], PI["mean_logit_cal"], PU["mean_logit_cal"], Pimgs),
            "tcf_g2 - mean_logit_cal": paired_boot(PI["tcf_g2"], PU["tcf_g2"], PI["mean_logit_cal"], PU["mean_logit_cal"], Pimgs),
            "tcf_g2 - ds_dynamic_g1": paired_boot(PI["tcf_g2"], PU["tcf_g2"], PI["ds_dynamic_g1"], PU["ds_dynamic_g1"], Pimgs),
            "tcf_g2 - ds_dynamic_g2": paired_boot(PI["tcf_g2"], PU["tcf_g2"], PI["ds_dynamic_g2"], PU["ds_dynamic_g2"], Pimgs),
            "tcf_g2 - linpool_g2": paired_boot(PI["tcf_g2"], PU["tcf_g2"], PI["linpool_g2"], PU["linpool_g2"], Pimgs),
        },
    }
    pp = out["pooled_4splits"]["pairs"]
    print("  [POOLED 4 RefCOCO/+ test splits] unique_imgs=", out["pooled_4splits"]["n_unique_images"])
    for pk, pv in pp.items():
        print(f"    {pk:32s}: oIoU {pv['diff_oIoU']:+.2f} [{pv['ci95'][0]:.2f}, {pv['ci95'][1]:.2f}] | "
              f"mIoU {pv['diff_mIoU']:+.2f} [{pv['ci95_mIoU'][0]:.2f}, {pv['ci95_mIoU'][1]:.2f}]")
    (A / "hyp_dynamic_ds_test.json").write_text(json.dumps(out, indent=1))
    return out


# =====================================================================
# Part 3: Image-Disjoint Cross-Dataset Arbiter Transfer & Overlap Audit
# =====================================================================
def fit_transfer_disjoint(F_src, F_tgt):
    """Cross-corpus image-parity CV: fit on src even image_ids -> eval on tgt odd image_ids, and vice versa.
    Guarantees 0 overlapping image_ids and 0 overlapping object instances between fitting and evaluation."""
    m, n_tgt, _ = F_tgt["X"].shape
    Z = np.zeros((m, n_tgt))
    src_par = F_src["imgs"] % 2
    tgt_par = F_tgt["imgs"] % 2
    for fold in (0, 1):
        s_tr = src_par != fold
        t_ev = tgt_par == fold
        assert set(F_src["imgs"][s_tr]).isdisjoint(set(F_tgt["imgs"][t_ev])), "IMAGE OVERLAP DETECTED!"
        mu, sd, w = fit_arbiter(F_src["X"][:, s_tr, :], F_src["y"][:, s_tr], F_src["onehot"])
        Z[:, t_ev] = score_arbiter(F_tgt["X"][:, t_ev, :], mu, sd, w)
    return Z


def run_transfer_disjoint(maps_root, workers=8):
    print("=== Part 3: Image-Disjoint Cross-Dataset Arbiter Transfer & Overlap Audit ===", flush=True)
    # 3a. Exact val overlap audit (image_id and COCO ann_id)
    val_sets = {}
    for ds in ("refcoco", "refcoco+", "refcocog"):
        refs = Refs(ds, "val")
        val_sets[ds] = {
            "images": {int(r["image_id"]) for r in refs.refs},
            "anns": {int(r["ann_id"]) for r in refs.refs},
            "n_refs": len(refs.refs),
        }
    overlap = {}
    for a, b in [("refcoco", "refcoco+"), ("refcoco", "refcocog"), ("refcoco+", "refcocog")]:
        im_ov = len(val_sets[a]["images"] & val_sets[b]["images"])
        an_ov = len(val_sets[a]["anns"] & val_sets[b]["anns"])
        overlap[f"{a}_vs_{b}"] = {
            "n_images_a": len(val_sets[a]["images"]), "n_images_b": len(val_sets[b]["images"]),
            "shared_images": im_ov,
            "n_anns_a": len(val_sets[a]["anns"]), "n_anns_b": len(val_sets[b]["anns"]),
            "shared_anns": an_ov,
        }
        print(f"  Overlap {a} val vs {b} val: {im_ov}/{len(val_sets[a]['images'])} images, {an_ov}/{len(val_sets[a]['anns'])} instances")

    # 3b. Image-disjoint parity-split zero-shot transfer
    F3_rc = load_features("refcoco", drop_onehot=False)
    F3_rcp = load_features("refcoco+", drop_onehot=False)
    F3_rc_no = load_features("refcoco", drop_onehot=True)
    F3_rcp_no = load_features("refcoco+", drop_onehot=True)
    F2_rc = load_features("refcoco", keep_experts={"lavt"}, drop_onehot=False)
    F2_rcp = load_features("refcoco+", keep_experts={"lavt"}, drop_onehot=False)
    F2_rcg = load_features("refcocog", keep_experts={"lavt"}, drop_onehot=False)
    F2_rc_no = load_features("refcoco", keep_experts={"lavt"}, drop_onehot=True)
    F2_rcg_no = load_features("refcocog", keep_experts={"lavt"}, drop_onehot=True)

    Z_rc_ex = {
        "xfer_from_rcp": fit_transfer_disjoint(F3_rcp, F3_rc),
        "xfer_from_rcp_noonehot": fit_transfer_disjoint(F3_rcp_no, F3_rc_no),
    }
    Z_rcp_ex = {
        "xfer_from_rc": fit_transfer_disjoint(F3_rc, F3_rcp),
        "xfer_from_rc_noonehot": fit_transfer_disjoint(F3_rc_no, F3_rcp_no),
    }
    Z_rcg_ex = {
        "xfer_from_rc2": fit_transfer_disjoint(F2_rc, F2_rcg),
        "xfer_from_rcp2": fit_transfer_disjoint(F2_rcp, F2_rcg),
        "xfer_from_rc2_noonehot": fit_transfer_disjoint(F2_rc_no, F2_rcg_no),
    }

    extras_by_ds = {"refcoco": (Z_rc_ex, F3_rc["y"]), "refcoco+": (Z_rcp_ex, F3_rcp["y"]), "refcocog": (Z_rcg_ex, F2_rcg["y"])}
    out_path = A / "hyp_transfer_disjoint_val.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["val_overlap"] = overlap
    out["protocol"] = "image-disjoint parity CV across corpora (0 shared images and 0 shared instances per fold)"
    for ds in ("refcoco", "refcoco+", "refcocog"):
        if ds in out and len(out[ds].get("transfers", {})) == len(extras_by_ds[ds][0]):
            print(f"  [DISJOINT {ds}] already computed, skipping", flush=True)
            continue
        Z_ex, Y_tgt = extras_by_ds[ds]
        I, U, imgs = eval_maps_with_weights(maps_root, ds, Z_ex, workers=workers)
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
            m_["shared_images_fit_eval"] = 0
            m_["minus_pixavg"] = paired_boot(I[ek], U[ek], I["mean_logit_cal"], U["mean_logit_cal"], imgs)
            m_["minus_indomain"] = paired_boot(I[ek], U[ek], I["tcf_g2"], U["tcf_g2"], imgs)
            xfer_ds["transfers"][ek] = m_
            print(f"  [DISJOINT {ds} <- {ek}] oIoU={m_['oIoU']:.2f} (vs avg {m_['minus_pixavg']['diff_oIoU']:+.2f} "
                  f"[{m_['minus_pixavg']['ci95'][0]:.2f}, {m_['minus_pixavg']['ci95'][1]:.2f}], "
                  f"vs in-dom {m_['minus_indomain']['diff_oIoU']:+.2f}) mIoU={m_['mIoU']:.2f} AUROC={m_['auroc']:.3f}", flush=True)
        out[ds] = xfer_ds
        out_path.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["all", "p1", "p2", "p3"], default="all")
    args = ap.parse_args()
    if args.only in ("all", "p1"):
        run_wrong_target_anatomy(args.maps_root, args.workers)
    if args.only in ("all", "p2"):
        run_dynamic_ds_test(args.maps_root, args.workers)
    if args.only in ("all", "p3"):
        run_transfer_disjoint(args.maps_root, args.workers)
    print("DIAGNOSTIC CPU ANALYSES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
