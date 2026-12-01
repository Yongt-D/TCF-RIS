"""Minimal TCF without host refinement and multi-threshold precision (P@0.5, P@0.7, P@0.9) on the test splits,
arbiter supervision threshold sensitivity, DES-kNN competence baseline in CLIP space, and controlled
GT-mask vs. predicted-mask verifier evaluation on RefCOCO val.
Writes experiments/fusion_if/analysis/hyp_noref_prec_test.json.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as maskUtils

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.hyp_select import metrics, iou as calc_iou
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments.fusion_if.hyp_fusion_baselines import ds_combine, gt_mask
from experiments.fusion_if.hyp_reliability import auroc
from experiments.fusion_if.hyp_supplement import (
    A, CFG, paired_boot, load_features, fit_arbiter, score_arbiter, eval_maps_with_weights
)
from experiments.fusion_if.hyp_mechanism_analysis import exact_patterns_from_A
from experiments.fusion_if import verifier as VER
import open_clip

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


def prec_metrics(I, U):
    iu = calc_iou(I, U)
    return {
        "oIoU": float(100.0 * I.sum() / max(U.sum(), 1.0)),
        "mIoU": float(100.0 * iu.mean()),
        "P@0.5": float(100.0 * (iu >= 0.5).mean()),
        "P@0.7": float(100.0 * (iu >= 0.7).mean()),
        "P@0.9": float(100.0 * (iu >= 0.9).mean()),
    }


def paired_boot_prec(Ia, Ua, Ib, Ub, imgs, draws=2000, seed=0):
    """Paired image-level bootstrap CI for oIoU, mIoU, P@0.5, P@0.7, P@0.9."""
    base = paired_boot(Ia, Ua, Ib, Ub, imgs, draws=draws, seed=seed)
    uniq, inv = np.unique(imgs, return_inverse=True)
    ni = len(uniq)
    sa = calc_iou(Ia, Ua); sb = calc_iou(Ib, Ub)
    cn_i = np.bincount(inv, minlength=ni)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ni, (draws, ni))
    den = cn_i[idx].sum(1)
    for thr_s, thr in [("P@0.5", 0.5), ("P@0.7", 0.7), ("P@0.9", 0.9)]:
        pa = (sa >= thr).astype(float); pb = (sb >= thr).astype(float)
        da_i = np.bincount(inv, pa - pb, ni)
        dP = 100.0 * da_i[idx].sum(1) / den
        base[f"diff_{thr_s}"] = float(100.0 * (pa.mean() - pb.mean()))
        base[f"ci95_{thr_s}"] = [float(np.percentile(dP, 2.5)), float(np.percentile(dP, 97.5))]
    return base


# =====================================================================
# Parts 1 & 2: Test splits Minimal TCF (no refinement) + P@0.5/0.7/0.9
# =====================================================================
_T = {}


def _t_init(ds, sp, maps_root, P_arr, offsets):
    _T["refs"] = Refs(ds, sp)
    _T["mroot"] = Path(maps_root) / f"{ds}_{sp}"
    _T["P"] = P_arr
    _T["offsets"] = offsets
    if ds == "refcoco":
        _T["exps"] = [("lavt", "lavt", "p", 0.5), ("xdetris_rcp", "xdetris_rcp", "p", 0.35)]
    elif ds == "refcoco+":
        _T["exps"] = [("lavt", "lavt", "p", 0.5), ("xdetris_rc", "xdetris_rc", "p", 0.35)]
    else:
        _T["exps"] = [("lavt", "lavt", "p", 0.5)]
    _T["sp"] = sp


def _t_chunk(n_range):
    refs = _T["refs"]; mroot = _T["mroot"]; P = _T["P"]; offsets = _T["offsets"]
    exps = _T["exps"]; sp = _T["sp"]
    rows = []
    for n in n_range:
        r = refs.refs[n]
        rid = int(r["ref_id"]); img_id = int(r["image_id"])
        g = gt_mask(refs, n)
        c1z = np.load(mroot / f"refiner/{sp}/pred" / f"{rid}.npz")
        q_r1 = c1z["round1"]; q_ref = c1z["final"]
        Q_exp = [np.load(mroot / sub / f"{rid}.npz")[key] for _, sub, key, _ in exps]
        j0 = offsets[n]
        for k_ in range(len(r["sentences"])):
            j = j0 + k_
            pz = P[:, j]
            w2 = pz ** 2; w2 /= w2.sum()
            # Full (with refinement)
            L_ref = np.stack([logit_cal(q_ref[k_], 0.35)] + [logit_cal(qe[k_], thr) for qe, (_, _, _, thr) in zip(Q_exp, exps)])
            # Minimal (without refinement: round-1 host)
            L_r1 = np.stack([logit_cal(q_r1[k_], 0.35)] + [logit_cal(qe[k_], thr) for qe, (_, _, _, thr) in zip(Q_exp, exps)])

            m_host = q_r1[k_] > np.floor(0.35 * 255)
            m_ref = q_ref[k_] > np.floor(0.35 * 255)
            m_avg_ref = L_ref.mean(0) > 0
            m_tcf_ref = np.tensordot(w2, L_ref, 1) > 0
            m_avg_nr = L_r1.mean(0) > 0
            m_tcf_nr = np.tensordot(w2, L_r1, 1) > 0
            m_ds_nr = ds_combine(1.0 / (1.0 + np.exp(-L_r1)), pz)

            def iu(m):
                return int((m & g).sum()), int((m | g).sum())

            rows.append((
                j, img_id,
                *iu(m_host), *iu(m_ref), *iu(m_avg_ref), *iu(m_tcf_ref),
                *iu(m_avg_nr), *iu(m_tcf_nr), *iu(m_ds_nr),
            ))
    return rows


def run_parts_1_and_2(maps_root, workers=8):
    print("=== Parts 1 & 2: Test-Split Minimal TCF (No Refinement) & P@0.5/0.7/0.9 ===", flush=True)
    t0 = time.time()
    out_nr = {"splits": {}, "pooled_4splits": {}}
    out_pr = {"splits": {}, "pooled_4splits": {}}

    pool_buf = defaultdict(list)
    pool_imgs = []
    img_offset = 0

    for ds, sp in TEST_SPLITS:
        refs = Refs(ds, sp)
        ch = json.load(open(A / f"hyp_choice_tcf_{ds}_{sp}.json"))["per_sentence"]
        names = CFG[ds]["names"]
        Z = np.stack([np.array(ch[f"score|{nm}"], float) for nm in names])
        P = 1.0 / (1.0 + np.exp(-Z))
        offsets, cur = [], 0
        for r in refs.refs:
            offsets.append(cur); cur += len(r["sentences"])
        assert cur == Z.shape[1]

        chunks = [range(i, min(i + 200, len(refs.refs))) for i in range(0, len(refs.refs), 200)]
        rows = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_t_init, initargs=(ds, sp, maps_root, P, offsets)) as ex:
            for res in ex.map(_t_chunk, chunks):
                rows.extend(res)
        rows.sort(key=lambda x: x[0])
        arr = np.array(rows, dtype=np.int64)
        imgs = arr[:, 1]

        mnames = ["host", "refined", "avg_ref", "tcf_ref", "avg_noref", "tcf_noref", "ds_dyn_noref"]
        IU = {}
        for idx_m, mn in enumerate(mnames):
            IU[mn] = (arr[:, 2 + 2 * idx_m].astype(float), arr[:, 3 + 2 * idx_m].astype(float))

        # Sanity check tcf_ref against frozen Table 2 JSON
        ref_t2 = json.load(open(A / f"hyp_pixel_tcf_{ds}_{sp}.json"))["results"]["select|weighted@2"]["oIoU"]
        got_t2 = prec_metrics(*IU["tcf_ref"])["oIoU"]
        assert abs(ref_t2 - got_t2) < 0.015, f"Mismatch on {ds} {sp}: {got_t2} vs {ref_t2}"

        skey = f"{ds} {sp}"
        out_nr["splits"][skey] = {
            "n": int(cur),
            "results": {k: prec_metrics(*IU[k]) for k in ("host", "avg_noref", "tcf_noref", "ds_dyn_noref")},
            "pairs": {
                "tcf_noref - avg_noref": paired_boot_prec(*IU["tcf_noref"], *IU["avg_noref"], imgs),
                "tcf_noref - host": paired_boot_prec(*IU["tcf_noref"], *IU["host"], imgs),
                "ds_dyn_noref - avg_noref": paired_boot_prec(*IU["ds_dyn_noref"], *IU["avg_noref"], imgs),
            },
        }
        out_pr["splits"][skey] = {
            "n": int(cur),
            "results": {k: prec_metrics(*IU[k]) for k in ("host", "refined", "avg_ref", "tcf_ref")},
            "pairs": {
                "tcf_ref - avg_ref": paired_boot_prec(*IU["tcf_ref"], *IU["avg_ref"], imgs),
                "tcf_ref - host": paired_boot_prec(*IU["tcf_ref"], *IU["host"], imgs),
            },
        }
        nr_r = out_nr["splits"][skey]["results"]
        nr_d = out_nr["splits"][skey]["pairs"]["tcf_noref - avg_noref"]
        pr_r = out_pr["splits"][skey]["results"]
        print(f"  [{skey:14s}] NoRef: Host={nr_r['host']['oIoU']:.2f}, Avg={nr_r['avg_noref']['oIoU']:.2f}/{nr_r['avg_noref']['mIoU']:.2f}, "
              f"TCF={nr_r['tcf_noref']['oIoU']:.2f}/{nr_r['tcf_noref']['mIoU']:.2f} "
              f"(dO={nr_d['diff_oIoU']:+.2f} [{nr_d['ci95'][0]:.2f},{nr_d['ci95'][1]:.2f}], dM={nr_d['diff_mIoU']:+.2f})", flush=True)
        print(f"                  Prec(TCF vs Avg): P@0.5 {pr_r['tcf_ref']['P@0.5']:.2f}/{pr_r['avg_ref']['P@0.5']:.2f}, "
              f"P@0.7 {pr_r['tcf_ref']['P@0.7']:.2f}/{pr_r['avg_ref']['P@0.7']:.2f}, "
              f"P@0.9 {pr_r['tcf_ref']['P@0.9']:.2f}/{pr_r['avg_ref']['P@0.9']:.2f}", flush=True)

        if ds in ("refcoco", "refcoco+"):
            # Pool across the 4 RefCOCO/+ test splits using unique image_id (matching hyp_bootstrap_pool.py!)
            # Note: hyp_bootstrap_pool uses raw image_id across the 4 splits (same image in RC and RC+ resampled together!)
            for mn in mnames:
                pool_buf[mn].append(IU[mn])
            pool_imgs.append(imgs)

    pimgs = np.concatenate(pool_imgs)
    PIU = {mn: (np.concatenate([x[0] for x in pool_buf[mn]]), np.concatenate([x[1] for x in pool_buf[mn]])) for mn in pool_buf}
    out_nr["pooled_4splits"] = {
        "n": int(len(pimgs)),
        "results": {k: prec_metrics(*PIU[k]) for k in ("host", "avg_noref", "tcf_noref", "ds_dyn_noref")},
        "pairs": {
            "tcf_noref - avg_noref": paired_boot_prec(*PIU["tcf_noref"], *PIU["avg_noref"], pimgs),
            "tcf_noref - host": paired_boot_prec(*PIU["tcf_noref"], *PIU["host"], pimgs),
            "ds_dyn_noref - avg_noref": paired_boot_prec(*PIU["ds_dyn_noref"], *PIU["avg_noref"], pimgs),
        },
    }
    out_pr["pooled_4splits"] = {
        "n": int(len(pimgs)),
        "results": {k: prec_metrics(*PIU[k]) for k in ("host", "refined", "avg_ref", "tcf_ref")},
        "pairs": {
            "tcf_ref - avg_ref": paired_boot_prec(*PIU["tcf_ref"], *PIU["avg_ref"], pimgs),
            "tcf_ref - host": paired_boot_prec(*PIU["tcf_ref"], *PIU["host"], pimgs),
        },
    }
    pnr = out_nr["pooled_4splits"]["pairs"]["tcf_noref - avg_noref"]
    ppr = out_pr["pooled_4splits"]["pairs"]["tcf_ref - avg_ref"]
    print(f"  [POOLED 4-split NoRef] TCF - Avg: oIoU {pnr['diff_oIoU']:+.2f} [{pnr['ci95'][0]:.2f}, {pnr['ci95'][1]:.2f}], "
          f"mIoU {pnr['diff_mIoU']:+.2f} [{pnr['ci95_mIoU'][0]:.2f}, {pnr['ci95_mIoU'][1]:.2f}]", flush=True)
    print(f"  [POOLED 4-split Prec ] TCF - Avg: P@0.5 {ppr['diff_P@0.5']:+.2f}, P@0.7 {ppr['diff_P@0.7']:+.2f}, P@0.9 {ppr['diff_P@0.9']:+.2f} ({time.time()-t0:.1f}s)", flush=True)
    return out_nr, out_pr


# =====================================================================
# Fast RefCOCO-val weighted-logit evaluator (skips redundant DS calls)
# =====================================================================
_FV = {}


def _fv_init(maps_root, P_tcf, W_extra, offsets):
    _FV["refs"] = Refs("refcoco", "val")
    _FV["mroot"] = Path(maps_root) / "refcoco_val"
    _FV["P_tcf"] = P_tcf
    _FV["W_extra"] = W_extra
    _FV["offsets"] = offsets


def _fv_chunk(n_range):
    refs = _FV["refs"]; mroot = _FV["mroot"]; P_tcf = _FV["P_tcf"]
    W_extra = _FV["W_extra"]; offsets = _FV["offsets"]
    srcs = CFG["refcoco"]["sources"]
    rows = []
    for n in n_range:
        r = refs.refs[n]; rid = int(r["ref_id"]); img_id = int(r["image_id"])
        g = gt_mask(refs, n)
        Q = [np.load(mroot / sub / f"{rid}.npz")[key] for _, sub, key, _ in srcs]
        j0 = offsets[n]
        for k_ in range(len(r["sentences"])):
            j = j0 + k_
            L = np.stack([logit_cal(Q[s][k_], srcs[s][3]) for s in range(3)])
            pz = P_tcf[:, j]; w2 = pz ** 2; w2 /= w2.sum()
            res = {}
            for name, m in [("mean_logit_cal", L.mean(0) > 0), ("tcf_g2", np.tensordot(w2, L, 1) > 0)]:
                res[name] = (int((m & g).sum()), int((m | g).sum()))
            for ek, W in W_extra.items():
                m = np.tensordot(W[:, j], L, 1) > 0
                res[ek] = (int((m & g).sum()), int((m | g).sum()))
            rows.append((j, img_id, res))
    return rows


def fast_eval_refcoco_val(maps_root, W_dict, workers=12):
    """W_dict: {key: normalized weights [3, N]} -> I_dict, U_dict, imgs."""
    refs = Refs("refcoco", "val")
    ch = json.load(open(CFG["refcoco"]["choice"]))["per_sentence"]
    Z_cv = np.stack([np.array(ch[f"score|{nm}"], float) for nm in CFG["refcoco"]["names"]])
    P_tcf = 1.0 / (1.0 + np.exp(-Z_cv))
    offsets, cur = [], 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    keys = ["mean_logit_cal", "tcf_g2"] + list(W_dict.keys())
    I = {k: np.zeros(cur) for k in keys}; U = {k: np.zeros(cur) for k in keys}
    imgs = np.zeros(cur, int)
    t0 = time.time()
    step = max(1, (len(refs) + workers * 4 - 1) // (workers * 4))
    chunks = [range(i, min(i + step, len(refs))) for i in range(0, len(refs), step)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_fv_init, initargs=(maps_root, P_tcf, W_dict, offsets)) as ex:
        for chunk_rows in ex.map(_fv_chunk, chunks):
            for j, img_id, d_ in chunk_rows:
                imgs[j] = img_id
                for kv, (iv, uv) in d_.items():
                    I[kv][j] = iv; U[kv][j] = uv
    print(f"  [fast refcoco val] scanned {len(refs)} refs ({cur} sents) in {time.time() - t0:.1f}s", flush=True)
    return I, U, imgs


# =====================================================================
# Part 3: Arbiter supervision threshold sensitivity (0.3, 0.5, 0.7)
# =====================================================================
def run_part_3(maps_root, workers=12):
    print("\n=== Part 3: Arbiter Supervision Threshold Sensitivity (RefCOCO val, 2-fold CV) ===", flush=True)
    t0 = time.time()
    feat = load_features("refcoco")
    X = feat["X"]; onehot = feat["onehot"]; imgs = feat["imgs"]
    ious_src = calc_iou(feat["I1"], feat["U1"])  # [3, N]
    y05 = (ious_src >= 0.5).astype(int)
    pat = exact_patterns_from_A(feat["A"])
    box_dis = pat != "all_agree"

    W_dict = {}
    P_dict = {}
    for tau in (0.3, 0.5, 0.7):
        y_tau = (ious_src >= tau).astype(float)
        Z = np.zeros((3, len(imgs)))
        for fold in (0, 1):
            tr = (imgs % 2) != fold; te = ~tr
            mu, sd, w = fit_arbiter(X[:, tr], y_tau[:, tr], onehot, l2=1e-2)
            Z[:, te] = score_arbiter(X[:, te], mu, sd, w)
        k = f"tau_{tau:.1f}"
        P = 1.0 / (1.0 + np.exp(-Z))
        P_dict[k] = P
        W = P ** 2; W /= W.sum(0, keepdims=True)
        W_dict[k] = W

    I_all, U_all, _ = fast_eval_refcoco_val(maps_root, W_dict, workers=workers)
    res = {}
    for tau in (0.3, 0.5, 0.7):
        k = f"tau_{tau:.1f}"
        P = P_dict[k]
        res[k] = {
            "tau": tau,
            "auroc_iou05_all": float(auroc(P.ravel(), y05.ravel())),
            "auroc_iou05_box_dis": float(auroc(P[:, box_dis].ravel(), y05[:, box_dis].ravel())),
            "tcf_g2": prec_metrics(I_all[k], U_all[k]),
            "minus_avg": paired_boot(I_all[k], U_all[k], I_all["mean_logit_cal"], U_all["mean_logit_cal"], imgs),
            "minus_tau05": paired_boot(I_all[k], U_all[k], I_all["tau_0.5"], U_all["tau_0.5"], imgs),
        }
        r = res[k]
        print(f"  tau={tau:.1f}: AUROC(all/boxdis)={r['auroc_iou05_all']:.3f}/{r['auroc_iou05_box_dis']:.3f}, "
              f"TCF@2 oIoU={r['tcf_g2']['oIoU']:.2f}, mIoU={r['tcf_g2']['mIoU']:.2f}, P@0.5={r['tcf_g2']['P@0.5']:.2f}", flush=True)
    print(f"  Part 3 done in {time.time()-t0:.1f}s", flush=True)
    return res


# =====================================================================
# Part 4: DES-kNN baseline in CLIP image+text space (RefCOCO val, 2-fold CV)
# =====================================================================
def run_part_4(maps_root, dev, workers=8):
    print("\n=== Part 4: DES-kNN Baseline in Frozen CLIP Space (RefCOCO val, 2-fold CV) ===", flush=True)
    t0 = time.time()
    refs = Refs("refcoco", "val")
    feat = load_features("refcoco")
    imgs = feat["imgs"]
    y05 = feat["y"].astype(float)  # [3, N]
    pat = exact_patterns_from_A(feat["A"])
    box_dis = pat != "all_agree"
    any_ok = (y05 >= 0.5).any(0); all_ok = (y05 >= 0.5).all(0)
    mixed = any_ok & (~all_ok)
    N = len(imgs)

    # Extract frozen OpenAI CLIP ViT-B/16 global image & text embeddings (strictly pretrained, zero fine-tuning!)
    clip = VER.load_clip(dev)
    cache = VER.Cache("refcoco", "val")
    v = clip.visual
    S = cache.split_at

    # 1. Image embeddings for the 1,500 unique RefCOCO val images from cached trunk tokens (blocks S..11)
    n_img = cache.tok.shape[0]
    img_embs = []
    bs = 64
    with torch.no_grad():
        for i in range(0, n_img, bs):
            x = torch.from_numpy(np.ascontiguousarray(cache.tok[i:i + bs])).to(dev).float()
            for blk in v.transformer.resblocks[S:]:
                x = blk(x)
            z = v.ln_post(x[:, 0]) @ v.proj
            img_embs.append(F.normalize(z.float(), dim=-1).cpu().numpy())
    img_embs = np.concatenate(img_embs, axis=0)  # [1500, 512]
    print(f"  Embedded {n_img} images in {time.time()-t0:.1f}s", flush=True)

    # 2. Text embeddings for all 10,834 RefCOCO val expressions
    t1 = time.time()
    sents = []
    sent_irows = []
    for r in refs.refs:
        irow = cache.img_row[int(r["image_id"])]
        for s in r["sentences"]:
            sents.append(s["sent"].strip())
            sent_irows.append(irow)
    assert len(sents) == N
    tokzr = open_clip.get_tokenizer("ViT-B-16")
    txt_embs = []
    with torch.no_grad():
        for i in range(0, N, 256):
            ids = tokzr(sents[i:i + 256]).to(dev)
            z = clip.encode_text(ids)
            txt_embs.append(F.normalize(z.float(), dim=-1).cpu().numpy())
    txt_embs = np.concatenate(txt_embs, axis=0)  # [N, 512]
    print(f"  Embedded {N} texts in {time.time()-t1:.1f}s", flush=True)

    img_per_sent = img_embs[np.array(sent_irows)]
    joint_emb = np.concatenate([img_per_sent, txt_embs], axis=1)
    joint_emb /= (np.linalg.norm(joint_emb, axis=1, keepdims=True) + 1e-8)

    # 3. Strict 2-fold image-parity CV DES-kNN competence estimation
    idx0 = np.where((imgs % 2) == 0)[0]
    idx1 = np.where((imgs % 2) == 1)[0]
    S01 = joint_emb[idx0] @ joint_emb[idx1].T  # [N0, N1]
    S10 = S01.T                                # [N1, N0]

    W_dict = {}
    P_store = {}
    for k in (5, 10, 20, 50):
        P_knn = np.zeros((3, N), dtype=float)
        for q_idx, b_idx, Smat in [(idx0, idx1, S01), (idx1, idx0, S10)]:
            top_i = np.argpartition(-Smat, k, axis=1)[:, :k]
            top_s = np.take_along_axis(Smat, top_i, axis=1)
            w_nn = np.clip(top_s, 1e-4, None)
            w_nn /= w_nn.sum(axis=1, keepdims=True)
            for s in range(3):
                yb = y05[s, b_idx]
                P_knn[s, q_idx] = (yb[top_i] * w_nn).sum(axis=1)
        P_store[k] = P_knn
        Pc = np.clip(P_knn, 1e-4, 1.0)
        w2 = Pc ** 2; w2 /= w2.sum(0, keepdims=True)
        w1 = Pc / Pc.sum(0, keepdims=True)
        wh = np.zeros((3, N)); wh[np.argmax(P_knn, axis=0), np.arange(N)] = 1.0
        W_dict[f"des_k{k}_g2"] = w2
        W_dict[f"des_k{k}_g1"] = w1
        W_dict[f"des_k{k}_hard"] = wh

    I_all, U_all, _ = fast_eval_refcoco_val(maps_root, W_dict, workers=workers)
    out = {"k_sweep": {}, "best_k": None}
    best_k = None; best_o = -1.0; best_key = None
    for k in (5, 10, 20, 50):
        P_knn = P_store[k]
        top_src = np.argmax(P_knn, axis=0)
        top_mix = float(100.0 * y05[top_src, np.arange(N)][mixed].mean())
        m_g2 = prec_metrics(I_all[f"des_k{k}_g2"], U_all[f"des_k{k}_g2"])
        m_g1 = prec_metrics(I_all[f"des_k{k}_g1"], U_all[f"des_k{k}_g1"])
        m_hd = prec_metrics(I_all[f"des_k{k}_hard"], U_all[f"des_k{k}_hard"])
        out["k_sweep"][f"k{k}"] = {
            "k": k,
            "auroc_all": float(auroc(P_knn.ravel(), y05.ravel())),
            "auroc_mixed": float(auroc(P_knn[:, mixed].ravel(), y05[:, mixed].ravel())),
            "auroc_box_dis": float(auroc(P_knn[:, box_dis].ravel(), y05[:, box_dis].ravel())),
            "top1_mixed_%": top_mix,
            "des_logit_g2": m_g2,
            "des_logit_g1": m_g1,
            "des_hard_dcs": m_hd,
            "minus_avg_g2": paired_boot(I_all[f"des_k{k}_g2"], U_all[f"des_k{k}_g2"], I_all["mean_logit_cal"], U_all["mean_logit_cal"], imgs),
            "minus_avg_g1": paired_boot(I_all[f"des_k{k}_g1"], U_all[f"des_k{k}_g1"], I_all["mean_logit_cal"], U_all["mean_logit_cal"], imgs),
        }
        r = out["k_sweep"][f"k{k}"]
        print(f"  DES-kNN (k={k:2d}): AUROC(all/mix/boxdis)={r['auroc_all']:.3f}/{r['auroc_mixed']:.3f}/{r['auroc_box_dis']:.3f}, "
              f"Top1(mix)={top_mix:.1f}%, logit@1={m_g1['oIoU']:.2f}/{m_g1['mIoU']:.2f}, "
              f"logit@2={m_g2['oIoU']:.2f}/{m_g2['mIoU']:.2f}, hardDCS={m_hd['oIoU']:.2f}/{m_hd['mIoU']:.2f}", flush=True)
        for kk, mm in [(f"des_k{k}_g2", m_g2), (f"des_k{k}_g1", m_g1)]:
            if mm["oIoU"] > best_o:
                best_o = mm["oIoU"]; best_k = k; best_key = kk

    out["best_k"] = best_k
    out["best_key"] = best_key
    out["tcf_minus_best_des"] = paired_boot(I_all["tcf_g2"], U_all["tcf_g2"], I_all[best_key], U_all[best_key], imgs)
    print(f"  TCF@2 minus best DES-kNN ({best_key}): oIoU {out['tcf_minus_best_des']['diff_oIoU']:+.2f} "
          f"[{out['tcf_minus_best_des']['ci95'][0]:.2f}, {out['tcf_minus_best_des']['ci95'][1]:.2f}], "
          f"mIoU {out['tcf_minus_best_des']['diff_mIoU']:+.2f} ({time.time()-t0:.1f}s)", flush=True)
    return out


# =====================================================================
# Part 5a: Controlled GT-mask vs. Predicted-mask Verifier Gap
#          + Cross-corpus verifier GT ranking (verifier_refcoco+_s7.pt on RefCOCO val)
# =====================================================================
_G5 = {}


def _p5_init(maps_root, offsets):
    refs = Refs("refcoco", "val")
    by_img = defaultdict(list)
    for ann in refs.ann.values():
        if not ann.get("iscrowd", 0):
            by_img[ann["image_id"]].append(ann)
    _G5["refs"] = refs
    _G5["by_img"] = by_img
    _G5["mroot"] = Path(maps_root) / "refcoco_val"
    _G5["offsets"] = offsets


def _p5_chunk(n_range):
    """Find conflict queries where models' predicted masks map to >= 2 distinct COCO instances including the GT referent."""
    refs = _G5["refs"]; by_img = _G5["by_img"]; mroot = _G5["mroot"]; offsets = _G5["offsets"]
    srcs = [("lavt", "lavt", "p", 0.5), ("xdetris_rcp", "xdetris_rcp", "p", 0.35)]
    hits = []
    for n in n_range:
        r = refs.refs[n]
        rid = int(r["ref_id"]); img_id = int(r["image_id"]); gt_aid = int(r["ann_id"])
        im = refs.img[img_id]; H, W = im["height"], im["width"]
        q_r1 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["round1"]
        Q_l = np.load(mroot / "lavt" / f"{rid}.npz")["p"]
        Q_d = np.load(mroot / "xdetris_rcp" / f"{rid}.npz")["p"]
        anns = by_img[img_id]
        decoded = None
        j0 = offsets[n]
        for k_, sent in enumerate(r["sentences"]):
            j = j0 + k_
            ms = [q_r1[k_] > np.floor(0.35 * 255), Q_l[k_] > np.floor(0.50 * 255), Q_d[k_] > np.floor(0.35 * 255)]
            # Quick check: skip if all 3 masks closely overlap pairwise
            i01 = (ms[0] & ms[1]).sum() / max((ms[0] | ms[1]).sum(), 1)
            i02 = (ms[0] & ms[2]).sum() / max((ms[0] | ms[2]).sum(), 1)
            if i01 >= 0.7 and i02 >= 0.7:
                continue
            if decoded is None:
                decoded = [(int(a["id"]), decode_ann(a, H, W)) for a in anns]
            matched = []
            matched_iou = []
            for mk in ms:
                best_id, best_v = -1, 0.0
                if mk.any():
                    for aid, am in decoded:
                        inter = int((mk & am).sum())
                        if inter > 0:
                            val = inter / int((mk | am).sum())
                            if val > best_v:
                                best_v = val; best_id = aid
                matched.append(best_id if best_v >= 0.5 else -1)
                matched_iou.append(float(best_v))
            # Require all 3 candidates match an annotated COCO instance (IoU >= 0.5), GT referent is present, and >= 2 distinct objects
            if all(a != -1 for a in matched) and (gt_aid in matched) and (len(set(matched)) >= 2):
                hits.append({
                    "j": j, "img_id": img_id, "rid": rid, "k": k_, "gt_aid": gt_aid,
                    "sent": sent["sent"].strip(), "matched_aids": matched, "matched_ious": matched_iou,
                })
    return hits


def run_part_5a(maps_root, dev, workers=8):
    print("\n=== Part 5a: Controlled GT-Mask vs. Predicted-Mask Verifier Gap & Cross-Corpus Verifier Check ===", flush=True)
    t0 = time.time()
    refs = Refs("refcoco", "val")
    offsets, cur = [], 0
    for r in refs.refs:
        offsets.append(cur); cur += len(r["sentences"])
    chunks = [range(i, min(i + 250, len(refs.refs))) for i in range(0, len(refs.refs), 250)]
    hits = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_p5_init, initargs=(maps_root, offsets)) as ex:
        for res in ex.map(_p5_chunk, chunks):
            hits.extend(res)
    hits.sort(key=lambda x: x["j"])
    print(f"  Matched distinct-COCO conflict queries (all 3 cands IoU>=0.5 to COCO inst, incl. GT): {len(hits)} across {len({h['img_id'] for h in hits})} images", flush=True)

    # Stored predicted-mask verifier logits from verifier_refcoco_s7.pt
    vp = json.load(open(CFG["refcoco"]["ver"]))["per_sentence"]
    V_pred_all = np.stack([np.array(vp[f"ver|{nm}"], float) for nm in CFG["refcoco"]["names"]])  # [3, N]

    cache = VER.Cache("refcoco", "val")
    uniq_aids = sorted({a for h in hits for a in h["matched_aids"]})
    aid2idx = {a: i for i, a in enumerate(uniq_aids)}
    cand_rows = [cache.ann_row[a] for a in uniq_aids]
    # Look up img_row for each unique ann_row
    ann_npz = np.load(VER.CACHE / "refcoco_val_ann.npz")
    img_rows = [int(ann_npz["img_row"][cr]) for cr in cand_rows]
    print(f"  Unique matched GT COCO instances to embed: {len(uniq_aids)}", flush=True)

    clip = VER.load_clip(dev)
    tokzr = open_clip.get_tokenizer("ViT-B-16")
    sents = [h["sent"] for h in hits]

    def embed_cands(head, irows, crows=None, fr=None, bx=None):
        uniq, inv = np.unique(np.asarray(irows), return_inverse=True)
        tok = torch.from_numpy(np.ascontiguousarray(cache.tok[uniq])).to(dev).float()[torch.from_numpy(inv.reshape(-1)).to(dev)]
        if fr is None:
            fr = torch.from_numpy(cache.frac[np.asarray(crows)])
            bx = torch.from_numpy(cache.box[np.asarray(crows)])
        return head.image(tok, fr.to(dev).float() / 255.0, bx.to(dev).float())

    def eval_ckpt(ckpt_name, is_indomain=False):
        t1 = time.time()
        ck = torch.load(VER.CACHE / ckpt_name, map_location="cpu")
        va = ck["args"]; S, T = va["split_at"], va["text_blocks"]
        head = VER.Head(clip, S, T).to(dev); head.load_state_dict(ck["head"]); head.eval()
        scale = float(head.logit_scale.exp().clamp(max=100).item())
        # Embed unique GT masks
        f_list = []
        with torch.no_grad():
            for i in range(0, len(cand_rows), 64):
                f_list.append(embed_cands(head, img_rows[i:i + 64], cand_rows[i:i + 64]).cpu().numpy())
        F_gt = np.concatenate(f_list, axis=0)  # [U, E]
        t_list = []
        with torch.no_grad():
            for i in range(0, len(sents), 256):
                t_list.append(head.text(clip, tokzr(sents[i:i + 256]).to(dev), T).cpu().numpy())
        T_emb = np.concatenate(t_list, axis=0)  # [H, E]

        # Score GT masks vs (if in-domain) stored predicted masks on the EXACT same 3-candidate tuples!
        gt_top1, gt_margin = [], []
        pr_top1, pr_margin = [], []
        # Also evaluate deduplicated unique-object ranking (2 or 3 distinct objects per query)
        gt_uniq_top1 = []
        for idx_h, h in enumerate(hits):
            aids = h["matched_aids"]; gt_a = h["gt_aid"]
            pos_s = [s for s in range(3) if aids[s] == gt_a]
            neg_s = [s for s in range(3) if aids[s] != gt_a]
            gt_scores = np.array([scale * float(T_emb[idx_h] @ F_gt[aid2idx[a]]) for a in aids])
            gt_top1.append(int(np.argmax(gt_scores) in pos_s))
            gt_margin.append(float(gt_scores[pos_s].max() - gt_scores[neg_s].max()))
            # Deduplicated object set
            u_aids = list(dict.fromkeys(aids))
            u_sc = [scale * float(T_emb[idx_h] @ F_gt[aid2idx[a]]) for a in u_aids]
            gt_uniq_top1.append(int(u_aids[int(np.argmax(u_sc))] == gt_a))
            if is_indomain:
                ps = V_pred_all[:, h["j"]]
                pr_top1.append(int(np.argmax(ps) in pos_s))
                pr_margin.append(float(ps[pos_s].max() - ps[neg_s].max()))

        out_c = {
            "ckpt": ckpt_name,
            "n_queries": len(hits),
            "n_images": len({h["img_id"] for h in hits}),
            "gt_masks_top1_%": float(100.0 * np.mean(gt_top1)),
            "gt_masks_mean_margin": float(np.mean(gt_margin)),
            "gt_dedup_top1_%": float(100.0 * np.mean(gt_uniq_top1)),
        }
        if is_indomain:
            out_c["pred_masks_top1_%"] = float(100.0 * np.mean(pr_top1))
            out_c["pred_masks_mean_margin"] = float(np.mean(pr_margin))
            out_c["top1_drop_gt_to_pred_pp"] = float(out_c["gt_masks_top1_%"] - out_c["pred_masks_top1_%"])
            out_c["margin_drop_gt_to_pred"] = float(out_c["gt_masks_mean_margin"] - out_c["pred_masks_mean_margin"])
        print(f"  [{ckpt_name}] GT-mask top1={out_c['gt_masks_top1_%']:.2f}% (margin {out_c['gt_masks_mean_margin']:+.2f})"
              + (f" | Pred-mask top1={out_c['pred_masks_top1_%']:.2f}% (drop {out_c['top1_drop_gt_to_pred_pp']:+.2f} pp, margin {out_c['pred_masks_mean_margin']:+.2f})" if is_indomain else "")
              + f" ({time.time()-t1:.1f}s)", flush=True)
        return out_c

    res_in = eval_ckpt("verifier_refcoco_s7.pt", is_indomain=True)
    res_x = eval_ckpt("verifier_refcoco+_s7.pt", is_indomain=False)
    # Also score the SAME conflict queries' predicted masks with cross-corpus verifier_refcoco+_s7.pt to test BOTH mask gap AND full verifier+arbiter cross-corpus transfer!
    # Wait: 3 * len(hits) candidates — let's check len(hits) and score predicted masks with verifier_refcoco+_s7.pt right here!
    t2 = time.time()
    ckx = torch.load(VER.CACHE / "verifier_refcoco+_s7.pt", map_location="cpu")
    vax = ckx["args"]; Sx, Tx = vax["split_at"], vax["text_blocks"]
    headx = VER.Head(clip, Sx, Tx).to(dev); headx.load_state_dict(ckx["head"]); headx.eval()
    scalex = float(headx.logit_scale.exp().clamp(max=100).item())
    mroot = Path(maps_root) / "refcoco_val"

    # Extract predicted masks' frac & box for the hits
    pred_irows, pred_fr, pred_bx = [], [], []
    by_rid = defaultdict(list)
    for idx_h, h in enumerate(hits):
        by_rid[h["rid"]].append((idx_h, h))
    rec_fb = [None] * (3 * len(hits))
    for rid, items in by_rid.items():
        img_id = items[0][1]["img_id"]
        im = refs.img[img_id]; H, W = im["height"], im["width"]
        irow = cache.img_row[img_id]
        q_r1 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["round1"]
        Q_l = np.load(mroot / "lavt" / f"{rid}.npz")["p"]
        Q_d = np.load(mroot / "xdetris_rcp" / f"{rid}.npz")["p"]
        for idx_h, h in items:
            k_ = h["k"]
            ms = [q_r1[k_] > np.floor(0.35 * 255), Q_l[k_] > np.floor(0.50 * 255), Q_d[k_] > np.floor(0.35 * 255)]
            for s, mk in enumerate(ms):
                rec_fb[3 * idx_h + s] = (irow, VER.mask_frac(mk, H, W), torch.from_numpy(VER.box_feat(mk, H, W)))

    irows_p = [x[0] for x in rec_fb]
    fr_p = torch.stack([x[1] for x in rec_fb])
    bx_p = torch.stack([x[2] for x in rec_fb])
    fp_list = []
    with torch.no_grad():
        for i in range(0, len(irows_p), 64):
            fp_list.append(embed_cands(headx, irows_p[i:i + 64], None, fr_p[i:i + 64], bx_p[i:i + 64]).cpu().numpy())
    Fp = np.concatenate(fp_list, axis=0).reshape(len(hits), 3, -1)
    tp_list = []
    with torch.no_grad():
        for i in range(0, len(sents), 256):
            tp_list.append(headx.text(clip, tokzr(sents[i:i + 256]).to(dev), Tx).cpu().numpy())
    Tp = np.concatenate(tp_list, axis=0)  # [H, E]
    Vx_pred = scalex * np.einsum("he,hse->hs", Tp, Fp)  # [H, 3]

    # Compare verifier_refcoco+_s7.pt predicted-mask accuracy & full zero-shot (RefCOCO+ verifier + RefCOCO+ arbiter) vs no-verifier & in-domain on these conflict queries!
    feat_rc = load_features("refcoco")
    feat_rcp = load_features("refcoco+")
    X_rc = feat_rc["X"]; y_rc = feat_rc["y"]; imgs_rc = feat_rc["imgs"]; oh_rc = feat_rc["onehot"]
    X_rcp = feat_rcp["X"]; y_rcp = feat_rcp["y"]; imgs_rcp = feat_rcp["imgs"]; oh_rcp = feat_rcp["onehot"]

    # Fit image-disjoint opposite-parity arbiters: (a) RefCOCO+ full arbiter, (b) RefCOCO no-verifier arbiter, (c) RefCOCO full arbiter
    arb_rcp = {}; arb_rc_full = {}; arb_rc_nover = {}
    for fold in (0, 1):
        tr_rcp = (imgs_rcp % 2) != fold
        tr_rc = (imgs_rc % 2) != fold
        arb_rcp[fold] = fit_arbiter(X_rcp[:, tr_rcp], y_rcp[:, tr_rcp], oh_rcp, l2=1e-2)
        arb_rc_full[fold] = fit_arbiter(X_rc[:, tr_rc], y_rc[:, tr_rc], oh_rc, l2=1e-2)
        arb_rc_nover[fold] = fit_arbiter(X_rc[:, tr_rc, :-3], y_rc[:, tr_rc], oh_rc[:-3], l2=1e-2)

    x_pred_top1 = []
    arb_hits = {"nover": [], "xfer_full_both": [], "xfer_arb_only": [], "indomain_full": []}
    for idx_h, h in enumerate(hits):
        j = h["j"]; fold = h["img_id"] % 2
        aids = h["matched_aids"]; gt_a = h["gt_aid"]
        pos_s = [s for s in range(3) if aids[s] == gt_a]
        vx = Vx_pred[idx_h]
        x_pred_top1.append(int(np.argmax(vx) in pos_s))

        # Construct feature slice with cross-corpus verifier scores vx
        pvx = np.exp(vx - vx.max()); pvx /= pvx.sum()
        X_mod = X_rc[:, j:j + 1, :].copy()
        for s in range(3):
            X_mod[s, 0, -3] = vx[s]
            X_mod[s, 0, -2] = vx[s] - np.delete(vx, s).max()
            X_mod[s, 0, -1] = pvx[s]

        z_nv = score_arbiter(X_rc[:, j:j + 1, :-3], *arb_rc_nover[fold])[:, 0]
        z_xb = score_arbiter(X_mod, *arb_rcp[fold])[:, 0]
        z_xa = score_arbiter(X_rc[:, j:j + 1, :], *arb_rcp[fold])[:, 0]
        z_in = score_arbiter(X_rc[:, j:j + 1, :], *arb_rc_full[fold])[:, 0]
        arb_hits["nover"].append(int(np.argmax(z_nv) in pos_s))
        arb_hits["xfer_full_both"].append(int(np.argmax(z_xb) in pos_s))
        arb_hits["xfer_arb_only"].append(int(np.argmax(z_xa) in pos_s))
        arb_hits["indomain_full"].append(int(np.argmax(z_in) in pos_s))

    res_x["pred_masks_top1_%"] = float(100.0 * np.mean(x_pred_top1))
    res_x["top1_drop_gt_to_pred_pp"] = float(res_x["gt_masks_top1_%"] - res_x["pred_masks_top1_%"])
    res_x["conflict_arbiter_top1_%"] = {k: float(100.0 * np.mean(v)) for k, v in arb_hits.items()}
    print(f"  [Cross-corpus verifier_refcoco+_s7.pt on RefCOCO conflict pred masks] ver top1={res_x['pred_masks_top1_%']:.2f}% | "
          f"Arbiter top1: no-ver={res_x['conflict_arbiter_top1_%']['nover']:.1f}%, "
          f"both-xfer={res_x['conflict_arbiter_top1_%']['xfer_full_both']:.1f}%, "
          f"arb-only-xfer={res_x['conflict_arbiter_top1_%']['xfer_arb_only']:.1f}%, "
          f"in-domain={res_x['conflict_arbiter_top1_%']['indomain_full']:.1f}% ({time.time()-t2:.1f}s)", flush=True)

    return {"indomain_refcoco_s7": res_in, "cross_corpus_refcoco+_s7_on_refcoco": res_x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", default=os.environ.get("TCF_MAPS_DIR", str(Path(os.environ.get("TCF_MAPS_DIR", str(Path.home() / "tcf_maps"))))))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)
    p_out = A / "hyp_noref_prec_test.json"
    out = json.loads(p_out.read_text(encoding="utf-8")) if (args.resume and p_out.exists()) else {}

    def save():
        p_out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    t_all = time.time()
    if "minimal_tcf_no_refinement_test" not in out or "test_multi_threshold_precision" not in out:
        out_nr, out_pr = run_parts_1_and_2(args.maps_root, args.workers)
        out["minimal_tcf_no_refinement_test"] = out_nr
        out["test_multi_threshold_precision"] = out_pr
        save()
    if "arbiter_supervision_threshold_val" not in out:
        out["arbiter_supervision_threshold_val"] = run_part_3(args.maps_root, args.workers)
        save()
    if "des_knn_clip_baseline_val" not in out:
        out["des_knn_clip_baseline_val"] = run_part_4(args.maps_root, dev, args.workers)
        save()
    if "verifier_gt_vs_pred_and_cross_corpus" not in out:
        out["verifier_gt_vs_pred_and_cross_corpus"] = run_part_5a(args.maps_root, dev, args.workers)
        save()
    print(f"\nALL DONE! Wrote {p_out} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
