"""
Qualitative examples for the TCF paper (RefCOCO val, development split), chosen by a fixed rule before looking at the
images: in dataset order and among expressions whose referent is not a person (COCO category 1; this avoids showing
identifiable people) and whose photograph may be reused with attribution in a commercial publication (COCO licence
ids in OPEN), the first case where both the host and calibrated-logit average miss the target (IoU < 0.5) and TCF
(gamma = 2) repairs it (IoU >= 0.8), the first host-protection case where the host is right (IoU >= 0.8), the average
collapses (IoU < 0.3) and TCF preserves it (IoU >= 0.8), the first failure where the host is right (IoU >= 0.8) and TCF
is wrong (IoU < 0.5), and, for Fig. 1 and the graphical abstract, the first repair in which the three models segment three different
objects (pairwise mask IoU < 0.5). Images skipped after visual inspection are listed with the reason in SKIP and in
selection.json. IoUs come from the stored per-sentence results; masks are recomputed from
the dumped probability maps exactly as in hyp_pixel.py. Run from the repository root:
    python paper/make_qualitative.py
Writes paper/figures/qual/row{0,1,2,t}_*.png and qual/selection.json.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.fusion_if.detris_eval import Refs, ROOT as DATA
from experiments.fusion_if.hyp_pixel import logit_cal

A = ROOT / "experiments" / "fusion_if" / "analysis"
MAPS = Path(os.environ.get("TCF_MAPS_DIR", str(Path.home() / "tcf_maps"))) / "refcoco_val"
OUT = Path(__file__).resolve().parent / "figures" / "qual"
SRC = {"own": ("refiner/val/pred", "round1", 0.35), "ref": ("refiner/val/pred", "final", 0.35), "lavt": ("lavt", "p", 0.5), "xdetris_rcp": ("xdetris_rcp", "p", 0.35)}
COL = {"pred": (0, 114, 178), "gt": (0, 158, 115)}       # colour-blind-safe blue / green
GAMMA = 2.0
SKIP = {}   # ref_id -> reason, filled after visual inspection of the rendered panels
OPEN = {4: "CC BY 2.0", 7: "no known copyright restrictions", 8: "United States Government work"}   # COCO licence ids


def iou(I, U):
    return I / max(U, 1)


def overlay(img, mask, rgb, alpha=0.5):
    a = img.astype(np.float32).copy(); m = mask.astype(bool)
    a[m] = (1 - alpha) * a[m] + alpha * np.array(rgb, np.float32)
    # 2-pixel outline for legibility
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    a[edge] = np.array(rgb, np.float32)
    return a.clip(0, 255).astype(np.uint8)


def main():
    ch = json.load(open(A / "hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json")); ps = ch["per_sentence"]; names = ch["names"]
    pv = json.load(open(A / "hyp_pixel_refcoco_val.json"))["per_sentence"]
    pw = json.load(open(A / "hyp_pixel_weighted_ver_refcoco_val.json"))["per_sentence"]
    assert ps["ref_id"] == pv["ref_id"] == pw["ref_id"]
    n = len(ps["ref_id"])
    host = [iou(ps["I|own_round1"][i], ps["U|own_round1"][i]) for i in range(n)]
    avg = [iou(pv["I|ref+lavt+xdetris_rcp|mean_logit_cal"][i], pv["U|ref+lavt+xdetris_rcp|mean_logit_cal"][i]) for i in range(n)]
    tcf = [iou(pw["I|select|weighted@2"][i], pw["U|select|weighted@2"][i]) for i in range(n)]
    refs = Refs("refcoco", "val"); byid = {int(r["ref_id"]): (k, r) for k, r in enumerate(refs.refs)}
    lic = {int(im["id"]): (int(im["license"]), im.get("flickr_url", "")) for im in json.load(open(DATA / "refcoco" / "instances.json"))["images"]}
    kidx, cnt = [], {}   # sentence index within its object
    for i in range(n):
        rid = int(ps["ref_id"][i]); kidx.append(cnt.get(rid, 0)); cnt[rid] = cnt.get(rid, 0) + 1

    def ok(i):
        r = byid[int(ps["ref_id"][i])][1]
        return r["category_id"] != 1 and int(ps["ref_id"][i]) not in SKIP and lic[int(r["image_id"])][0] in OPEN

    def load(i):
        rid = int(ps["ref_id"][i]); k = kidx[i]; idx, r = byid[rid]; img_t, g, sents, _ = refs[idx]
        Q = {nm: np.load(MAPS / sub / f"{rid}.npz")[key][k] for nm, (sub, key, t) in SRC.items()}
        on = {nm: Q[nm] > np.floor(SRC[nm][2] * 255) for nm in SRC}
        cal = {nm: logit_cal(Q[nm], SRC[nm][2]) for nm in SRC}
        return rid, k, r, img_t.permute(1, 2, 0).numpy(), g.numpy(), sents, on, cal

    def mi(a, b):
        return float((a & b).sum() / max((a | b).sum(), 1))

    wins = [i for i in range(n) if ok(i) and host[i] < 0.5 and avg[i] < 0.5 and tcf[i] >= 0.8]
    prot = [i for i in range(n) if ok(i) and host[i] >= 0.8 and avg[i] < 0.3 and tcf[i] >= 0.8]
    fail = [i for i in range(n) if ok(i) and host[i] >= 0.8 and tcf[i] < 0.5][:1]
    teaser = None
    for i in wins:
        on = load(i)[6]
        if max(mi(on["own"], on["lavt"]), mi(on["own"], on["xdetris_rcp"]), mi(on["lavt"], on["xdetris_rcp"])) < 0.5:
            teaser = i; break
    assert len(wins) >= 1 and len(prot) >= 1 and fail and teaser is not None
    OUT.mkdir(parents=True, exist_ok=True); sel = []
    for row, kind, i in ((0, "win", wins[0]), (1, "protect", prot[0]), (2, "failure", fail[0]), ("t", "teaser", teaser)):
        rid, k, r, img, g, sents, on, cal = load(i)
        avg_m = np.mean([cal["ref"], cal["lavt"], cal["xdetris_rcp"]], 0) > 0
        z = np.array([ps[f"score|{nm}"][i] for nm in names]); pz = 1 / (1 + np.exp(-z)); w = pz ** GAMMA; w = w / w.sum()
        mem = ["ref" if nm == "own" else nm for nm in names]
        tcf_m = np.sum([w_ * cal[m_] for w_, m_ in zip(w, mem)], 0) > 0
        # recompute IoUs from these masks as a consistency check against the stored results
        chk = {"host": mi(on["own"], g), "avg": mi(avg_m, g), "tcf": mi(tcf_m, g)}
        assert abs(chk["host"] - host[i]) < 0.01 and abs(chk["avg"] - avg[i]) < 0.01 and abs(chk["tcf"] - tcf[i]) < 0.01, (rid, chk, host[i], avg[i], tcf[i])
        H, W = img.shape[:2]; s = 600 / W
        for col, m, rgb in (("image", None, None), ("host", on["own"], COL["pred"]), ("avg", avg_m, COL["pred"]), ("tcf", tcf_m, COL["pred"]), ("gt", g, COL["gt"]),
                            ("lavt", on["lavt"], COL["pred"]), ("cross", on["xdetris_rcp"], COL["pred"])):
            a = img if m is None else overlay(img, m, rgb)
            Image.fromarray(a).resize((600, round(H * s)), Image.BICUBIC).save(OUT / f"row{row}_{col}.png")
        L = lic[int(r["image_id"])]
        sel.append({"row": row, "kind": kind, "ref_id": rid, "sentence_index": k, "expression": sents[k],
                    "image_id": int(r["image_id"]), "category_id": int(r["category_id"]), "licence": OPEN[L[0]], "flickr_url": L[1],
                    "iou_lavt": round(mi(on["lavt"], g), 3), "iou_cross": round(mi(on["xdetris_rcp"], g), 3), "iou_host": round(host[i], 3),
                    "iou_avg": round(avg[i], 3), "iou_tcf": round(tcf[i], 3),
                    "pairwise_mask_iou": {"host-lavt": round(mi(on["own"], on["lavt"]), 3), "host-cross": round(mi(on["own"], on["xdetris_rcp"]), 3),
                                          "lavt-cross": round(mi(on["lavt"], on["xdetris_rcp"]), 3)},
                    "area_px": {"host": int(on["own"].sum()), "lavt": int(on["lavt"].sum()), "cross": int(on["xdetris_rcp"].sum()), "avg": int(avg_m.sum()),
                                "tcf": int(tcf_m.sum()), "gt": int(g.sum())},
                    "weights": {nm: round(float(x), 3) for nm, x in zip(names, w)}})
    json.dump({"rule": " ".join(__doc__.strip().splitlines()[1:8]), "gamma": GAMMA, "open_licences": OPEN, "skipped": SKIP, "examples": sel},
              open(OUT / "selection.json", "w"), indent=1)
    for e in sel:
        print(e)


if __name__ == "__main__":
    main()
