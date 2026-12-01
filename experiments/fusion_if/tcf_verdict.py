"""
Mechanical verdict on the pre-specified TCF confirmation criteria (docs/preregistration/TCF_prereg_2026-11-29.en.md section 3) from the
once-only test outputs: analysis/hyp_bootstrap_tcf_<dataset>_<split>.json (pairs tcf - host / refined / pixavg / within),
analysis/hyp_bootstrap_pool_tcf_test_pixavg.json (pooled tcf - pixavg over the four RefCOCO/RefCOCO+ test splits) and
analysis/hyp_pixel_tcf_<dataset>_<split>.json (absolute numbers). Writes analysis/tcf_test_verdict.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
A = REPO_ROOT / "experiments" / "fusion_if" / "analysis"
MAIN = [("refcoco", "testA"), ("refcoco", "testB"), ("refcoco+", "testA"), ("refcoco+", "testB")]
G = ("refcocog", "test")


def pairs(ds, sp):
    return json.load(open(A / f"hyp_bootstrap_tcf_{ds}_{sp}.json"))["pairs"]


def absolute(ds, sp):
    d = json.load(open(A / f"hyp_pixel_tcf_{ds}_{sp}.json")); r = d["results"]; g = format(d["gammas"][0], "g")
    ens = [e for e in d["ensembles"] if e.startswith("ref")][0].replace(",", "+")
    pick = {"host": "own|own", "refined": "ref|own", "pixavg": f"{ens}|mean_logit_cal", "select": "select|chosen",
            "within": "select|within_target_cal", "tcf": f"select|weighted@{g}"}
    return {k: {m: round(r[v][m], 2) for m in ("oIoU", "mIoU", "P@0.5")} for k, v in pick.items()}, g


def main():
    out = {"splits": {}, "criteria": {}}
    ok = {1: [], 2: [], 3: [], 4: []}
    for ds, sp in MAIN + [G]:
        P = pairs(ds, sp); ab, g = absolute(ds, sp)
        d = {k.split(" - ")[1]: {"oIoU": round(v["diff_oIoU"], 2), "ci95": [round(x, 2) for x in v["ci95"]],
                                  "mIoU": round(v["diff_mIoU"], 2), "ci95_mIoU": [round(x, 2) for x in v["ci95_mIoU"]]} for k, v in P.items()}
        out["splits"][f"{ds} {sp}"] = {"gamma": g, "absolute": ab, "tcf_minus": d}
        if (ds, sp) in MAIN:
            ok[1].append(d["host"]["oIoU"] >= 2.0); ok[2].append(d["refined"]["oIoU"] >= 1.0)
            ok[3].append(d["pixavg"]["oIoU"] > 0); ok[4].append(d["pixavg"]["mIoU"] >= 0.5)
    pool = json.load(open(A / "hyp_bootstrap_pool_tcf_test_pixavg.json"))
    pooled_ok = pool["diff_oIoU"] >= 0.3 and pool["ci95"][0] > 0
    out["pooled_tcf_minus_pixavg"] = {"oIoU": round(pool["diff_oIoU"], 2), "ci95": [round(x, 2) for x in pool["ci95"]],
                                      "mIoU": round(pool["diff_mIoU"], 2), "ci95_mIoU": [round(x, 2) for x in pool["ci95_mIoU"]]}
    c = out["criteria"]
    c["1_tcf_minus_host_ge_2.0_each"] = ok[1]; c["2_tcf_minus_refined_ge_1.0_each"] = ok[2]
    c["3a_tcf_minus_pixavg_oIoU_gt_0_each"] = ok[3]; c["3b_pooled_ge_0.3_ci_excludes_0"] = pooled_ok
    c["4_tcf_minus_pixavg_mIoU_ge_0.5_each"] = ok[4]
    c["claim_TCF_beats_pixel_fusion"] = all(ok[3]) and pooled_ok and all(ok[4])
    c["claim_stable_gain_over_host_and_refine_only"] = all(ok[1]) and all(ok[2])
    gd = out["splits"]["refcocog test"]["tcf_minus"]
    c["refcocog_reference"] = {"tcf_minus_host_ge_1.0": gd["host"]["oIoU"] >= 1.0,
                               "tcf_minus_pixavg_gt_0_oIoU_and_mIoU": gd["pixavg"]["oIoU"] > 0 and gd["pixavg"]["mIoU"] > 0}
    p = A / "tcf_test_verdict.json"; p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
