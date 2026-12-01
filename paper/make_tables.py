"""
Generate every number-bearing LaTeX table of the TCF paper (and the data files of its plots) from the result JSONs, so
that no number in the manuscript is typed by hand. Run from the repository root:
    python docs/paper/tex/make_tables.py
Writes paper/tables/*.tex and paper/data/*.dat.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "experiments" / "fusion_if" / "analysis"
OUT_T = Path(__file__).resolve().parent / "tables"
OUT_D = Path(__file__).resolve().parent / "data"
TEST = [("refcoco", "testA"), ("refcoco", "testB"), ("refcoco+", "testA"), ("refcoco+", "testB"), ("refcocog", "test")]
DSNAME = {"refcoco": "RefCOCO", "refcoco+": "RefCOCO+", "refcocog": "RefCOCOg"}
DX = {"refcoco": "xdetris_rcp", "refcoco+": "xdetris_rc", "refcocog": None}
TS = [0.3, 0.35, 0.4, 0.45, 0.5]


def J(name):
    return json.load(open(A / f"{name}.json"))


def ens(ds, host="ref"):
    return "+".join([host, "lavt"] + ([DX[ds]] if DX[ds] else []))


def val_files(ds):
    """Development-split result files (2-fold CV arbiter): pixel baselines and target-level variants."""
    if ds == "refcoco":
        return J("hyp_pixel_refcoco_val")["results"], J("hyp_pixel_weighted_ver_refcoco_val")["results"]
    r = J(f"hyp_pixel_tcf_{ds}_val")["results"]
    return r, r


def best_t(ds):
    """Probability-mean threshold chosen on the development split (oIoU), used unchanged on test."""
    base, _ = val_files(ds)
    return max(TS, key=lambda t: base[f"{ens(ds)}|mean_prob@{t:g}"]["oIoU"])


def f2(x):
    return f"{x:.2f}"


def sg(x, d=2):
    """Signed number for LaTeX: +0.57 or $-$0.70 (a real minus sign, not a hyphen)."""
    t = f"{abs(x):.{d}f}"
    return ("$-$" + t) if x < 0 else ("+" + t)


def nb(x, d=2):
    """Unsigned-format number that may be negative (CI bounds)."""
    return ("$-$" + f"{abs(x):.{d}f}") if x < 0 else f"{x:.{d}f}"


def bold_best(cells, d=2, higher=True):
    """cells: list of floats or None per row; returns formatted strings with the column optimum in bold."""
    vals = [round(c, d) for c in cells if c is not None]
    m = (max(vals) if higher else min(vals)) if vals else None
    fmt = lambda x: f"{x:.{d}f}"
    return ["--" if c is None else (r"\textbf{" + fmt(c) + "}" if round(c, d) == m else fmt(c)) for c in cells]


CLASSIC = [("staple", "STAPLE"), ("ds_discount", "Dempster--Shafer, discounted"), ("conf_weighted", "Confidence-weighted mean"),
           ("static_lr", "Logistic stacking (static weights)")]


def classic_res(ds, sp):
    f = A / f"hyp_fusionbase_{ds}_{sp}.json"
    return json.load(open(f))["results"] if f.exists() else None


def rows_for(res_base, res_sel, ds, tcf_key, t, cls=None):
    e = ens(ds); dx = DX[ds]
    extra = [("pixel", n, cls[k]) for k, n in CLASSIC] if cls else []
    return [
        ("single", "Host: DETRIS-L", res_base["own|own"]),
        ("single", "Host + refinement", res_base["ref|own"]),
        ("single", "LAVT (expert)", res_base["lavt|own"]),
        ("single", "DETRIS-L, other corpus (expert)", res_base[f"{dx}|own"] if dx else None),
        ("pixel", f"Probability mean ($t$ from val)", res_base[f"{e}|mean_prob@{t:g}"]),
        ("pixel", "Calibrated-logit mean", res_base[f"{e}|mean_logit_cal"]),
        ("pixel", "Majority vote", res_base[f"{e}|majority"]),
    ] + extra + [
        ("target", "Hard selection", res_sel["select|chosen"]),
        ("target", "Hard within-target fusion", res_sel["select|within_target_cal"]),
        ("tcf", "TCF (ours)", res_sel[tcf_key]),
    ]


def results_table(kind):
    """kind = test (once-only runs, gamma = 2 from val) or val (2-fold CV, side-by-side oIoU/mIoU)."""
    cols, metr = [], ["oIoU", "mIoU"]
    if kind == "test":
        for ds, sp in TEST:
            r = J(f"hyp_pixel_tcf_{ds}_{sp}")["results"]
            cols.append((f"{DSNAME[ds]} {sp}", rows_for(r, r, ds, "select|weighted@2", best_t(ds), classic_res(ds, sp))))
        names = [(g, n) for g, n, _ in cols[0][1]]
        lines = []
        for mi, m in enumerate(metr):
            lines.append(r"\midrule" if mi else "")
            lines.append(r"\multicolumn{%d}{l}{\textit{%s}}\\" % (len(cols) + 1, m))
            percol = [bold_best([(row[2][m] if row[2] is not None else None) for row in c[1]]) for c in cols]
            prev = None
            for i, (g, n) in enumerate(names):
                if prev is not None and g != prev:
                    lines.append(r"\addlinespace[2pt]")
                prev = g
                lines.append(n + " & " + " & ".join(pc[i] for pc in percol) + r" \\")
        head = " & ".join(c[0] for c in cols)
        spec = "l" + "c" * len(cols)
        body = "\n".join(l for l in lines if l)
        return (r"\begin{tabular}{" + spec + "}\n\\toprule\nMethod & " + head + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")

    for ds in ["refcoco", "refcoco+", "refcocog"]:
        b, s = val_files(ds)
        cols.append((f"{DSNAME[ds]} val", rows_for(b, s, ds, "select|weighted_cv", best_t(ds), classic_res(ds, "val"))))
    names = [(g, n) for g, n, _ in cols[0][1]]
    per_o = [bold_best([(row[2]["oIoU"] if row[2] is not None else None) for row in c[1]]) for c in cols]
    per_m = [bold_best([(row[2]["mIoU"] if row[2] is not None else None) for row in c[1]]) for c in cols]
    lines = []
    prev = None
    for i, (g, n) in enumerate(names):
        if prev is not None and g != prev:
            lines.append(r"\addlinespace[2pt]")
        prev = g
        cells = []
        for j in range(len(cols)):
            cells += [per_o[j][i], per_m[j][i]]
        lines.append(n + " & " + " & ".join(cells) + r" \\")
    head = (r"& \multicolumn{2}{c}{RefCOCO val} & \multicolumn{2}{c}{RefCOCO+ val} & \multicolumn{2}{c}{RefCOCOg val}\\"
            r" \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7} Method & oIoU & mIoU & oIoU & mIoU & oIoU & mIoU")
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def ci(p, key, m="oIoU"):
    v = p[key]
    if m == "oIoU":
        return f"{sg(v['diff_oIoU'])} [{nb(v['ci95'][0])}, {nb(v['ci95'][1])}]"
    return f"{sg(v['diff_mIoU'])} [{nb(v['ci95_mIoU'][0])}, {nb(v['ci95_mIoU'][1])}]"


def bootstrap_table():
    lines = []
    for ds, sp in TEST:
        p = J(f"hyp_bootstrap_tcf_{ds}_{sp}")["pairs"]
        lines.append(f"{DSNAME[ds]} {sp} & " + " & ".join([ci(p, "tcf - host"), ci(p, "tcf - refined"), ci(p, "tcf - pixavg"),
                                                           ci(p, "tcf - pixavg", "mIoU"), ci(p, "tcf - within")]) + r" \\")
    pool = J("hyp_bootstrap_pool_tcf_test_pixavg")
    lines.append(r"\midrule")
    lines.append(r"\textbf{Pooled (4 RefCOCO/+ splits)} & -- & -- & "
                 + r"\textbf{" + f"{sg(pool['diff_oIoU'])} [{nb(pool['ci95'][0])}, {nb(pool['ci95'][1])}]" + r"} & "
                 + r"\textbf{" + f"{sg(pool['diff_mIoU'])} [{nb(pool['ci95_mIoU'][0])}, {nb(pool['ci95_mIoU'][1])}]" + r"} & --" + r" \\")
    fpsa = A / "hyp_noref_prec_test.json"
    
    if fpsa.exists():
        nrp = json.load(open(fpsa))["minimal_tcf_no_refinement_test"]["pooled_4splits"]["pairs"]
        pa = nrp["tcf_noref - avg_noref"]; ph = nrp["tcf_noref - host"]
        lines.append(
            r"\textbf{Pooled, no host refinement} & "
            + r"\textbf{" + f"{sg(ph['diff_oIoU'])} [{nb(ph['ci95'][0])}, {nb(ph['ci95'][1])}]" + r"} & -- & "
            + r"\textbf{" + f"{sg(pa['diff_oIoU'])} [{nb(pa['ci95'][0])}, {nb(pa['ci95'][1])}]" + r"} & "
            + r"\textbf{" + f"{sg(pa['diff_mIoU'])} [{nb(pa['ci95_mIoU'][0])}, {nb(pa['ci95_mIoU'][1])}]" + r"} & --" + r" \\"
        )
    head = (r"Split & TCF $-$ host & TCF $-$ refined & TCF $-$ calib.\ mean & TCF $-$ calib.\ mean & TCF $-$ hard \\"
            "\n"
            r" & (oIoU) & host (oIoU) & (oIoU) & (mIoU) & within-target (oIoU)")
    return r"\begin{tabular}{lccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def ablation_table():
    full = J("hyp_pixel_weighted_ver_refcoco_val")["results"]
    rows = [
        ("TCF (full)", full["select|weighted_cv"]),
        ("$\\gamma = 0$ (calibrated mean)", full["select|weighted@0"]),
        ("$\\gamma = 16$", full["select|weighted@16"]),
        ("Hard within-target", full["select|within_target_cal"]),
        ("No verifier", J("hyp_pixel_weighted_nover_refcoco_val")["results"]["select|weighted_cv"]),
        ("No host refinement", J("hyp_pixel_abl_norefine_refcoco_val")["results"]["select|weighted_cv"]),
        ("LAVT expert only", J("hyp_pixel_abl_onlylavt_refcoco_val")["results"]["select|weighted_cv"]),
        ("Other-corpus expert only", J("hyp_pixel_abl_onlyxdetris_rcp_refcoco_val")["results"]["select|weighted_cv"]),
    ]
    pa = {"No host refinement": J("hyp_pixel_abl_norefine_refcoco_val")["results"]["select|weighted@0"],
          "LAVT expert only": J("hyp_pixel_abl_onlylavt_refcoco_val")["results"]["select|weighted@0"],
          "Other-corpus expert only": J("hyp_pixel_abl_onlyxdetris_rcp_refcoco_val")["results"]["select|weighted@0"],
          "No verifier": full["select|weighted@0"]}
    co = bold_best([r["oIoU"] for _, r in rows])
    cm = bold_best([r["mIoU"] for _, r in rows])
    cp = bold_best([r["P@0.5"] for _, r in rows])
    lines = []
    for i, (n, r) in enumerate(rows):
        ref = pa.get(n, full["select|weighted@0"])
        lines.append(f"{n} & {co[i]} & {cm[i]} & {cp[i]} & " + (sg(r['oIoU'] - ref['oIoU']) if n not in ("$\\gamma = 0$ (calibrated mean)",) else "--") + r" \\")
    return (r"\begin{tabular}{lcccc}" + "\n\\toprule\nVariant & oIoU & mIoU & P@0.5 & $\\Delta$ oIoU" + r" \\"
            + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def pattern_table():
    d = J("hyp_conflict_refcoco_val")["patterns"]
    fb = A / "hyp_bottleneck_refcoco_val.json"
    cg = json.load(open(fb))["cg_attribution"]["tcf_g2_by_pattern"] if fb.exists() else None
    order = [("all_agree", "All three agree"), ("host_with_one", "Host agrees with one expert"),
             ("experts_vs_host", "Experts agree, host differs"), ("all_differ", "All three differ")]
    lines = []
    for k, name in order:
        p = d[k]; m = p["methods"]
        tcf_v = cg["groups"][k]["sub_tcf_oIoU"] if cg else m["tcf"]["oIoU"]
        cells = bold_best([m["host"]["oIoU"], m["refined"]["oIoU"], m["pixavg"]["oIoU"], m["select"]["oIoU"], tcf_v])
        if cg:
            g = cg["groups"][k]
            extra = f" & {sg(g['sub_diff_oIoU'])} & {sg(g['C_oIoU'])} ({g['C_oIoU_share_%']:.1f}\\%) & {sg(g['C_mIoU'])} ({g['C_mIoU_share_%']:.1f}\\%)"
        else:
            extra = ""
        lines.append(f"{name} & {p['share_%']:.1f} & {p['first_spec_wrong_%']:.1f} & {p['share_of_first_spec_error_%']:.1f} & " + " & ".join(cells) + extra + r" \\")
    if cg:
        conf_keys = ["host_with_one", "experts_vs_host", "all_differ"]
        c_share = sum(d[k]["share_%"] for k in conf_keys)
        c_err = sum(d[k]["share_of_first_spec_error_%"] for k in conf_keys)
        c_co = sum(cg["groups"][k]["C_oIoU"] for k in conf_keys)
        c_cos = sum(cg["groups"][k]["C_oIoU_share_%"] for k in conf_keys)
        c_cm = sum(cg["groups"][k]["C_mIoU"] for k in conf_keys)
        c_cms = sum(cg["groups"][k]["C_mIoU_share_%"] for k in conf_keys)
        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{Subtotal: target conflict}} & {c_share:.1f} & -- & {c_err:.1f} & -- & -- & -- & -- & -- & -- & "
            f"\\textbf{{{sg(c_co)} ({c_cos:.1f}\\%)}} & \\textbf{{{sg(c_cm)} ({c_cms:.1f}\\%)}}" + r" \\"
        )
        bn_all = json.load(open(fb))
        oc_all = bn_all["oracle_controls"]
        uc_all = bn_all["unified_8bit_counts"]
        pv_all = J("hyp_pixel_refcoco_val")["results"]
        wv_all = J("hyp_pixel_weighted_ver_refcoco_val")["results"]
        lines.append(
            f"\\textbf{{All expressions (total gain)}} & 100.0 & {uc_all['host_low_iou_pct']:.1f} & 100.0 & "
            f"{f2(uc_all['host_oIoU_8bit'])} & {f2(pv_all['ref|own']['oIoU'])} & {f2(oc_all['calibrated_mean']['oIoU'])} & "
            f"{f2(wv_all['select|chosen']['oIoU'])} & \\textbf{{{f2(oc_all['tcf_g2']['oIoU'])}}} & {sg(cg['total_diff_oIoU'])} & "
            f"\\textbf{{{sg(cg['total_diff_oIoU'])} (100.0\\%)}} & \\textbf{{{sg(cg['total_diff_mIoU'])} (100.0\\%)}}" + r" \\"
        )
        head = (r"Pattern & \% sent. & Host wrong & \% host err. & Host & + ref. & Calib.\ mean & Hard sel. & TCF ($\gamma=2$) & $\Delta$ vs.\ avg & $C_{\mathrm{oIoU}}$ (share) & $C_{\mathrm{mIoU}}$ (share)")
        return r"\begin{tabular}{lccccccccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    head = r"Pattern & \% sent. & Host wrong (\%) & \% of host error & Host & + refine & Calib.-logit mean & Hard sel. & TCF"
    return r"\begin{tabular}{lcccccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def compute_table():
    df = J("detris_flops"); da = J("detris_refiner_flops"); ff = J("fusion_flops")
    lf = J("fusion_latency") if (A / "fusion_latency.json").exists() else None
    host = df["sizes"]["448"]["gflops"]; two = da["gflops_per_query"]["pred:448:448"]
    lavt = ff["lavt_480"]; ver3 = ff["verifier_total_3_candidates"]
    if lf:
        lat = lf["components"]; tot = lf["totals_median_ms"]
        v_r1 = lat["host_round1_448"]["peak_vram_mb"] / 1024.0
        v_ref = lat["host_refined_448"]["peak_vram_mb"] / 1024.0
        v_lav = lat["expert_lavt_480"]["peak_vram_mb"] / 1024.0
        v_ver = lat["verifier_3cand_full"]["peak_vram_mb"] / 1024.0
        t_r1 = lat["host_round1_448"]["median_ms"]
        t_ref = lat["host_refined_448"]["median_ms"]
        t_lav = lat["expert_lavt_480"]["median_ms"]
        t_ver = lat["verifier_3cand_full"]["median_ms"]
        t_cpu = lat["cpu_arbiter_and_fusion"]["median_ms"]
        rows = [
            ("Host DETRIS-L, round 1 (448 px)", f"{host:.0f}", f"{t_r1:.1f}", f"{v_r1:.2f}"),
            ("Host + refinement (two rounds)", f"{two:.0f}", f"{t_ref:.1f}", f"{v_ref:.2f}"),
            ("Expert: DETRIS-L, other corpus (448 px)", f"{host:.0f}", f"{t_r1:.1f}", f"{v_r1:.2f}"),
            ("Expert: LAVT (480 px)", f"{lavt:.0f}", f"{t_lav:.1f}", f"{v_lav:.2f}"),
            ("Verifier (3 candidates, 336 px)", f"{ver3:.0f}", f"{t_ver:.1f}", f"{v_ver:.2f}"),
            ("Arbiter + pixel fusion (CPU)", "$<$0.01", f"{t_cpu:.1f}", "--"),
        ]
        lines = [f"{n} & {g} & {t} & {v}" + r" \\" for n, g, t, v in rows]
        lines.append(r"\midrule")
        lines.append(f"Calibrated-logit mean (sequential) & {two + host + lavt:.0f} & {tot['pixavg_3src_sequential']:.1f} & {v_ref + v_r1 + v_lav:.2f}$^*$" + r" \\")
        lines.append(f"TCF (sequential) & {two + host + lavt + ver3:.0f} & {tot['tcf_3src_sequential']:.1f} & {v_ref + v_r1 + v_lav + v_ver:.2f}$^*$" + r" \\")
        lines.append(f"TCF (parallel models + verifier) & {two + host + lavt + ver3:.0f} & {tot['tcf_3src_parallel_models']:.1f}$^\\dagger$ & {v_ref + v_r1 + v_lav + v_ver:.2f}$^*$" + r" \\")
        return (r"\begin{tabular}{lccc}" + "\n\\toprule\nComponent & GFLOPs / expr. $\\downarrow$ & Latency (ms) $\\downarrow$ & Peak VRAM (GiB) $\\downarrow$" + r" \\"
                + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = [("Host DETRIS-L, round 1 (448 px)", host), ("Host + refinement (two rounds)", two),
            ("Expert: DETRIS-L, other corpus (448 px)", host), ("Expert: LAVT (480 px)", lavt),
            ("Verifier (3 candidates)", ver3)]
    lines = [f"{n} & {v:.0f}" + r" \\" for n, v in rows]
    lines.append(r"\midrule")
    lines.append(f"Calibrated-logit mean of the same models & {two + host + lavt:.0f}" + r" \\")
    lines.append(f"TCF (all of the above) & {two + host + lavt + ver3:.0f}" + r" \\")
    return r"\begin{tabular}{lc}" + "\n\\toprule\nComponent & GFLOPs / expression" + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def verdict_table():
    v = J("tcf_test_verdict"); c = v["criteria"]; spl = ["RefCOCO testA", "RefCOCO testB", "RefCOCO+ testA", "RefCOCO+ testB"]
    yes = lambda b: r"\checkmark" if b else r"$\times$"
    rows = [("TCF $-$ host $\\ge$ 2.0 oIoU", c["1_tcf_minus_host_ge_2.0_each"], "host"),
            ("TCF $-$ refined host $\\ge$ 1.0 oIoU", c["2_tcf_minus_refined_ge_1.0_each"], "refined"),
            ("TCF $-$ calibrated mean $>$ 0 oIoU", c["3a_tcf_minus_pixavg_oIoU_gt_0_each"], "pixavg"),
            ("TCF $-$ calibrated mean $\\ge$ 0.5 mIoU", c["4_tcf_minus_pixavg_mIoU_ge_0.5_each"], "pixavgM")]
    keys = ["refcoco testA", "refcoco testB", "refcoco+ testA", "refcoco+ testB"]
    lines = []
    for name, oks, k in rows:
        vals = []
        for key, ok in zip(keys, oks):
            d = v["splits"][key]["tcf_minus"]["pixavg" if k == "pixavgM" else k]
            vals.append(f"{sg(d['mIoU'] if k == 'pixavgM' else d['oIoU'])} {yes(ok)}")
        lines.append(name + " & " + " & ".join(vals) + r" \\")
    pool = v["pooled_tcf_minus_pixavg"]
    lines.append(r"\midrule")
    lines.append(r"\textbf{Pooled TCF $-$ calibrated mean $\ge$ 0.3 oIoU, CI excludes 0} & \multicolumn{4}{c}{\textbf{" + f"{sg(pool['oIoU'])} [{nb(pool['ci95'][0])}, {nb(pool['ci95'][1])}] {yes(c['3b_pooled_ge_0.3_ci_excludes_0'])}" + r"}} \\")
    return (r"\begin{tabular}{lcccc}" + "\n\\toprule\nPre-specified criterion & " + " & ".join(spl) + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def qual_rows():
    """Macros of the qualitative examples (Fig. 1 row t, Fig. 4 rows a-c) from figures/qual/selection.json and the
    photograph credits from figures/qual/credits.json."""
    qd = Path(__file__).resolve().parent / "figures" / "qual"
    q = json.load(open(qd / "selection.json")); cr = json.load(open(qd / "credits.json"))["photos"]
    def tex(x):
        for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$")):
            x = x.replace(a, b)
        return x
    who = (("iou_host", "the host"), ("iou_lavt", "LAVT"), ("iou_cross", "the other-corpus DETRIS-L"))
    out = []
    for e in q["examples"]:
        X = "T" if e["row"] == "t" else "ABC"[e["row"]]
        lab = "" if X == "T" else "(" + X.lower() + ") "
        out.append(f"\\newcommand{{\\qualExpr{X}}}{{{lab}``{tex(e['expression'])}''}}")
        out.append(f"\\newcommand{{\\qualIoU{X}}}{{host {e['iou_host']:.2f}, average {e['iou_avg']:.2f}, TCF {e['iou_tcf']:.2f}}}")
        for k_, nm in (("iou_host", "Host"), ("iou_lavt", "Lavt"), ("iou_cross", "Cross"), ("iou_avg", "Avg"), ("iou_tcf", "Tcf")):
            out.append(f"\\newcommand{{\\qual{nm}{X}}}{{{e[k_]:.2f}}}")
            out.append(f"\\newcommand{{\\qualCol{nm}{X}}}{{{'cbGreen!70!black' if e[k_] >= 0.5 else 'cbRed'}}}")   # panel label colour
        out.append(f"\\newcommand{{\\qualText{X}}}{{{tex(e['expression'])}}}")
        for k_, nm in (("own", "Own"), ("lavt", "Lavt"), ("xdetris_rcp", "Cross")):   # fusion weights w_s of the example
            out.append(f"\\newcommand{{\\qualW{nm}{X}}}{{{e['weights'][k_]:.3f}}}")
        right = [n for k_, n in who if e[k_] >= 0.5]
        out.append(f"\\newcommand{{\\qualRight{X}}}{{{' and '.join(right) if right else 'none of the models'}}}")
        out.append(f"\\newcommand{{\\qualAvgPct{X}}}{{{100 * e['area_px']['avg'] / max(e['area_px']['gt'], 1):.0f}}}")   # average's area, % of the referent
        c = cr[e["flickr_url"].rstrip("/").split("/")[-1].split("_")[0]]
        out.append(f"\\newcommand{{\\qualCredit{X}}}{{``{tex(c['title'])}'' by {tex(c['author'])}, {c['licence']}}}")
    return "% Qualitative example metrics and MS-COCO photograph attributions.\n" + "\n".join(out) + "\n"


def rules_pooled_table():
    rows = []
    for k, n in [("mean_logit_cal", "Calibrated-logit mean")] + CLASSIC:
        f = A / f"hyp_bootstrap_pool_tcf_test_rule_{k}.json"; g = A / f"hyp_bootstrap_tcf_rules_refcocog_test.json"
        if not f.exists():
            return None
        p = json.load(open(f)); gp = json.load(open(g))["pairs"][f"tcf - {k}"] if g.exists() else None
        rows.append(f"{n} & {sg(p['diff_oIoU'])} [{nb(p['ci95'][0])}, {nb(p['ci95'][1])}] & {sg(p['diff_mIoU'])} [{nb(p['ci95_mIoU'][0])}, {nb(p['ci95_mIoU'][1])}]"
                    + (f" & {sg(gp['diff_oIoU'])} [{nb(gp['ci95'][0])}, {nb(gp['ci95'][1])}]" if gp else " & --") + r" \\")
    head = r"TCF minus & oIoU, 4 RefCOCO/+ test splits & mIoU, 4 RefCOCO/+ test splits & oIoU, RefCOCOg test"
    return r"\begin{tabular}{lccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def reliability_table():
    f = A / "hyp_reliability_refcoco_val.json"
    fb = A / "hyp_reliability_boxdis_refcoco_val.json"
    fbot = A / "hyp_bottleneck_refcoco_val.json"
    if not f.exists():
        return None
    r = json.load(open(f))["variants"]
    rb = json.load(open(fb))["variants"] if fb.exists() else None
    bot = json.load(open(fbot)) if fbot.exists() else None
    order = [("confonly", "Confidence", "x_confonly"), ("agreeonly", "Agreement", "x_agreeonly"), ("veronly", "Verifier", "x_veronly"),
             ("nover", "Confidence + agreement", "weighted_nover_refcoco_val"), ("full", "All three (TCF)", "weighted_ver_refcoco_val")]
    pxs = [json.load(open(A / f"hyp_pixel_{pf}.json"))["results"]["select|weighted_cv"] for _, _, pf in order]
    c_all = bold_best([r[k]["auroc_all"] for k, _, _ in order], d=3)
    c_dis = bold_best([r[k]["auroc_disagree"] for k, _, _ in order], d=3)
    c_ece = bold_best([r[k]["ece"] for k, _, _ in order], d=3, higher=False)
    c_oio = bold_best([p["oIoU"] for p in pxs], d=2)
    c_mio = bold_best([p["mIoU"] for p in pxs], d=2)
    c_box = bold_best([rb[k]["auroc_box_disagree"] for k, _, _ in order], d=3) if rb else None
    c_top = bold_best([r[k]["top_target_acc_%"] for k, _, _ in order], d=1)
    if rb and bot:
        c_id = bold_best([bot["identity_vs_shape_diagnostic"]["variants"][k]["auroc_target_identity"] for k, _, _ in order], d=3)
        c_sh = bold_best([bot["identity_vs_shape_diagnostic"]["variants"][k]["auroc_within_right_shape"] for k, _, _ in order], d=3)
        c_tm = bold_best([bot["top_target_conflict"]["variants"][k]["mixed_outcome_%"] for k, _, _ in order], d=1)
        c_td = bold_best([bot["top_target_conflict"]["variants"][k]["mixed_and_box_disagree_%"] for k, _, _ in order], d=1)
    lines = []
    for i, (k, n, pf) in enumerate(order):
        if rb and bot:
            lines.append(
                f"{n} & {c_all[i]} & {c_dis[i]} & {c_box[i]} & "
                f"{c_id[i]} / {c_sh[i]} & "
                f"{c_ece[i]} & {c_tm[i]} / {c_td[i]} & "
                f"{c_oio[i]} / {c_mio[i]}" + r" \\"
            )
        elif rb:
            lines.append(f"{n} & {c_all[i]} & {c_dis[i]} & {c_box[i]} & {c_ece[i]} & {c_top[i]} & {c_oio[i]} & {c_mio[i]}" + r" \\")
        else:
            lines.append(f"{n} & {c_all[i]} & {c_dis[i]} & {c_ece[i]} & {c_top[i]} & {c_oio[i]} & {c_mio[i]}" + r" \\")
    if rb and bot:
        fpsa = A / "hyp_noref_prec_test.json"
        if fpsa.exists():
            des = json.load(open(fpsa))["des_knn_clip_baseline_val"]
            bk = des["best_k"]; db = des["k_sweep"][f"k{bk}"]
            des_row = (
                f"DES-$k$NN (CLIP space, $k={bk}$) & {db['auroc_all']:.3f} & {db['auroc_mixed']:.3f} & {db['auroc_box_dis']:.3f} & "
                f"-- & -- & {db['top1_mixed_%']:.1f} / -- & "
                f"{f2(db['des_logit_g2']['oIoU'])} / {f2(db['des_logit_g2']['mIoU'])}" + r" \\"
            )
            lines = [des_row, r"\midrule"] + lines
        head = (r"Evidence & AUROC $\uparrow$ & AUROC (mixed) $\uparrow$ & AUROC (box dis.) $\uparrow$ & Identity / shape $\uparrow$ & "
                r"ECE $\downarrow$ & Top-1 (mix / mix+dis, \%) $\uparrow$ & TCF oIoU / mIoU $\uparrow$")
        return r"\begin{tabular}{lccccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    if rb:
        head = r"Evidence & AUROC $\uparrow$ & AUROC (mixed) $\uparrow$ & AUROC (box dis.) $\uparrow$ & ECE $\downarrow$ & Top target (\%) $\uparrow$ & TCF oIoU $\uparrow$ & TCF mIoU $\uparrow$"
        return r"\begin{tabular}{lccccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    head = r"Evidence & AUROC & AUROC (disagree) & ECE & Top target (\%) & TCF oIoU & TCF mIoU"
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def bottleneck_table():
    """Recoverable opportunity set R, oracle-reliability pooling control and 3-stage failure attribution on RefCOCO val."""
    f = A / "hyp_bottleneck_refcoco_val.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    oc = d["oracle_controls"]; b = d["bottleneck"]["fused_pool"]
    af = b["all_tcf_failures"]; ur = b["unrecovered_R"]
    lines = [
        r"\multicolumn{5}{l}{\textit{(a) Recovery of averaging failures ($\mathcal{R}$: avg $<0.5$, $\max_s\text{IoU}\ge 0.5$; $|\mathcal{R}| = " + f"{b['n_recoverable_R']}" + r"$) and oracle controls}} \\",
        r"System / control & oIoU & mIoU & P@0.5 & Recovery in $\mathcal{R}$ (breaks in avg $\ge 0.5$) \\",
        r"\midrule",
        f"Calibrated-logit mean ($\\gamma = 0$) & {f2(oc['calibrated_mean']['oIoU'])} & {f2(oc['calibrated_mean']['mIoU'])} & {f2(oc['calibrated_mean']['P@0.5'])} & 0 / {b['n_recoverable_R']} (0.0\\%) \\\\",
        f"TCF ($\\gamma = 2$, learned reliabilities) & \\textbf{{{f2(oc['tcf_g2']['oIoU'])}}} & \\textbf{{{f2(oc['tcf_g2']['mIoU'])}}} & \\textbf{{{f2(oc['tcf_g2']['P@0.5'])}}} & \\textbf{{{b['tcf_recovered_in_R']} / {b['n_recoverable_R']} ({b['tcf_recovery_rate_%']:.1f}\\%)}} ({b['tcf_breaks_in_avg_ok']}, {b['tcf_break_rate_%']:.2f}\\%) \\\\",
        f"Oracle-reliability pool ($y_s$ in Eq.~\\eqref{{eq:tcf}}) & {f2(oc['oracle_reliability_pool_fused']['oIoU'])} & {f2(oc['oracle_reliability_pool_fused']['mIoU'])} & {f2(oc['oracle_reliability_pool_fused']['P@0.5'])} & {b['oracle_pool_recovered_in_R']} / {b['n_recoverable_R']} ({b['oracle_pool_recovery_rate_%']:.1f}\\%) \\\\",
        f"Single-source best-of-three reference (fused pool) & {f2(oc['single_source_best_fused_pool']['oIoU'])} & {f2(oc['single_source_best_fused_pool']['mIoU'])} & {f2(oc['single_source_best_fused_pool']['P@0.5'])} & -- \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{(b) Three-stage attribution of remaining TCF failures ($n = " + f"{af['total']}" + r"$) and unrecovered $\mathcal{R}$ ($n = " + f"{ur['total']}" + r"$)$^*$}} \\",
        r"Pipeline stage & \multicolumn{2}{c}{All TCF failures ($n = " + f"{af['total']}" + r"$)} & \multicolumn{2}{c}{Unrecovered $\mathcal{R}$ ($n = " + f"{ur['total']}" + r"$)} \\",
        r"\midrule",
        f"1. Candidate supply ($\\max_s \\text{{IoU}} < 0.5$) & \\multicolumn{{2}}{{c}}{{{af['supply_n']} ({af['supply_%']:.1f}\\%)}} & \\multicolumn{{2}}{{c}}{{--}} \\\\",
        f"2. Target arbitration (top-1 arbiter wrong) & \\multicolumn{{2}}{{c}}{{{af['arbiter_n']} ({af['arbiter_%']:.1f}\\%)}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{ur['arbiter_n']} ({ur['arbiter_%']:.1f}\\%)}}}} \\\\",
        f"3. Pixel pooling (top-1 right, fused $< 0.5$) & \\multicolumn{{2}}{{c}}{{{af['pooling_n']} ({af['pooling_%']:.1f}\\%)}} & \\multicolumn{{2}}{{c}}{{{ur['pooling_n']} ({ur['pooling_%']:.1f}\\%)}} \\\\",
    ]
    return r"\begin{tabular}{lcccc}" + "\n\\toprule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def semantic_swap_table():
    """Fixed-candidate, expression-swap semantic intervention on RefCOCO val (same-category referent pairs)."""
    f = A / "hyp_semantic_swap_refcoco_val.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    pa = d["protocol_A_natural_conflict"]; pb = d["protocol_B_symmetric_pairs"]
    a_all = pa["all"]; a_maj = pa["by_regime"]["majority_on_A"]; a_bal = pa["by_regime"]["balanced_1v1"]
    lines = [
        f"Natural 3-model conflict, no-verifier (all) & {a_all['n']:,} / {a_all['n_images']} & -- & 0.0 & 0.0 & 0.000 \\\\",
        f"Natural 3-model conflict, full TCF (all) & {a_all['n']:,} / {a_all['n_images']} & {a_all['ver_paired_switch_%']:.1f} / {a_all['ver_B_acc_%']:.1f} & \\textbf{{{a_all['arb_paired_switch_%']:.1f}}} / {a_all['arb_B_acc_%']:.1f} & \\textbf{{{a_all['mask_paired_switch_%']:.1f}}} / {a_all['mask_B_ok_%']:.1f} & \\textbf{{+{a_all['mean_dwB']:.3f}}} [{a_all['dwB_ci95'][0]:.3f}, {a_all['dwB_ci95'][1]:.3f}] \\\\",
        f"\\quad Majority frozen on $A$ (2 vs.\\ 1 headwind) & {a_maj['n']:,} / {a_maj['n_images']} & {a_maj['ver_paired_switch_%']:.1f} / {a_maj['ver_B_acc_%']:.1f} & {a_maj['arb_paired_switch_%']:.1f} / {a_maj['arb_B_acc_%']:.1f} & {a_maj['mask_paired_switch_%']:.1f} / {a_maj['mask_B_ok_%']:.1f} & +{a_maj['mean_dwB']:.3f} [{a_maj['dwB_ci95'][0]:.3f}, {a_maj['dwB_ci95'][1]:.3f}] \\\\",
        f"\\quad Balanced 1-vs-1 candidates & {a_bal['n']:,} / {a_bal['n_images']} & {a_bal['ver_paired_switch_%']:.1f} / {a_bal['ver_B_acc_%']:.1f} & {a_bal['arb_paired_switch_%']:.1f} / {a_bal['arb_B_acc_%']:.1f} & {a_bal['mask_paired_switch_%']:.1f} / {a_bal['mask_B_ok_%']:.1f} & +{a_bal['mean_dwB']:.3f} [{a_bal['dwB_ci95'][0]:.3f}, {a_bal['dwB_ci95'][1]:.3f}] \\\\",
        r"\midrule",
        f"Symmetric predicted-mask pairs, no-verifier & {pb['n_pairs']:,} / {pb['n_images']:,} & -- & 0.0 & -- & 0.000 \\\\",
        f"Symmetric predicted-mask pairs, full TCF & {pb['n_pairs']:,} / {pb['n_images']:,} & -- & \\textbf{{{pb['paired_bidirectional_switch_%']:.1f}}} / {pb['single_dir_acc_%']:.1f} & -- & \\textbf{{+{pb['mean_dw_new_target']:.3f}}} [{pb['dw_ci95'][0]:.3f}, {pb['dw_ci95'][1]:.3f}] \\\\",
    ]
    head = (r"Intervention setting (fixed masks, text $x_A \to x_B$) & Pairs / imgs & Verifier (pair / $B$, \%) & "
            r"Arbiter top-1 (pair / $B$, \%) & Fused mask (pair / $B$, \%) & $\Delta w_B$ [95\% CI]")
    return r"\begin{tabular}{lccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def arbiter_weights_table():
    """Standardised logistic arbiter weights (mean across the two CV folds) on the three development splits."""
    files = [("RefCOCO", "hyp_select_tcf_refcoco_val"), ("RefCOCO+", "hyp_select_tcf_refcoco+_val"), ("RefCOCOg", "hyp_select_tcf_refcocog_val")]
    if not all((A / f"{fn}.json").exists() for _, fn in files):
        return None
    feats = [
        ("Mean box IoU with others", 2),
        ("Confidence $c_s$", 0),
        ("Verifier margin $v_s - \\max_{r\\neq s} v_r$", 6),
        ("Confidence $\\times$ \\#agreeing", 4),
        ("Verifier score $v_s$", 5),
        ("Verifier softmax share", 7),
        ("\\#agreeing models", 1),
        ("Box area", 3),
    ]
    data = {}
    for label, fn in files:
        w = J(fn)["weights"]
        m = len(w["fold0"]["names"])
        v0, v1 = w["fold0"]["w"][m:m + 8], w["fold1"]["w"][m:m + 8]
        data[label] = [0.5 * (a + b) for a, b in zip(v0, v1)]
    lines = []
    for fname, idx in feats:
        vals = [sg(data[lab][idx], 2) for lab, _ in files]
        lines.append(f"{fname} & " + " & ".join(vals) + r" \\")
    head = r"Standardised feature & RefCOCO val & RefCOCO+ val & RefCOCOg val"
    return r"\begin{tabular}{lccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def dynamic_ds_table():
    """Disentangling input-dependent target reliability from the pixel-level combination operator (dev splits)."""
    f = A / "hyp_dynamic_ds_val.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    rows = [
        ("mean_logit_cal", "Calibrated-logit mean ($\\gamma = 0$)"),
        ("ds_static", "Dempster--Shafer, static ($\\alpha_s = \\text{P@0.5}$)"),
        ("ds_dynamic_g1", "Dempster--Shafer, dynamic ($\\alpha_s = \\sigma(z_s)$)"),
        ("ds_dynamic_g2", "Dempster--Shafer, dynamic ($\\alpha_s = \\sigma(z_s)^2$)"),
        ("linpool_g2", "Linear probability pool ($w_s \\propto \\sigma(z_s)^2$)"),
        ("tcf_g2", "TCF logarithmic pool ($\\gamma = 2$, ours)"),
    ]
    dss = ["refcoco", "refcoco+", "refcocog"]
    per_o = [bold_best([d[ds]["results"][k]["oIoU"] for k, _ in rows]) for ds in dss]
    per_m = [bold_best([d[ds]["results"][k]["mIoU"] for k, _ in rows]) for ds in dss]
    lines = []
    for i, (k, name) in enumerate(rows):
        if i == 2:
            lines.append(r"\addlinespace[2pt]")
        cells = []
        for j in range(len(dss)):
            cells += [per_o[j][i], per_m[j][i]]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = (r"& \multicolumn{2}{c}{RefCOCO val} & \multicolumn{2}{c}{RefCOCO+ val} & \multicolumn{2}{c}{RefCOCOg val}\\"
            r" \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7} Combination rule & oIoU & mIoU & oIoU & mIoU & oIoU & mIoU")
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def error_anatomy_table():
    """MS-COCO instance-level breakdown of host DETRIS-L low-IoU (<0.5) errors on RefCOCO val."""
    f = A / "hyp_wrong_target_anatomy_refcoco_val.json"
    if not f.exists():
        return None
    st = json.load(open(f))["subtypes"]
    spec = [
        ("other_instance_same_cat", "Other COCO instance, same cat.\\ (IoU $\\ge 0.5$)", False),
        ("other_instance_diff_cat", "Other COCO instance, diff.\\ cat.\\ (IoU $\\ge 0.5$)", False),
        ("wrong_other_disjoint", "Other object, disjoint ($<$20\\% GT recall)", False),
        ("unannotated_background", "Unannotated background ($<$20\\% GT recall)", False),
        ("empty_mask", "Empty prediction", False),
        ("non_target_total", r"\textbf{Subtotal: wrong / non-target}", True),
        ("merged_spillover", "Same object, merged / spillover ($\\ge$50\\% recall)", False),
        ("partial_correct_object", "Same object, partial mask (20--50\\% recall)", False),
        ("same_object_poor_mask", r"\textbf{Subtotal: same object, poor mask}", True),
        ("all_low_iou", r"\textbf{All host low-IoU (IoU $< 0.5$)}", True),
    ]
    lines = []
    for k, lab, is_sub in spec:
        r = st[k]
        if k in ("non_target_total", "same_object_poor_mask", "all_low_iou"):
            lines.append(r"\midrule")
        elif k == "merged_spillover":
            lines.append(r"\addlinespace[2pt]")
        diff = r.get("tcf_minus_pixavg")
        if diff is not None:
            dstr = f"{sg(diff['diff_oIoU'])} [{nb(diff['ci95'][0])}, {nb(diff['ci95'][1])}]" if is_sub else sg(diff["diff_oIoU"])
        else:
            dstr = "--"
        lines.append(
            f"{lab} & {r['n']:,} & {r['share_of_low_iou_%']:.1f} & {r['share_of_total_error_mass_%']:.1f} & "
            f"{r['pixavg_repairs']} / {r['tcf_repairs']} & {dstr}" + r" \\"
        )
    head = r"Host round-1 error subtype (IoU $<0.5$) & $n$ & \% low-IoU & \% err.\ mass & Repairs (avg / TCF) & TCF $-$ avg (oIoU)"
    return r"\begin{tabular}{lccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def dynamic_ds_test_table():
    """Test-split decoupling of dynamic reliability vs. pooling operator."""
    f = A / "hyp_dynamic_ds_test.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    rows = [
        ("mean_logit_cal", "Calibrated-logit mean ($\\gamma = 0$)"),
        ("ds_static", "Dempster--Shafer, static ($\\alpha_s = \\text{P@0.5}$)"),
        ("ds_dynamic_g1", "Dempster--Shafer, dynamic ($\\alpha_s = \\sigma(z_s)$)"),
        ("ds_dynamic_g2", "Dempster--Shafer, dynamic ($\\alpha_s = \\sigma(z_s)^2$)"),
        ("linpool_g2", "Linear probability pool ($w_s \\propto \\sigma(z_s)^2$)"),
        ("tcf_g2", "TCF logarithmic pool ($\\gamma = 2$, ours)"),
    ]
    sp_keys = ["refcoco testA", "refcoco testB", "refcoco+ testA", "refcoco+ testB", "refcocog test"]
    col_res = [d["splits"][sk]["results"] for sk in sp_keys] + [d["pooled_4splits"]["results"]]
    lines = []
    for mi, m in enumerate(("oIoU", "mIoU")):
        if mi:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{\textit{" + m + r"}}\\")
        percol = [bold_best([cr[k][m] for k, _ in rows]) for cr in col_res]
        for i, (k, lab) in enumerate(rows):
            if i == 2:
                lines.append(r"\addlinespace[2pt]")
            lines.append(lab + " & " + " & ".join(pc[i] for pc in percol) + r" \\")
    # Paired bootstrap summary block
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\textit{Paired bootstrap differences [95\% CI over images] (percentage points)}}\\")
    lines.append(r"Comparison & \multicolumn{2}{c}{4 RefCOCO/+ pooled (oIoU)} & \multicolumn{2}{c}{4 RefCOCO/+ pooled (mIoU)} & \multicolumn{2}{c}{RefCOCOg test (oIoU)} \\")
    lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    pp = d["pooled_4splits"]["pairs"]
    gp = d["splits"]["refcocog test"]["pairs"]
    pair_spec = [
        ("ds_dynamic_g1 - ds_static", "Dynamic DS ($\\sigma(z_s)$) $-$ static DS"),
        ("ds_dynamic_g1 - mean_logit_cal", "Dynamic DS ($\\sigma(z_s)$) $-$ calib.\\ mean"),
        ("linpool_g2 - mean_logit_cal", "Linear pool $-$ calib.\\ mean"),
        ("tcf_g2 - ds_dynamic_g1", "TCF $-$ dynamic DS ($\\sigma(z_s)$)"),
        ("tcf_g2 - ds_dynamic_g2", "TCF $-$ dynamic DS ($\\sigma(z_s)^2$)"),
        ("tcf_g2 - linpool_g2", "TCF $-$ linear pool"),
    ]
    for pk, plab in pair_spec:
        lines.append(
            f"{plab} & \\multicolumn{{2}}{{c}}{{{ci(pp, pk, 'oIoU')}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ci(pp, pk, 'mIoU')}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ci(gp, pk, 'oIoU')}}} " + r"\\"
        )
    head = "Combination rule & RefCOCO testA & RefCOCO testB & RefCOCO+ testA & RefCOCO+ testB & RefCOCOg test & 4-split pooled"
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def verifier_seeds_table():
    """Three-seed stability of the mask-conditioned verifier on RefCOCO val (2-fold CV arbiter)."""
    f = A / "hyp_verifier_seeds_refcoco_val.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    lines = []
    for skey, lab in [("seed7", "Seed 7 (main)"), ("seed2024", "Seed 2024"), ("seed31337", "Seed 31337")]:
        s = d["seeds"][skey]
        ar = s["arbiter"]; rs = s["results"]; pr = s["pairs"]
        lines.append(
            f"{lab} & {s['ver_val_acc_%']:.2f} & {ar['auroc_all']:.3f} / {ar['auroc_box_disagree']:.3f} & "
            f"{f2(rs['tcf_g2']['oIoU'])} / {f2(rs['tcf_g2']['mIoU'])} & "
            f"{sg(pr['tcf_g2 - mean_logit_cal']['diff_oIoU'])} & "
            f"{sg(pr['tcf_g2 - nover_g1']['diff_oIoU'])} & "
            f"{sg(pr['tcf_g2 - ds_dynamic_g1']['diff_oIoU'])} / {sg(pr['tcf_g2 - linpool_g2']['diff_oIoU'])}" + r" \\"
        )
    sm = d["summary"]
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Mean $\\pm$ SD}} & {sm['ver_val_acc_%']['mean']:.2f} $\\pm$ {sm['ver_val_acc_%']['sd']:.2f} & "
        f"{sm['auroc_all']['mean']:.3f} $\\pm$ {sm['auroc_all']['sd']:.3f} / {sm['auroc_box_disagree']['mean']:.3f} $\\pm$ {sm['auroc_box_disagree']['sd']:.3f} & "
        f"{sm['tcf_oIoU']['mean']:.2f} $\\pm$ {sm['tcf_oIoU']['sd']:.2f} / {sm['tcf_mIoU']['mean']:.2f} $\\pm$ {sm['tcf_mIoU']['sd']:.2f} & "
        f"{sg(sm['gain_vs_pixavg_oIoU']['mean'])} $\\pm$ {sm['gain_vs_pixavg_oIoU']['sd']:.2f} & "
        f"{sg(sm['gain_vs_nover_oIoU']['mean'])} $\\pm$ {sm['gain_vs_nover_oIoU']['sd']:.2f} & "
        f"{sg(sm['gain_vs_ds_g1_oIoU']['mean'])} $\\pm$ {sm['gain_vs_ds_g1_oIoU']['sd']:.2f} / {sg(sm['gain_vs_lin_g2_oIoU']['mean'])} $\\pm$ {sm['gain_vs_lin_g2_oIoU']['sd']:.2f}" + r" \\"
    )
    head = r"Verifier seed & Ver.\ acc.\ (\%) & AUROC (all / box dis.) & TCF oIoU / mIoU & $\Delta$ vs.\ avg & $\Delta$ vs.\ no ver. & $\Delta$ vs.\ dyn.\ DS / lin."
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def transfer_table():
    """Zero-shot cross-dataset arbiter transfer without target-domain refitting (gamma = 2, image-disjoint dev splits)."""
    f = A / "hyp_transfer_disjoint_val.json"
    if not f.exists():
        f = A / "hyp_transfer_val.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    if not all(k in d for k in ("refcoco", "refcoco+", "refcocog")):
        f = A / "hyp_transfer_val.json"
        if not f.exists():
            return None
        d = json.load(open(f))
    spec = [
        ("refcoco", "xfer_from_rcp", "RefCOCO+ $\\to$ RefCOCO"),
        ("refcoco", "xfer_from_rcp_noonehot", "RefCOCO+ $\\to$ RefCOCO (no ID)"),
        ("refcoco+", "xfer_from_rc", "RefCOCO $\\to$ RefCOCO+"),
        ("refcoco+", "xfer_from_rc_noonehot", "RefCOCO $\\to$ RefCOCO+ (no ID)"),
        ("refcocog", "xfer_from_rc2", "RefCOCO (2 src) $\\to$ RefCOCOg"),
        ("refcocog", "xfer_from_rcp2", "RefCOCO+ (2 src) $\\to$ RefCOCOg"),
        ("refcocog", "xfer_from_rc2_noonehot", "RefCOCO (2 src, no ID) $\\to$ RefCOCOg"),
    ]
    lines = []
    for ds, tk, lab in spec:
        t = d[ds]["transfers"][tk]
        mp = t["minus_pixavg"]; mi = t["minus_indomain"]
        lines.append(
            f"{lab} & {f2(t['oIoU'])} & {f2(t['mIoU'])} & "
            f"{sg(mp['diff_oIoU'])} [{nb(mp['ci95'][0])}, {nb(mp['ci95'][1])}] & "
            f"{sg(mi['diff_oIoU'])} & {t['auroc']:.3f}" + r" \\"
        )
    head = r"Arbiter transfer (zero-shot, image-disjoint) & oIoU $\uparrow$ & mIoU $\uparrow$ & $\Delta$ vs.\ calib.\ mean [95\% CI] & $\Delta$ vs.\ in-domain & AUROC $\uparrow$"
    return r"\begin{tabular}{lccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def size_table():
    """Object-size breakdown on RefCOCO val (oIoU, mIoU, P@0.5 and union share)."""
    f = A / "hyp_size_tcf_weighted_refcoco_val.json"
    if not f.exists():
        return None
    r = json.load(open(f))["results"]
    bins = [("small", "Small ($<$5\\%)"), ("medium", "Medium (5--20\\%)"), ("large", "Large ($\\ge$20\\%)")]
    def pair_bold(a, b):
        pa, pb = bold_best([a, b])
        return f"{pa} / {pb}"
    lines = []
    for k, lab in bins:
        pa, tc = r["pixavg"][k], r["tcf"][k]
        lines.append(
            f"{lab} & {tc['n']:,} & {tc['share_of_U_%']:.1f} & "
            f"{pair_bold(pa['oIoU'], tc['oIoU'])} & "
            f"{pair_bold(pa['mIoU'], tc['mIoU'])} & "
            f"{pair_bold(pa['P@0.5'], tc['P@0.5'])}" + r" \\"
        )
    head = r"Object area & $n$ & \% union & oIoU (avg / TCF) & mIoU (avg / TCF) & P@0.5 (avg / TCF)"
    return r"\begin{tabular}{lccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def robustness_table():
    rows = [("mean_logit_cal", "Calibrated-logit mean"), ("staple", "STAPLE"), ("ds_discount", "Dempster--Shafer, discounted"),
            ("conf_weighted", "Confidence-weighted mean"), ("static_lr", "Logistic stacking"), ("tcf", "TCF (ours)")]
    cols = []
    for ds, w4 in [("refcoco", "xlavt_rcp"), ("refcoco+", "xlavt_rc")]:
        f3, f4 = A / f"hyp_fusionbase_{ds}_val.json", A / f"hyp_fusionbase_{ds}_val_4src.json"
        p3 = A / ("hyp_pixel_weighted_ver_refcoco_val.json" if ds == "refcoco" else f"hyp_pixel_tcf_{ds}_val.json"); p4 = A / f"hyp_pixel_x4_{ds}_val.json"
        if not (f3.exists() and f4.exists() and p4.exists()):
            return None
        b3, b4 = json.load(open(f3))["results"], json.load(open(f4))["results"]; t3 = json.load(open(p3))["results"]["select|weighted_cv"]; t4 = json.load(open(p4))["results"]["select|weighted_cv"]
        cols.append({k: ((t3 if k == "tcf" else b3[k])["oIoU"], (t4 if k == "tcf" else b4[k])["oIoU"]) for k, _ in rows})
    best_a = [bold_best([c[k][0] for k, _ in rows]) for c in cols]
    best_b = [bold_best([c[k][1] for k, _ in rows]) for c in cols]
    lines = []
    for i, (k, n) in enumerate(rows):
        cells = []
        for j, c in enumerate(cols):
            a, b = c[k]; cells += [best_a[j][i], best_b[j][i], sg(b - a)]
        lines.append(n + " & " + " & ".join(cells) + r" \\")
    head = r"& \multicolumn{3}{c}{RefCOCO val} & \multicolumn{3}{c}{RefCOCO+ val}\\ \cmidrule(lr){2-4}\cmidrule(lr){5-7} Method & 3 sources & + weak source & $\Delta$ & 3 sources & + weak source & $\Delta$"
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def sensitivity_data():
    base = J("hyp_pixel_weighted_ver_refcoco_val")["results"]["select|weighted_cv"]
    sets = {"l2": [(0.001, "x_l2_0.001"), (0.01, None), (0.1, "x_l2_0.1"), (1.0, "x_l2_1")],
            "thr": [(0.3, "x_thr_0.3"), (0.5, None), (0.7, "x_thr_0.7")]}
    for name, items in sets.items():
        rows = []
        for i, (v, tag) in enumerate(items):
            f = A / f"hyp_pixel_{tag}.json" if tag else None
            if f is not None and not f.exists():
                break
            r = base if tag is None else json.load(open(f))["results"]["select|weighted_cv"]
            rows.append(f"{i} {v:g} {r['oIoU']:.3f} {r['mIoU']:.3f}")
        else:
            (OUT_D / f"sens_{name}.dat").write_text("idx value oIoU mIoU\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")


SOTA_JSON = Path(__file__).resolve().parent / "sota" / "published_results.json"
SPLITS = [("refcoco", 0), ("refcoco", 1), ("refcoco", 2), ("refcoco+", 0), ("refcoco+", 1), ("refcoco+", 2), ("refcocog", 0), ("refcocog", 1)]
SPLITNAMES = [("refcoco", "val"), ("refcoco", "testA"), ("refcoco", "testB"), ("refcoco+", "val"), ("refcoco+", "testA"), ("refcoco+", "testB"),
              ("refcocog", "val"), ("refcocog", "test")]


def ours_by_split(kind, metric):
    """kind: host | tcf. Test splits from the once-only runs, val splits from the cross-validated development runs."""
    vals = []
    for ds, sp in SPLITNAMES:
        if sp == "val":
            _, sel = val_files(ds); base, _ = val_files(ds)
            r = base["own|own"] if kind == "host" else sel["select|weighted_cv"]
        else:
            r = J(f"hyp_pixel_tcf_{ds}_{sp}")["results"]; r = r["own|own"] if kind == "host" else r["select|weighted@2"]
        vals.append(r[metric])
    return vals


def sota_table():
    if not SOTA_JSON.exists():
        return None
    meth = json.load(open(SOTA_JSON))["methods"]
    lines = []
    for metric, label in (("oIoU", "oIoU"), ("mIoU", "mIoU")):
        lines.append(r"\midrule" if lines else "")
        lines.append(r"\multicolumn{11}{l}{\textit{" + label + r"}}\\")
        pub_rows = []
        for m in meth:
            d = m[metric]
            if d is None:
                continue
            vals = [d[ds][i] for ds, i in SPLITS]
            if all(v is None for v in vals):
                continue
            mark = (r"$^\dagger$" if m["extra_data"] else "") + (r"$^\ddagger$" if (metric == "mIoU" and m["key"] == "wang2022cris") else "") \
                   + (r"$^\S$" if (metric == "oIoU" and m["key"] == "huang2025detris") else "")
            cite = r"~\cite{" + m["key"] + "}"
            pub_rows.append((f"{m['name']}{mark}{cite}", m["venue"], m["backbone"], vals, 1 if m["key"] == "huang2025detris" else 2))
        host = ours_by_split("host", metric); tcf = ours_by_split("tcf", metric)
        all_vals = [r[3] for r in pub_rows] + [host, tcf]
        col_max = [max(v[c] for v in all_vals if v[c] is not None) for c in range(len(SPLITS))]
        def fmt_row(vals, d=2):
            out = []
            for c, v in enumerate(vals):
                if v is None:
                    out.append("--")
                else:
                    s = f"{v:.{d}f}"
                    out.append(r"\textbf{" + s + "}" if abs(v - col_max[c]) < 1e-9 else s)
            return out
        for name_c, venue, bb, vals, d in pub_rows:
            lines.append(f"{name_c} & {venue} & {bb} & " + " & ".join(fmt_row(vals, d)) + r" \\")
        lines.append(r"\addlinespace[2pt]")
        lines.append(r"DETRIS-L, our evaluation (host) & -- & DINOv2-L / CLIP text & " + " & ".join(fmt_row(host, 2)) + r" \\")
        lines.append(r"TCF (ours, three models) & -- & see Section~\ref{sec:impl} & " + " & ".join(fmt_row(tcf, 2)) + r" \\")
    head = (r"& & & \multicolumn{3}{c}{RefCOCO} & \multicolumn{3}{c}{RefCOCO+} & \multicolumn{2}{c}{RefCOCOg (UMD)}\\"
            r" \cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11} Method & Venue & Backbone & val & testA & testB & val & testA & testB & val & test")
    body = "\n".join(l for l in lines if l)
    return r"\begin{tabular}{lll" + "c" * 8 + "}\n\\toprule\n" + head + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"


def repro_macros():
    """Agreement of our host evaluation with the DETRIS authors' published numbers (README oIoU, paper mIoU)."""
    if not SOTA_JSON.exists():
        return {}
    d = [m for m in json.load(open(SOTA_JSON))["methods"] if m["key"] == "huang2025detris"][0]
    diffs = []
    for metric in ("oIoU", "mIoU"):
        pub = [d[metric][ds][i] for ds, i in SPLITS]; ours = ours_by_split("host", metric)
        diffs += [abs(a - b) for a, b in zip(ours, pub)]
    return {"ReproMaxDiff": f"{max(diffs):.2f}"}


def gamma_data():
    gs = [0, 0.5, 1, 2, 4, 8, 16]
    for ds in ["refcoco", "refcoco+", "refcocog"]:
        _, s = val_files(ds)
        with open(OUT_D / f"gamma_{ds.replace('+', 'p')}_val.dat", "w", encoding="utf-8", newline="\n") as f:
            f.write("idx gamma oIoU mIoU P50 dO dM\n")
            r0 = s["select|weighted@0"]
            for i, g in enumerate(gs):
                r = s[f"select|weighted@{g:g}"]
                f.write(f"{i} {g:g} {r['oIoU']:.3f} {r['mIoU']:.3f} {r['P@0.5']:.3f} {r['oIoU'] - r0['oIoU']:.3f} {r['mIoU'] - r0['mIoU']:.3f}\n")


def noref_prec_test_table():
    """Test-split minimal TCF without host refinement (Panel a) and multi-threshold precision P@0.5/0.7/0.9 (Panel b)."""
    f = A / "hyp_noref_prec_test.json"
    
    if not f.exists():
        return None
    d = json.load(open(f))
    nr = d["minimal_tcf_no_refinement_test"]
    pr = d["test_multi_threshold_precision"]
    sp_order = [
        ("refcoco testA", "RefCOCO testA"),
        ("refcoco testB", "RefCOCO testB"),
        ("refcoco+ testA", "RefCOCO+ testA"),
        ("refcoco+ testB", "RefCOCO+ testB"),
        ("refcocog test", "RefCOCOg test"),
    ]
    lines = [
        r"\multicolumn{7}{l}{\textit{(a) Minimal TCF without host refinement on test splits (oIoU / mIoU, \%)}} \\",
        r"Split & Host: DETRIS-L & Calib.\ mean (no ref.) & Dyn.\ DS (no ref.) & Minimal TCF (no ref.) & TCF $-$ mean (oIoU) [95\% CI] & TCF $-$ mean (mIoU) \\",
        r"\midrule",
    ]
    def nr_row(lab, block, bold_lab=False):
        rs = block["results"]; pa = block["pairs"]["tcf_noref - avg_noref"]
        bo = bold_best([rs["host"]["oIoU"], rs["avg_noref"]["oIoU"], rs["ds_dyn_noref"]["oIoU"], rs["tcf_noref"]["oIoU"]])
        bm = bold_best([rs["host"]["mIoU"], rs["avg_noref"]["mIoU"], rs["ds_dyn_noref"]["mIoU"], rs["tcf_noref"]["mIoU"]])
        lbl = r"\textbf{" + lab + "}" if bold_lab else lab
        do = f"{sg(pa['diff_oIoU'])} [{nb(pa['ci95'][0])}, {nb(pa['ci95'][1])}]"
        dm = f"{sg(pa['diff_mIoU'])} [{nb(pa['ci95_mIoU'][0])}, {nb(pa['ci95_mIoU'][1])}]"
        if bold_lab:
            do = r"\textbf{" + do + "}"; dm = r"\textbf{" + dm + "}"
        return f"{lbl} & {bo[0]} / {bm[0]} & {bo[1]} / {bm[1]} & {bo[2]} / {bm[2]} & {bo[3]} / {bm[3]} & {do} & {dm}" + r" \\"
    for sk, lab in sp_order:
        lines.append(nr_row(lab, nr["splits"][sk]))
    lines.append(r"\midrule")
    lines.append(nr_row("Pooled (4 RefCOCO/+ splits)", nr["pooled_4splits"], bold_lab=True))

    lines += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{(b) Multi-threshold test precision P@0.5 / P@0.7 / P@0.9 (\%, full system of Table~\ref{tab:test})}} \\",
        r"Split & Host: DETRIS-L & Host + refinement & Calib.\ mean & TCF ($\gamma = 2$, ours) & \multicolumn{2}{c}{TCF $-$ mean ($\Delta$P@0.5 / $\Delta$P@0.7 / $\Delta$P@0.9)} \\",
        r"\midrule",
    ]
    def pr_row(lab, block, bold_lab=False):
        rs = block["results"]; pa = block["pairs"]["tcf_ref - avg_ref"]
        keys = ["host", "refined", "avg_ref", "tcf_ref"]
        b5 = bold_best([rs[k]["P@0.5"] for k in keys])
        b7 = bold_best([rs[k]["P@0.7"] for k in keys])
        b9 = bold_best([rs[k]["P@0.9"] for k in keys])
        lbl = r"\textbf{" + lab + "}" if bold_lab else lab
        cells = [f"{b5[i]} / {b7[i]} / {b9[i]}" for i in range(4)]
        dp = f"{sg(pa['diff_P@0.5'])} / {sg(pa['diff_P@0.7'])} / {sg(pa['diff_P@0.9'])}"
        if bold_lab:
            dp = r"\textbf{" + dp + "}"
        return f"{lbl} & " + " & ".join(cells) + r" & \multicolumn{2}{c}{" + dp + r"} \\"
    for sk, lab in sp_order:
        lines.append(pr_row(lab, pr["splits"][sk]))
    lines.append(r"\midrule")
    lines.append(pr_row("Pooled (4 RefCOCO/+ splits)", pr["pooled_4splits"], bold_lab=True))
    return r"\begin{tabular}{lcccccc}" + "\n\\toprule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def numbers_tex():
    """Macros for numbers quoted in the running text (all from JSON)."""
    m = {}
    err = J("hyp_errors_refcoco_val")["results"]
    m["HostWrongPct"] = f"{err['host']['wrong_target_%']:.1f}"
    m["HostWrongErrPct"] = f"{err['host']['wrong_target_share_of_error_%']:.1f}"
    m["HostRightPct"] = f"{100 - err['host']['wrong_target_%']:.1f}"; m["HostRightErrPct"] = f"{100 - err['host']['wrong_target_share_of_error_%']:.1f}"
    sel = J("hyp_select_dev_lavt_xdetris_rcp")["results"]
    m["OracleChoice"] = f2(sel["oracle_round1_choice"]["oIoU"])
    m["HostVal"] = f2(sel["own_round1"]["oIoU"])
    pool = J("hyp_bootstrap_pool_tcf_test_pixavg")
    m["PoolDiff"] = f"{pool['diff_oIoU']:.2f}"; m["PoolLo"] = f"{pool['ci95'][0]:.2f}"; m["PoolHi"] = f"{pool['ci95'][1]:.2f}"
    m["PoolDiffM"] = f"{pool['diff_mIoU']:.2f}"; m["PoolLoM"] = f"{pool['ci95_mIoU'][0]:.2f}"; m["PoolHiM"] = f"{pool['ci95_mIoU'][1]:.2f}"
    for ds in ["refcoco", "refcoco+", "refcocog"]:
        m["BestT" + DSNAME[ds].replace("+", "Plus")] = f"{best_t(ds):g}"
    vtr = {"RefCOCO": "VERtrain_verifier_refcoco_s7", "RefCOCOPlus": "VERtrain_verifier_refcoco+_s7", "RefCOCOg": "VERtrain_verifier_refcocog_s7"}
    rv = ROOT / "experiments" / "fusion_if" / "results_verifier"
    for k, f in vtr.items():
        m["VerAcc" + k] = f"{json.load(open(rv / f'{f}.json'))['epochs'][-1]['acc']:.1f}"
    ov = J("split_overlap")
    m["OvGinRCval"] = f"{ov['refcoco/val']['in refcocog train']}"; m["NRCvalImg"] = f"{ov['refcoco/val']['n_images']}"
    m["OvRCinGval"] = f"{ov['refcocog/val']['in refcoco train']}"; m["NGvalImg"] = f"{ov['refcocog/val']['n_images']}"
    m["OvRCinGtest"] = f"{ov['refcocog/test']['in refcoco train']}"; m["NGtestImg"] = f"{ov['refcocog/test']['n_images']}"
    for ds, sp in [("refcoco", "val"), ("refcoco", "testA"), ("refcoco", "testB"), ("refcoco+", "val"), ("refcoco+", "testA"),
                   ("refcoco+", "testB"), ("refcocog", "val"), ("refcocog", "test")]:
        m["N" + DSNAME[ds].replace("+", "Plus") + sp] = f"{J(f'hyp_select_tcf_{ds}_{sp}')['n']:,}"
    pv = J("hyp_pixel_refcoco_val")["results"]; wv = J("hyp_pixel_weighted_ver_refcoco_val")["results"]
    m["FixLAVT"] = f"{pv['lavt|own']['fixed_%']:.1f}"; m["FixCrossDetris"] = f"{pv['xdetris_rcp|own']['fixed_%']:.1f}"
    m["ValRefinedP"] = f2(pv["ref|own"]["P@0.5"]); m["ValAvgP"] = f2(pv["ref+lavt+xdetris_rcp|mean_logit_cal"]["P@0.5"])
    m["ValAvg"] = f2(pv["ref+lavt+xdetris_rcp|mean_logit_cal"]["oIoU"]); m["ValSel"] = f2(wv["select|chosen"]["oIoU"])
    m["ValAvgRCP"] = f2(J("hyp_pixel_tcf_refcoco+_val")["results"]["ref+lavt+xdetris_rc|mean_logit_cal"]["oIoU"])
    m["ValSelP"] = f2(wv["select|chosen"]["P@0.5"]); m["ValTCF"] = f2(wv["select|weighted_cv"]["oIoU"]); m["ValTCFm"] = f2(wv["select|weighted_cv"]["mIoU"])
    m["ValRefined"] = f2(pv["ref|own"]["oIoU"])
    nov = J("hyp_pixel_weighted_nover_refcoco_val")["results"]["select|weighted_cv"]["oIoU"]
    nrf_res = J("hyp_pixel_abl_norefine_refcoco_val")["results"]
    nrf = nrf_res["select|weighted_cv"]["oIoU"]
    m["VerGain"] = f"{wv['select|weighted_cv']['oIoU'] - nov:.2f}"; m["RefGain"] = f"{wv['select|weighted_cv']['oIoU'] - nrf:.2f}"
    m["NoRefDelta"] = f"{nrf - nrf_res['select|weighted@0']['oIoU']:.2f}"
    m["ValTcfDelta"] = f"{wv['select|weighted_cv']['oIoU'] - wv['select|weighted@0']['oIoU']:.2f}"
    gh, gr, gp = [], [], []
    for ds, sp in TEST[:4]:
        p = J(f"hyp_bootstrap_tcf_{ds}_{sp}")["pairs"]
        gh.append(p["tcf - host"]["diff_oIoU"]); gr.append(p["tcf - refined"]["diff_oIoU"]); gp.append(p["tcf - pixavg"]["diff_oIoU"])
    m["HostGainMin"], m["HostGainMax"] = f"{min(gh):.2f}", f"{max(gh):.2f}"
    gh_all = gh + [J("hyp_bootstrap_tcf_refcocog_test")["pairs"]["tcf - host"]["diff_oIoU"]]   # all five test splits
    m["HostGainMinAll"], m["HostGainMaxAll"] = f"{min(gh_all):.2f}", f"{max(gh_all):.2f}"
    m["RefGainMin"], m["RefGainMax"] = f"{min(gr):.2f}", f"{max(gr):.2f}"
    m["AvgGainMin"], m["AvgGainMax"] = f"{min(gp):.2f}", f"{max(gp):.2f}"
    pg = J("hyp_bootstrap_tcf_refcocog_test")["pairs"]["tcf - pixavg"]
    m["GAvgGain"] = f"{pg['diff_oIoU']:.2f}"; m["GAvgLo"] = f"{pg['ci95'][0]:.2f}"; m["GAvgHi"] = f"{pg['ci95'][1]:.2f}"; m["GAvgGainM"] = f"{pg['diff_mIoU']:.2f}"
    df = J("detris_flops"); da = J("detris_refiner_flops"); ff = J("fusion_flops")
    host = df["sizes"]["448"]["gflops"]; two = da["gflops_per_query"]["pred:448:448"]; avg = two + host + ff["lavt_480"]; tcf = avg + ff["verifier_total_3_candidates"]
    m["FlopsHost"] = f"{host:.0f}"; m["FlopsRef"] = f"{two:.0f}"; m["FlopsAvg"] = f"{avg:.0f}"; m["FlopsTCF"] = f"{tcf:.0f}"; m["FlopsVer"] = f"{ff['verifier_total_3_candidates']:.0f}"
    m["FlopsOverAvgPct"] = f"{100 * (tcf / avg - 1):.1f}"; m["FlopsOverHost"] = f"{tcf / host:.1f}"
    gams = {J(f)["gamma_cv"]["gamma_on_all_val"] for f in ["hyp_pixel_weighted_ver_refcoco_val", "hyp_pixel_tcf_refcoco+_val", "hyp_pixel_tcf_refcocog_val"]}
    assert len(gams) == 1; m["Gamma"] = f"{gams.pop():g}"
    pt = J("hyp_conflict_refcoco_val")["patterns"]
    m["PatternAgree"] = f"{pt['all_agree']['share_%']:.1f}"
    sz = J("hyp_size_tcf_weighted_refcoco_val")["results"]
    for b in ("small", "medium", "large"):
        for k_, nm in (("pixavg", "Avg"), ("tcf", "TCF")):
            m[f"Size{b.capitalize()}{nm}"] = f2(sz[k_][b]["oIoU"]); m[f"Size{b.capitalize()}{nm}M"] = f2(sz[k_][b]["mIoU"])
    # ---- supplementary analyses (only once their JSONs exist)
    pools = [A / f"hyp_bootstrap_pool_tcf_test_rule_{k}.json" for k, _ in CLASSIC]
    if all(f.exists() for f in pools):
        d = [json.load(open(f)) for f in pools]
        m["RuleMinPool"] = f"{min(x['diff_oIoU'] for x in d):.2f}"; m["RuleMaxPool"] = f"{max(x['diff_oIoU'] for x in d):.2f}"
        m["RuleMinPoolM"] = f"{min(x['diff_mIoU'] for x in d):.2f}"; m["RuleMaxPoolM"] = f"{max(x['diff_mIoU'] for x in d):.2f}"
    rf = A / "hyp_reliability_refcoco_val.json"
    if rf.exists():
        r = json.load(open(rf))["variants"]
        m["AucConf"] = f"{r['confonly']['auroc_all']:.3f}"; m["AucAgree"] = f"{r['agreeonly']['auroc_all']:.3f}"; m["AucVer"] = f"{r['veronly']['auroc_all']:.3f}"
        m["AucNoVer"] = f"{r['nover']['auroc_all']:.3f}"; m["AucFull"] = f"{r['full']['auroc_all']:.3f}"
        m["AucDisConf"] = f"{r['confonly']['auroc_disagree']:.3f}"; m["AucDisFull"] = f"{r['full']['auroc_disagree']:.3f}"
        m["AucDisNoVer"] = f"{r['nover']['auroc_disagree']:.3f}"; m["EceAgree"] = f"{r['agreeonly']['ece']:.3f}"
        m["EceFull"] = f"{r['full']['ece']:.3f}"; m["EceConf"] = f"{r['confonly']['ece']:.3f}"
    rob = {}
    for ds, key in (("refcoco", "RC"), ("refcoco+", "RCP")):
        f3, f4 = A / f"hyp_fusionbase_{ds}_val.json", A / f"hyp_fusionbase_{ds}_val_4src.json"; p4 = A / f"hyp_pixel_x4_{ds}_val.json"
        p3 = A / ("hyp_pixel_weighted_ver_refcoco_val.json" if ds == "refcoco" else f"hyp_pixel_tcf_{ds}_val.json")
        if f3.exists() and f4.exists() and p4.exists():
            b3, b4 = json.load(open(f3))["results"], json.load(open(f4))["results"]
            t3, t4 = json.load(open(p3))["results"]["select|weighted_cv"], json.load(open(p4))["results"]["select|weighted_cv"]
            m[f"RobAvg{key}"] = sg(b4['mean_logit_cal']['oIoU'] - b3['mean_logit_cal']['oIoU']); m[f"RobTcf{key}"] = sg(t4['oIoU'] - t3['oIoU'])
    m["WeakOIoU"] = f2(J("hyp_pixel_refcoco_val")["results"]["xlavt_rcp|own"]["oIoU"])
    sl = OUT_D / "sens_l2.dat"; st = OUT_D / "sens_thr.dat"
    if sl.exists() and st.exists():
        for nm, f in (("Ltwo", sl), ("Thr", st)):
            v = [float(l.split()[2]) for l in f.read_text().splitlines()[1:]]
            m[f"Sens{nm}Min"] = f"{min(v):.2f}"; m[f"Sens{nm}Max"] = f"{max(v):.2f}"
    # repairs and breaks on RefCOCO val: expressions whose answer TCF (gamma = 2, cross-validated arbiter) moves across
    # IoU 0.5 relative to the host's first round and to the calibrated-logit mean of the same models
    ch = J("hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val")["per_sentence"]
    pv_ = J("hyp_pixel_refcoco_val")["per_sentence"]; pw_ = J("hyp_pixel_weighted_ver_refcoco_val")["per_sentence"]
    def right(I, U):
        return [(i / u if u > 0 else 0.0) >= 0.5 for i, u in zip(I, U)]
    rh, ra = right(ch["I|own_round1"], ch["U|own_round1"]), right(pv_["I|ref+lavt+xdetris_rcp|mean_logit_cal"], pv_["U|ref+lavt+xdetris_rcp|mean_logit_cal"])
    rt = right(pw_["I|select|weighted@2"], pw_["U|select|weighted@2"])
    assert len(rh) == len(ra) == len(rt)
    m["FixHost"] = str(sum(1 for x, y in zip(rh, rt) if not x and y)); m["BreakHost"] = str(sum(1 for x, y in zip(rh, rt) if x and not y))
    m["FixAvg"] = str(sum(1 for x, y in zip(ra, rt) if not x and y)); m["BreakAvg"] = str(sum(1 for x, y in zip(ra, rt) if x and not y))
    # ---- development-split & hardware footprint analyses
    if (A / "hyp_reliability_boxdis_refcoco_val.json").exists():
        rb = J("hyp_reliability_boxdis_refcoco_val")
        m["MixedShare"] = f"{rb['mixed_outcome_share_%']:.1f}"
        m["BoxDisShare"] = f"{rb['box_disagree_share_%']:.1f}"
        m["AucBoxConf"] = f"{rb['variants']['confonly']['auroc_box_disagree']:.3f}"
        m["AucBoxNoVer"] = f"{rb['variants']['nover']['auroc_box_disagree']:.3f}"
        m["AucBoxFull"] = f"{rb['variants']['full']['auroc_box_disagree']:.3f}"
    if (A / "hyp_dynamic_ds_val.json").exists():
        dd = J("hyp_dynamic_ds_val")
        m["DynDsGainRC"] = f"{dd['refcoco']['pairs']['ds_dynamic_g1 - ds_static']['diff_oIoU']:.2f}"
        m["DynDsGainRCP"] = f"{dd['refcoco+']['pairs']['ds_dynamic_g1 - ds_static']['diff_oIoU']:.2f}"
        m["DynDsGainRCG"] = f"{dd['refcocog']['pairs']['ds_dynamic_g1 - ds_static']['diff_oIoU']:.2f}"
        m["TcfOverDynDsRCP"] = f"{dd['refcoco+']['pairs']['tcf_g2 - ds_dynamic_g1']['diff_oIoU']:.2f}"
        m["TcfOverLinRCP"] = f"{dd['refcoco+']['pairs']['tcf_g2 - linpool_g2']['diff_oIoU']:.2f}"
        m["TcfOverLinRC"] = f"{dd['refcoco']['pairs']['tcf_g2 - linpool_g2']['diff_oIoU']:.2f}"
    # ---- instance-level error anatomy, test-split dynamic pooling, disjoint transfer, 3-seed verifier
    if (A / "hyp_wrong_target_anatomy_refcoco_val.json").exists():
        an = J("hyp_wrong_target_anatomy_refcoco_val")["subtypes"]
        nt = an["non_target_total"]; spm = an["same_object_poor_mask"]; al = an["all_low_iou"]
        oi = an["confirmed_other_instance_iou05"]; cwo = an["confirmed_wrong_object"]
        m["LowIoUN"] = f"{al['n']:,}"; m["LowIoUPct"] = f"{al['share_of_all_%']:.1f}"; m["LowIoUErrPct"] = f"{al['share_of_total_error_mass_%']:.1f}"
        m["NonTgtN"] = f"{nt['n']:,}"; m["NonTgtPctAll"] = f"{nt['share_of_all_%']:.1f}"
        m["NonTgtPctLow"] = f"{nt['share_of_low_iou_%']:.1f}"; m["NonTgtErrPct"] = f"{nt['share_of_total_error_mass_%']:.1f}"
        m["NonTgtAvgRep"] = str(nt["pixavg_repairs"]); m["NonTgtTcfRep"] = str(nt["tcf_repairs"])
        m["NonTgtExtraRep"] = str(nt["tcf_repairs"] - nt["pixavg_repairs"])
        m["NonTgtDiffO"] = f"{nt['tcf_minus_pixavg']['diff_oIoU']:.2f}"
        m["NonTgtDiffOLo"] = nb(nt["tcf_minus_pixavg"]["ci95"][0]); m["NonTgtDiffOHi"] = nb(nt["tcf_minus_pixavg"]["ci95"][1])
        m["NonTgtDiffM"] = f"{nt['tcf_minus_pixavg']['diff_mIoU']:.2f}"
        m["NonTgtDiffMLo"] = nb(nt["tcf_minus_pixavg"]["ci95_mIoU"][0]); m["NonTgtDiffMHi"] = nb(nt["tcf_minus_pixavg"]["ci95_mIoU"][1])
        m["OtherInstN"] = f"{oi['n']:,}"; m["OtherInstPctLow"] = f"{oi['share_of_low_iou_%']:.1f}"; m["OtherInstErrPct"] = f"{oi['share_of_total_error_mass_%']:.1f}"
        m["OtherSameCatN"] = f"{an['other_instance_same_cat']['n']:,}"; m["OtherDiffCatN"] = f"{an['other_instance_diff_cat']['n']:,}"
        m["ConfWrongN"] = f"{cwo['n']:,}"; m["ConfWrongPctLow"] = f"{cwo['share_of_low_iou_%']:.1f}"; m["ConfWrongErrPct"] = f"{cwo['share_of_total_error_mass_%']:.1f}"
        m["DisjointWrongN"] = f"{an['wrong_other_disjoint']['n']:,}"; m["UnannBgN"] = f"{an['unannotated_background']['n']:,}"
        m["EmptyN"] = str(an["empty_mask"]["n"]); m["EmptyPctLow"] = f"{an['empty_mask']['share_of_low_iou_%']:.1f}"
        m["SameObjPoorN"] = f"{spm['n']:,}"; m["SameObjPoorPctAll"] = f"{spm['share_of_all_%']:.1f}"
        m["SameObjPoorPctLow"] = f"{spm['share_of_low_iou_%']:.1f}"; m["SameObjPoorErrPct"] = f"{spm['share_of_total_error_mass_%']:.1f}"
        m["SameObjAvgRep"] = str(spm["pixavg_repairs"]); m["SameObjTcfRep"] = str(spm["tcf_repairs"])
        m["SameObjExtraRep"] = str(spm["tcf_repairs"] - spm["pixavg_repairs"])
        m["SameObjDiffO"] = f"{spm['tcf_minus_pixavg']['diff_oIoU']:.2f}"
        m["SameObjDiffOLo"] = nb(spm["tcf_minus_pixavg"]["ci95"][0]); m["SameObjDiffOHi"] = nb(spm["tcf_minus_pixavg"]["ci95"][1])
        m["SameObjMergedN"] = str(an["merged_spillover"]["n"]); m["SameObjPartialN"] = str(an["partial_correct_object"]["n"])
        m["AllLowExtraRep"] = str(al["tcf_repairs"] - al["pixavg_repairs"])
        m["RightTgtPct"] = f"{an['right_target']['share_of_all_%']:.1f}"
        m["RightTgtErrPct"] = f"{an['right_target']['share_of_total_error_mass_%']:.1f}"
    if (A / "hyp_dynamic_ds_test.json").exists():
        dt = J("hyp_dynamic_ds_test")
        pp = dt["pooled_4splits"]["pairs"]; gp = dt["splits"]["refcocog test"]["pairs"]
        m["TestDynDsStaticDiffO"] = f"{pp['ds_dynamic_g1 - ds_static']['diff_oIoU']:.2f}"
        m["TestDynDsStaticLo"] = nb(pp["ds_dynamic_g1 - ds_static"]["ci95"][0]); m["TestDynDsStaticHi"] = nb(pp["ds_dynamic_g1 - ds_static"]["ci95"][1])
        m["TestDynDsStaticDiffM"] = f"{pp['ds_dynamic_g1 - ds_static']['diff_mIoU']:.2f}"
        m["TestDynDsAvgDiffO"] = f"{pp['ds_dynamic_g1 - mean_logit_cal']['diff_oIoU']:.2f}"
        m["TestDynDsAvgLo"] = nb(pp["ds_dynamic_g1 - mean_logit_cal"]["ci95"][0]); m["TestDynDsAvgHi"] = nb(pp["ds_dynamic_g1 - mean_logit_cal"]["ci95"][1])
        m["TestDynDsAvgDiffM"] = f"{pp['ds_dynamic_g1 - mean_logit_cal']['diff_mIoU']:.2f}"
        m["TestDynDsTwoAvgDiffO"] = f"{pp['ds_dynamic_g2 - mean_logit_cal']['diff_oIoU']:.2f}"
        m["TestDynDsTwoAvgDiffM"] = f"{pp['ds_dynamic_g2 - mean_logit_cal']['diff_mIoU']:.2f}"
        m["TestLinAvgDiffO"] = f"{pp['linpool_g2 - mean_logit_cal']['diff_oIoU']:.2f}"
        m["TestLinAvgLo"] = nb(pp["linpool_g2 - mean_logit_cal"]["ci95"][0]); m["TestLinAvgHi"] = nb(pp["linpool_g2 - mean_logit_cal"]["ci95"][1])
        m["TestLinAvgDiffM"] = f"{pp['linpool_g2 - mean_logit_cal']['diff_mIoU']:.2f}"
        m["TestTcfDynDsOneDiffO"] = f"{pp['tcf_g2 - ds_dynamic_g1']['diff_oIoU']:.2f}"
        m["TestTcfDynDsOneLo"] = nb(pp["tcf_g2 - ds_dynamic_g1"]["ci95"][0]); m["TestTcfDynDsOneHi"] = nb(pp["tcf_g2 - ds_dynamic_g1"]["ci95"][1])
        m["TestTcfDynDsOneDiffM"] = f"{pp['tcf_g2 - ds_dynamic_g1']['diff_mIoU']:.2f}"
        m["TestTcfDynDsTwoDiffO"] = f"{pp['tcf_g2 - ds_dynamic_g2']['diff_oIoU']:.2f}"
        m["TestTcfDynDsTwoLo"] = nb(pp["tcf_g2 - ds_dynamic_g2"]["ci95"][0]); m["TestTcfDynDsTwoHi"] = nb(pp["tcf_g2 - ds_dynamic_g2"]["ci95"][1])
        m["TestTcfDynDsTwoDiffM"] = f"{abs(pp['tcf_g2 - ds_dynamic_g2']['diff_mIoU']):.2f}"
        m["TestTcfLinDiffO"] = f"{pp['tcf_g2 - linpool_g2']['diff_oIoU']:.2f}"
        m["TestTcfLinLo"] = nb(pp["tcf_g2 - linpool_g2"]["ci95"][0]); m["TestTcfLinHi"] = nb(pp["tcf_g2 - linpool_g2"]["ci95"][1])
        m["TestTcfLinDiffM"] = f"{abs(pp['tcf_g2 - linpool_g2']['diff_mIoU']):.2f}"
        m["TestGDynDsStaticDiffO"] = f"{gp['ds_dynamic_g1 - ds_static']['diff_oIoU']:.2f}"
        m["TestGDynDsAvgDiffO"] = f"{gp['ds_dynamic_g1 - mean_logit_cal']['diff_oIoU']:.2f}"
        m["TestGTcfDynDsOneDiffO"] = sg(gp["tcf_g2 - ds_dynamic_g1"]["diff_oIoU"])
        m["TestGTcfLinDiffO"] = sg(gp["tcf_g2 - linpool_g2"]["diff_oIoU"])
    xf_path = A / "hyp_transfer_disjoint_val.json"
    if not xf_path.exists() or not all(k in json.load(open(xf_path)) for k in ("refcoco", "refcoco+", "refcocog")):
        xf_path = A / "hyp_transfer_val.json"
    if xf_path.exists():
        xf = json.load(open(xf_path))
        if "val_overlap" in xf:
            vo = xf["val_overlap"]
            m["ValOvImgRCvsRCP"] = f"{vo['refcoco_vs_refcoco+']['shared_images']:,}"
            m["ValOvAnnRCvsRCP"] = f"{vo['refcoco_vs_refcoco+']['shared_anns']:,}"
            m["ValNAnnRC"] = f"{vo['refcoco_vs_refcoco+']['n_anns_a']:,}"
            m["ValNAnnRCP"] = f"{vo['refcoco_vs_refcoco+']['n_anns_b']:,}"
            m["ValOvImgRCvsRCG"] = f"{vo['refcoco_vs_refcocog']['shared_images']:,}"
            m["ValOvAnnRCvsRCG"] = f"{vo['refcoco_vs_refcocog']['shared_anns']:,}"
        m["XferRCPtoRC"] = f2(xf["refcoco"]["transfers"]["xfer_from_rcp"]["oIoU"])
        m["XferRCPtoRCDrop"] = f"{abs(xf['refcoco']['transfers']['xfer_from_rcp']['minus_indomain']['diff_oIoU']):.2f}"
        m["XferRCtoRCP"] = f2(xf["refcoco+"]["transfers"]["xfer_from_rc"]["oIoU"])
        m["XferRCtoRCPDrop"] = f"{abs(xf['refcoco+']['transfers']['xfer_from_rc']['minus_indomain']['diff_oIoU']):.2f}"
        m["XferRCPtoRCG"] = f2(xf["refcocog"]["transfers"]["xfer_from_rcp2"]["oIoU"])
        m["XferRCtoRCG"] = f2(xf["refcocog"]["transfers"]["xfer_from_rc2"]["oIoU"])
        all_xf_gains = [t["minus_pixavg"]["diff_oIoU"] for ds_ in ("refcoco", "refcoco+", "refcocog") for t in xf[ds_]["transfers"].values()]
        m["XferMinGain"] = f"{min(all_xf_gains):.2f}"
        m["XferMaxGain"] = f"{max(all_xf_gains):.2f}"
    if (A / "hyp_verifier_seeds_refcoco_val.json").exists():
        vs = J("hyp_verifier_seeds_refcoco_val")["summary"]
        m["SeedVerAccMean"] = f"{vs['ver_val_acc_%']['mean']:.2f}"; m["SeedVerAccSD"] = f"{vs['ver_val_acc_%']['sd']:.2f}"
        m["SeedAucAllMean"] = f"{vs['auroc_all']['mean']:.3f}"; m["SeedAucAllSD"] = f"{vs['auroc_all']['sd']:.3f}"
        m["SeedAucMixMean"] = f"{vs['auroc_mixed']['mean']:.3f}"; m["SeedAucMixSD"] = f"{vs['auroc_mixed']['sd']:.3f}"
        m["SeedAucBoxMean"] = f"{vs['auroc_box_disagree']['mean']:.3f}"; m["SeedAucBoxSD"] = f"{vs['auroc_box_disagree']['sd']:.3f}"
        m["SeedEceMean"] = f"{vs['ece']['mean']:.3f}"; m["SeedEceSD"] = f"{vs['ece']['sd']:.3f}"
        m["SeedTcfOMean"] = f"{vs['tcf_oIoU']['mean']:.2f}"; m["SeedTcfOSD"] = f"{vs['tcf_oIoU']['sd']:.2f}"
        m["SeedTcfMMean"] = f"{vs['tcf_mIoU']['mean']:.2f}"; m["SeedTcfMSD"] = f"{vs['tcf_mIoU']['sd']:.2f}"
        m["SeedVsAvgOMean"] = f"{vs['gain_vs_pixavg_oIoU']['mean']:.2f}"; m["SeedVsAvgOSD"] = f"{vs['gain_vs_pixavg_oIoU']['sd']:.2f}"
        m["SeedVsAvgMMean"] = f"{vs['gain_vs_pixavg_mIoU']['mean']:.2f}"; m["SeedVsAvgMSD"] = f"{vs['gain_vs_pixavg_mIoU']['sd']:.2f}"
        m["SeedVsNoVerOMean"] = f"{vs['gain_vs_nover_oIoU']['mean']:.2f}"; m["SeedVsNoVerOSD"] = f"{vs['gain_vs_nover_oIoU']['sd']:.2f}"
        m["SeedVsNoVerMMean"] = f"{vs['gain_vs_nover_mIoU']['mean']:.2f}"; m["SeedVsNoVerMSD"] = f"{vs['gain_vs_nover_mIoU']['sd']:.2f}"
        m["SeedVsDynDsOMean"] = sg(vs['gain_vs_ds_g1_oIoU']['mean']); m["SeedVsDynDsOSD"] = f"{vs['gain_vs_ds_g1_oIoU']['sd']:.2f}"
        m["SeedVsLinOMean"] = sg(vs['gain_vs_lin_g2_oIoU']['mean']); m["SeedVsLinOSD"] = f"{vs['gain_vs_lin_g2_oIoU']['sd']:.2f}"
    if (A / "hyp_cascade_val.json").exists():
        ca = J("hyp_cascade_val")
        # index 5 = 25% call rate, index 8 = 50% call rate
        rc_r25 = ca["refcoco"]["from_refined"][5]; rc_r50 = ca["refcoco"]["from_refined"][8]
        rc_h25 = ca["refcoco"]["from_host"][5]
        rcp_r25 = ca["refcoco+"]["from_refined"][5]; rcp_h25 = ca["refcoco+"]["from_host"][5]
        m["CascRefQuarterRC"] = f2(rc_r25["oIoU"]); m["CascRefQuarterGF"] = f"{rc_r25['gflops']:.0f}"
        m["CascRefHalfRC"] = f2(rc_r50["oIoU"]); m["CascRefHalfGF"] = f"{rc_r50['gflops']:.0f}"
        m["CascHostQuarterRC"] = f2(rc_h25["oIoU"]); m["CascHostQuarterGF"] = f"{rc_h25['gflops']:.0f}"
        m["CascHostQuarterRatio"] = f"{rc_h25['ratio_host']:.2f}"
        m["CascRefQuarterRCP"] = f2(rcp_r25["oIoU"]); m["CascHostQuarterRCP"] = f2(rcp_h25["oIoU"])
        m["CascRefQuarterRCPm"] = f2(rcp_r25["mIoU"])
        m["CascRefSavePct"] = f"{100 * (1 - rc_r25['gflops'] / avg):.0f}"
        m["CascHalfSavePct"] = f"{100 * (1 - rc_r50['gflops'] / avg):.0f}"
    if (A / "fusion_latency.json").exists():
        lf = J("fusion_latency")
        lt = lf["components"]; tot = lf["totals_median_ms"]
        m["CpuFuseMs"] = f"{lt['cpu_arbiter_and_fusion']['median_ms']:.1f}"
        m["LatHostMs"] = f"{lt['host_round1_448']['median_ms']:.1f}"
        m["LatRefMs"] = f"{lt['host_refined_448']['median_ms']:.1f}"
        m["LatLavtMs"] = f"{lt['expert_lavt_480']['median_ms']:.1f}"
        m["LatVerMs"] = f"{lt['verifier_3cand_full']['median_ms']:.1f}"
        m["LatVerCachedMs"] = f"{lt['verifier_3cand_cached_trunk']['median_ms']:.1f}"
        m["LatAvgSeqMs"] = f"{tot['pixavg_3src_sequential']:.1f}"
        m["LatTcfSeqMs"] = f"{tot['tcf_3src_sequential']:.1f}"
        m["LatTcfParMs"] = f"{tot['tcf_3src_parallel_models']:.1f}"
        m["LatOverAvgPct"] = f"{tot['tcf_over_avg_seq_pct']:.1f}"
        m["LatOverHostSeq"] = f"{tot['tcf_over_host_seq_ratio']:.1f}"
        m["LatOverHostPar"] = f"{tot['tcf_over_host_par_ratio']:.1f}"
        tot_vram = (lt["host_refined_448"]["peak_vram_mb"] + lt["host_round1_448"]["peak_vram_mb"]
                    + lt["expert_lavt_480"]["peak_vram_mb"] + lt["verifier_3cand_full"]["peak_vram_mb"]) / 1024.0
        m["TotalVramGB"] = f"{tot_vram:.1f}"
    if (A / "detris_res_eval.json").exists():
        dr = J("detris_res_eval")["results"]
        m["HiResMaxGain"] = f"{max(v['oIoU'] for v in dr.values()) - dr['448']['oIoU']:.2f}"
        m["HiResBestOIoU"] = f2(dr["588"]["oIoU"])
    hires_ctrl = ROOT / "experiments" / "fusion_if" / "results_detris" / "DETRIS_hires602_ctrl_s7.json"
    
    if hires_ctrl.exists():
        hc = json.load(open(hires_ctrl))["evals"]["featzoom"]["final"]["oiou"] * 100
        m["HiResCtrlOIoU"] = f2(hc)
        m["HiResCtrlGF"] = f"{da['gflops_per_query']['featzoom:602:448']:.0f}"
    m["SizeSmallAvgP"] = f2(sz["pixavg"]["small"]["P@0.5"])
    m["SizeSmallTCFP"] = f2(sz["tcf"]["small"]["P@0.5"])
    m["SizeSmallUShare"] = f"{sz['tcf']['small']['share_of_U_%']:.1f}"
    # ---- Mechanism diagnostics: unified 8-bit counts, bottleneck/oracle, C_g attribution, identity-vs-shape, semantic swap
    if (A / "hyp_bottleneck_refcoco_val.json").exists():
        bn = J("hyp_bottleneck_refcoco_val")
        uc = bn["unified_8bit_counts"]; oc = bn["oracle_controls"]; bp = bn["bottleneck"]["fused_pool"]
        af = bp["all_tcf_failures"]; ur = bp["unrecovered_R"]
        # Unify 8-bit host baseline & repair counts with Table 1 & Table 4
        m["HostVal"] = f"{uc['host_oIoU_8bit']:.2f}"
        m["HostWrongPct"] = f"{uc['host_low_iou_pct']:.1f}"
        m["FixHost"] = str(uc["tcf_g2_repairs_vs_host"])
        m["BreakHost"] = str(uc["tcf_g2_breaks_vs_host"])
        m["FixAvg"] = str(uc["tcf_g2_repairs_vs_avg"])
        m["BreakAvg"] = str(uc["tcf_g2_breaks_vs_avg"])
        m["ValTCFTwo"] = f2(oc["tcf_g2"]["oIoU"]); m["ValTCFmTwo"] = f2(oc["tcf_g2"]["mIoU"])
        m["ValTcfTwoDelta"] = f"{oc['tcf_g2']['oIoU'] - oc['calibrated_mean']['oIoU']:.2f}"
        m["OracleSingleFused"] = f2(oc["single_source_best_fused_pool"]["oIoU"])
        m["OraclePoolOIoU"] = f2(oc["oracle_reliability_pool_fused"]["oIoU"])
        m["OraclePoolMIoU"] = f2(oc["oracle_reliability_pool_fused"]["mIoU"])
        m["OraclePoolP"] = f2(oc["oracle_reliability_pool_fused"]["P@0.5"])
        m["AvgFailN"] = f"{bp['n_avg_fail']:,}"; m["SupplyFailInAvgN"] = str(bp["n_supply_fail_in_avg_fail"])
        m["RecovN"] = str(bp["n_recoverable_R"]); m["TcfRecovN"] = str(bp["tcf_recovered_in_R"])
        m["TcfRecovPct"] = f"{bp['tcf_recovery_rate_%']:.1f}"
        m["OracleRecovN"] = str(bp["oracle_pool_recovered_in_R"])
        m["OracleRecovPct"] = f"{bp['oracle_pool_recovery_rate_%']:.1f}"
        m["TcfBreakAvgPct"] = f"{bp['tcf_break_rate_%']:.2f}"
        m["FailAllN"] = str(af["total"])
        m["FailSupplyN"] = str(af["supply_n"]); m["FailSupplyPct"] = f"{af['supply_%']:.1f}"
        m["FailArbN"] = str(af["arbiter_n"]); m["FailArbPct"] = f"{af['arbiter_%']:.1f}"
        m["FailPoolN"] = str(af["pooling_n"]); m["FailPoolPct"] = f"{af['pooling_%']:.1f}"
        m["UnrecN"] = str(ur["total"])
        m["UnrecArbN"] = str(ur["arbiter_n"]); m["UnrecArbPct"] = f"{ur['arbiter_%']:.1f}"
        m["UnrecPoolN"] = str(ur["pooling_n"]); m["UnrecPoolPct"] = f"{ur['pooling_%']:.1f}"
        m["SoftRescueN"] = str(bp["soft_pooling_rescues_arbiter_error_n"])
        m["MarginPoolLoss"] = f"{bp['median_margin_pooling_loss']:.3f}"
        m["MarginRecov"] = f"{bp['median_margin_recovered']:.3f}"
        # C_g attribution (Table 10 conflict patterns + bidirectional breakdown)
        cgp = bn["cg_attribution"]["tcf_g2_by_pattern"]["groups"]
        conf_co_pct = sum(cgp[k]["C_oIoU_share_%"] for k in ("host_with_one", "experts_vs_host", "all_differ"))
        conf_cm_pct = sum(cgp[k]["C_mIoU_share_%"] for k in ("host_with_one", "experts_vs_host", "all_differ"))
        m["CgConflictOPct"] = f"{conf_co_pct:.1f}"; m["CgConflictMPct"] = f"{conf_cm_pct:.1f}"
        m["CgAgreeOPct"] = f"{cgp['all_agree']['C_oIoU_share_%']:.1f}"
        m["CgAllDiffOPct"] = f"{cgp['all_differ']['C_oIoU_share_%']:.1f}"
        m["CgAllDiffGain"] = f"{cgp['all_differ']['sub_diff_oIoU']:.2f}"
        cgb = bn["cg_attribution"]["tcf_g2_by_bidirectional"]["groups"]
        m["CgProtOPct"] = f"{cgb['host_right_conflict']['C_oIoU_share_%']:.1f}"
        m["CgProtMPct"] = f"{cgb['host_right_conflict']['C_mIoU_share_%']:.1f}"
        m["CgProtSubDiff"] = f"{cgb['host_right_conflict']['sub_diff_oIoU']:.2f}"
        m["CgRepMPct"] = f"{cgb['host_wrong_conflict']['C_mIoU_share_%']:.1f}"
        m["CgRepSubDiff"] = f"{cgb['host_wrong_conflict']['sub_diff_oIoU']:.2f}"
        cga = bn["cg_attribution"]["tcf_g2_by_avg_outcome"]["groups"]
        m["CgAvgWrongOPct"] = f"{cga['avg_wrong']['C_oIoU_share_%']:.1f}"
        m["CgAvgWrongMPct"] = f"{cga['avg_wrong']['C_mIoU_share_%']:.1f}"
        # Mixed-outcome expression-level top-target accuracy
        ttc = bn["top_target_conflict"]["variants"]
        m["TopMixNoVer"] = f"{ttc['nover']['mixed_outcome_%']:.1f}"
        m["TopMixFull"] = f"{ttc['full']['mixed_outcome_%']:.1f}"
        m["TopMixBoxNoVer"] = f"{ttc['nover']['mixed_and_box_disagree_%']:.1f}"
        m["TopMixBoxFull"] = f"{ttc['full']['mixed_and_box_disagree_%']:.1f}"
        # Identity vs shape AUROC
        ids = bn["identity_vs_shape_diagnostic"]["variants"]
        m["AucIdConf"] = f"{ids['confonly']['auroc_target_identity']:.3f}"; m["AucShConf"] = f"{ids['confonly']['auroc_within_right_shape']:.3f}"
        m["AucIdAgree"] = f"{ids['agreeonly']['auroc_target_identity']:.3f}"; m["AucShAgree"] = f"{ids['agreeonly']['auroc_within_right_shape']:.3f}"
        m["AucIdVer"] = f"{ids['veronly']['auroc_target_identity']:.3f}"; m["AucShVer"] = f"{ids['veronly']['auroc_within_right_shape']:.3f}"
        m["AucIdNoVer"] = f"{ids['nover']['auroc_target_identity']:.3f}"; m["AucShNoVer"] = f"{ids['nover']['auroc_within_right_shape']:.3f}"
        m["AucIdFull"] = f"{ids['full']['auroc_target_identity']:.3f}"; m["AucShFull"] = f"{ids['full']['auroc_within_right_shape']:.3f}"
    if (A / "hyp_semantic_swap_refcoco_val.json").exists():
        sw = J("hyp_semantic_swap_refcoco_val")
        sa = sw["protocol_A_natural_conflict"]["all"]; sb = sw["protocol_B_symmetric_pairs"]
        m["SwapNatN"] = f"{sa['n']:,}"; m["SwapNatImg"] = f"{sa['n_images']:,}"
        m["SwapNatVerPair"] = f"{sa['ver_paired_switch_%']:.1f}"
        m["SwapNatVerB"] = f"{sa['ver_B_acc_%']:.1f}"
        m["SwapNatArbPair"] = f"{sa['arb_paired_switch_%']:.1f}"
        m["SwapNatArbB"] = f"{sa['arb_B_acc_%']:.1f}"
        m["SwapNatMaskPair"] = f"{sa['mask_paired_switch_%']:.1f}"
        m["SwapNatMaskB"] = f"{sa['mask_B_ok_%']:.1f}"
        m["SwapNatWBefore"] = f"{sa['mean_wB_under_A']:.3f}"; m["SwapNatWAfter"] = f"{sa['mean_wB_under_B']:.3f}"
        m["SwapNatDw"] = f"{sa['mean_dwB']:.3f}"
        m["SwapNatDwLo"] = f"{sa['dwB_ci95'][0]:.3f}"; m["SwapNatDwHi"] = f"{sa['dwB_ci95'][1]:.3f}"
        m["SwapNatMargin"] = f"{sa['ver_margin_shift_mean']:.2f}"
        smaj = sw["protocol_A_natural_conflict"]["by_regime"]["majority_on_A"]
        m["SwapMajN"] = f"{smaj['n']:,}"
        m["SwapMajDw"] = f"{smaj['mean_dwB']:.3f}"
        m["SwapMajArbPair"] = f"{smaj['arb_paired_switch_%']:.1f}"
        m["SwapMajMaskPair"] = f"{smaj['mask_paired_switch_%']:.1f}"
        m["SwapSymN"] = f"{sb['n_pairs']:,}"; m["SwapSymImg"] = f"{sb['n_images']:,}"
        m["SwapSymSingle"] = f"{sb['single_dir_acc_%']:.1f}"
        m["SwapSymPair"] = f"{sb['paired_bidirectional_switch_%']:.1f}"
        m["SwapSymDw"] = f"{sb['mean_dw_new_target']:.3f}"
        m["SwapSymDwLo"] = f"{sb['dw_ci95'][0]:.3f}"; m["SwapSymDwHi"] = f"{sb['dw_ci95'][1]:.3f}"
        m["SwapSymMargin"] = f"{sb['mean_correct_margin']:.2f}"
    fps_ctrl = A / "hyp_noref_prec_test.json"
    
    if fps_ctrl.exists():
        ps = json.load(open(fps_ctrl))
        nr = ps["minimal_tcf_no_refinement_test"]
        nrp = nr["pooled_4splits"]["pairs"]["tcf_noref - avg_noref"]
        m["NoRefPoolO"] = f"{nrp['diff_oIoU']:.2f}"; m["NoRefPoolOLo"] = f"{nrp['ci95'][0]:.2f}"; m["NoRefPoolOHi"] = f"{nrp['ci95'][1]:.2f}"
        m["NoRefPoolM"] = f"{nrp['diff_mIoU']:.2f}"; m["NoRefPoolMLo"] = f"{nrp['ci95_mIoU'][0]:.2f}"; m["NoRefPoolMHi"] = f"{nrp['ci95_mIoU'][1]:.2f}"
        nr_os = [nr["splits"][k]["pairs"]["tcf_noref - avg_noref"]["diff_oIoU"] for k in ("refcoco testA", "refcoco testB", "refcoco+ testA", "refcoco+ testB")]
        nr_hs = [nr["splits"][k]["pairs"]["tcf_noref - host"]["diff_oIoU"] for k in ("refcoco testA", "refcoco testB", "refcoco+ testA", "refcoco+ testB", "refcocog test")]
        m["NoRefMinO"] = f"{min(nr_os):.2f}"; m["NoRefMaxO"] = f"{max(nr_os):.2f}"
        m["NoRefHostMin"] = f"{min(nr_hs):.2f}"; m["NoRefHostMax"] = f"{max(nr_hs):.2f}"
        nrg = nr["splits"]["refcocog test"]["pairs"]["tcf_noref - avg_noref"]
        m["NoRefGO"] = f"{nrg['diff_oIoU']:.2f}"; m["NoRefGM"] = f"{nrg['diff_mIoU']:.2f}"
        prp = ps["test_multi_threshold_precision"]["pooled_4splits"]
        prpa = prp["pairs"]["tcf_ref - avg_ref"]
        m["PrecPoolPFive"] = f"{prpa['diff_P@0.5']:.2f}"; m["PrecPoolPSeven"] = f"{prpa['diff_P@0.7']:.2f}"; m["PrecPoolPNine"] = f"{prpa['diff_P@0.9']:.2f}"
        m["PrecTcfPFive"] = f"{prp['results']['tcf_ref']['P@0.5']:.2f}"; m["PrecTcfPSeven"] = f"{prp['results']['tcf_ref']['P@0.7']:.2f}"; m["PrecTcfPNine"] = f"{prp['results']['tcf_ref']['P@0.9']:.2f}"
        m["PrecAvgPFive"] = f"{prp['results']['avg_ref']['P@0.5']:.2f}"; m["PrecAvgPSeven"] = f"{prp['results']['avg_ref']['P@0.7']:.2f}"; m["PrecAvgPNine"] = f"{prp['results']['avg_ref']['P@0.9']:.2f}"
        m["PrecRefPNine"] = f"{prp['results']['refined']['P@0.9']:.2f}"; m["PrecHostPNine"] = f"{prp['results']['host']['P@0.9']:.2f}"
        tau = ps["arbiter_supervision_threshold_val"]
        m["TauThreeO"] = f"{tau['tau_0.3']['tcf_g2']['oIoU']:.2f}"; m["TauFiveO"] = f"{tau['tau_0.5']['tcf_g2']['oIoU']:.2f}"; m["TauSevenO"] = f"{tau['tau_0.7']['tcf_g2']['oIoU']:.2f}"
        m["TauThreeBox"] = f"{tau['tau_0.3']['auroc_iou05_box_dis']:.3f}"; m["TauFiveBox"] = f"{tau['tau_0.5']['auroc_iou05_box_dis']:.3f}"; m["TauSevenBox"] = f"{tau['tau_0.7']['auroc_iou05_box_dis']:.3f}"
        des = ps["des_knn_clip_baseline_val"]
        bk = des["best_k"]; db = des["k_sweep"][f"k{bk}"]; dg = des["tcf_minus_best_des"]
        m["DesBestK"] = str(bk)
        m["DesAucAll"] = f"{db['auroc_all']:.3f}"; m["DesAucMix"] = f"{db['auroc_mixed']:.3f}"; m["DesAucBox"] = f"{db['auroc_box_dis']:.3f}"
        m["DesTopMix"] = f"{db['top1_mixed_%']:.1f}"
        m["DesHardO"] = f"{db['des_hard_dcs']['oIoU']:.2f}"
        m["DesLogitO"] = f"{db['des_logit_g2']['oIoU']:.2f}"; m["DesLogitM"] = f"{db['des_logit_g2']['mIoU']:.2f}"
        m["DesGapO"] = f"{dg['diff_oIoU']:.2f}"; m["DesGapOLo"] = f"{dg['ci95'][0]:.2f}"; m["DesGapOHi"] = f"{dg['ci95'][1]:.2f}"
        m["DesGapM"] = f"{dg['diff_mIoU']:.2f}"
        vg = ps["verifier_gt_vs_pred_and_cross_corpus"]
        vin = vg["indomain_refcoco_s7"]; vx = vg["cross_corpus_refcoco+_s7_on_refcoco"]
        m["VerGapN"] = f"{vin['n_queries']:,}"; m["VerGapImg"] = f"{vin['n_images']:,}"
        m["VerGtTop"] = f"{vin['gt_masks_top1_%']:.2f}"; m["VerPredTop"] = f"{vin['pred_masks_top1_%']:.2f}"
        m["VerDropPP"] = f"{vin['top1_drop_gt_to_pred_pp']:.2f}"
        m["VerGtMargin"] = f"{vin['gt_masks_mean_margin']:.2f}"; m["VerPredMargin"] = f"{vin['pred_masks_mean_margin']:.2f}"
        m["VerXferGtTop"] = f"{vx['gt_masks_top1_%']:.2f}"; m["VerXferPredTop"] = f"{vx['pred_masks_top1_%']:.2f}"
        ca = vx["conflict_arbiter_top1_%"]
        m["VerXferArbNoVer"] = f"{ca['nover']:.1f}"; m["VerXferArbBoth"] = f"{ca['xfer_full_both']:.1f}"
        m["VerXferArbOnly"] = f"{ca['xfer_arb_only']:.1f}"; m["VerXferArbIn"] = f"{ca['indomain_full']:.1f}"
    m.update(repro_macros())
    lines = [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in m.items()]
    return "% Quantitative result macros for the manuscript.\n" + "\n".join(lines) + "\n"


def main():
    OUT_T.mkdir(exist_ok=True); OUT_D.mkdir(exist_ok=True)
    wt = lambda p, s: p.write_text(s, encoding="utf-8", newline="\n")
    wt(OUT_T / "results_test.tex", results_table("test"))
    wt(OUT_T / "results_val.tex", results_table("val"))
    wt(OUT_T / "bootstrap_test.tex", bootstrap_table())
    wt(OUT_T / "ablation.tex", ablation_table())
    wt(OUT_T / "patterns.tex", pattern_table())
    wt(OUT_T / "compute.tex", compute_table())
    wt(OUT_T / "verdict.tex", verdict_table())
    for name, fn in (("error_anatomy", error_anatomy_table), ("rules_pooled", rules_pooled_table), ("reliability", reliability_table),
                     ("arbiter_weights", arbiter_weights_table), ("dynamic_ds", dynamic_ds_table), ("dynamic_ds_test", dynamic_ds_test_table),
                     ("transfer", transfer_table), ("robustness", robustness_table), ("size", size_table), ("sota", sota_table),
                     ("verifier_seeds", verifier_seeds_table), ("bottleneck", bottleneck_table), ("semantic_swap", semantic_swap_table),
                     ("noref_prec_test", noref_prec_test_table)):
        t = fn()
        if t:
            wt(OUT_T / f"{name}.tex", t)
    sensitivity_data()
    wt(OUT_T / "numbers.tex", numbers_tex())
    wt(OUT_T / "qual_rows.tex", qual_rows())
    gamma_data()
    print("tables:", sorted(p.name for p in OUT_T.iterdir())); print("data:", sorted(p.name for p in OUT_D.iterdir()))


if __name__ == "__main__":
    main()
