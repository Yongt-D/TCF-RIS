"""
Wall-clock inference latency and peak GPU memory benchmark for TCF components (batch size 1).
Measures each component individually (loading and freeing one model at a time to stay within low
free-VRAM budgets) on real RefCOCO val images and expressions, matching the exact inference paths
of eval_detris_refiner.py, lavt_boxes.py, verifier.py, and hyp_pixel.py:
  1. Host DETRIS-L round 1 (448 px, bf16 autocast)
  2. Host + refinement (two rounds, 448 px global + 448 px crop + RefinerBlock, bf16 autocast)
  3. Expert: LAVT (480 px, Swin-B + BERT, fp32)
  4. Mask-conditioned verifier (CLIP ViT-B/16, 336 px, fp16 autocast: trunk + 3 or 2 candidates + text)
  5. CPU arbiter + reliability-weighted pixel fusion (Eq. 4) on original-resolution RefCOCO val maps

Writes experiments/fusion_if/analysis/fusion_latency.json.
"""
from __future__ import annotations
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(os.environ["TCF_REPO_ROOT"]) if os.environ.get("TCF_REPO_ROOT") else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if import lavt_common as LC
from experiments.fusion_if.detris_eval import Refs, ROOT as DATA_ROOT
from experiments.fusion_if.detris_refiner import DetrisRefiner, Rounds
from experiments.fusion_if.train_detris_refiner import build_model, bn_eval
from experiments.fusion_if import verifier as V
from experiments.fusion_if.hyp_pixel import logit_cal
from experiments import provenance


def time_gpu(fn, n_warm=10, n_run=100):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i in range(n_warm):
            fn(i)
        torch.cuda.synchronize()
        times = []
        for i in range(n_run):
            t0 = time.perf_counter()
            fn(i)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    arr = np.array(times)
    return {
        "min_ms": float(arr.min()),
        "p25_ms": float(np.percentile(arr, 25)),
        "median_ms": float(np.median(arr)),
        "p75_ms": float(np.percentile(arr, 75)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p90_ms": float(np.percentile(arr, 90)),
        "peak_vram_mb": float(peak_mb),
        "n_run": n_run,
    }


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-warm", type=int, default=10)
    ap.add_argument("--n-run", type=int, default=100)
    ap.add_argument("--n-cpu", type=int, default=200)
    ap.add_argument("--maps-root", default=str(Path(os.environ.get("TCF_MAPS_DIR", str(Path.home() / "tcf_maps"))) / "refcoco_val"))
    ap.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("TCF_CACHE_DIR", str(Path.home() / "tcf_cache")), "ckpt"))
    ap.add_argument("--ver-ckpt", default=os.path.join(os.environ.get("TCF_CACHE_DIR", str(Path.home() / "tcf_cache")), "verifier", "verifier_refcoco_s7.pt"))
    ap.add_argument("--out", default="")
    ap.add_argument("--gpu-margin-gb", type=float, default=0.8)
    args = ap.parse_args()

    dev = torch.device("cuda")
    free_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
    print(f"GPU: {torch.cuda.get_device_name(0)}, free VRAM at start: {free_gb:.2f} GiB", flush=True)
    if free_gb < 3.0:
        raise SystemExit(f"Need >= 3.0 GiB free VRAM for safe sequential benchmarking; only {free_gb:.2f} GiB free")
    DC.gpu_guard(args.gpu_margin_gb, need_gb=2.2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    refs = Refs("refcoco", "val")
    # Load 20 real RefCOCO val images + first expression each
    samples = []
    for i in range(20):
        img_t, g, sents, _ = refs[i]
        r = refs.refs[i]; im = refs.img[r["image_id"]]
        samples.append({
            "ref_id": int(r["ref_id"]), "img_t": img_t, "H": im["height"], "W": im["width"],
            "sent": sents[0], "path": DATA_ROOT / "images" / "train2014" / im["file_name"],
        })

    out = {
        "batch": 1, "gpu": torch.cuda.get_device_name(0),
        "n_warm": args.n_warm, "n_run": args.n_run,
        "components": {}, "provenance": provenance.collect(),
    }

    # 1 & 2. DETRIS-L round 1 and Host + refinement (two rounds)
    print("Benchmarking DETRIS-L round 1 and Host + refinement...", flush=True)
    run_meta = json.load(open(REPO_ROOT / "experiments" / "fusion_if" / "results_detris" / "refiner_refcoco_s7.json"))
    a = run_meta["args"]
    detris, tokenize, cfg, _ = DC.load("refcoco", dev)
    detris.requires_grad_(False)
    R = Rounds(detris, a["global_size"], a["crop_size"], a["box_scale"], a["box_min"])
    model = build_model(detris, a).to(dev)
    model.load_state_dict(torch.load(Path(args.ckpt_dir) / "refiner_refcoco_s7.pt", map_location=dev))
    model.eval(); bn_eval(model)

    imgs_gpu = [s["img_t"].to(dev) for s in samples]
    words_gpu = [tokenize([s["sent"]]).to(dev) for s in samples]
    invs = [DC.letterbox_mat(s["H"], s["W"], 448)[1] for s in samples]

    def fn_r1(i):
        k = i % len(samples)
        fq, word, state, pad, p1, mats = R.round1([imgs_gpu[k]], words_gpu[k])
        _ = DC.warp_affine(p1[0], invs[k], (samples[k]["H"], samples[k]["W"]), 0.0)

    def fn_ref(i):
        k = i % len(samples)
        fq, word, state, pad, p1, mats = R.round1([imgs_gpu[k]], words_gpu[k])
        box = R.boxes(p1, "pred")
        fq_c = R.crops([imgs_gpu[k]], mats, box, words_gpu[k])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(fq, word, state, pad, fq_c, box)
        _ = DC.warp_affine(res["prob"][0], invs[k], (samples[k]["H"], samples[k]["W"]), 0.0)

    out["components"]["host_round1_448"] = time_gpu(fn_r1, args.n_warm, args.n_run)
    out["components"]["host_refined_448"] = time_gpu(fn_ref, args.n_warm, args.n_run)
    print(f"  DETRIS-L R1: {out['components']['host_round1_448']['median_ms']:.2f} ms, "
          f"peak {out['components']['host_round1_448']['peak_vram_mb']:.0f} MB", flush=True)
    print(f"  Host+Ref   : {out['components']['host_refined_448']['median_ms']:.2f} ms, "
          f"peak {out['components']['host_refined_448']['peak_vram_mb']:.0f} MB", flush=True)
    del model, R, detris, imgs_gpu, words_gpu
    cleanup()

    # 3. LAVT (480 px)
    print("Benchmarking LAVT (480 px)...", flush=True)
    lavt, bert, tok, _ = LC.load("refcoco", dev)
    mean_l = torch.tensor(LC.MEAN, device=dev).view(3, 1, 1)
    std_l = torch.tensor(LC.STD, device=dev).view(3, 1, 1)
    lavt_inputs = []
    for s in samples:
        x = F.interpolate(s["img_t"][None].float().to(dev) / 255.0, size=(480, 480), mode="bilinear", align_corners=False)[0]
        x = ((x - mean_l) / std_l)[None]
        ids, att = LC.encode_text(tok, [s["sent"]])
        lavt_inputs.append((x, ids.to(dev), att.to(dev), s["H"], s["W"]))

    def fn_lavt(i):
        x, ids, att, H, W = lavt_inputs[i % len(lavt_inputs)]
        o = LC.forward(lavt, bert, x, ids, att).float()
        d = o[:, 1] - o[:, 0]
        _ = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)

    out["components"]["expert_lavt_480"] = time_gpu(fn_lavt, args.n_warm, args.n_run)
    print(f"  LAVT 480   : {out['components']['expert_lavt_480']['median_ms']:.2f} ms, "
          f"peak {out['components']['expert_lavt_480']['peak_vram_mb']:.0f} MB", flush=True)
    del lavt, bert, lavt_inputs
    cleanup()

    # 4. Mask-conditioned verifier (CLIP ViT-B/16, 336 px, fp16 autocast)
    print("Benchmarking Verifier (336 px, 3 & 2 candidates)...", flush=True)
    import open_clip
    ck = torch.load(Path(args.ver_ckpt), map_location="cpu")
    S, T = ck["args"]["split_at"], ck["args"]["text_blocks"]
    clip = V.load_clip(dev)
    trunk = V.Trunk(clip.visual, S).to(dev).eval()
    head = V.Head(clip, S, T).to(dev).eval()
    head.load_state_dict(ck["head"])
    tokzr = open_clip.get_tokenizer("ViT-B-16")
    ver_inputs = []
    for s in samples:
        x = V.img_tensor(s["path"], s["H"], s["W"])[None].to(dev)
        t_ids = tokzr([s["sent"]]).to(dev)
        fr3 = torch.rand(3, V.G * V.G, device=dev)
        bx3 = torch.rand(3, 7, device=dev)
        ver_inputs.append((x, t_ids, fr3, bx3))

    def fn_ver(k_cand):
        def _f(i):
            x, t_ids, fr3, bx3 = ver_inputs[i % len(ver_inputs)]
            with torch.autocast("cuda", dtype=torch.float16):
                tok_ = trunk(x)
                f = head.image(tok_.expand(k_cand, -1, -1), fr3[:k_cand], bx3[:k_cand])
                t = head.text(clip, t_ids, T)
                _ = head.logit_scale.exp().clamp(max=100) * (f @ t.T)
        return _f

    def fn_ver_cached(k_cand):
        cached_tok = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _, _, _ in ver_inputs:
                cached_tok.append(trunk(x))
        def _f(i):
            _, t_ids, fr3, bx3 = ver_inputs[i % len(ver_inputs)]
            tok_ = cached_tok[i % len(ver_inputs)]
            with torch.autocast("cuda", dtype=torch.float16):
                f = head.image(tok_.expand(k_cand, -1, -1), fr3[:k_cand], bx3[:k_cand])
                t = head.text(clip, t_ids, T)
                _ = head.logit_scale.exp().clamp(max=100) * (f @ t.T)
        return _f

    out["components"]["verifier_3cand_full"] = time_gpu(fn_ver(3), args.n_warm, args.n_run)
    out["components"]["verifier_2cand_full"] = time_gpu(fn_ver(2), args.n_warm, args.n_run)
    out["components"]["verifier_3cand_cached_trunk"] = time_gpu(fn_ver_cached(3), args.n_warm, args.n_run)
    print(f"  Verifier 3c: {out['components']['verifier_3cand_full']['median_ms']:.2f} ms (cached trunk: "
          f"{out['components']['verifier_3cand_cached_trunk']['median_ms']:.2f} ms), "
          f"peak {out['components']['verifier_3cand_full']['peak_vram_mb']:.0f} MB", flush=True)
    del clip, trunk, head, ver_inputs
    cleanup()

    # 5. CPU arbiter + reliability-weighted pixel fusion on real RefCOCO val maps
    print("Benchmarking CPU arbiter + Eq. (4) pixel fusion...", flush=True)
    mroot = Path(args.maps_root)
    maps_loaded = []
    for n in range(min(args.n_cpu, len(refs))):
        rid = int(refs.refs[n]["ref_id"])
        q0 = np.load(mroot / "refiner/val/pred" / f"{rid}.npz")["final"][0]
        q1 = np.load(mroot / "lavt" / f"{rid}.npz")["p"][0]
        q2 = np.load(mroot / "xdetris_rcp" / f"{rid}.npz")["p"][0]
        maps_loaded.append((q0, q1, q2))
    w_arb = np.random.randn(12)
    x_arb = np.random.randn(3, 12)
    times_cpu = []
    for q0, q1, q2 in maps_loaded:
        t0 = time.perf_counter()
        z = x_arb @ w_arb
        pz = 1.0 / (1.0 + np.exp(-z))
        w = (pz ** 2); w /= w.sum()
        l0 = logit_cal(q0, 0.35); l1 = logit_cal(q1, 0.5); l2 = logit_cal(q2, 0.35)
        _ = (w[0] * l0 + w[1] * l1 + w[2] * l2) > 0
        times_cpu.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_cpu)
    out["components"]["cpu_arbiter_and_fusion"] = {
        "median_ms": float(np.median(arr)), "mean_ms": float(arr.mean()), "std_ms": float(arr.std()), "n_run": len(arr)
    }
    print(f"  CPU fusion : {out['components']['cpu_arbiter_and_fusion']['median_ms']:.2f} ms", flush=True)

    # Aggregates
    c = out["components"]
    r1 = c["host_round1_448"]["median_ms"]
    ref = c["host_refined_448"]["median_ms"]
    lav = c["expert_lavt_480"]["median_ms"]
    ver3 = c["verifier_3cand_full"]["median_ms"]
    ver2 = c["verifier_2cand_full"]["median_ms"]
    cpuf = c["cpu_arbiter_and_fusion"]["median_ms"]
    out["totals_median_ms"] = {
        "host_round1": r1,
        "host_refined": ref,
        "pixavg_3src_sequential": ref + r1 + lav + cpuf,
        "tcf_3src_sequential": ref + r1 + lav + ver3 + cpuf,
        "tcf_3src_parallel_models": max(ref, r1, lav) + ver3 + cpuf,
        "tcf_2src_sequential": ref + lav + ver2 + cpuf,
        "tcf_2src_parallel_models": max(ref, lav) + ver2 + cpuf,
        "tcf_over_avg_seq_pct": 100.0 * (ver3 / (ref + r1 + lav + cpuf)),
        "tcf_over_host_seq_ratio": (ref + r1 + lav + ver3 + cpuf) / r1,
        "tcf_over_host_par_ratio": (max(ref, r1, lav) + ver3 + cpuf) / r1,
    }
    p = Path(args.out) if args.out else (REPO_ROOT / "experiments" / "fusion_if" / "analysis" / "fusion_latency.json")
    p.write_text(json.dumps(out, indent=1))
    print("Totals (median ms):", json.dumps(out["totals_median_ms"], indent=1), flush=True)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
