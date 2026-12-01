"""
Published DETRIS-L round 1 with the weights of one corpus (--model) on a split of another corpus (--dataset), eval
only: per-sentence mask box and confidence as an external target hypothesis (policy "ext"), in the format of
lavt_boxes.py. A pair is allowed only if no training image of the --model corpus is in the evaluated split (RefCOCO
and RefCOCO+ share one image split; RefCOCOg-umd train holds 918 of the 1500 RefCOCO val images, so it fails).
Box: tight box of the official mask (p > 0.35 at the original resolution), image-relative [0,1], x0 y0 x1 y1.
Confidence: mean p over the mask, and the peak. Official protocol otherwise (detris_eval.py).
Writes experiments/fusion_if/results_detris/DETRISx_boxes_<model>_on_<dataset>_<split>.json.
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.detris_eval import Refs, ROOT
from experiments import provenance


def split_images(ds, split):
    by = "umd" if ds == "refcocog" else "unc"
    return {r["image_id"] for r in pickle.load(open(ROOT / ds / f"refs({by}).p", "rb")) if r["split"] == split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(DC.CKPT), help="corpus whose DETRIS weights are used")
    ap.add_argument("--dataset", default="refcoco", choices=list(DC.CKPT))
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_detris"))
    ap.add_argument("--dump-maps", default="", help="directory: one npz per object, p = uint8 probability maps [S,H,W] (p*255)")
    args = ap.parse_args()
    assert args.allow_test or args.split in ("val", "train"), "development split only"
    assert args.model != args.dataset, "use detris_eval.py for the host itself"
    overlap = len(split_images(args.model, "train") & split_images(args.dataset, args.split))
    assert overlap == 0, f"{args.model} train contains {overlap} images of {args.dataset} {args.split}"
    dev = torch.device("cuda")
    model, tokenize, cfg, info = DC.load(args.model, dev)
    ds = Refs(args.dataset, args.split)
    if args.max_refs:
        ds.refs = ds.refs[:args.max_refs]
    per = {k: [] for k in ["ref_id", "k", "box", "conf_mean", "conf_peak", "area", "I", "U"]}
    t0 = time.time()
    if args.dump_maps:
        Path(args.dump_maps).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for n, (img, gfull, sents, idx) in enumerate(DataLoader(ds, batch_size=None, num_workers=args.workers)):
            H, W = gfull.shape
            x, inv = DC.preprocess(img.to(dev), cfg.input_size)
            prob = DC.predict_prob(model, x[None].expand(len(sents), -1, -1, -1), tokenize(sents).to(dev), inv, (H, W))
            m = prob > DC.THRESH; g = gfull.to(dev)[None]
            if args.dump_maps:
                np.savez_compressed(Path(args.dump_maps) / f"{int(ds.refs[idx]['ref_id'])}.npz",
                                    p=(prob.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
            I = (m & g).flatten(1).sum(1); U = (m | g).flatten(1).sum(1)
            cols, rows = m.any(1), m.any(2)                                    # [S,W], [S,H]
            for j in range(len(sents)):
                xs, ys = torch.nonzero(cols[j])[:, 0], torch.nonzero(rows[j])[:, 0]
                box = [0.0, 0.0, 1.0, 1.0] if len(xs) == 0 else \
                    [float(xs[0]) / W, float(ys[0]) / H, float(xs[-1] + 1) / W, float(ys[-1] + 1) / H]
                msum = int(m[j].sum())
                per["ref_id"].append(int(ds.refs[idx]["ref_id"])); per["k"].append(j)
                per["box"].append([round(v, 5) for v in box])
                per["conf_mean"].append(round(float(prob[j][m[j]].mean()) if msum else 0.0, 5))
                per["conf_peak"].append(round(float(prob[j].max()), 5))
                per["area"].append(round(msum / (H * W), 5)); per["I"].append(int(I[j])); per["U"].append(int(U[j]))
            if n % 500 == 0:
                print(f"ref {n}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    i, u = np.array(per["I"], float), np.array(per["U"], float)
    iou = i / np.maximum(u, 1)
    res = {"method": f"DETRIS-L trained on {args.model}, round 1; mask boxes as an external target hypothesis",
           "model": args.model, "dataset": args.dataset, "split": args.split, "n_sentences": len(i),
           "train_image_overlap": overlap, "oIoU": float(i.sum() / u.sum()), "mIoU": float(iou.mean()),
           "P@0.5": float((iou >= 0.5).mean()), "box": "tight box of the mask (p > 0.35, original resolution), image-relative",
           "weights": info, "sec": time.time() - t0, "provenance": provenance.collect(), "per_sentence": per}
    stem = ("debug_" if args.max_refs else "") + f"DETRISx_boxes_{args.model}_on_{args.dataset}_{args.split}"
    json.dump(res, open(Path(args.out) / f"{stem}.json", "w"))
    print(f"[DETRIS {args.model} on {args.dataset} {args.split}] oIoU {res['oIoU']:.4f} P@0.5 {res['P@0.5']:.4f} -> {stem}.json", flush=True)


if __name__ == "__main__":
    main()
