"""
Published LAVT, round 1 only (eval only): per-sentence mask box and confidence, used as an independent target
hypothesis for the DETRIS second round (policy "ext" in train_detris_refiner.evaluate).
Box: tight box of LAVT's mask (logit difference > 0 at 480x480). LAVT resizes without letterbox, so the box is in
image-relative [0,1] coordinates. Confidence: mean foreground probability over the mask, and the peak.
Writes experiments/fusion_if/results_lavt/LAVT_boxes_<dataset>_<split>.json (summary + per sentence), or
LAVTx_boxes_<model>_on_<dataset>_<split>.json with --model (weights of another corpus, image overlap checked).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import lavt_common as LC
from experiments.fusion_if.lavt_eval import Refs
from experiments.fusion_if.refiner_arch import mask_to_box
from experiments import provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="refcoco", choices=list(LC.CKPT))
    ap.add_argument("--model", default="", choices=[""] + list(LC.CKPT), help="corpus of the weights (default: --dataset); a "
                    "different corpus is allowed only if none of its training images is in the evaluated split")
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_lavt"))
    ap.add_argument("--dump-maps", default="", help="directory: one npz per object, p = uint8 foreground probability [S,H,W] "
                    "(sigmoid of the upsampled 2-class logit difference, *255)")
    args = ap.parse_args()
    assert args.allow_test or args.split in ("val", "train"), "development split only"
    model_ds = args.model or args.dataset
    if model_ds != args.dataset:
        from experiments.fusion_if.detris_boxes import split_images
        overlap = len(split_images(model_ds, "train") & split_images(args.dataset, args.split))
        assert overlap == 0, f"{model_ds} train contains {overlap} images of {args.dataset} {args.split}"
    dev = torch.device("cuda")
    model, bert, tok, info = LC.load(model_ds, dev)
    ds = Refs(args.dataset, args.split)
    if args.max_refs:
        ds.refs = ds.refs[:args.max_refs]
    per = {k: [] for k in ["ref_id", "k", "box", "conf_mean", "conf_peak", "area", "I", "U"]}
    t0 = time.time()
    if args.dump_maps:
        Path(args.dump_maps).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for n, (x, g480, gfull, sents) in enumerate(DataLoader(ds, batch_size=None, num_workers=args.workers)):
            S = len(sents); H, W = gfull.shape
            ids, att = LC.encode_text(tok, sents)
            out = LC.forward(model, bert, x[None].expand(S, -1, -1, -1).to(dev), ids.to(dev), att.to(dev)).float()
            d = out[:, 1] - out[:, 0]                                            # 2-class logit difference
            p = torch.sigmoid(d); m = d > 0
            box = mask_to_box(p[:, None], thr=0.5)
            dl = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            dfull = dl > 0
            if args.dump_maps:
                np.savez_compressed(Path(args.dump_maps) / f"{int(ds.refs[n]['ref_id'])}.npz",
                                    p=(torch.sigmoid(dl) * 255).round().to(torch.uint8).cpu().numpy())
            gf = gfull.to(dev)[None]
            I = (dfull & gf).flatten(1).sum(1); U = (dfull | gf).flatten(1).sum(1)
            area = m.flatten(1).float().mean(1)
            cm = (p * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)
            pk = p.flatten(1).max(1)[0]
            rid = ds.refs[n]["ref_id"]
            for j in range(S):
                per["ref_id"].append(int(rid)); per["k"].append(j)
                per["box"].append([round(float(v), 5) for v in box[j]])
                per["conf_mean"].append(round(float(cm[j]), 5)); per["conf_peak"].append(round(float(pk[j]), 5))
                per["area"].append(round(float(area[j]), 5)); per["I"].append(int(I[j])); per["U"].append(int(U[j]))
            if n % 500 == 0:
                print(f"ref {n}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    i, u = np.array(per["I"], float), np.array(per["U"], float)
    iou = i / np.maximum(u, 1)
    res = {"method": "LAVT round 1; mask boxes as an external target hypothesis", "model": model_ds, "dataset": args.dataset, "split": args.split,
           "n_sentences": len(i), "oIoU": float(i.sum() / u.sum()), "mIoU": float(iou.mean()), "P@0.5": float((iou >= 0.5).mean()),
           "box": "tight box of the mask (logit difference > 0 at 480x480), image-relative [0,1], x0 y0 x1 y1",
           "weights": info, "sec": time.time() - t0, "provenance": provenance.collect(), "per_sentence": per}
    stem = ("debug_" if args.max_refs else "") + (f"LAVT_boxes_{args.dataset}_{args.split}" if model_ds == args.dataset
                                                  else f"LAVTx_boxes_{model_ds}_on_{args.dataset}_{args.split}")
    json.dump(res, open(Path(args.out) / f"{stem}.json", "w"))
    print(f"[LAVT boxes {args.dataset} {args.split}] oIoU {res['oIoU']:.4f} n={len(i)} -> {stem}.json", flush=True)


if __name__ == "__main__":
    main()
