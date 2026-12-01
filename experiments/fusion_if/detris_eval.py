"""
Evaluate the published DETRIS-L on one split with its own protocol (engine.inference): letterbox to 448, processed
sentences (`sent`), CLIP tokens truncated to 17, sigmoid -> bicubic -> inverse warp -> > 0.35, IoU against the
union-of-polygons GT mask at the original resolution, every sentence of every object.

  --sample N   evaluate a random subset of N objects (seed --seed), e.g. on train to see whether round 1 is saturated
  --max-refs N debug: first N objects only (output prefixed debug_)

Writes experiments/fusion_if/results_detris/DETRIS_<dataset>_<split>[_nN_sS].json and a _per_sentence.json with I/U.
"""
from __future__ import annotations
import argparse, json, pickle, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as maskUtils
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.datasets.refcoco_data import ROOT
from experiments import provenance

PREC = (0.5, 0.6, 0.7, 0.8, 0.9)
ALLOWED = {("refcoco", "val"), ("refcoco", "train"), ("refcoco+", "train"), ("refcocog", "train")}


class Refs(Dataset):
    """One item per referred object: uint8 RGB image, union-of-polygons GT mask (as refer.getMask, saved *255 and
    read back as > 0 in DETRIS), processed sentences in their stored order."""

    def __init__(self, dataset, split):
        splitby = "umd" if dataset == "refcocog" else "unc"
        refs = pickle.load(open(ROOT / dataset / f"refs({splitby}).p", "rb"))
        inst = json.load(open(ROOT / dataset / "instances.json"))
        self.ann = {a["id"]: a for a in inst["annotations"]}; self.img = {im["id"]: im for im in inst["images"]}
        self.refs = [r for r in refs if r["split"] == split]

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, i):
        r = self.refs[i]; im = self.img[r["image_id"]]; H, W = im["height"], im["width"]
        img = TF.pil_to_tensor(Image.open(ROOT / "images" / "train2014" / im["file_name"]).convert("RGB"))
        seg = self.ann[r["ann_id"]]["segmentation"]
        rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
        m = maskUtils.decode(rle)
        m = (m.sum(2) if m.ndim == 3 else m) > 0
        return img, torch.from_numpy(m), [s["sent"].strip() for s in r["sentences"]], i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="refcoco", choices=list(DC.CKPT))
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true", help="final runs only: permit a confirmatory split")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_detris"))
    args = ap.parse_args()
    assert args.allow_test or (args.dataset, args.split) in ALLOWED, "development split only"
    dev = torch.device(args.device)
    model, tokenize, cfg, info = DC.load(args.dataset, dev)
    ds = Refs(args.dataset, args.split)
    if args.sample:
        ds.refs = random.Random(args.seed).sample(ds.refs, args.sample)
    if args.max_refs:
        ds.refs = ds.refs[:args.max_refs]
    I, U, sent_ref = [], [], []
    t0 = time.time()
    for k, (img, gfull, sents, idx) in enumerate(DataLoader(ds, batch_size=None, num_workers=args.workers)):
        H, W = gfull.shape
        x, inv = DC.preprocess(img.to(dev), cfg.input_size)
        words = tokenize(sents).to(dev)
        prob = DC.predict_prob(model, x[None].expand(len(sents), -1, -1, -1), words, inv, (H, W))
        m = prob > DC.THRESH; g = gfull.to(dev)[None]
        I += (m & g).flatten(1).sum(1).tolist(); U += (m | g).flatten(1).sum(1).tolist()
        sent_ref += [ds.refs[idx]["ref_id"]] * len(sents)
        if k % 200 == 0:
            print(f"ref {k}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
    i, u = np.array(I, float), np.array(U, float); iou = np.where(u > 0, i / np.maximum(u, 1), 0.0)
    res = {"oiou": float(i.sum() / u.sum()), "miou": float(iou.mean()), "n_sentences": len(iou),
           "prec_at": {str(t): float((iou >= t).mean()) for t in PREC}}
    tag = (f"_n{args.sample}_s{args.seed}" if args.sample else "")
    name = ("debug_" if args.max_refs else "") + f"DETRIS_{args.dataset}_{args.split}{tag}"
    out = {"method": "DETRIS-L (published weights), official inference protocol", "dataset": args.dataset,
           "split": args.split, "n_refs": len(ds), "sample": args.sample, "sample_seed": args.seed if args.sample else None,
           "input_size": cfg.input_size, "threshold": DC.THRESH, "results": res, "weights": info,
           "debug": bool(args.max_refs), "seconds": round(time.time() - t0, 1), "provenance": provenance.collect()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(args.out) / f"{name}.json", "w"), indent=1)
    json.dump({"ref_id": sent_ref, "I": I, "U": U}, open(Path(args.out) / f"{name}_per_sentence.json", "w"))
    print(json.dumps({k: (round(100 * v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "prec_at"}))


if __name__ == "__main__":
    main()
