"""
Reproduce the published LAVT on one split with its own preprocessing (480x480 resize, raw sentences, BERT ids
truncated to 20) and report two protocols:
  lavt480   IoU against the GT mask resized to 480x480 with nearest neighbour, as LAVT's test.py does
  original  logits upsampled to the original image size, IoU there (the protocol of every other result in this repo)
Writes experiments/fusion_if/results_lavt/LAVT_<dataset>_<split>.json.
"""
from __future__ import annotations
import argparse, json, pickle, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as maskUtils
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import lavt_common as LC
from experiments.datasets.refcoco_data import ROOT
from experiments import provenance

PREC = (0.5, 0.6, 0.7, 0.8, 0.9)
DEV = {("refcoco", "val"), ("refcoco", "train")}


class Refs(Dataset):
    """One item per referred object, with all its raw sentences (as LAVT's ReferDataset in eval mode)."""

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
        img = Image.open(ROOT / "images" / "train2014" / im["file_name"]).convert("RGB")
        seg = self.ann[r["ann_id"]]["segmentation"]
        rle = maskUtils.frPyObjects(seg, H, W) if isinstance(seg, list) or isinstance(seg["counts"], list) else seg
        m = maskUtils.decode(rle)
        msum = m.sum(2) if m.ndim == 3 else m
        m, m_lavt = msum > 0, msum == 1          # LAVT's refer.getMask sums polygons and keeps value 1 only
        x = TF.normalize(TF.to_tensor(TF.resize(img, [LC.IMG_SIZE, LC.IMG_SIZE])), LC.MEAN, LC.STD)
        g480 = np.array(TF.resize(Image.fromarray(m_lavt.astype(np.uint8), mode="P"), [LC.IMG_SIZE, LC.IMG_SIZE],
                                  interpolation=TF.InterpolationMode.NEAREST)) > 0
        return x, torch.from_numpy(g480), torch.from_numpy(m), [s["raw"] for s in r["sentences"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="refcoco", choices=list(LC.CKPT))
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-test", action="store_true", help="final runs only: permit a confirmatory split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="random subset of N objects (as detris_eval.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-refs", type=int, default=0, help="debug: first N objects only")
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_lavt"))
    args = ap.parse_args()
    assert args.allow_test or (args.dataset, args.split) in DEV, "development split only"
    dev = torch.device("cuda")
    model, bert, tok, info = LC.load(args.dataset, dev)
    ds = Refs(args.dataset, args.split)
    if args.sample:
        ds.refs = random.Random(args.seed).sample(ds.refs, args.sample)
    if args.max_refs:
        ds.refs = ds.refs[:args.max_refs]
    acc = {p: {"I": [], "U": []} for p in ("lavt480", "original")}
    for k, (x, g480, gfull, sents) in enumerate(DataLoader(ds, batch_size=None, num_workers=args.workers)):
        ids, att = LC.encode_text(tok, sents)
        xb = x[None].expand(len(sents), -1, -1, -1).to(dev)
        with torch.autocast("cuda", enabled=False):
            out = LC.forward(model, bert, xb, ids.to(dev), att.to(dev)).float()       # [S,2,480,480]
        p480 = out.argmax(1).cpu().bool(); g4 = g480[None]
        acc["lavt480"]["I"] += (p480 & g4).flatten(1).sum(1).tolist(); acc["lavt480"]["U"] += (p480 | g4).flatten(1).sum(1).tolist()
        H, W = gfull.shape
        up = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False).argmax(1).bool()
        gf = gfull.to(dev)[None]
        acc["original"]["I"] += (up & gf).flatten(1).sum(1).tolist(); acc["original"]["U"] += (up | gf).flatten(1).sum(1).tolist()
        if k % 200 == 0:
            print(f"ref {k}/{len(ds)}", flush=True)
    res = {}
    for p, a in acc.items():
        I, U = np.array(a["I"], float), np.array(a["U"], float); iou = np.where(U > 0, I / np.maximum(U, 1), 0.0)
        res[p] = {"oiou": float(I.sum() / U.sum()), "miou": float(iou.mean()), "n_sentences": len(iou),
                  "prec_at": {str(t): float((iou >= t).mean()) for t in PREC}}
    out = {"method": "LAVT (published weights)", "dataset": args.dataset, "split": args.split, "n_refs": len(ds), "sample": args.sample, "sample_seed": args.seed if args.sample else None,
           "img_size": LC.IMG_SIZE, "results": res, "weights": info, "debug": bool(args.max_refs),
           "provenance": provenance.collect()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tag = f"_n{args.sample}_s{args.seed}" if args.sample else ""
    name = ("debug_" if args.max_refs else "") + f"LAVT_{args.dataset}_{args.split}{tag}.json"
    json.dump(out, open(Path(args.out) / name, "w"), indent=2)
    print(json.dumps({p: {k: round(100 * v, 2) for k, v in r.items() if k in ("oiou", "miou")} for p, r in res.items()}))


if __name__ == "__main__":
    main()
