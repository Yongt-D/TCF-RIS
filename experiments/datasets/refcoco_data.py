"""Minimal RefCOCO / RefCOCO+ / RefCOCOg dataset loader (avoids legacy Python 2 `refer` dependencies).

Expected directory layout under `$TCF_DATA_ROOT` (defaults to `<repo>/data/refcoco`):
  refcoco/{refs(unc).p, instances.json}
  refcoco+/{refs(unc).p, instances.json}
  refcocog/{refs(umd).p, instances.json}
  images/train2014/COCO_train2014_*.jpg
"""
from __future__ import annotations
import json, os, pickle, random, re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFile
from pycocotools import mask as maskUtils

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(os.environ.get("TCF_DATA_ROOT") or Path(__file__).resolve().parents[2] / "data" / "refcoco")
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_LR_SWAP = {"left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost"}
_LR_RE = re.compile(r"\b(left|right|leftmost|rightmost)\b", re.IGNORECASE)


def swap_left_right(sent: str) -> str:
    """Swap left/right directional tokens when horizontal flip augmentation is enabled."""
    def rep(m):
        w = _LR_SWAP[m.group(0).lower()]
        return w.capitalize() if m.group(0)[0].isupper() else w
    return _LR_RE.sub(rep, sent)


class RefCOCO(Dataset):
    def __init__(self, split="train", size=384, splitby=None, root=ROOT, augment=False, dataset="refcoco",
                 flip_fix=False):
        self.size = size
        self.augment = augment and split == "train"
        self.flip_fix = flip_fix
        sub = dataset
        if splitby is None:
            splitby = "umd" if dataset == "refcocog" else "unc"
        refs = pickle.load(open(root / sub / f"refs({splitby}).p", "rb"))
        inst = json.load(open(root / sub / "instances.json"))
        self.ann = {a["id"]: a for a in inst["annotations"]}
        self.img = {im["id"]: im for im in inst["images"]}
        self.img_dir = root / "images" / "train2014"
        self.items = []
        for r in refs:
            if r["split"] != split:
                continue
            for s in r["sentences"]:
                self.items.append((r["image_id"], r["ann_id"], s["sent"]))

    def __len__(self):
        return len(self.items)

    def _mask(self, ann, h, w):
        seg = ann["segmentation"]
        if isinstance(seg, list):
            rle = maskUtils.merge(maskUtils.frPyObjects(seg, h, w))
        elif isinstance(seg["counts"], list):
            rle = maskUtils.frPyObjects(seg, h, w)
        else:
            rle = seg
        return maskUtils.decode(rle).astype(np.float32)

    def __getitem__(self, i):
        image_id, ann_id, sent = self.items[i]
        im_meta = self.img[image_id]
        ann = self.ann[ann_id]
        img = Image.open(self.img_dir / im_meta["file_name"]).convert("RGB")
        W, H = img.size
        mask = self._mask(ann, H, W)
        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask[:, ::-1].copy()
            if self.flip_fix:
                sent = swap_left_right(sent)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        mask = np.array(Image.fromarray(mask).resize((self.size, self.size), Image.NEAREST))
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        x = (x - IMG_MEAN) / IMG_STD
        y = torch.from_numpy(mask)[None].float()
        return {"image": x, "mask": y, "sent": sent}


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "sent": [b["sent"] for b in batch],
    }
