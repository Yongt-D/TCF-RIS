"""
Image overlap between every evaluated split and the training split of every other corpus (CPU), to decide which
cross-corpus models may serve as experts. Writes experiments/fusion_if/analysis/split_overlap.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.detris_boxes import split_images

SPLITS = {"refcoco": ["val", "testA", "testB"], "refcoco+": ["val", "testA", "testB"], "refcocog": ["val", "test"]}


def main():
    tr = {d: split_images(d, "train") for d in SPLITS}
    out = {}
    for ds, splits in SPLITS.items():
        for sp in splits:
            im = split_images(ds, sp)
            out[f"{ds}/{sp}"] = {"n_images": len(im), **{f"in {d} train": len(im & tr[d]) for d in tr if d != ds}}
            print(ds, sp, out[f"{ds}/{sp}"])
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / "split_overlap.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
