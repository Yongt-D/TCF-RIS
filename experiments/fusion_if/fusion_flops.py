"""
GFLOPs per query of the TCF components that analysis/detris_flops.json and detris_refiner_flops.json do not cover:
LAVT (RefCOCO weights, 480 x 480, BERT-base text) and the target verifier (frozen trunk once per image + trainable
blocks once per candidate + text tower), torch FlopCounterMode, batch 1, CPU. The verifier is counted for 3 and 2
candidates (RefCOCO/RefCOCO+ and RefCOCOg). Writes experiments/fusion_if/analysis/fusion_flops.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import lavt_common as LC
from experiments.fusion_if import verifier as V
import open_clip


def count(fn):
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        fn()
    return fc.get_total_flops() / 1e9


def main():
    dev = torch.device("cpu"); out = {"batch": 1, "device": "cpu"}
    model, bert, tok, info = LC.load("refcoco", dev); model.eval(); bert.eval()
    ids, att = LC.encode_text(tok, ["the man on the left in a red shirt"])
    x = torch.zeros(1, 3, 480, 480)
    out["lavt_480"] = count(lambda: LC.forward(model, bert, x, ids, att))
    del model, bert
    clip = V.load_clip(dev); trunk = V.Trunk(clip.visual, 8).eval(); head = V.Head(clip, 8, 4).eval()
    img = torch.zeros(1, 3, V.R, V.R); t = open_clip.get_tokenizer("ViT-B-16")(["the man on the left in a red shirt"])
    out["verifier_trunk"] = count(lambda: trunk(img))
    tokens = trunk(img)
    for k in (1, 2, 3):
        out[f"verifier_candidates_{k}"] = count(lambda: head.image(tokens.expand(k, -1, -1), torch.zeros(k, V.G * V.G), torch.zeros(k, 7)))
    out["verifier_text"] = count(lambda: head.text(clip, t, 4))
    for k in (2, 3):
        out[f"verifier_total_{k}_candidates"] = out["verifier_trunk"] + out[f"verifier_candidates_{k}"] + out["verifier_text"]
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / "fusion_flops.json"
    p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
