"""
GFLOPs per query of the published DETRIS-L forward at several square input sizes (torch FlopCounterMode, batch 1,
fp32 on CPU; FLOP counts do not depend on the device). Used to pick the compute-matched higher-resolution baseline
for the host and compute-matched resolution controls. Writes experiments/fusion_if/analysis/detris_flops.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments import provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="224,252,280,448,476,490,504,518")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    model, tokenize, cfg, info = DC.load("refcoco", args.device)
    words = tokenize(["the man on the left in a red shirt"]).to(args.device)
    res = {}
    for s in map(int, args.sizes.split(",")):
        x = torch.zeros(1, 3, s, s, device=args.device)
        parts = {}
        with torch.no_grad():
            fc = FlopCounterMode(display=False)
            with fc:
                vis, word, state = model.fusion(x, words, model.txt_backbone, model.dinov2)
            parts["backbone_fusion"] = fc.get_total_flops() / 1e9
            fc = FlopCounterMode(display=False)
            with fc:
                fq = model.neck(vis, state); b, c, h, w = fq.shape
                pad = torch.zeros_like(words).masked_fill_(words == 0, 1).bool()
                fq = model.decoder(fq, word, pad).reshape(b, c, h, w)
                pred = model.proj(fq, state)
            parts["neck_decoder_proj"] = fc.get_total_flops() / 1e9
        res[str(s)] = {"tokens": (s // 14) ** 2, "gflops": sum(parts.values()), "parts": parts,
                       "out_res": list(pred.shape[-2:])}
        print(s, {k: round(v, 1) for k, v in parts.items()}, round(sum(parts.values()), 1), flush=True)
    out = {"model": "DETRIS-L (refcoco checkpoint)", "batch": 1, "note": "text encoder included (runs inside Fusion)",
           "sizes": res, "weights": info, "provenance": provenance.collect()}
    json.dump(out, open(REPO_ROOT / "experiments" / "fusion_if" / "analysis" / "detris_flops.json", "w"), indent=1)


if __name__ == "__main__":
    main()
