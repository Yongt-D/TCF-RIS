"""GFLOPs per query of DETRIS-L + second-pass host refiner (FlopCounterMode, batch 1, CPU)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.detris_refiner import DetrisRefiner, Rounds
from experiments.fusion_if.train_detris_refiner import step_forward
from experiments import provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="pred:448:224,featzoom:448:224,featzoom:504:224,pred:448:448,featzoom:448:448,featzoom:602:448,featzoom:616:448")
    args = ap.parse_args()
    detris, tokenize, cfg, info = DC.load("refcoco", "cpu")
    words = tokenize(["the man on the left in a red shirt"])
    g = torch.Generator().manual_seed(0)
    img = (torch.rand(3, 480, 640, generator=g) * 255).to(torch.uint8)
    out = {}
    for c in args.configs.split(","):
        pol, G, S = c.split(":"); G, S = int(G), int(S)
        R = Rounds(detris, G, S)
        model = DetrisRefiner(detris, crop_grid=S // 14, out_res=G).eval()
        fc = FlopCounterMode(display=False)
        with torch.no_grad(), fc:
            step_forward(model, R, [img], words, pol)
        out[c] = fc.get_total_flops() / 1e9
        print(c, round(out[c], 1), flush=True)
    json.dump({"gflops_per_query": out, "batch": 1, "note": "round 1 + box + crop/featzoom + second-round module",
               "provenance": provenance.collect()}, open(REPO_ROOT / "experiments" / "fusion_if" / "analysis" / "detris_refiner_flops.json", "w"), indent=1)


if __name__ == "__main__":
    main()
