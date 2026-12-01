"""Second-pass boundary refinement module on top of frozen DETRIS-L.

Round 1 runs the official frozen DETRIS-L at 448 letterbox resolution to obtain global decoder tokens and the
initial mask. A square crop around the predicted mask box (1.25x side, minimum 0.2 of frame) is re-encoded by
frozen DETRIS at crop resolution; one bidirectional RefinerBlock exchanges features between crop, global, and
text tokens before compositing the refined crop prediction inside the box via a learned scalar gate.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.detris_refiner import Rounds
from experiments.fusion_if.detris_eval import Refs
from experiments.fusion_if.train_detris_refiner import DEV_SPLITS, build_model, bn_eval, evaluate
from experiments import provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", required=True, help="comma separated, e.g. testA,testB")
    ap.add_argument("--policies", default="", help="default: the trained policy")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--outside", default="", help="comma separated factors for probabilities outside the box (e.g. none,0,0.5); none = no suppression")
    ap.add_argument("--ext-boxes", default="", help="JSON with per_sentence ref_id/k/box (image-relative) for policy ext")
    ap.add_argument("--ext-tag", default="", help="name of the external hypothesis source, used in keys and file names")
    ap.add_argument("--eval-gates", default="", help="comma separated fixed gate values for evaluation; learned = the trained gate (default)")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--dump-maps", default="", help="directory: <split>/<key>/<ref_id>.npz with round-1 and final maps (uint8)")
    ap.add_argument("--max-refs", type=int, default=0, help="debug: first N objects only")
    ap.add_argument("--gpu-margin-gb", type=float, default=1.5)
    ap.add_argument("--results", default=str(REPO_ROOT / "experiments" / "fusion_if" / "results_detris"))
    ap.add_argument("--ckpt-dir", default=os.path.join(os.environ.get("TCF_CACHE_DIR", str(Path.home() / "tcf_cache")), "ckpt"))
    args = ap.parse_args()
    splits = args.splits.split(",")
    assert args.allow_test or set(splits) <= DEV_SPLITS, "development split only"
    run = json.load(open(Path(args.results) / f"{args.name}.json"))
    a = run["args"]; dataset = a.get("dataset", "refcoco")
    dev = torch.device("cuda")
    DC.gpu_guard(args.gpu_margin_gb)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    detris, tokenize, cfg, info = DC.load(dataset, dev)
    detris.requires_grad_(False)
    R = Rounds(detris, a["global_size"], a["crop_size"], a["box_scale"], a["box_min"]); R.tokenize = tokenize
    model = build_model(detris, a).to(dev)
    model.load_state_dict(torch.load(Path(args.ckpt_dir) / f"{args.name}.pt", map_location=dev))
    model.eval(); bn_eval(model)
    policies = args.policies.split(",") if args.policies else [a["policy"]]
    outs = [None if x == "none" else float(x) for x in args.outside.split(",")] if args.outside else [None]
    gates = [None if x == "learned" else float(x) for x in args.eval_gates.split(",")] if args.eval_gates else [None]
    ext = None
    if args.ext_boxes:
        ps = json.load(open(args.ext_boxes))["per_sentence"]
        ext = {(int(r), int(k)): b for r, k, b in zip(ps["ref_id"], ps["k"], ps["box"])}
    for split in splits:
        refs = Refs(dataset, split)
        evals, per = {}, {}
        for pol in policies:
            for o, gv in [(o, gv) for o in outs for gv in gates]:
                model.fixed_gate = gv if gv is not None else a.get("fixed_gate")
                k = (pol if pol != "ext" else f"ext-{args.ext_tag}") + ("" if o is None else f"_out{o:g}") + ("" if gv is None else f"_g{gv:g}")
                dd = None
                if args.dump_maps:
                    dd = Path(args.dump_maps) / split / k; dd.mkdir(parents=True, exist_ok=True)
                evals[k], per[k] = evaluate(model, R, refs, pol, dev, max_refs=args.max_refs or None, rows_per_batch=args.rows,
                                            outside=o, ext=ext, dump_dir=dd)
                extra = "" if o is None else f" round1_boxed={evals[k]['round1_boxed']['oiou']:.4f}"
                print(f"[DETRIS-Refiner eval {dataset} {split}] {args.name} {k}: round1={evals[k]['round1']['oiou']:.4f} "
                      f"final={evals[k]['final']['oiou']:.4f}{extra}", flush=True)
        out = {"name": args.name, "dataset": dataset, "split": split, "train_args": a, "evals": evals, "detris": info,
               "provenance": provenance.collect()}
        stem = ("debug_" if args.max_refs else "") + f"{args.name}_{split}" + (f"_ext-{args.ext_tag}" if args.ext_boxes else "") \
            + ("_outside" if args.outside else "") + ("_gates" if args.eval_gates else "")
        json.dump(out, open(Path(args.results) / f"{stem}.json", "w"), indent=1)
        json.dump(per, open(Path(args.results) / f"{stem}_per_sentence.json", "w"))


if __name__ == "__main__":
    main()
