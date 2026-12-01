"""
Paired bootstrap over images for oIoU and mIoU differences between two per-sentence results (CPU).
Each result is file:prefix, where the file holds per_sentence {ref_id, I|<prefix>..., U|<prefix>...} (hyp_select.py
--save-choice, hyp_pixel.py) or file:key of a second-round eval ({key: {ref_id, I_final, U_final}}; add :round1 for the
round-1 columns). Images are resampled with replacement (B draws, fixed seed); oIoU = sum I / sum U over the draw,
mIoU = mean per-sentence I/U over the draw.
Writes experiments/fusion_if/analysis/hyp_bootstrap_<tag>.json.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.fusion_if.hyp_arbitrate import RES
from experiments.fusion_if.detris_eval import Refs


def load(spec):
    parts = spec.split(":")
    f, k = parts[0], parts[1]; col = parts[2] if len(parts) > 2 else "final"
    d = json.load(open(f if Path(f).is_absolute() or Path(f).exists() else RES / f))
    if "per_sentence" in d and f"I|{k}" in d["per_sentence"]:
        ps = d["per_sentence"]; return ps["ref_id"], np.array(ps[f"I|{k}"], float), np.array(ps[f"U|{k}"], float)
    e = d[k]; return e["ref_id"], np.array(e[f"I_{col}"], float), np.array(e[f"U_{col}"], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs="+", required=True, help="name_a=spec_a,name_b=spec_b (difference a - b)")
    ap.add_argument("--dataset", default="refcoco")
    ap.add_argument("--split", default="val")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    refs = Refs(args.dataset, args.split); img = {r["ref_id"]: r["image_id"] for r in refs.refs}
    rng = np.random.default_rng(0)
    out = {"draws": args.draws, "unit": "image", "pairs": {}}
    for pr in args.pair:
        (na, sa), (nb, sb) = [x.split("=", 1) for x in pr.split(",")]
        ra, Ia, Ua = load(sa); rb, Ib, Ub = load(sb)
        assert list(ra) == list(rb), f"sentence order differs: {pr}"
        ims = np.array([img[int(r)] for r in ra]); uniq, inv = np.unique(ims, return_inverse=True)
        sIa, sUa, sIb, sUb = (np.bincount(inv, w, len(uniq)) for w in (Ia, Ua, Ib, Ub))
        dS = np.bincount(inv, Ia / np.maximum(Ua, 1) - Ib / np.maximum(Ub, 1), len(uniq)); nS = np.bincount(inv, minlength=len(uniq)).astype(float)
        d0 = 100 * (Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum()); m0 = 100 * dS.sum() / nS.sum()
        ds, ms = [], []
        for _ in range(args.draws):
            c = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
            ds.append(100 * ((c * sIa).sum() / (c * sUa).sum() - (c * sIb).sum() / (c * sUb).sum()))
            ms.append(100 * (c * dS).sum() / (c * nS).sum())
        ds, ms = np.array(ds), np.array(ms)
        out["pairs"][f"{na} - {nb}"] = {"a": sa, "b": sb, "diff_oIoU": float(d0), "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                                        "p_le_0": float((ds <= 0).mean()), "diff_mIoU": float(m0),
                                        "ci95_mIoU": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
                                        "p_le_0_mIoU": float((ms <= 0).mean()), "n_images": int(len(uniq))}
        print(f"{na} - {nb}: oIoU {d0:+.2f} [{np.percentile(ds, 2.5):+.2f}, {np.percentile(ds, 97.5):+.2f}] P<=0 {(ds <= 0).mean():.4f} | "
              f"mIoU {m0:+.2f} [{np.percentile(ms, 2.5):+.2f}, {np.percentile(ms, 97.5):+.2f}] P<=0 {(ms <= 0).mean():.4f}")
    p = REPO_ROOT / "experiments" / "fusion_if" / "analysis" / f"hyp_bootstrap_{args.tag}.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


if __name__ == "__main__":
    main()
