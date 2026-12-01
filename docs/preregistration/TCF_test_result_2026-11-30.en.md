# TCF test results and confirmation verdict (2026-11-30)

> **English translation prepared for the public release.** The Chinese original, `TCF_test_result_2026-11-30.zh.md` in
> this folder, was recorded at 2026-11-30 01:39 +08:00 immediately after the single-pass test evaluation completed. The
> corresponding execution logs are archived in `docs/run_logs/test/` (with machine-specific filesystem paths normalised
> to environment variable names).

Following Section 4 of `TCF_prereg_2026-11-29.en.md`, each test split was evaluated once:
- GPU stage: started 2026-11-30 00:03 +08:00 on two GPU workstations (`gpu-host-1` and `gpu-host-2`) in parallel.
- CPU stage: finished at 01:35 +08:00.
- Arbiter weights and `γ` came strictly from the `val` split of each dataset (`γ = 2` on all three datasets).
- No split was rerun and no hyperparameter was modified.
- Run logs are in `docs/run_logs/test/`; the confirmation check is produced mechanically by
  `experiments/fusion_if/tcf_verdict.py` and saved in `experiments/fusion_if/analysis/tcf_test_verdict.json`.

## Results (oIoU / mIoU, single seed)

| Split | Host DETRIS-L | Refinement only | Pixel averaging | Hard selection | Hard within-target fusion | TCF |
|---|---|---|---|---|---|---|
| RefCOCO testA | 78.29 / 78.97 | 79.74 / 81.52 | 81.66 / 81.65 | 80.73 / 82.19 | 81.93 / 82.46 | **82.11 / 82.67** |
| RefCOCO testB | 73.20 / 75.23 | 74.24 / 77.25 | 75.52 / 76.27 | 75.32 / 77.93 | 76.05 / 78.07 | **76.58 / 78.35** |
| RefCOCO+ testA | 73.32 / 75.38 | 74.89 / 77.91 | 76.02 / 77.15 | 75.28 / 78.37 | 76.00 / 78.24 | **76.48 / 78.59** |
| RefCOCO+ testB | 60.26 / 64.77 | 61.17 / 66.59 | 62.93 / 65.15 | 62.32 / 67.47 | 62.98 / 67.55 | **63.83 / 67.97** |
| RefCOCOg test | 68.04 / 70.18 | 69.22 / 72.99 | 69.76 / 71.60 | 70.06 / 73.56 | 70.25 / 73.30 | **70.82 / 73.52** |

TCF minus each baseline in oIoU (and mIoU for pixel averaging), with 95% paired image-bootstrap intervals in brackets
(2,000 draws, `analysis/hyp_bootstrap_tcf_<dataset>_<split>.json`):

| Split | − host | − refinement only | − pixel averaging | − pixel averaging (mIoU) |
|---|---|---|---|---|
| RefCOCO testA | +3.82 [3.20, 4.50] | +2.36 [1.71, 3.04] | +0.45 [0.15, 0.74] | +1.01 [0.80, 1.24] |
| RefCOCO testB | +3.38 [2.57, 4.20] | +2.33 [1.52, 3.21] | +1.05 [0.61, 1.57] | +2.08 [1.75, 2.45] |
| RefCOCO+ testA | +3.16 [2.39, 3.99] | +1.60 [0.80, 2.38] | +0.46 [0.02, 0.87] | +1.43 [1.14, 1.76] |
| RefCOCO+ testB | +3.57 [2.54, 4.53] | +2.66 [1.70, 3.72] | +0.90 [0.35, 1.47] | +2.82 [2.40, 3.26] |
| RefCOCOg test | +2.78 [2.27, 3.30] | +1.59 [1.07, 2.13] | +1.06 [0.74, 1.38] | +1.92 [1.70, 2.16] |

Pooled `TCF − pixel averaging` across the four RefCOCO/RefCOCO+ test splits
(`analysis/hyp_bootstrap_pool_tcf_test_pixavg.json`):
- 21,367 expressions across 1,500 unique images, resampled by image across splits.
- oIoU `+0.66 [0.41, 0.92]`, mIoU `+1.79 [1.62, 1.97]`.

## Confirmation verdict (Section 3 of the specification)

1. `TCF − host ≥ +2.0` oIoU: holds on all four splits.
2. `TCF − refinement only ≥ +1.0` oIoU: holds on all four splits.
3. `TCF − pixel averaging > 0` on all four splits, and pooled `+0.66 ≥ +0.3` with 95% CI excluding 0: holds.
4. `TCF − pixel averaging ≥ +0.5` mIoU: holds on all four splits.

Conclusions:
- "TCF outperforms pixel-level averaging" holds.
- "Consistent improvement over the host and over host refinement alone" holds.
- The RefCOCOg reference standard also holds (`+2.78` oIoU over the host, and `> 0` over pixel averaging in both oIoU and mIoU).

## Notes

- Single seed: both the host refiners and verifiers use seed 7. Confidence intervals reflect sampling variability over
  test images rather than training-seed variance (multi-seed verifier stability is analysed separately on RefCOCO `val`).
- TCF achieves higher oIoU than hard within-target fusion on all five splits (`+0.18` to `+0.84`), with the RefCOCO
  `testA` interval `[−0.05, 0.41]` straddling zero.
- Computation: ~3,056 GFLOPs per expression for 3-source TCF, ~2,966 GFLOPs for pixel averaging of the same models, and
  ~830 GFLOPs for the standalone host (`analysis/fusion_flops.json` and related files).
