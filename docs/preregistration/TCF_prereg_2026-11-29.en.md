# Target-consistent reliability-weighted fusion (TCF): pre-specified method and confirmation plan

> **English translation prepared for the public release.** The Chinese original, `TCF_prereg_2026-11-29.zh.md` in this
> folder, was frozen at 2026-11-29 23:01 +08:00 prior to evaluating any test split (the test runs started at
> 2026-11-30 00:03 +08:00). File paths below are relative to `experiments/fusion_if/` unless they start with `docs/` or
> `scripts/`. The pipeline scripts correspond to `scripts/gpu_train.sh`, `scripts/gpu_maps.sh`, `scripts/cpu_dev.sh`,
> and `scripts/cpu_test.sh` in this repository.

Fixed at 2026-11-29 23:01 (+08:00). At this point the method had been developed on RefCOCO `val` only; fusion results on
RefCOCO+ `val`, RefCOCOg `val`, and all `test` splits had not been inspected (training monitor curves of the individual
refiners and verifiers on `val` had been observed). Once frozen, the specification was not altered; post-execution notes
are appended at the end as dated entries.

## 1. Development basis (RefCOCO val, single seed, arbiter 2-fold cross-validated)

| Method | oIoU | mIoU | P@0.5 | Source |
|---|---|---|---|---|
| Host DETRIS-L, round 1 | 76.07 | 77.29 | 89.15 | analysis/hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json |
| Refinement only (round 2 at the host's own box) | 77.57 | 79.79 | 89.39 | same |
| Pixel averaging (refined host + two experts, calibrated-logit mean) | 79.25 | 79.60 | 89.63 | analysis/hyp_pixel_refcoco_val.json |
| Select, then refine (arbiter with verifier) | 78.88 | 80.63 | 90.45 | analysis/hyp_pixel_ver_refcoco_val.json |
| Within-target fusion (hard selection, arbiter with verifier) | 79.54 | 80.74 | 90.80 | same |
| **TCF: reliability-weighted fusion, γ cross-validated** | **79.82** | **80.84** | **90.91** | analysis/hyp_pixel_weighted_ver_refcoco_val.json |
| TCF, arbiter without verifier (cross-validation picks γ = 1) | 79.51 | 80.41 | 90.45 | analysis/hyp_pixel_weighted_nover_refcoco_val.json |

Paired bootstrap over images (2,000 draws, `analysis/hyp_bootstrap_weighted_ver_refcoco_val.json`): TCF minus pixel
averaging oIoU +0.57 [0.31, 0.83], mIoU +1.24 [1.06, 1.43]; minus within-target fusion with hard selection oIoU
+0.28 [0.06, 0.50]; minus refinement only +2.25 [1.70, 2.81]; minus the host +3.75 [3.22, 4.28]. On the γ grid
`{0, 0.5, 1, 2, 4, 8, 16}`, the two parity folds selected 1 and 2; the highest oIoU over all of `val` is at `γ = 2`
(79.84).

## 2. Fixed method

1. **Host:** official DETRIS-L weights of the dataset, round 1 unchanged (448 letterbox, threshold 0.35).
2. **Host refiner:** counterfactual conflict training (`G = 0.3`, `B = 0.2`, sentence mode, 6 epochs, seed 7,
   `scripts/gpu_train.sh`), trained on the `train` split of the dataset; round 2 runs only at the host's own predicted
   box with the learned gate. Checkpoints: `refiner_refcoco_s7` (RefCOCO), `refiner_refcoco+_s7` (RefCOCO+),
   `refiner_refcocog_s7` (RefCOCOg).
3. **Experts** (zero image overlap between training images and the evaluated split, `analysis/split_overlap.json`):
   - RefCOCO: LAVT (RefCOCO weights), DETRIS-L (RefCOCO+ weights).
   - RefCOCO+: LAVT (RefCOCO+ weights), DETRIS-L (RefCOCO weights).
   - RefCOCOg: LAVT only (RefCOCOg-umd weights).
4. **Verifier (`verifier.py`):** CLIP ViT-B/16 (OpenAI weights in `$DETRIS_ROOT/pretrain/ViT-B-16.pt`), 336 letterbox;
   the first 8 vision blocks are frozen and cached per image, while the last 4 vision blocks and last 4 text blocks are
   fine-tuned; the candidate mask is injected into patch embeddings proportionally to its area within each 16-px patch,
   plus a box-geometry embedding. Trained on the `train` split of the dataset for 6 epochs (batch 16, learning rate
   `1e-5` for pretrained parameters and `1e-3` for new parameters, seed 7, at most 10 candidates per expression); the
   final epoch-6 checkpoint is used without validation checkpoint selection. Checkpoints: `verifier_refcoco_s7`
   (RefCOCO), `verifier_refcoco+_s7` (RefCOCO+), `verifier_refcocog_s7` (RefCOCOg). On RefCOCO `val`, the verifier
   contributes +0.31 oIoU and +0.43 mIoU in weighted fusion (last two rows of the table above), so it is retained.
5. **Arbiter (`hyp_select.py`):** L2-regularised logistic regression per candidate (`λ = 0.01`, Newton's method).
   Candidates are the round-1 masks of the host and of each expert. Features: source one-hot, confidence, number of
   agreeing other sources (squared-box IoU ≥ 0.5), mean box IoU with other sources, box area, confidence × agreeing
   count, verifier logit, verifier margin over the best competing candidate, and verifier softmax share among
   candidates. Supervision label: candidate round-1 mask IoU ≥ 0.5. On `val`: 2-fold cross-validation by image-ID
   parity; on `test`: fitted once on all `val` expressions of the same dataset (`--save-weights`) and applied once to
   each test split (`--fit-from`).
6. **Fusion (`hyp_pixel.py`, `select|weighted@γ`):** each source's probability map is threshold-calibrated via
   `logit(p) − logit(τ_s)` (DETRIS `0.35`, LAVT `0.5`); the host uses its refined probability map. Weights are
   `w_s ∝ σ(z_s)^γ` (normalised), where `z_s` is the arbiter logit for source `s`; pixels whose weighted logit sum
   exceeds 0 are predicted as foreground. `γ` is selected from `{0, 0.5, 1, 2, 4, 8, 16}` on the dataset's `val` split
   using cross-validated logits (RefCOCO: `γ = 2`) and held fixed on the test splits.
7. **RefCOCOg** uses two sources (host + LAVT) under the identical procedure.

## 3. Confirmation criteria (single seed; each test split evaluated once)

Let TCF denote the method above and "pixel averaging" denote the calibrated-logit mean of the same sources (with the
refined host map), i.e. `γ = 0`.

Evaluated on each of the four splits RefCOCO `testA`, `testB` and RefCOCO+ `testA`, `testB`:
1. `TCF − host round 1 ≥ +2.0` oIoU.
2. `TCF − refinement only ≥ +1.0` oIoU.
3. `TCF − pixel averaging > 0` oIoU on each split, and `≥ +0.3` oIoU when pooled across the four splits with a 95%
   image-level paired bootstrap interval excluding 0.
4. `TCF − pixel averaging ≥ +0.5` mIoU.

The primary claim ("TCF outperforms pixel-level averaging") requires criteria 3 and 4 to hold on all four splits.
Stating a consistent gain over the host and over host refinement alone requires criteria 1 and 2 to hold on all four
splits.

RefCOCOg `test` (two-source setting) is reported alongside with reference thresholds `TCF − host ≥ +1.0` oIoU and
`TCF − pixel averaging > 0` in both oIoU and mIoU.

RefCOCO+ `val` and RefCOCOg `val` (2-fold cross-validation) are inspected once before running the test splits as a
development-split replication check without modifying the method.

## 4. Test execution procedure

- Per test split: host round 1 + round 2 (`eval_detris_refiner.py --allow-test`, exporting probability maps), expert
  probability maps (`lavt_boxes.py` and `detris_boxes.py --allow-test --dump-maps`), and verifier caching/scoring
  (`verifier.py --allow-test`).
- CPU stage: `hyp_select.py --fit-from` (`val`-fitted weights) → `hyp_pixel.py --gammas <val γ>,0` → `hyp_bootstrap.py`.
- Each test split is executed once, with all scripts, run logs, and output JSONs archived.

## Post-execution note (2026-11-30 01:45)

All five test splits were evaluated once following Section 4 without modifying the method or criteria. Full results and
the mechanical check are recorded in `TCF_test_result_2026-11-30.en.md` and
`experiments/fusion_if/analysis/tcf_test_verdict.json`: all four criteria in Section 3 hold on all four RefCOCO/RefCOCO+
splits, and the RefCOCOg reference standard also holds.
