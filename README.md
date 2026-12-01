# Target-consistent fusion (TCF) of heterogeneous referring image segmentation models

Code, per-expression results and trained weights for:

> **Fuse Decisions Before Pixels: Target-Consistent Fusion of Heterogeneous Referring Image Segmentation Models**
> Yongtao Deng, Dajiang Lei, Liping Zhang, Jiaxin Li, and Weisheng Li.

Strong referring image segmentation (RIS) models fail mainly by segmenting the wrong object, and heterogeneous models
fail on different expressions. Averaging their probability maps has no notion of which object is meant: it refines
agreement and abstains or collapses under conflict. TCF fuses the identity of the referred object as a decision before
it fuses pixels. A target arbiter estimates, for every model and input, the probability `σ(z_s)` that the model's target
is the referent, combining each model's confidence, pairwise target agreement across models, and a mask-conditioned CLIP
verifier. The output pools threshold-calibrated logits with weights `w_s ∝ σ(z_s)^γ`: `γ = 0` recovers the calibrated
pixel average and `γ → ∞` approaches hard selection; `γ = 2` is selected on the development split of every dataset.

## Results

Test splits, each evaluated once under a pre-specified confirmation protocol ([docs/preregistration](docs/preregistration));
oIoU / mIoU in %, single seed. Numbers are read mechanically from
`experiments/fusion_if/analysis/hyp_pixel_tcf_<dataset>_<split>.json` and `hyp_choice_tcf_<dataset>_<split>.json`.

| Split | Host (DETRIS-L) | Host + refinement | Calibrated average | **TCF** |
|---|---|---|---|---|
| RefCOCO testA | 78.29 / 78.97 | 79.74 / 81.52 | 81.66 / 81.65 | **82.11 / 82.67** |
| RefCOCO testB | 73.20 / 75.23 | 74.24 / 77.25 | 75.52 / 76.27 | **76.58 / 78.35** |
| RefCOCO+ testA | 73.32 / 75.38 | 74.89 / 77.91 | 76.02 / 77.15 | **76.48 / 78.59** |
| RefCOCO+ testB | 60.26 / 64.77 | 61.17 / 66.59 | 62.93 / 65.15 | **63.83 / 67.97** |
| RefCOCOg test | 68.04 / 70.18 | 69.22 / 72.99 | 69.76 / 71.60 | **70.82 / 73.52** |

Host: DETRIS-L. Experts: LAVT trained on the same corpus and DETRIS-L trained on the complementary corpus
(RefCOCO ↔ RefCOCO+); RefCOCOg uses LAVT only. A model is admitted only if its training images have zero overlap with
the evaluated split (`experiments/fusion_if/analysis/split_overlap.json`). Pooled over the four RefCOCO/RefCOCO+ test
splits, TCF exceeds the calibrated average of the same models by +0.66 oIoU [0.41, 0.92] and +1.79 mIoU [1.62, 1.97]
(95% paired bootstrap intervals over images, `analysis/hyp_bootstrap_pool_tcf_test_pixavg.json`).

## Contents

| Path | Content |
|---|---|
| `experiments/fusion_if/` | complete pipeline: host second-pass refiner, mask-conditioned verifier, target arbiter, fusion rules, established fusion baselines, bootstrap statistics, and diagnostic analyses |
| `experiments/fusion_if/analysis/`, `results_*/` | per-expression outputs and every intermediate JSON behind the manuscript's 23 tables and 8 figures |
| `paper/` | `make_tables.py` (turns stored JSONs into all 23 `.tex` tables, `numbers.tex`, and 11 `.dat` plot files) and its committed outputs |
| `scripts/` | end-to-end reproduction commands: GPU stage (`gpu_*.sh`) and CPU stage (`cpu_*.sh`) |
| `docs/` | pre-specification and test confirmation records (Chinese originals and English translations) and execution logs (`docs/run_logs/test/` and `docs/run_logs/extra/`) |
| `CHECKPOINTS.md` | our six trained weights (host refiner and verifier for each dataset) with SHA-256 checksums |
| `THIRD_PARTY.md` | external code, pretrained backbones, datasets, and their licences |
| `LICENSE` | MIT License (with GPL-3.0 notice for the three optional LAVT runtime wrappers) |

Datasets, third-party pretrained weights, and dumped probability maps are not redistributed in the git tree.

## Reproducing the paper

### Level 1: every table, macro and plot dataset from the stored results (CPU, under 15 seconds)

```bash
python paper/make_tables.py      # Python 3.8+, standard library only
git status --short paper/        # empty output: regenerated files match the committed ones byte-for-byte
```

### Level 2: fusion, bootstrap intervals and diagnostic analyses from the probability maps (CPU)

The probability maps (`uint8` probability maps of every model on every evaluated split, ~5 GB in total) are exported by
`scripts/gpu_maps.sh`. With the maps placed in `$TCF_MAPS_DIR`:

```bash
cp scripts/env.example.sh scripts/env.sh   # set local paths, then:
source scripts/env.sh
for ds in refcoco refcoco+ refcocog; do bash scripts/cpu_dev.sh $ds; done   # arbiter, gamma grid, dev baselines (val)
bash scripts/cpu_test.sh                                                     # test splits, bootstrap, confirmation verdict
bash scripts/cpu_extra.sh                                                    # established rules and diagnostic analyses
python paper/make_tables.py
```

### Level 3: full training and map export (GPU)

1. **Environment.** Python 3.10 and PyTorch 2.8 with CUDA 12.8; `requirements.txt` records exact package versions.
   Runs were executed on an NVIDIA RTX 5080 (16 GB) and an NVIDIA RTX 3080 Ti (12 GB).
2. **Third-party code and weights** (see `THIRD_PARTY.md`). Set `DETRIS_ROOT`, `LAVT_ROOT`, and `LAVT_BERT_DIR`:

   ```
   $DETRIS_ROOT/checkpoints/{lagre_refcoco.pth, large_refcoco+.pth, large_refcocog_u.pth}    # official file names
   $DETRIS_ROOT/pretrain/{dinov2_vitl14_reg4_pretrain.pth, ViT-B-16.pt}
   $LAVT_ROOT/checkpoints/{refcoco.pth, refcoco+.pth, gref_umd.pth}
   $LAVT_BERT_DIR/                                                                           # bert-base-uncased
   ```

   SHA-256 checksums of the third-party weight files used in our experiments:

   ```
   c623b640a86968fdd286d501b758a41ddce682545eb71ff2963e32cea07c0318  DETRIS-main/checkpoints/lagre_refcoco.pth
   77a15dfd95968f0d5ea9433acc12ac9d0c82caeb81aa0dd8b173a669fc0090e6  DETRIS-main/checkpoints/large_refcoco+.pth
   2ca45376202dd6ba7ce9b7cbc6069a54c3c2710ce1d76abe5213547f4875a52b  DETRIS-main/checkpoints/large_refcocog_u.pth
   5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f  DETRIS-main/pretrain/ViT-B-16.pt
   36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51  DETRIS-main/pretrain/dinov2_vitl14_reg4_pretrain.pth
   b3203e91d0185227f45ccf6a7f113a827b10ec2115cdcd9d65d9dc5224c2164c  LAVT-RIS-main/checkpoints/refcoco.pth
   3bf71c11622cd271c7314d0839290ac4e5a95a0e09ed90d69a0279ee9c31021d  LAVT-RIS-main/checkpoints/refcoco+.pth
   5b09596c46a024e8eb6776e44d787c2aa5d2687632a34c0da4d333e8b2fe64ff  LAVT-RIS-main/checkpoints/gref_umd.pth
   ```

3. **Data.** RefCOCO and RefCOCO+ (UNC splits) and RefCOCOg (UMD split) in `refer` format, plus MS-COCO `train2014`
   images, under `$TCF_DATA_ROOT`:

   ```
   $TCF_DATA_ROOT/refcoco/{refs(unc).p, instances.json}
   $TCF_DATA_ROOT/refcoco+/{refs(unc).p, instances.json}
   $TCF_DATA_ROOT/refcocog/{refs(umd).p, instances.json}
   $TCF_DATA_ROOT/images/train2014/COCO_train2014_*.jpg
   ```
4. **Trained weights.** Download the six release assets listed in `CHECKPOINTS.md` into `$TCF_CACHE_DIR/ckpt/` and
   `$TCF_CACHE_DIR/verifier/`, or retrain them from scratch with
   `bash scripts/gpu_train.sh <refcoco|refcoco+|refcocog>`.
5. **Probability maps.** Run `bash scripts/gpu_maps.sh <dataset> <split>` for RefCOCO and RefCOCO+ `val/testA/testB`
   and RefCOCOg `val/test`, then run Level 2.

## Protocol notes

- **Zero-contamination rule.** RefCOCOg `train` shares 918 of the 1,500 RefCOCO `val` images, and RefCOCO/RefCOCO+
  `train` share 634 of the 1,300 RefCOCOg `val` images and 1,257 of its 2,600 `test` images; RefCOCOg is therefore fused
  with a single in-domain expert (LAVT). RefCOCO and RefCOCO+ share zero training and evaluation images (`split_overlap.py`).
- **Development and test separation.** All fitted parameters (arbiter weights, `γ`, and hyperparameters of established
  fusion rules) are fitted on the `val` split of the same dataset; `val` evaluations use 2-fold cross-validation by
  image-ID parity. Evaluating any test split requires `--allow-test`; primary confirmation runs were executed once per
  split (`docs/run_logs/test/`).
- **Diagnostic and post-confirmation analyses.** Established fusion rules (`fusionbase_*`, `hyp_fusionbase_*`), arbiter
  ablations (`x_*`), reliability diagrams, fourth-source robustness (`x4_*`), dynamic pooling comparisons, error anatomy,
  cross-corpus transfer, multi-seed verifier stability, bottleneck/oracle controls, and minimal no-refinement test
  evaluations reuse the fixed `val`-fitted arbiter without refitting on test splits.
- **File naming conventions.** `tcf_*`: primary confirmation pipeline; `dev_*`: RefCOCO `val` development evaluations;
  `abl_*`: ablations; `xdetris_rcp` / `xdetris_rc`: cross-corpus DETRIS-L experts; `xlavt_rcp` / `xlavt_rc`:
  cross-corpus LAVT fourth-source stress-test experts.
- **Path portability.** Machine-specific filesystem paths in stored JSONs and logs are normalised to the environment
  variable names in `scripts/env.example.sh` (such as `$TCF_MAPS_DIR`); all numerical results are unchanged.

## Citation

```bibtex
@article{deng2026tcf,
  title   = {Fuse Decisions Before Pixels: Target-Consistent Fusion of Heterogeneous Referring Image Segmentation Models},
  author  = {Deng, Yongtao and Lei, Dajiang and Zhang, Liping and Li, Jiaxin and Li, Weisheng},
  year    = {2026},
  url     = {https://github.com/Yongt-D/TCF-RIS}
}
```

## Licence

Released under the [MIT License](LICENSE), except for the three optional LAVT runtime wrapper scripts
(`experiments/fusion_if/lavt_common.py`, `lavt_boxes.py`, and `lavt_eval.py`), which are licensed under GPL-3.0 to
comply with LAVT's licence; see [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE](LICENSE).
