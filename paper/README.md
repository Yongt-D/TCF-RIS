# Paper tables and plot data

- `make_tables.py` reads the JSON files in `experiments/fusion_if/analysis/`, `results_detris/`, and `results_verifier/`
  and generates all 23 LaTeX tables (`tables/*.tex`), the manuscript's quantitative macros (`tables/numbers.tex` and
  `tables/qual_rows.tex`), and the plot data files (`data/*.dat`). Running `python paper/make_tables.py` followed by
  `git status --short paper/` produces empty output, verifying byte-for-byte reproducibility from the stored JSONs.
- `data/reliability_*.dat` and `data/cascade_*.dat` are generated from the stored prediction scores by
  `experiments/fusion_if/hyp_reliability.py` and `experiments/fusion_if/hyp_supplement.py` (see `scripts/cpu_extra.sh`).
- `sota/published_results.json` records the published metrics of single-model RIS baselines compared in the paper,
  transcribed from each method's paper or official repository (with table/page provenance and evaluation-metric notes).
  `sota/repo_check.json` records metadata of the corresponding official repositories.
- `make_qualitative.py` selects and renders the qualitative panels using a deterministic dataset-order rule (see its
  docstring); running it requires MS-COCO `train2014` images and the RefCOCO `val` probability maps.
  `figures/qual/selection.json` records the selected examples and their open licences, and `figures/qual/credits.json`
  records the Flickr attributions (all CC BY 2.0).
