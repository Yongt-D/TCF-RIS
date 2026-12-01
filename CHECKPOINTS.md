# Trained weights

The six files below are the weights trained for the paper (seed 7). They are distributed as GitHub Release assets at
`https://github.com/Yongt-D/TCF-RIS/releases/tag/v1.0`. Each second-pass refinement checkpoint stores only the
parameters of the refinement module; the host itself uses the official DETRIS-L checkpoint of the corresponding dataset.
Each verifier checkpoint stores the fine-tuned parameters (CLIP ViT-B/16 vision blocks 9-12, text blocks 9-12, mask and
box embeddings, and projection); the frozen trunk comes from the OpenAI CLIP ViT-B/16 weights in
`$DETRIS_ROOT/pretrain/ViT-B-16.pt`.

| File | Dataset | Component | Size | SHA-256 |
|---|---|---|---|---|
| `refiner_refcoco_s7.pt` | RefCOCO | host second-pass refiner | 87.3 MB | `e9f79911b6f026e11ebea5fd9f4d777cb431e05e148d1afa9a35801590cee39b` |
| `refiner_refcoco+_s7.pt` | RefCOCO+ | host second-pass refiner | 87.3 MB | `d2e306e4571c0fe71bc9182f4a25604d29d4d97732ef3af92aa129e522c917a9` |
| `refiner_refcocog_s7.pt` | RefCOCOg | host second-pass refiner | 87.3 MB | `332bbe79e51e2e6498035bb8dc2276846c916a39d0474f95c5cb540b7abc0095` |
| `verifier_refcoco_s7.pt` | RefCOCO | mask-conditioned verifier | 166.5 MB | `f88b07c5782e37d566c7f6ce0e6ea8cf9773a61084da1e5c56b1d7dd2d6128f8` |
| `verifier_refcoco+_s7.pt` | RefCOCO+ | mask-conditioned verifier | 166.5 MB | `c067cbd102e93dbaf93e53a451008ce81250ce4c9ebfdf96e8ac4a5149fd2a8d` |
| `verifier_refcocog_s7.pt` | RefCOCOg | mask-conditioned verifier | 166.5 MB | `53faccd77111a94ac4b297ec35789424ed318671417c7f81f2a712bf4b3e1983` |

Place the refinement checkpoints in `$TCF_CACHE_DIR/ckpt/` and the verifier checkpoints in `$TCF_CACHE_DIR/verifier/`,
or retrain them with `scripts/gpu_train.sh`. Training configurations are recorded alongside the evaluation summaries in
`experiments/fusion_if/results_detris/refiner_<dataset>_s7.json` (`args`) and
`experiments/fusion_if/results_verifier/VERtrain_verifier_<dataset>_s7.json`.
Verify integrity with `sha256sum -c checkpoints.sha256` inside the checkpoint directory.
