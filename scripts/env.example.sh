# Copy to scripts/env.sh, set local paths, and run `source scripts/env.sh` before invoking pipeline scripts.
export TCF_DATA_ROOT=/path/to/refcoco_data        # refcoco/, refcoco+/, refcocog/ (refer annotations) and images/train2014/
export TCF_CACHE_DIR=/path/to/cache               # feature caches; trained weights go in $TCF_CACHE_DIR/ckpt/ and /verifier/
export TCF_MAPS_DIR=/path/to/maps                 # probability maps, one folder <dataset>_<split> per split (~5 GB total)
export DETRIS_ROOT=/path/to/DETRIS-main           # github.com/jiaqihuang01/DETRIS, with checkpoints/ and pretrain/
export LAVT_ROOT=/path/to/LAVT-RIS-main           # github.com/yz93/LAVT-RIS, with checkpoints/
export LAVT_BERT_DIR=/path/to/bert-base-uncased   # huggingface.co/bert-base-uncased
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
