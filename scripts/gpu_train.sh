#!/bin/bash
# GPU stage 1: train the host second-pass refiner and mask-conditioned verifier for one dataset (seed 7).
# Writes experiments/fusion_if/results_detris/<name>.json, $TCF_CACHE_DIR/ckpt/<name>.pt, and
# $TCF_CACHE_DIR/verifier/<tag>.pt. Pretrained weights are listed in CHECKPOINTS.md; skip this stage to use them.
# Usage: bash scripts/gpu_train.sh <refcoco|refcoco+|refcocog>
set -euo pipefail
cd "$(dirname "$0")/.."; FI=experiments/fusion_if
DS=$1
case $DS in
  refcoco)  NAME=refiner_refcoco_s7;   VTAG=verifier_refcoco_s7;   ACC="--accum 1 --eval-rows 24";;
  refcoco+) NAME=refiner_refcoco+_s7;  VTAG=verifier_refcoco+_s7;  ACC="--accum 1 --eval-rows 24";;
  refcocog) NAME=refiner_refcocog_s7;  VTAG=verifier_refcocog_s7;  ACC="--accum 2 --eval-rows 8";;   # 2 chunks per batch of 16 (12 GB GPU)
  *) echo "unknown dataset $DS"; exit 1;;
esac
# host refiner: second pass at the host's own predicted box, counterfactual conflicts G 0.3 / B 0.2, 6 epochs
python $FI/train_detris_refiner.py --name $NAME --dataset $DS --crop-size 448 --epochs 6 --seed 7 --policy pred \
  --extra-eval-policies oracle --conflict-g 0.3 --conflict-b 0.2 --conflict-global sentence $ACC
# verifier: frozen CLIP blocks 1-8 cached once per image; blocks 9-12 and top 4 text blocks fine-tuned
python $FI/verifier.py cache --dataset $DS --split train --workers 12
python $FI/verifier.py cache --dataset $DS --split val --workers 12
python $FI/verifier.py train --dataset $DS --tag $VTAG --epochs 6
