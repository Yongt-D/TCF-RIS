#!/bin/bash
# GPU stage 2: export probability maps, boxes, confidences, and verifier scores on one split.
# Maps go to $TCF_MAPS_DIR/<dataset>_<split>/<source>/; per-expression JSONs go to experiments/fusion_if/results_*.
# Test splits require --allow-test; in the paper each test split was processed once.
# Usage: bash scripts/gpu_maps.sh <refcoco|refcoco+|refcocog> <val|testA|testB|test>
set -euo pipefail
cd "$(dirname "$0")/.."; FI=experiments/fusion_if
DS=$1; SP=$2; M=$TCF_MAPS_DIR/${DS}_$SP; T=""; [ "$SP" != val ] && T="--allow-test"
case $DS in
  refcoco)  NAME=refiner_refcoco_s7;  VTAG=verifier_refcoco_s7;  DX=xdetris_rcp; DXM=refcoco+; LX=xlavt_rcp;;
  refcoco+) NAME=refiner_refcoco+_s7; VTAG=verifier_refcoco+_s7; DX=xdetris_rc;  DXM=refcoco;  LX=xlavt_rc;;
  refcocog) NAME=refiner_refcocog_s7; VTAG=verifier_refcocog_s7; DX="";          DXM="";       LX="";;
  *) echo "unknown dataset $DS"; exit 1;;
esac
mkdir -p $M
# host: round 1 and refined round 2 (maps refiner/<split>/pred/{round1,final}); per-expression results in results_detris/
python $FI/eval_detris_refiner.py --name $NAME --splits $SP --policies pred --rows 16 $T --dump-maps $M/refiner
# expert: LAVT trained on the evaluated corpus
python $FI/lavt_boxes.py --dataset $DS --split $SP $T --dump-maps $M/lavt --out $M
cp $M/LAVT_boxes_${DS}_$SP.json $FI/results_lavt/
SRC="own=refiner/$SP/pred:round1:0.35 lavt=lavt:p:0.5"
if [ -n "$DX" ]; then
  # expert: DETRIS-L trained on the complementary corpus (RefCOCO <-> RefCOCO+; none for RefCOCOg, see split_overlap.json)
  python $FI/detris_boxes.py --model $DXM --dataset $DS --split $SP $T --dump-maps $M/$DX --out $M
  cp $M/DETRISx_boxes_${DXM}_on_${DS}_$SP.json $FI/results_detris/
  SRC="$SRC $DX=$DX:p:0.35"
fi
# verifier scores of candidate targets (round-1 masks of the host and experts)
[ "$SP" != val ] && python $FI/verifier.py cache --dataset $DS --split $SP --allow-test --workers 12
python $FI/verifier.py score --dataset $DS --split $SP $T --tag $VTAG --maps-root $M --source $SRC
if [ "$SP" = val ] && [ -n "$LX" ]; then
  # four-source robustness stress test (val only): cross-corpus LAVT added as an unscreened fourth source
  python $FI/lavt_boxes.py --model $DXM --dataset $DS --split val --dump-maps $M/$LX --out $M
  cp $M/LAVTx_boxes_${DXM}_on_${DS}_val.json $FI/results_lavt/
  python $FI/verifier.py score --dataset $DS --split val --tag $VTAG --maps-root $M --source $SRC $LX=$LX:p:0.5 \
    --out-name VER_${VTAG}_4src_${DS}_val.json
fi
