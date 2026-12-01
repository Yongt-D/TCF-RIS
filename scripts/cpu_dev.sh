#!/bin/bash
# CPU stage, development split (val) of one dataset: target arbiter with 2-fold image-parity cross-validation (plus full-val
# weights saved for test splits), TCF across the gamma grid, pixel-level baselines, and image-level paired bootstrap.
# Requires probability maps exported by `scripts/gpu_maps.sh <dataset> val`.
# Usage: bash scripts/cpu_dev.sh <refcoco|refcoco+|refcocog>
set -euo pipefail
cd "$(dirname "$0")/.."; FI=experiments/fusion_if; A=$FI/analysis; R=$FI/results_detris; L=$FI/results_lavt; V=$FI/results_verifier
DS=$1; MR=$TCF_MAPS_DIR/${DS}_val; G=0,0.5,1,2,4,8,16
case $DS in
  refcoco)  OWN=refiner_refcoco_s7_val_per_sentence.json:pred; VT=verifier_refcoco_s7
            EXP="lavt=$L/LAVT_boxes_refcoco_val.json xdetris_rcp=$R/DETRISx_boxes_refcoco+_on_refcoco_val.json"
            VSRC="own=refiner/val/pred:round1:0.35 lavt=lavt:p:0.5 xdetris_rcp=xdetris_rcp:p:0.35"
            ENS="ref,lavt,xdetris_rcp own,lavt,xdetris_rcp";;
  refcoco+) OWN=refiner_refcoco+_s7_val_per_sentence.json:pred; VT=verifier_refcoco+_s7
            EXP="lavt=$L/LAVT_boxes_refcoco+_val.json xdetris_rc=$R/DETRISx_boxes_refcoco_on_refcoco+_val.json"
            VSRC="own=refiner/val/pred:round1:0.35 lavt=lavt:p:0.5 xdetris_rc=xdetris_rc:p:0.35"
            ENS="ref,lavt,xdetris_rc own,lavt,xdetris_rc";;
  refcocog) OWN=refiner_refcocog_s7_val_per_sentence.json:pred; VT=verifier_refcocog_s7
            EXP="lavt=$L/LAVT_boxes_refcocog_val.json"
            VSRC="own=refiner/val/pred:round1:0.35 lavt=lavt:p:0.5"
            ENS="ref,lavt own,lavt";;
  *) echo "unknown dataset $DS"; exit 1;;
esac
VER=$V/VER_${VT}_${DS}_val.json; CH=$A/hyp_choice_tcf_${DS}_val.json
python $FI/hyp_select.py --own $OWN --expert $EXP --dataset $DS --split val --verifier $VER --save-choice $CH \
  --save-weights $A/arbiter_weights_tcf_$DS.json --tag tcf_${DS}_val
if [ $DS != refcoco ]; then
  PX=$A/hyp_pixel_tcf_${DS}_val.json; FIRST=$(echo $ENS | cut -d" " -f1)
  python $FI/hyp_pixel.py --maps-root $MR --source ref=refiner/val/pred:final:0.35 $VSRC --ensemble $ENS --select $CH \
    --refined ref --host1 own --gammas $G --dataset $DS --tag tcf_${DS}_val
  python $FI/hyp_bootstrap.py --dataset $DS --tag tcf_${DS}_val \
    --pair "tcf=$PX:select|weighted_cv,pixavg=$PX:${FIRST//,/+}|mean_logit_cal" "tcf=$PX:select|weighted_cv,within=$PX:select|within_target_cal" \
           "tcf=$PX:select|weighted_cv,refined=$CH:own_refined" "tcf=$PX:select|weighted_cv,host=$CH:own_round1"
  exit 0
fi
# Development-split decomposition runs on RefCOCO val (with and without verifier, hard selection, and 4-source baselines)
C0=$A/hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json; C1=$A/hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json
python $FI/hyp_select.py --own $OWN --expert $EXP --dataset refcoco --split val --save-choice $C0 --tag dev_lavt_xdetris_rcp
python $FI/hyp_select.py --own $OWN --expert $EXP --dataset refcoco --split val --verifier $VER --save-choice $C1 --tag dev_lavt_xdetris_rcp_ver
S="own=refiner/val/pred:round1:0.35 ref=refiner/val/pred:final:0.35 lavt=lavt:p:0.5 xdetris_rcp=xdetris_rcp:p:0.35"
python $FI/hyp_pixel.py --maps-root $MR --source $S xlavt_rcp=xlavt_rcp:p:0.5 \
  --ensemble own,lavt,xdetris_rcp ref,lavt,xdetris_rcp own,lavt ref,lavt own,lavt,xdetris_rcp,xlavt_rcp ref,lavt,xdetris_rcp,xlavt_rcp \
  --select $C0 --refined ref --host1 own --tag refcoco_val
python $FI/hyp_pixel.py --maps-root $MR --source $S --select $C1 --refined ref --host1 own --tag ver_refcoco_val
python $FI/hyp_pixel.py --maps-root $MR --source $S --select $C1 --refined ref --host1 own --gammas $G --tag weighted_ver_refcoco_val
python $FI/hyp_pixel.py --maps-root $MR --source $S --select $C0 --refined ref --host1 own --gammas $G --tag weighted_nover_refcoco_val
PX=$A/hyp_pixel_weighted_ver_refcoco_val.json
python $FI/hyp_bootstrap.py --dataset refcoco --tag weighted_ver_refcoco_val \
  --pair "weighted=$PX:select|weighted_cv,pixens=$A/hyp_pixel_refcoco_val.json:ref+lavt+xdetris_rcp|mean_logit_cal" \
         "weighted=$PX:select|weighted_cv,within_ver=$PX:select|within_target_cal" "weighted=$PX:select|weighted_cv,refined=$C0:own_refined" \
         "weighted=$PX:select|weighted_cv,host=$C0:own_round1" "weighted=$PX:select|weighted_cv,atr_ver=$PX:select|chosen"
