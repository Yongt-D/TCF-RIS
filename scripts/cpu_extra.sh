#!/bin/bash
# CPU/diagnostic stage: established fusion baselines, ablations, reliability diagrams, fourth-source robustness,
# dynamic pooling comparisons, error anatomy, cross-corpus transfer, multi-seed stability, bottleneck/oracle controls,
# minimal no-refinement test controls, and FLOP/latency accounting.
# Usage: bash scripts/cpu_extra.sh
set -euo pipefail
cd "$(dirname "$0")/.."; FI=experiments/fusion_if; A=$FI/analysis; R=$FI/results_detris; L=$FI/results_lavt; V=$FI/results_verifier
M=$TCF_MAPS_DIR; G=0,0.5,1,2,4,8,16
OWN=refiner_refcoco_s7_val_per_sentence.json:pred
EXP="lavt=$L/LAVT_boxes_refcoco_val.json xdetris_rcp=$R/DETRISx_boxes_refcoco+_on_refcoco_val.json"
SRC="own=refiner/val/pred:round1:0.35 ref=refiner/val/pred:final:0.35 lavt=lavt:p:0.5 xdetris_rcp=xdetris_rcp:p:0.35"
C0=$A/hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json; C1=$A/hyp_choice_dev_lavt_xdetris_rcp_ver_refcoco_val.json
P0=$A/hyp_pixel_refcoco_val.json; PV=$A/hyp_pixel_ver_refcoco_val.json; PW=$A/hyp_pixel_weighted_ver_refcoco_val.json

# 1. zero-contamination check: image overlap of every evaluated split with every training split
python $FI/split_overlap.py

# 2. established fusion rules (STAPLE, discounted Dempster-Shafer, confidence-weighted mean, logistic stacking)
base() {
  local ds=$1 sp=$2 refn=$3; shift 3
  local srcs="ref=refiner/$sp/pred:final:0.35" confs="ref=${refn}_${sp}_per_sentence.json:pred:conff"
  for e in "$@"; do local nm=${e%%=*} rest=${e#*=}; srcs="$srcs $nm=${rest%=*}"; confs="$confs $nm=${rest##*=}:conf_mean"; done
  local fit="--fit-out $A/fusionbase_params_$ds.json"; [ $sp != val ] && fit="--fit-from $A/fusionbase_params_$ds.json --allow-test"
  python $FI/hyp_fusion_baselines.py --maps-root $M/${ds}_$sp --source $srcs --conf $confs --dataset $ds --split $sp $fit --tag ${ds}_$sp
}
for sp in val testA testB; do
  base refcoco $sp refiner_refcoco_s7 lavt=lavt:p:0.5=$L/LAVT_boxes_refcoco_$sp.json xdetris_rcp=xdetris_rcp:p:0.35=$R/DETRISx_boxes_refcoco+_on_refcoco_$sp.json
  base refcoco+ $sp refiner_refcoco+_s7 lavt=lavt:p:0.5=$L/LAVT_boxes_refcoco+_$sp.json xdetris_rc=xdetris_rc:p:0.35=$R/DETRISx_boxes_refcoco_on_refcoco+_$sp.json
done
for sp in val test; do base refcocog $sp refiner_refcocog_s7 lavt=lavt:p:0.5=$L/LAVT_boxes_refcocog_$sp.json; done
part() { echo "$1:$2:$A/hyp_pixel_tcf_$1_$2.json@select|weighted@2:$A/hyp_fusionbase_$1_$2.json@$3"; }
for k in mean_logit_cal staple ds_discount conf_weighted static_lr; do
  python $FI/hyp_bootstrap_pool.py --tag tcf_test_rule_$k --part $(part refcoco testA $k) $(part refcoco testB $k) $(part refcoco+ testA $k) $(part refcoco+ testB $k)
done
PG=$A/hyp_pixel_tcf_refcocog_test.json; BG=$A/hyp_fusionbase_refcocog_test.json
python $FI/hyp_bootstrap.py --dataset refcocog --split test --tag tcf_rules_refcocog_test \
  --pair "tcf=$PG:select|weighted@2,mean_logit_cal=$BG:mean_logit_cal" "tcf=$PG:select|weighted@2,staple=$BG:staple" \
         "tcf=$PG:select|weighted@2,ds_discount=$BG:ds_discount" "tcf=$PG:select|weighted@2,conf_weighted=$BG:conf_weighted" \
         "tcf=$PG:select|weighted@2,static_lr=$BG:static_lr"

# 3. arbiter evidence & hyperparameter sensitivity on RefCOCO val
variant() {
  local tag=$1; shift
  python $FI/hyp_select.py --own $OWN --expert $EXP --dataset refcoco --split val --verifier $V/VER_verifier_refcoco_s7_refcoco_val.json \
    --save-choice $A/hyp_choice_x_$tag.json --tag x_$tag "$@"
  python $FI/hyp_pixel.py --maps-root $M/refcoco_val --source $SRC --select $A/hyp_choice_x_$tag.json --refined ref --host1 own --gammas $G --tag x_$tag
}
variant confonly --drop agree,area,verifier
variant agreeonly --drop conf,area,verifier
variant veronly --drop conf,agree,area
variant l2_0.001 --l2 0.001
variant l2_0.1 --l2 0.1
variant l2_1 --l2 1
variant thr_0.3 --agree-thr 0.3
variant thr_0.7 --agree-thr 0.7

# 4. reliability evaluation & diagrams
python $FI/hyp_reliability.py --tag refcoco_val --own $OWN --expert $EXP \
  --variant confonly=$A/hyp_choice_x_confonly.json agreeonly=$A/hyp_choice_x_agreeonly.json veronly=$A/hyp_choice_x_veronly.json \
            nover=$C0 full=$C1 --diagram confonly full

# 5. fourth-source robustness stress test (cross-corpus LAVT on val)
four() {
  local ds=$1 refn=$2 dx=$3 dxj=$4 lx=$5 lxj=$6 vt=$7
  python $FI/hyp_select.py --own ${refn}_val_per_sentence.json:pred --expert lavt=$L/LAVT_boxes_${ds}_val.json $dx=$dxj $lx=$lxj \
    --dataset $ds --split val --verifier $V/VER_${vt}_4src_${ds}_val.json --save-choice $A/hyp_choice_x4_${ds}_val.json --tag x4_${ds}_val
  python $FI/hyp_pixel.py --maps-root $M/${ds}_val --source own=refiner/val/pred:round1:0.35 ref=refiner/val/pred:final:0.35 lavt=lavt:p:0.5 \
    $dx=$dx:p:0.35 $lx=$lx:p:0.5 --ensemble ref,lavt,$dx,$lx --select $A/hyp_choice_x4_${ds}_val.json --refined ref --host1 own \
    --gammas $G --dataset $ds --tag x4_${ds}_val
  python $FI/hyp_fusion_baselines.py --maps-root $M/${ds}_val --source ref=refiner/val/pred:final:0.35 lavt=lavt:p:0.5 $dx=$dx:p:0.35 $lx=$lx:p:0.5 \
    --conf ref=${refn}_val_per_sentence.json:pred:conff lavt=$L/LAVT_boxes_${ds}_val.json:conf_mean $dx=$dxj:conf_mean $lx=$lxj:conf_mean \
    --dataset $ds --split val --fit-out $A/fusionbase_params_${ds}_4src.json --tag ${ds}_val_4src
}
four refcoco refiner_refcoco_s7 xdetris_rcp $R/DETRISx_boxes_refcoco+_on_refcoco_val.json xlavt_rcp $L/LAVTx_boxes_refcoco+_on_refcoco_val.json verifier_refcoco_s7
four refcoco+ refiner_refcoco+_s7 xdetris_rc $R/DETRISx_boxes_refcoco_on_refcoco+_val.json xlavt_rc $L/LAVTx_boxes_refcoco_on_refcoco+_val.json verifier_refcoco+_s7

# 6. component & source-pool ablations on RefCOCO val
python $FI/hyp_pixel.py --maps-root $M/refcoco_val --source own=refiner/val/pred:round1:0.35 lavt=lavt:p:0.5 xdetris_rcp=xdetris_rcp:p:0.35 \
  --select $C1 --refined own --host1 own --gammas $G --tag abl_norefine_refcoco_val
for e in lavt xdetris_rcp; do
  if [ $e = lavt ]; then X=lavt=$L/LAVT_boxes_refcoco_val.json; T=0.5; else X=xdetris_rcp=$R/DETRISx_boxes_refcoco+_on_refcoco_val.json; T=0.35; fi
  python $FI/hyp_select.py --own $OWN --expert $X --dataset refcoco --split val --verifier $V/VER_verifier_refcoco_s7_refcoco_val.json \
    --save-choice $A/hyp_choice_abl_only${e}_refcoco_val.json --tag abl_only${e}_refcoco_val
  python $FI/hyp_pixel.py --maps-root $M/refcoco_val --source own=refiner/val/pred:round1:0.35 ref=refiner/val/pred:final:0.35 $e=$e:p:$T \
    --select $A/hyp_choice_abl_only${e}_refcoco_val.json --refined ref --host1 own --gammas $G --tag abl_only${e}_refcoco_val
done

# 7. error decomposition, agreement patterns, and object-size stratification
python $FI/hyp_errors.py --tag refcoco_val --spec "host=$C0:own_round1" "refined=$C0:own_refined" \
  "pixavg=$P0:ref+lavt+xdetris_rcp|mean_logit_cal" "tcf=$PW:select|weighted_cv"
python $FI/hyp_conflict.py --own $OWN --expert $EXP --dataset refcoco --split val --tag refcoco_val \
  --spec "host=$C0:own_round1" "refined=$C0:own_refined" "pixavg=$P0:ref+lavt+xdetris_rcp|mean_logit_cal" "select=$PV:select|chosen" \
         "within=$PV:select|within_target_cal" "tcf=$PW:select|weighted_cv"
python $FI/hyp_size.py --dataset refcoco --split val --tag tcf_weighted_refcoco_val \
  --spec "host=$C0:own_round1" "refined=$C0:own_refined" "pixavg=$P0:ref+lavt+xdetris_rcp|mean_logit_cal" "tcf=$PW:select|weighted_cv"

# 8. dynamic pooling, cross-corpus transfer, error anatomy, seed stability, mechanism & minimal test diagnostics
python $FI/hyp_supplement.py --maps-root $M
python $FI/hyp_anatomy_and_pooling.py --maps-root $M
python $FI/hyp_seed_stability.py --maps-root $M
python $FI/hyp_mechanism_analysis.py --maps-root $M
python $FI/hyp_test_controls_and_des.py --maps-root $M

# 9. computation per expression (FLOP counts)
python $FI/detris_flops.py
python $FI/detris_refiner_flops.py
python $FI/fusion_flops.py
