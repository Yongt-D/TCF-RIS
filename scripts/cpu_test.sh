#!/bin/bash
# CPU stage, test splits (evaluated once under the pre-specified confirmation protocol): applies val-fitted arbiter weights
# and val-selected gamma, computes per-split and 4-split pooled image-level paired bootstrap intervals, and writes verdict.
# Usage: bash scripts/cpu_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."; FI=experiments/fusion_if; A=$FI/analysis; M=$TCF_MAPS_DIR
gam() { python -c "import json; print(format(json.load(open('$1'))['gamma_cv']['gamma_on_all_val'], 'g'))"; }
G_rc=$(gam $A/hyp_pixel_weighted_ver_refcoco_val.json); G_rcp=$(gam $A/hyp_pixel_tcf_refcoco+_val.json); G_rcg=$(gam $A/hyp_pixel_tcf_refcocog_val.json)
echo "gamma chosen on val: refcoco $G_rc, refcoco+ $G_rcp, refcocog $G_rcg"
stage() {
  local ds=$1 s=$2 own=$3 vt=$4 g=$5 exp=$6 src=$7 ens=$8
  local CH=$A/hyp_choice_tcf_${ds}_$s.json PX=$A/hyp_pixel_tcf_${ds}_$s.json first=$(echo $ens | cut -d" " -f1)
  python $FI/hyp_select.py --allow-test --own $own --expert $exp --dataset $ds --split $s \
    --verifier $FI/results_verifier/VER_${vt}_${ds}_$s.json --fit-from $A/arbiter_weights_tcf_$ds.json --save-choice $CH --tag tcf_${ds}_$s
  python $FI/hyp_pixel.py --allow-test --maps-root $M/${ds}_$s --source ref=refiner/$s/pred:final:0.35 $src --ensemble $ens \
    --select $CH --refined ref --host1 own --gammas $g --dataset $ds --split $s --tag tcf_${ds}_$s
  python $FI/hyp_bootstrap.py --dataset $ds --split $s --tag tcf_${ds}_$s \
    --pair "tcf=$PX:select|weighted@$g,pixavg=$PX:${first//,/+}|mean_logit_cal" "tcf=$PX:select|weighted@$g,refined=$CH:own_refined" \
           "tcf=$PX:select|weighted@$g,host=$CH:own_round1" "tcf=$PX:select|weighted@$g,within=$PX:select|within_target_cal"
}
for s in testA testB; do
  stage refcoco $s refiner_refcoco_s7_${s}_per_sentence.json:pred verifier_refcoco_s7 $G_rc \
    "lavt=$FI/results_lavt/LAVT_boxes_refcoco_$s.json xdetris_rcp=$FI/results_detris/DETRISx_boxes_refcoco+_on_refcoco_$s.json" \
    "own=refiner/$s/pred:round1:0.35 lavt=lavt:p:0.5 xdetris_rcp=xdetris_rcp:p:0.35" "ref,lavt,xdetris_rcp own,lavt,xdetris_rcp"
  stage refcoco+ $s refiner_refcoco+_s7_${s}_per_sentence.json:pred verifier_refcoco+_s7 $G_rcp \
    "lavt=$FI/results_lavt/LAVT_boxes_refcoco+_$s.json xdetris_rc=$FI/results_detris/DETRISx_boxes_refcoco_on_refcoco+_$s.json" \
    "own=refiner/$s/pred:round1:0.35 lavt=lavt:p:0.5 xdetris_rc=xdetris_rc:p:0.35" "ref,lavt,xdetris_rc own,lavt,xdetris_rc"
done
stage refcocog test refiner_refcocog_s7_test_per_sentence.json:pred verifier_refcocog_s7 $G_rcg \
  "lavt=$FI/results_lavt/LAVT_boxes_refcocog_test.json" "own=refiner/test/pred:round1:0.35 lavt=lavt:p:0.5" "ref,lavt own,lavt"
part() { echo "$1:$2:$A/hyp_pixel_tcf_$1_$2.json@select|weighted@$3:$A/hyp_pixel_tcf_$1_$2.json@$4|mean_logit_cal"; }
python $FI/hyp_bootstrap_pool.py --tag tcf_test_pixavg \
  --part $(part refcoco testA $G_rc ref+lavt+xdetris_rcp) $(part refcoco testB $G_rc ref+lavt+xdetris_rcp) \
         $(part refcoco+ testA $G_rcp ref+lavt+xdetris_rc) $(part refcoco+ testB $G_rcp ref+lavt+xdetris_rc)
python $FI/tcf_verdict.py
