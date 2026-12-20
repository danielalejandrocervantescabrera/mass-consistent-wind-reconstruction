#!/usr/bin/env bash
set -euo pipefail
ROOT=$(realpath "${MELISSA_ROOT:-../melissa}")
OUT=$(realpath -m revision_R2/results)
PYTHON=${PYTHON:-python3}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MPLBACKEND=Agg OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p "$OUT" revision_R2/logs
exec 9>revision_R2/logs/overnight.lock
echo "Waiting for E06/E07 lock..."
flock 9
echo "Lock acquired"
for f in prepare_melissa_hourly.py train_melissa_split_protocol.py analyze_melissa_vertical_velocity_split.py train_melissa_reconstruction_final.py; do test -f "$ROOT/src/$f"; done
BASE="$ROOT/data/processed"
for seed in 1234 2345 3456; do test -f "$ROOT/outputs/split_protocol/models/seed_$seed/best_model.pt"; done
run_model() {
 local dest=$1 data=$2 beta=$3 seed=$4 model analysis
 model="$dest/models/seed_$seed"; analysis="$dest/analysis/seed_$seed"; mkdir -p "$model" "$analysis"
 if [[ ! -f "$model/.trained_ok" ]]; then
  "$PYTHON" "$ROOT/src/train_melissa_split_protocol.py" --data_dir "$data" --outdir "$model" --seed "$seed" --split_seed 260926 --train_fraction .70 --val_fraction .15 --width 80 --depth 5 --nEpoch 2500 --nBatch 25 --dataBatchSize 512 --divBatchSize 2048 --bottomBatchSize 1024 --valDataSize 24000 --testDataSize 100000 --evalDivSize 8192 --evalBdySize 8192 --lr .01 --weight_decay .000001 --step_size 200 --gamma .5 --grad_clip 1 --beta_div "$beta" --beta_bdy 1 --eval_every 20 --log_every 20 > "$model/training.log" 2>&1 || return 1
  test -s "$model/best_model.pt" && test -s "$model/summary.json" || return 1
  touch "$model/.trained_ok"
 fi
 if [[ ! -f "$analysis/.analysis_ok" ]]; then
  "$PYTHON" "$ROOT/src/analyze_melissa_vertical_velocity_split.py" --data_dir "$data" --model_dir "$model" --outdir "$analysis" > "$analysis/analysis.log" 2>&1 || return 1
  test -s "$analysis/vertical_velocity_summary.json" || return 1
  touch "$analysis/.analysis_ok"
 fi
}
SCRIPTS=$(realpath revision_R2/scripts)
for family in melissa_alpha/alpha_0p05 melissa_alpha/alpha_0p15 melissa_alpha/alpha_0p20 melissa_beta_R2/beta_0p1 melissa_beta_R2/beta_0p3; do
 for seed in 1234 2345 3456; do test -f "$OUT/$family/analysis/seed_$seed/.analysis_ok" || { echo "Incomplete previous run: $family $seed"; exit 1; }; done
done
prepare_case() {
 local dest=$1 raw=$2 nx=$3 dz=$4 dt=$5
 mkdir -p "$dest"
 if [[ ! -f "$dest/.prepared_ok" ]]; then
 "$PYTHON" "$ROOT/src/prepare_melissa_hourly.py" --input_dir "$raw" --centers "$raw/hourly_eye_centers.csv" --outdir "$dest" --dev_key '' --val_key '' --test_key '' --nx "$nx" --ny "$nx" --dz "$dz" --dt_minutes "$dt" --holdout_gap_minutes 0 --wahba_lambda .001 --max_height 300 > "$dest/prepare.log" 2>&1
 touch "$dest/.prepared_ok"
 fi
}
D="$OUT/melissa_holdout/block"
"$PYTHON" "$SCRIPTS/R2_remaining_helper.py" split "$ROOT" "$D"
prepare_case "$D/prepared" "$D/raw" 40 20 5
for seed in 1234 2345 3456; do echo "E04 seed=$seed"; run_model "$D" "$D/prepared" .03 "$seed"; done
"$PYTHON" "$SCRIPTS/R2_remaining_helper.py" holdout "$ROOT" "$D"
D="$OUT/E08_matched"; mkdir -p "$D"
for seed in 3 4 5 6 7 8 9; do
 for arch in resnet mlp; do
 tag="cmp_${arch}_w60_d2_i512_b64_nobs1024_s${seed}"
 if [[ ! -f "$D/$tag.ok" ]]; then
 echo "E08 $arch seed=$seed"
 "$PYTHON" deepWind3D_vortex_autograd_mlp_vs_resnet.py --architecture "$arch" --width 60 --depth 2 --nEpoch 2000 --nBatch 25 --innerBatchSize 512 --bdyBatchSize 64 --nObs 1024 --obsSampling lhs --obsSeed 12345 --nVal 5000 --nTest 10000 --evalSeed 54321 --penalty 1 --penalty2 1 --lr .01 --decay .000001 --step_size 200 --gamma .5 --valEvery 10 --logEvery 30 --seed "$seed" --device cuda:0 --outdir "$D" --tag "$tag" --noPlots > "$D/$tag.log" 2>&1
 test -s "$D/checkpoints/${tag}_best.pt"; touch "$D/$tag.ok"
 fi
 done
done
"$PYTHON" "$SCRIPTS/eval_R2_E08.py" --device cuda:0
for spec in 'horizontal 20 20 5' 'vertical 40 40 5' 'temporal 40 20 15'; do
 read -r name nx dz dt <<< "$spec"; D="$OUT/melissa_density/$name"
 prepare_case "$D/prepared" "$ROOT/data/raw" "$nx" "$dz" "$dt"
 for seed in 1234 2345 3456; do echo "E09 $name seed=$seed"; run_model "$D" "$D/prepared" .03 "$seed"; done
done
"$PYTHON" "$SCRIPTS/R2_remaining_helper.py" common "$ROOT" "$OUT"
echo 'R2 remaining completed'
