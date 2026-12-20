#!/usr/bin/env bash
set -euo pipefail
ROOT="$(realpath "${MELISSA_ROOT:-../melissa}")"
OUT="$(realpath -m revision_R2/results/melissa_wahba)"
PYTHON="${PYTHON:-python3}"
RAW="${RAW:-$ROOT/data/raw}"
mkdir -p "$OUT"
[[ -f "$RAW/hourly_eye_centers.csv" ]] || { echo "Missing raw data: $RAW" >&2; exit 1; }
for lambda in ${LAMBDAS:-0 0.001 0.01 0.1}; do
 tag="lambda_${lambda//./p}"
 dest="$OUT/$tag"; mkdir -p "$dest"
 data="$dest/prepared"
 if [[ "$lambda" == 0.001 ]]; then data="$ROOT/data/processed"; fi
 if [[ ! -f "$data/manifest.json" ]]; then
  [[ "$lambda" != 0.001 ]] || { echo 'Missing original reference'; exit 1; }
  "$PYTHON" "$ROOT/src/prepare_melissa_hourly.py" --input_dir "$RAW" --centers "$RAW/hourly_eye_centers.csv" --outdir "$data" --dev_key '' --val_key '' --test_key '' --nx 40 --ny 40 --dz 20 --dt_minutes 5 --holdout_gap_minutes 0 --wahba_lambda "$lambda" --max_height 300 2>&1 | tee "$dest/prepare.log"
 fi
 "$PYTHON" - "$data" "$lambda" <<'PY'
import json,sys,numpy as np
from pathlib import Path
p=Path(sys.argv[1]); m=json.loads((p/'manifest.json').read_text()); q=m['preprocessing']
assert m['n_train_snapshots']==m['n_power_snapshots_available']==61
assert not any(m.get(k) for k in ('dev_key','val_key','test_key_reserved'))
assert q['wahba_lambda']==float(sys.argv[2]) and q['nx']==q['ny']==40 and q['dz_requested_m']==20 and q['dt_minutes']==5
assert np.load(p/'train_X.npy',mmap_mode='r').shape==(17304000,4)
assert np.load(p/'train_Yuv.npy',mmap_mode='r').shape==(17304000,2)
PY
 for seed in ${SEEDS:-1234}; do
  model="$dest/models/seed_$seed"; analysis="$dest/analysis/seed_$seed"
  if [[ "$lambda" == 0.001 ]]; then model="$ROOT/outputs/split_protocol/models/seed_$seed"; fi
  if [[ ! -f "$model/summary.json" || ! -f "$model/best_model.pt" ]]; then
   [[ "$lambda" != 0.001 ]] || { echo "Missing baseline $model"; exit 1; }
   mkdir -p "$model"
   "$PYTHON" "$ROOT/src/train_melissa_split_protocol.py" --data_dir "$data" --outdir "$model" --seed "$seed" --split_seed 260926 --train_fraction .70 --val_fraction .15 --width 80 --depth 5 --nEpoch 2500 --nBatch 25 --dataBatchSize 512 --divBatchSize 2048 --bottomBatchSize 1024 --valDataSize 24000 --testDataSize 100000 --evalDivSize 8192 --evalBdySize 8192 --lr .01 --weight_decay .000001 --step_size 200 --gamma .5 --grad_clip 1 --beta_div .03 --beta_bdy 1 --eval_every 20 --log_every 20 2>&1 | tee "$model/training.log"
  fi
  mkdir -p "$analysis"
  if [[ ! -f "$analysis/vertical_velocity_summary.json" ]]; then
   MPLBACKEND=Agg "$PYTHON" "$ROOT/src/analyze_melissa_vertical_velocity_split.py" --data_dir "$data" --model_dir "$model" --outdir "$analysis" 2>&1 | tee "$analysis/analysis.log"
  fi
 done
done
