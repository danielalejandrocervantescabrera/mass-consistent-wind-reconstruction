#!/usr/bin/env bash
set -euo pipefail
ROOT=$(realpath "${MELISSA_ROOT:-../melissa}")
OUT=$(realpath -m revision_R2/results)
PYTHON=${PYTHON:-python3}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MPLBACKEND=Agg OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p "$OUT" revision_R2/logs
exec 9>revision_R2/logs/overnight.lock
flock -n 9 || { echo 'Another overnight run is active'; exit 1; }
for f in prepare_melissa_hourly.py train_melissa_split_protocol.py analyze_melissa_vertical_velocity_split.py train_melissa_reconstruction_final.py; do test -f "$ROOT/src/$f"; done
BASE="$ROOT/data/processed"
for seed in 1234 2345 3456; do test -f "$ROOT/outputs/split_protocol/models/seed_$seed/best_model.pt"; done
prepare() {
 local dest=$1 raw=$2 nx=$3 dt=$4
 if [[ ! -f "$dest/.prepared_ok" ]]; then
  "$PYTHON" "$ROOT/src/prepare_melissa_hourly.py" --input_dir "$raw" --centers "$raw/hourly_eye_centers.csv" --outdir "$dest" --dev_key '' --val_key '' --test_key '' --nx "$nx" --ny "$nx" --dz 20 --dt_minutes "$dt" --holdout_gap_minutes 0 --wahba_lambda .001 --max_height 300 || return 1
  touch "$dest/.prepared_ok"
 fi
 "$PYTHON" - "$dest" "$nx" "$dt" <<'PY'
import sys,json,numpy as np
from pathlib import Path
p=Path(sys.argv[1]); n=int(sys.argv[2]); dt=int(sys.argv[3]); m=json.loads((p/'manifest.json').read_text()); q=m['preprocessing']; assert m['n_train_snapshots']==61 and not any(m.get(k) for k in ('dev_key','val_key','test_key_reserved')); assert q['nx']==q['ny']==n and q['dt_minutes']==dt and q['wahba_lambda']==.001
N=(3600//dt+1)*n*n*15
assert np.load(p/'train_X.npy',mmap_mode='r').shape==(N,4); assert np.load(p/'train_Yuv.npy',mmap_mode='r').shape==(N,2)
PY
}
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
alpha_case() {
 local alpha=$1 dest raw
 dest="$OUT/melissa_alpha/alpha_${alpha//./p}"; raw="$dest/raw"; mkdir -p "$raw"
 "$PYTHON" - "$ROOT/data/raw" "$raw" "$alpha" <<'PY' || return 1
import sys,shutil,numpy as np
from pathlib import Path
src,dst=map(Path,sys.argv[1:3]); alpha=float(sys.argv[3]); files=sorted(src.glob('*.dat')); assert len(files)==61
shutil.copy2(src/'hourly_eye_centers.csv',dst/'hourly_eye_centers.csv')
for f in files:
 a=np.loadtxt(f); assert a.shape==(800,8); xy,inv=np.unique(a[:,:2],axis=0,return_inverse=True); assert len(xy)==100
 for j in range(len(xy)):
  ix=np.flatnonzero(inv==j); assert np.array_equal(np.sort(a[ix,2]),[10,50,90,130,170,210,250,290]); k=ix[a[ix,2]==50][0]; a[ix,6]=a[k,6]*(a[ix,2]/50)**alpha; a[ix,7]=a[k,7]; th=np.deg2rad(a[ix,7]); a[ix,3]=-a[ix,6]*np.sin(th); a[ix,4]=-a[ix,6]*np.cos(th)
 np.savetxt(dst/f.name,a,fmt='%.8f',header='lat lon z u v w speed direction')
PY
 prepare "$dest/prepared" "$raw" 40 5 > "$dest/prepare.log" 2>&1 || return 1
 for seed in ${SEEDS:-1234 2345 3456}; do echo "E06 alpha=$alpha seed=$seed"; run_model "$dest" "$dest/prepared" .03 "$seed" || return 1; done
}
 beta_case() {
 local beta=$1 dest="$OUT/melissa_beta_R2/beta_${1//./p}"
 for seed in ${SEEDS:-1234 2345 3456}; do echo "E07 beta=$beta seed=$seed"; run_model "$dest" "$BASE" "$beta" "$seed" || return 1; done
}
fail=0
for alpha in ${ALPHAS:-0.05 0.15 0.20}; do alpha_case "$alpha" || { echo "FAILED E06 $alpha"; fail=1; }; done
for beta in ${BETAS:-0.1 0.3}; do beta_case "$beta" || { echo "FAILED E07 $beta"; fail=1; }; done
"$PYTHON" - "$OUT" "$ROOT" <<'PY'
import sys,json,pandas as pd
from pathlib import Path
out,root=map(Path,sys.argv[1:]); rows=[]
for family in ['melissa_alpha','melissa_beta_R2']:
 for p in sorted((out/family).glob('*/models/seed_*/summary.json')):
  if not (p.parent/'.trained_ok').exists(): continue
  s=json.loads(p.read_text()); row=dict(experiment=family,case=p.parents[2].name,seed=s['seeds']['network_and_collocation']); row.update({k:v for k,v in s['test'].items() if isinstance(v,(int,float))}); row.update({k:v for k,v in s['test_physics'].items() if isinstance(v,(int,float))}); q=p.parents[2]/'analysis'/p.parent.name/'vertical_velocity_summary.json'
  if q.exists() and (q.parent/'.analysis_ok').exists():
   for k,v in json.loads(q.read_text()).get('statistics_over_real_hourly_times',{}).items():
    if isinstance(v,dict) and 'mean' in v: row[k]=v['mean']
  rows.append(row)
if rows:
 d=pd.DataFrame(rows); d.to_csv(out/'overnight_runs.csv',index=False); d.drop(columns='seed').groupby(['experiment','case']).agg(['mean','std']).to_csv(out/'overnight_mean.csv')
PY
exit "$fail"
