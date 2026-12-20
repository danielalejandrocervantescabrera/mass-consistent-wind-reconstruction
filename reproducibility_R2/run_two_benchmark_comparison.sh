#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}

DW1_SCRIPT=${DW1_SCRIPT:-deepwind_example1_fixed_lhs.py}
SA1_SCRIPT=${SA1_SCRIPT:-sasaki_example1_corrected.py}
DW2_SCRIPT=${DW2_SCRIPT:-deepwind_example2_fixed_lhs.py}
SA2_SCRIPT=${SA2_SCRIPT:-sasaki_example2_corrected.py}

DW1_OUT=${DW1_OUT:-out_example1_deepwind}
SA1_OUT=${SA1_OUT:-out_example1_sasaki}
DW2_OUT=${DW2_OUT:-out_example2_deepwind}
SA2_OUT=${SA2_OUT:-out_example2_sasaki}

mkdir -p "$DW1_OUT" "$SA1_OUT" "$DW2_OUT" "$SA2_OUT"

# ============================================================
# EXAMPLE I: favorable classical case
# ============================================================
for seed in 0 1 2; do
  tag="example1_resnet_seed${seed}"
  summary="${DW1_OUT}/summary/${tag}_eval_summary.csv"
  if [[ -f "$summary" ]]; then
    echo "[SKIP] DeepWind Example I seed=${seed}"
  else
    echo "[RUN] DeepWind Example I seed=${seed}"
    "$PYTHON" "$DW1_SCRIPT" \
      --width 60 --depth 2 \
      --nEpoch 2000 --nBatch 25 \
      --innerBatchSize 512 --bdyBatchSize 64 \
      --nObs 1024 --obsSampling lhs --obsSeed 12345 \
      --nVal 5000 --nTest 10000 --evalSeed 54321 \
      --penalty 1.0 --penalty2 1.0 --epsilon 0.1 \
      --lr 1e-2 --decay 1e-6 --step_size 200 --gamma 0.5 \
      --valEvery 10 --logEvery 30 \
      --seed "$seed" --outdir "$DW1_OUT" --tag "$tag" --noPlots
  fi
done

# Historical Sasaki setup in good.py used approximately n=100 and ep=0.01.
# We keep ep fixed and increase center count only as a numerical-resolution check.
for ncenters in 100 216 512; do
  tag="sasaki_example1_n${ncenters}_ep001"
  summary="${SA1_OUT}/summary/${tag}_eval_summary.csv"
  if [[ -f "$summary" ]]; then
    echo "[SKIP] Sasaki Example I nCenters=${ncenters}"
  else
    echo "[RUN] Sasaki Example I nCenters=${ncenters}, ep=0.01"
    "$PYTHON" "$SA1_SCRIPT" \
      --nCenters "$ncenters" --ep 0.01 --epsilon 0.1 \
      --nTest 10000 --nBottomEval 5000 --evalSeed 54321 \
      --outdir "$SA1_OUT" --tag "$tag"
  fi
done

# ============================================================
# EXAMPLE II: zero-source classical correction case
# ============================================================
for seed in 0 1 2; do
  tag="example2_resnet_seed${seed}"
  summary="${DW2_OUT}/summary/${tag}_eval_summary.csv"
  if [[ -f "$summary" ]]; then
    echo "[SKIP] DeepWind Example II seed=${seed}"
  else
    echo "[RUN] DeepWind Example II seed=${seed}"
    "$PYTHON" "$DW2_SCRIPT" \
      --width 60 --depth 2 \
      --nEpoch 2000 --nBatch 25 \
      --innerBatchSize 512 --bdyBatchSize 64 \
      --nObs 1024 --obsSampling lhs --obsSeed 12345 \
      --nVal 5000 --nTest 10000 --nBottomEval 5000 --evalSeed 54321 \
      --penalty 1.0 --penalty2 1.0 \
      --lr 1e-2 --decay 1e-6 --step_size 200 --gamma 0.5 \
      --valEvery 10 --logEvery 30 \
      --seed "$seed" --outdir "$DW2_OUT" --tag "$tag" --noPlots
  fi
done

# Historical vector_field_7.py used ep=1 and a 10x10x10-type grid (~1000 centers).
# Lower center counts are retained only as a numerical-resolution check.
for ncenters in 216 512 1000; do
  tag="sasaki_example2_n${ncenters}_ep1"
  summary="${SA2_OUT}/summary/${tag}_eval_summary.csv"
  if [[ -f "$summary" ]]; then
    echo "[SKIP] Sasaki Example II nCenters=${ncenters}"
  else
    echo "[RUN] Sasaki Example II nCenters=${ncenters}, ep=1.0"
    "$PYTHON" "$SA2_SCRIPT" \
      --nCenters "$ncenters" --ep 1.0 \
      --nTest 10000 --nBottomEval 5000 --evalSeed 54321 \
      --outdir "$SA2_OUT" --tag "$tag"
  fi
done

# ============================================================
# Aggregate both cases
# ============================================================
"$PYTHON" - "$DW1_OUT" "$SA1_OUT" "$DW2_OUT" "$SA2_OUT" <<'PY'
import csv, glob, os, sys
import numpy as np

DW1, SA1, DW2, SA2 = sys.argv[1:]

def read_one(path):
    with open(path, newline='') as f:
        return next(csv.DictReader(f))

def deepwind_stats(pattern, bottom_key):
    rows=[read_one(p) for p in sorted(glob.glob(pattern))]
    if not rows: return None, []
    keys=['best_val_mse_uv','test_mse_uv','test_mse_uvw','test_relL2_field','test_rms_div',bottom_key,'best_epoch','train_seconds']
    s={'n_runs':len(rows)}
    for k in keys:
        v=np.array([float(r[k]) for r in rows])
        s[k+'_mean']=float(v.mean())
        s[k+'_std']=float(v.std(ddof=1)) if len(v)>1 else 0.0
    return s,rows

s1,r1=deepwind_stats(os.path.join(DW1,'summary','example1_resnet_seed*_eval_summary.csv'),'test_rms_u3_bottom')
s2,r2=deepwind_stats(os.path.join(DW2,'summary','example2_resnet_seed*_eval_summary.csv'),'test_rms_bottom_bc')

sa1=[read_one(p) for p in sorted(glob.glob(os.path.join(SA1,'summary','sasaki_example1_n*_eval_summary.csv')))]
sa2=[read_one(p) for p in sorted(glob.glob(os.path.join(SA2,'summary','sasaki_example2_n*_eval_summary.csv')))]

# Save raw/mean helper files
for name,rows in [('deepwind_example1_runs.csv',r1),('deepwind_example2_runs.csv',r2),('sasaki_example1_resolution.csv',sa1),('sasaki_example2_resolution.csv',sa2)]:
    if rows:
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# Use highest prescribed numerical resolution as headline Sasaki result.
sa1_head=max(sa1,key=lambda r:int(r['nCenters_actual'])) if sa1 else None
sa2_head=max(sa2,key=lambda r:int(r['nCenters_actual'])) if sa2 else None

allrows=[]
def append_case(case, ds, ss, bottom_key):
    if ds:
        allrows.append({
          'case':case,'method':'DeepWind ResNet (mean 3 seeds)',
          'MSE_uv':ds['test_mse_uv_mean'],'MSE_uvw':ds['test_mse_uvw_mean'],
          'RMS_div':ds['test_rms_div_mean'],'RMS_bottom_BC':ds[bottom_key+'_mean'],
          'relL2':ds['test_relL2_field_mean'],
          'note':'frozen configuration selected on Example I'
        })
    if ss:
        allrows.append({
          'case':case,'method':f"Sasaki/RBF ({ss['nCenters_actual']} centers)",
          'MSE_uv':ss['test_mse_uv'],'MSE_uvw':ss['test_mse_uvw'],
          'RMS_div':ss['test_rms_div'],'RMS_bottom_BC':ss['test_rms_bottom_bc'],
          'relL2':ss['test_relL2_field'],
          'note':f"ep={ss['ep']}; cond={float(ss.get('gram_condition', ss.get('cond_gram'))):.3e}"
        })

append_case('Example I',s1,sa1_head,'test_rms_u3_bottom')
append_case('Example II',s2,sa2_head,'test_rms_bottom_bc')

if allrows:
    with open('two_benchmark_comparison.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    # individual case files
    for case,fn in [('Example I','example1_comparison.csv'),('Example II','example2_comparison.csv')]:
        rr=[r for r in allrows if r['case']==case]
        with open(fn,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)

print('[DONE] two_benchmark_comparison.csv')
PY

echo "Finished both benchmarks."
echo "Main output: two_benchmark_comparison.csv"
