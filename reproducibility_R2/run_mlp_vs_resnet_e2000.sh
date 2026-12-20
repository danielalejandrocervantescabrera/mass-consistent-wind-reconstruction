#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Controlled MLP vs ResNet comparison
# ============================================================
# Same physics functional, observations, optimizer, parameter count,
# width, depth and training budget.  The ONLY architectural change is
# whether each two-layer body block has the residual addition x <- x+y.
#
# Frozen protocol:
#   width=60, depth=2
#   N_obs=1024 fixed LHS
#   innerBatchSize=512, bdyBatchSize=64
#   beta1=beta2=1
#   nEpoch=2000, nBatch=25, valEvery=10
#   seeds=0,1,2
#
# 2 architectures x 3 seeds = 6 runs.
# Checkpoint selection: best validation MSE(u,v) only.
# test_* outputs are development diagnostics, not final virgin test.
# ============================================================

PYTHON_BIN="${PYTHON_BIN:-python3}"
CODE="${CODE:-deepWind3D_vortex_autograd_mlp_vs_resnet.py}"
OUTDIR="${OUTDIR:-out_mlp_vs_resnet}"
LOGDIR="${LOGDIR:-mlp_vs_resnet_logs}"

WIDTH=60
DEPTH=2
INNER=512
BDY=64
NOBS=1024
OBS_SAMPLING="lhs"
OBS_SEED=12345
EVAL_SEED=54321
EPOCHS=2000
NVAL=5000
NTEST=10000
VAL_EVERY=10
BETA1=1.0
BETA2=1.0
SEEDS=(0 1 2)
ARCHS=(resnet mlp)

mkdir -p "$OUTDIR" "$LOGDIR"

if [[ ! -f "$CODE" ]]; then
    echo "[ERROR] Trainer not found: $CODE"
    echo "Run from the directory containing the trainer, or set CODE=/full/path/..."
    exit 2
fi

total_runs=$((${#ARCHS[@]} * ${#SEEDS[@]}))
run_no=0

echo "======================================================================"
echo "Controlled MLP vs ResNet comparison"
echo "======================================================================"
echo "Code         : $CODE"
echo "Outdir       : $OUTDIR"
echo "Architecture : width=$WIDTH depth=$DEPTH"
echo "Observations : N_obs=$NOBS, sampling=$OBS_SAMPLING, obsSeed=$OBS_SEED"
echo "Collocation  : inner=$INNER, bottom=$BDY"
echo "Penalties    : beta1=$BETA1, beta2=$BETA2"
echo "Epochs       : $EPOCHS"
echo "Seeds        : ${SEEDS[*]}"
echo "Total runs   : $total_runs"
echo "======================================================================"

for ARCH in "${ARCHS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    run_no=$((run_no + 1))
    TAG="cmp_${ARCH}_w${WIDTH}_d${DEPTH}_i${INNER}_b${BDY}_nobs${NOBS}_s${SEED}"
    SUMMARY="${OUTDIR}/summary/${TAG}_eval_summary.csv"
    LOGFILE="${LOGDIR}/${TAG}.log"

    if [[ -f "$SUMMARY" ]]; then
      echo "[$run_no/$total_runs] [SKIP] $TAG"
      continue
    fi

    echo
    echo "[$run_no/$total_runs] [RUN] architecture=$ARCH seed=$SEED"
    echo "  tag=$TAG"
    echo "  log=$LOGFILE"

    "$PYTHON_BIN" "$CODE" \
      --architecture "$ARCH" \
      --width "$WIDTH" \
      --depth "$DEPTH" \
      --innerBatchSize "$INNER" \
      --bdyBatchSize "$BDY" \
      --nObs "$NOBS" \
      --obsSampling "$OBS_SAMPLING" \
      --obsSeed "$OBS_SEED" \
      --evalSeed "$EVAL_SEED" \
      --nVal "$NVAL" \
      --nTest "$NTEST" \
      --nEpoch "$EPOCHS" \
      --valEvery "$VAL_EVERY" \
      --penalty "$BETA1" \
      --penalty2 "$BETA2" \
      --seed "$SEED" \
      --outdir "$OUTDIR" \
      --tag "$TAG" \
      --noPlots \
      > "$LOGFILE" 2>&1

    echo "[$run_no/$total_runs] [DONE] $TAG"
    tail -n 15 "$LOGFILE" || true
  done
done

# Aggregate comparison.
"$PYTHON_BIN" - "$OUTDIR" <<'PY'
import csv
import glob
import os
import statistics
import sys

outdir = sys.argv[1]
files = sorted(glob.glob(os.path.join(outdir, "summary", "cmp_*_eval_summary.csv")))
if not files:
    raise SystemExit("No comparison summaries found")

rows = []
for fn in files:
    with open(fn, newline="") as f:
        r = next(csv.DictReader(f))
    rows.append({
        "architecture": r["architecture"],
        "n_params": int(r["n_params"]),
        "seed": int(r["seed"]),
        "width": int(r["width"]),
        "depth": int(r["depth"]),
        "best_epoch": int(r["best_epoch"]),
        "best_val_mse_uv": float(r["best_val_mse_uv"]),
        "best_val_mse_uvw_diag": float(r["best_val_mse_uvw"]),
        "dev_mse_uv": float(r["test_mse_uv"]),
        "dev_mse_uvw": float(r["test_mse_uvw"]),
        "dev_relL2_field": float(r["test_relL2_field"]),
        "dev_rms_div": float(r["test_rms_div"]),
        "dev_rms_bottom": float(r["test_rms_u3_bottom"]),
        "train_seconds": float(r["train_seconds"]),
        "summary_file": fn,
    })

rows.sort(key=lambda x: (x["architecture"], x["seed"]))
with open("mlp_vs_resnet_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

groups = {}
for r in rows:
    groups.setdefault(r["architecture"], []).append(r)

metrics = [
    "best_val_mse_uv", "best_val_mse_uvw_diag",
    "dev_mse_uv", "dev_mse_uvw", "dev_relL2_field",
    "dev_rms_div", "dev_rms_bottom", "best_epoch", "train_seconds"
]

agg = []
for arch in ["mlp", "resnet"]:
    grp = groups.get(arch, [])
    if not grp:
        continue
    params = {r["n_params"] for r in grp}
    if len(params) != 1:
        raise RuntimeError(f"Inconsistent parameter counts for {arch}: {params}")
    out = {
        "architecture": arch,
        "n_params": next(iter(params)),
        "n_seeds": len(grp),
    }
    for m in metrics:
        vals = [float(r[m]) for r in grp]
        out[f"mean_{m}"] = statistics.mean(vals)
        out[f"std_{m}"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    agg.append(out)

# Explicit fairness check: MLP and ResNet must have the same parameter count.
if len(agg) == 2 and agg[0]["n_params"] != agg[1]["n_params"]:
    raise RuntimeError(
        f"Parameter mismatch: MLP={agg[0]['n_params']} ResNet={agg[1]['n_params']}"
    )

with open("mlp_vs_resnet_mean.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
    w.writeheader(); w.writerows(agg)

print()
print("================================================================================")
print("MLP vs ResNet -- mean ± std over seeds")
print("Same trainable parameter count; same physics/data/training protocol")
print("================================================================================")
print(f"{'architecture':<12} {'params':>8} {'val MSEuv':>13} {'dev MSEuvw':>13} {'RMS div':>12} {'RMS bottom':>12}")
for r in agg:
    print(
        f"{r['architecture']:<12} {r['n_params']:8d} "
        f"{r['mean_best_val_mse_uv']:13.5e} "
        f"{r['mean_dev_mse_uvw']:13.5e} "
        f"{r['mean_dev_rms_div']:12.5e} "
        f"{r['mean_dev_rms_bottom']:12.5e}"
    )
print()
print("Wrote: mlp_vs_resnet_runs.csv")
print("Wrote: mlp_vs_resnet_mean.csv")
print("NOTE: dev_* values are development diagnostics, not final virgin-test results.")
PY

echo
echo "======================================================================"
echo "MLP vs ResNet comparison completed"
echo "======================================================================"
