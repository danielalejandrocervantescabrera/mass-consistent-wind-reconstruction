#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "======================================================"
echo "FINAL SASAKI BENCHMARK - TSVD rcond=1e-14"
echo "======================================================"

echo
echo "[1/3] Example I"
${PYTHON_BIN} test_sasaki_svd_conditioning.py \
    --example 1 \
    --code-dir . \
    --nCenters1 512 \
    --ep1 0.01 \
    --epsilon 0.1 \
    --rconds 1e-14 \
    --nTest 10000 \
    --nBottomEval 5000 \
    --evalSeed 54321 \
    --chunk 2500 \
    --output sasaki_final_example1_tsvd.csv


echo
echo "[2/3] Example II"
${PYTHON_BIN} test_sasaki_svd_conditioning.py \
    --example 2 \
    --code-dir . \
    --nCenters2 1000 \
    --ep2 1.0 \
    --rconds 1e-14 \
    --nTest 10000 \
    --nBottomEval 5000 \
    --evalSeed 54321 \
    --chunk 2500 \
    --output sasaki_final_example2_tsvd.csv


echo
echo "[3/3] Extracting final TSVD rows"

${PYTHON_BIN} - <<'PY'
import csv

files = [
    ("sasaki_final_example1_tsvd.csv", "Example I"),
    ("sasaki_final_example2_tsvd.csv", "Example II"),
]

out = []

for filename, case_name in files:

    with open(filename, newline="") as f:
        rows = list(csv.DictReader(f))

    rows = [
        r for r in rows
        if r["method"] == "tsvd"
        and abs(float(r["rcond"]) - 1e-14) < 1e-20
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one TSVD row in {filename}, found {len(rows)}"
        )

    r = rows[0]

    out.append({
        "case": case_name,
        "method": "Sasaki-TSVD",
        "rcond": r["rcond"],
        "nCenters": r["nCenters_actual"],
        "ep": r["ep"],
        "raw_condition_2": r["raw_condition_2"],
        "retained_rank": r["retained_rank"],
        "effective_condition": r["effective_condition"],
        "system_rel_residual": r["system_rel_residual"],
        "coefficient_l2_norm": r["coefficient_l2_norm"],
        "mse_uv": r["test_mse_uv"],
        "mse_uvw": r["test_mse_uvw"],
        "relL2_field": r["test_relL2_field"],
        "rms_div": r["test_rms_div"],
        "rms_bottom_bc": r["test_rms_bottom_bc"],
    })


fieldnames = [
    "case",
    "method",
    "rcond",
    "nCenters",
    "ep",
    "raw_condition_2",
    "retained_rank",
    "effective_condition",
    "system_rel_residual",
    "coefficient_l2_norm",
    "mse_uv",
    "mse_uvw",
    "relL2_field",
    "rms_div",
    "rms_bottom_bc",
]

with open(
    "sasaki_final_tsvd_summary.csv",
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(out)


print()
print("FINAL SASAKI RESULTS")
print("=" * 90)

for r in out:

    print()
    print(r["case"])
    print("-" * 50)
    print(f"MSE(u,v)       = {float(r['mse_uv']):.6e}")
    print(f"MSE(u,v,w)     = {float(r['mse_uvw']):.6e}")
    print(f"RMS(div)       = {float(r['rms_div']):.6e}")
    print(f"RMS(bottom BC) = {float(r['rms_bottom_bc']):.6e}")
    print(f"rank           = {r['retained_rank']}")
    print(
        f"cond effective = "
        f"{float(r['effective_condition']):.6e}"
    )

print()
print("Wrote: sasaki_final_tsvd_summary.csv")
PY


echo
echo "======================================================"
echo "FINAL SASAKI BENCHMARK COMPLETE"
echo "======================================================"
echo
echo "Files:"
echo "  sasaki_final_example1_tsvd.csv"
echo "  sasaki_final_example2_tsvd.csv"
echo "  sasaki_final_tsvd_summary.csv"
