#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
SCRIPT=${SCRIPT:-proposed_method_noise_robustness.py}
OUTDIR=${OUTDIR:-out_noise_proposed}
DEVICE=${DEVICE:-cuda:0}

mkdir -p "${OUTDIR}"

noise_levels=(0 0.005 0.01 0.02 0.05)
noise_labels=("p000" "p005" "p010" "p020" "p050")
new_seeds=(3 4)

for idx in "${!noise_levels[@]}"; do
    alpha="${noise_levels[$idx]}"
    label="${noise_labels[$idx]}"

    for seed in "${new_seeds[@]}"; do
        tag="proposed_noise_${label}_pair${seed}"

        echo
        echo "======================================================================"
        echo "RUN: noiseFraction=${alpha}, networkSeed=${seed}, noiseSeed=${seed}"
        echo "tag=${tag}"
        echo "======================================================================"

        "${PYTHON}" "${SCRIPT}" \
            --width 60 \
            --depth 2 \
            --nObs 1024 \
            --obsSampling lhs \
            --obsSeed 12345 \
            --noiseFraction "${alpha}" \
            --noiseSeed "${seed}" \
            --innerBatchSize 512 \
            --bdyBatchSize 64 \
            --penalty 1.0 \
            --penalty2 1.0 \
            --nEpoch 2000 \
            --nBatch 25 \
            --lr 0.01 \
            --decay 1e-6 \
            --step_size 200 \
            --gamma 0.5 \
            --nVal 5000 \
            --nTest 10000 \
            --evalSeed 54321 \
            --valEvery 10 \
            --logEvery 100 \
            --device "${DEVICE}" \
            --outdir "${OUTDIR}" \
            --tag "${tag}" \
            --seed "${seed}" \
            --noPlots
    done
done

echo
echo "Completed the 10 additional runs for paired seeds 3 and 4."
echo "Now evaluate all five seeds with:"
echo "  ${PYTHON} evaluate_proposed_noise_n5.py --outdir ${OUTDIR} --device ${DEVICE}"
