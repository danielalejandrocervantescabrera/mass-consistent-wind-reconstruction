#!/usr/bin/env python3
"""
N=10 evaluation of the already-frozen regularized cubic-RBF + continuity baseline.

IMPORTANT:
The smoothing values are NOT re-selected:
    noise 0%       -> tau = 0
    noise 0.5%     -> tau = 1e-2
    noise 1%       -> tau = 1e-2
    noise 2%       -> tau = 1e-2
    noise 5%       -> tau = 1e-1

This script simply evaluates paired noise seeds 0--9.
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


NOBS = 1024
OBS_SEED = 12345

NTEST = 50000
COMMON_EVAL_SEED = 260926

EPSILON = 0.1

LOWER = np.array([-7.0, -7.0, 0.0], dtype=np.float64)
UPPER = np.array([ 7.0,  7.0, 7.0], dtype=np.float64)

NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05]
PAIRED_SEEDS = list(range(10))

FROZEN_TAU = {
    0.0:   0.0,
    0.005: 1.0e-2,
    0.01:  1.0e-2,
    0.02:  1.0e-2,
    0.05:  1.0e-1,
}

OUT_RUNS = "continuity_rbf_smoothing_test_runs_n10.csv"
OUT_MEAN = "continuity_rbf_smoothing_test_mean_n10.csv"


def load_module(path):
    spec = importlib.util.spec_from_file_location("rbf_smoothing_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mean_std(values):
    x = np.asarray(values, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1))


def main():
    mod = load_module(
        Path("sweep_smoothing_continuity_rbf.py").resolve()
    )

    Xobs = mod.sample_latin_hypercube(
        NOBS,
        LOWER,
        UPPER,
        OBS_SEED,
    )

    Uobs_exact = mod.exact_field(
        Xobs,
        EPSILON,
    )
    UVobs_exact = Uobs_exact[:, :2]

    std_u = float(np.std(UVobs_exact[:, 0], ddof=1))
    std_v = float(np.std(UVobs_exact[:, 1], ddof=1))

    # Same kernel scaling convention used in smoothing selection.
    R0 = cdist(Xobs, Xobs)
    K0 = R0**3
    tri = np.triu_indices(NOBS, k=1)
    kernel_scale = float(np.median(K0[tri]))

    rng_test = np.random.RandomState(COMMON_EVAL_SEED)
    Xtest = rng_test.uniform(
        LOWER,
        UPPER,
        size=(NTEST, 3),
    )
    Utest = mod.exact_field(
        Xtest,
        EPSILON,
    )

    rows = []

    for alpha in NOISE_LEVELS:
        tau = FROZEN_TAU[alpha]

        for seed in PAIRED_SEEDS:
            rng = np.random.RandomState(seed)

            noise = np.empty_like(UVobs_exact)
            noise[:, 0] = alpha * std_u * rng.randn(NOBS)
            noise[:, 1] = alpha * std_v * rng.randn(NOBS)

            UVobs = UVobs_exact + noise

            spline = mod.RegularizedCubicRBFSplineUV(
                Xobs,
                UVobs,
                tau=tau,
                kernel_scale=kernel_scale,
            )

            Upred = spline.evaluate_full(
                Xtest,
                chunk=1000,
            )

            row = {
                "noise_fraction": alpha,
                "noise_percent": 100.0 * alpha,
                "paired_seed": seed,
                "noise_seed": seed,
                "frozen_tau": tau,
                "frozen_lambda_abs": tau * kernel_scale,
                "mse_uv": mod.mse_uv(Upred, Utest),
                "mse_w": mod.mse_w(Upred, Utest),
                "mse_uvw": mod.mse_uvw(Upred, Utest),
                "relL2_uvw": mod.relative_l2(Upred, Utest),
                "rms_bottom": 0.0,
            }
            rows.append(row)

            print(
                f"noise={100*alpha:5.2f}% seed={seed} tau={tau:.1e} | "
                f"MSEuv={row['mse_uv']:.6e} "
                f"MSEw={row['mse_w']:.6e} "
                f"MSEuvw={row['mse_uvw']:.6e}"
            )

    with open(OUT_RUNS, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = ["mse_uv", "mse_w", "mse_uvw", "relL2_uvw"]
    summary = []

    for alpha in NOISE_LEVELS:
        subset = [r for r in rows if abs(r["noise_fraction"] - alpha) < 1e-15]

        out = {
            "noise_fraction": alpha,
            "noise_percent": 100.0 * alpha,
            "frozen_tau": FROZEN_TAU[alpha],
            "n_pairs": len(subset),
        }

        for key in metrics:
            m, s = mean_std([r[key] for r in subset])
            out[key + "_mean"] = m
            out[key + "_std"] = s

        summary.append(out)

    with open(OUT_MEAN, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print()
    print("=" * 112)
    print("REGULARIZED RBF + CONTINUITY -- N=10, FROZEN SMOOTHING")
    print("=" * 112)
    for r in summary:
        print(
            f"noise={r['noise_percent']:5.2f}% tau={r['frozen_tau']:.1e} | "
            f"MSEuv={r['mse_uv_mean']:.6e}±{r['mse_uv_std']:.2e} "
            f"MSEw={r['mse_w_mean']:.6e}±{r['mse_w_std']:.2e} "
            f"MSEuvw={r['mse_uvw_mean']:.6e}±{r['mse_uvw_std']:.2e}"
        )

    print()
    print(f"Wrote: {OUT_RUNS}")
    print(f"Wrote: {OUT_MEAN}")


if __name__ == "__main__":
    main()
