#!/usr/bin/env python3

import csv
import numpy as np

from baseline_direct_continuity_cubic_rbf import (
    CubicRBFSplineUV,
    sample_latin_hypercube,
    exact_field,
    mse_uv,
    mse_w,
    mse_uvw,
    relative_l2,
    LOWER,
    UPPER,
    NOBS,
    OBS_SEED,
    NTEST,
    EVAL_SEED,
)


# ============================================================
# Noise experiment
# ============================================================

NOISE_LEVELS = [
    0.0,
    0.005,
    0.01,
    0.02,
    0.05,
]

NOISE_SEEDS = [
    0,
    1,
    2,
]

CHUNK = 1000

OUTPUT_RUNS = "continuity_rbf_noise_runs.csv"
OUTPUT_MEAN = "continuity_rbf_noise_mean.csv"


# ============================================================
# Fixed observation locations
# ============================================================

Xobs = sample_latin_hypercube(
    NOBS,
    LOWER,
    UPPER,
    OBS_SEED,
)

Uobs_exact = exact_field(
    Xobs
)

UV_exact = Uobs_exact[:, :2]


# Scale noise independently for u and v
std_u = np.std(
    UV_exact[:, 0],
    ddof=1,
)

std_v = np.std(
    UV_exact[:, 1],
    ddof=1,
)


# ============================================================
# Fixed virgin test set
# ============================================================

rng_test = np.random.RandomState(
    EVAL_SEED
)

Xtest = rng_test.uniform(
    LOWER,
    UPPER,
    size=(NTEST, 3),
)

Utest = exact_field(
    Xtest
)


# ============================================================
# Runs
# ============================================================

rows = []


for alpha in NOISE_LEVELS:

    for noise_seed in NOISE_SEEDS:

        rng = np.random.RandomState(
            noise_seed
        )

        noise = np.empty_like(
            UV_exact
        )

        noise[:, 0] = (
            alpha
            *
            std_u
            *
            rng.randn(NOBS)
        )

        noise[:, 1] = (
            alpha
            *
            std_v
            *
            rng.randn(NOBS)
        )

        UV_noisy = (
            UV_exact
            +
            noise
        )


        print()
        print("=" * 78)
        print(
            f"noise={100*alpha:.2f}% "
            f"| seed={noise_seed}"
        )
        print("=" * 78)


        # ----------------------------------------------------
        # Fit exact cubic RBF interpolant to noisy observations
        # ----------------------------------------------------

        spline = CubicRBFSplineUV(
            Xobs,
            UV_noisy,
        )


        # ----------------------------------------------------
        # Reconstruct complete field
        # ----------------------------------------------------

        Upred = spline.evaluate_full(
            Xtest,
            chunk=CHUNK,
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        MSE_UV = mse_uv(
            Upred,
            Utest,
        )

        MSE_W = mse_w(
            Upred,
            Utest,
        )

        MSE_UVW = mse_uvw(
            Upred,
            Utest,
        )

        REL_UVW = relative_l2(
            Upred,
            Utest,
        )


        # Noise actually injected at sensors
        rms_noise_u = float(
            np.sqrt(
                np.mean(
                    noise[:, 0]**2
                )
            )
        )

        rms_noise_v = float(
            np.sqrt(
                np.mean(
                    noise[:, 1]**2
                )
            )
        )


        # Bottom BC is exactly satisfied by construction
        # because w is integrated from z=0.
        RMS_BOTTOM = 0.0


        print(
            f"MSE_uv   = {MSE_UV:.8e}"
        )

        print(
            f"MSE_w    = {MSE_W:.8e}"
        )

        print(
            f"MSE_uvw  = {MSE_UVW:.8e}"
        )

        print(
            f"relL2    = {REL_UVW:.8e}"
        )


        rows.append(
            {
                "noise_fraction":
                    alpha,

                "noise_percent":
                    100.0 * alpha,

                "noise_seed":
                    noise_seed,

                "sigma_u":
                    alpha * std_u,

                "sigma_v":
                    alpha * std_v,

                "rms_noise_u":
                    rms_noise_u,

                "rms_noise_v":
                    rms_noise_v,

                "mse_uv":
                    MSE_UV,

                "mse_w":
                    MSE_W,

                "mse_uvw":
                    MSE_UVW,

                "relL2_uvw":
                    REL_UVW,

                "rms_bottom":
                    RMS_BOTTOM,

                "fit_seconds":
                    spline.fit_seconds,
            }
        )


# ============================================================
# Save individual runs
# ============================================================

with open(
    OUTPUT_RUNS,
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        rows
    )


# ============================================================
# Mean ± std by noise level
# ============================================================

summary = []


metrics = [
    "mse_uv",
    "mse_w",
    "mse_uvw",
    "relL2_uvw",
]


for alpha in NOISE_LEVELS:

    subset = [
        r
        for r in rows
        if abs(
            r["noise_fraction"]
            -
            alpha
        ) < 1e-15
    ]


    row = {
        "noise_fraction":
            alpha,

        "noise_percent":
            100.0 * alpha,

        "nSeeds":
            len(subset),
    }


    for key in metrics:

        vals = np.array(
            [
                r[key]
                for r in subset
            ],
            dtype=float,
        )

        row[
            key + "_mean"
        ] = float(
            vals.mean()
        )

        row[
            key + "_std"
        ] = float(
            vals.std(
                ddof=1
            )
        )


    summary.append(
        row
    )


with open(
    OUTPUT_MEAN,
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            summary[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        summary
    )


# ============================================================
# Console table
# ============================================================

print()
print("=" * 100)
print("CUBIC RBF + DIRECT CONTINUITY — NOISE SENSITIVITY")
print("=" * 100)

print(
    f"{'noise %':>9}  "
    f"{'MSEuv':>16}  "
    f"{'MSEw':>16}  "
    f"{'MSEuvw':>16}  "
    f"{'relL2':>14}"
)

for r in summary:

    print(
        f"{r['noise_percent']:9.2f}  "
        f"{r['mse_uv_mean']:16.6e}  "
        f"{r['mse_w_mean']:16.6e}  "
        f"{r['mse_uvw_mean']:16.6e}  "
        f"{r['relL2_uvw_mean']:14.6e}"
    )

print()
print("Generated:")
print(f"  {OUTPUT_RUNS}")
print(f"  {OUTPUT_MEAN}")
print("=" * 100)

