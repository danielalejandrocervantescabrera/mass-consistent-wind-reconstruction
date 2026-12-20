#!/usr/bin/env python3
"""
Regularized cubic-RBF + direct-continuity baseline
==================================================

Synthetic Example I.

For each observation-noise level alpha:
  1) use the same fixed 1024 LHS sensor locations (obsSeed=12345);
  2) add Gaussian noise only to observed (u,v);
  3) fit a cubic RBF smoother
         f(x) = sum_j a_j ||x-x_j||^3 + p_1(x),
     solving
         (K + lambda I) a + P c = y,
                  P^T a = 0;
  4) choose ONE smoothing parameter per noise level using ONLY the
     mean validation MSE(u,v) over noise seeds 0,1,2;
  5) freeze that smoothing parameter;
  6) reconstruct
         w(x,y,z) = -int_0^z [u_x(x,y,s)+v_y(x,y,s)] ds
     analytically from the fitted cubic RBF;
  7) evaluate the frozen baseline on the same 50,000-point stationary
     virgin test set (seed=260926).

The exact vertical velocity w is never used for smoothing selection or
reconstruction.  It is used only for final test diagnostics.

The dimensionless smoothing parameter tau is converted to
    lambda = tau * K_scale,
where K_scale is the median off-diagonal value of r^3 for the fixed
sensor layout.  This makes the sweep less dependent on the physical
coordinate scale.
"""

import csv
import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist


# ============================================================
# Configuration
# ============================================================

NOBS = 1024
OBS_SEED = 12345

NVAL = 5000
DEV_EVAL_SEED = 54321

NTEST = 50000
VIRGIN_TEST_SEED = 260926

EPSILON = 0.1

LOWER = np.array([-7.0, -7.0, 0.0], dtype=np.float64)
UPPER = np.array([ 7.0,  7.0, 7.0], dtype=np.float64)

NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05]
NOISE_SEEDS = [0, 1, 2]

# Dimensionless regularization sweep.
# lambda_abs = tau * median_offdiag(r^3)
TAU_GRID = [
    0.0,
    1.0e-8,
    1.0e-7,
    1.0e-6,
    1.0e-5,
    1.0e-4,
    1.0e-3,
    1.0e-2,
    1.0e-1,
    1.0,
]

CHUNK = 1000

OUT_VALIDATION = "continuity_rbf_smoothing_validation.csv"
OUT_SELECTED = "continuity_rbf_smoothing_selected.csv"
OUT_TEST_RUNS = "continuity_rbf_smoothing_test_runs.csv"
OUT_TEST_MEAN = "continuity_rbf_smoothing_test_mean.csv"


# ============================================================
# Utilities
# ============================================================

def sample_latin_hypercube(n, lower, upper, seed):
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    rng = np.random.RandomState(seed)
    dim = lower.size
    unit = np.empty((n, dim), dtype=np.float64)

    for j in range(dim):
        strata = rng.permutation(n)
        jitter = rng.rand(n)
        unit[:, j] = (strata + jitter) / float(n)

    return lower + unit * (upper - lower)


def exact_field(xyz, epsilon=EPSILON):
    xyz = np.asarray(xyz, dtype=np.float64)

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    ga = np.exp(-(x*x + y*y + z*z) / 49.0)

    out = np.empty((xyz.shape[0], 3), dtype=np.float64)
    out[:, 0] =  2.0*y*ga - 0.5*epsilon*x*z
    out[:, 1] = -2.0*x*ga - 0.5*epsilon*y*z
    out[:, 2] =  0.5*epsilon*z*z

    return out


def mse_uv(pred, exact):
    return float(np.mean((pred[:, :2] - exact[:, :2])**2))


def mse_w(pred, exact):
    return float(np.mean((pred[:, 2] - exact[:, 2])**2))


def mse_uvw(pred, exact):
    return float(np.mean((pred - exact)**2))


def relative_l2(pred, exact):
    return float(
        np.sqrt(
            np.sum((pred - exact)**2)
            /
            np.sum(exact**2)
        )
    )


def mean_std(values):
    x = np.asarray(values, dtype=np.float64)
    if x.size <= 1:
        return float(x.mean()), 0.0
    return float(x.mean()), float(x.std(ddof=1))


# ============================================================
# Regularized cubic RBF
# ============================================================

@dataclass
class FitInfo:
    tau: float
    lambda_abs: float
    fit_seconds: float


class RegularizedCubicRBFSplineUV:
    """
    Cubic RBF with affine polynomial tail:

        f(x) = sum_j a_j ||x-x_j||^3 + c0 + cx*x + cy*y + cz*z.

    Smoothing system:

        [K + lambda I   P] [a] = [y]
        [P^T            0] [c]   [0]

    with lambda >= 0.
    """

    def __init__(self, centers, uv_data, tau, kernel_scale=None):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.uv_data = np.asarray(uv_data, dtype=np.float64)
        self.tau = float(tau)

        n = self.centers.shape[0]
        if self.uv_data.shape != (n, 2):
            raise ValueError("uv_data must have shape (N,2)")

        t0 = time.time()

        R = cdist(self.centers, self.centers)
        K = R**3

        if kernel_scale is None:
            tri = np.triu_indices(n, k=1)
            vals = K[tri]
            positive = vals[vals > 0.0]
            if positive.size == 0:
                raise RuntimeError("Unable to define RBF kernel scale.")
            kernel_scale = float(np.median(positive))

        self.kernel_scale = float(kernel_scale)
        self.lambda_abs = self.tau * self.kernel_scale

        P = np.column_stack([
            np.ones(n, dtype=np.float64),
            self.centers,
        ])

        A = np.block([
            [K + self.lambda_abs*np.eye(n, dtype=np.float64), P],
            [P.T, np.zeros((4, 4), dtype=np.float64)],
        ])

        rhs = np.vstack([
            self.uv_data,
            np.zeros((4, 2), dtype=np.float64),
        ])

        coeff = solve(
            A,
            rhs,
            assume_a="sym",
            check_finite=False,
        )

        self.lam = coeff[:n, :]
        self.poly = coeff[n:, :]

        self.fit_info = FitInfo(
            tau=self.tau,
            lambda_abs=self.lambda_abs,
            fit_seconds=time.time() - t0,
        )

    def evaluate_uv(self, xyz, chunk=CHUNK):
        xyz = np.asarray(xyz, dtype=np.float64)
        out = np.empty((xyz.shape[0], 2), dtype=np.float64)

        for start in range(0, xyz.shape[0], chunk):
            stop = min(start + chunk, xyz.shape[0])
            q = xyz[start:stop]

            R = cdist(q, self.centers)
            Phi = R**3

            Pq = np.column_stack([
                np.ones(q.shape[0], dtype=np.float64),
                q,
            ])

            out[start:stop] = Phi @ self.lam + Pq @ self.poly

        return out

    @staticmethod
    def _primitive_sqrt(t, rho2):
        """
        Primitive of sqrt(t^2 + rho^2):

          1/2 [ t sqrt(t^2+rho^2) + rho^2 asinh(t/rho) ].

        Uses the rho->0 limit automatically.
        """
        t, rho2 = np.broadcast_arrays(t, rho2)

        root = np.sqrt(t*t + rho2)
        result = 0.5 * t * root

        rho = np.sqrt(rho2)
        mask = rho > 1.0e-14

        if np.any(mask):
            tmp = np.zeros_like(result)
            tmp[mask] = np.arcsinh(t[mask] / rho[mask])
            result += 0.5 * rho2 * tmp

        return result

    def reconstruct_w(self, xyz, chunk=CHUNK):
        """
        Exact vertical integration for the fitted cubic RBF:

          w(x,y,z) = -int_0^z [u_x + v_y](x,y,s) ds,

        with g_b = 0.
        """
        xyz = np.asarray(xyz, dtype=np.float64)
        out = np.empty(xyz.shape[0], dtype=np.float64)

        lam_u = self.lam[:, 0]
        lam_v = self.lam[:, 1]

        cx = self.centers[:, 0]
        cy = self.centers[:, 1]
        cz = self.centers[:, 2]

        # Polynomial contribution to u_x + v_y
        cdiv = self.poly[1, 0] + self.poly[2, 1]

        for start in range(0, xyz.shape[0], chunk):
            stop = min(start + chunk, xyz.shape[0])
            q = xyz[start:stop]

            x = q[:, 0]
            y = q[:, 1]
            z = q[:, 2]

            dx = x[:, None] - cx[None, :]
            dy = y[:, None] - cy[None, :]
            rho2 = dx*dx + dy*dy

            t_upper = z[:, None] - cz[None, :]
            t_lower = -cz[None, :]

            integral_r = (
                self._primitive_sqrt(t_upper, rho2)
                -
                self._primitive_sqrt(t_lower, rho2)
            )

            coeff = (
                dx * lam_u[None, :]
                +
                dy * lam_v[None, :]
            )

            integral_div = (
                3.0 * np.sum(coeff * integral_r, axis=1)
                +
                cdiv * z
            )

            out[start:stop] = -integral_div

        return out

    def evaluate_full(self, xyz, chunk=CHUNK):
        uv = self.evaluate_uv(xyz, chunk=chunk)
        w = self.reconstruct_w(xyz, chunk=chunk)
        return np.column_stack([uv, w])


# ============================================================
# Main experiment
# ============================================================

def main():
    print()
    print("=" * 88)
    print("REGULARIZED CUBIC RBF + DIRECT CONTINUITY")
    print("Smoothing selected only with validation MSE(u,v)")
    print("=" * 88)

    # --------------------------------------------------------
    # Fixed sensor layout
    # --------------------------------------------------------
    Xobs = sample_latin_hypercube(
        NOBS, LOWER, UPPER, OBS_SEED
    )

    Uobs_exact = exact_field(Xobs)
    UVobs_exact = Uobs_exact[:, :2]

    std_u = float(np.std(UVobs_exact[:, 0], ddof=1))
    std_v = float(np.std(UVobs_exact[:, 1], ddof=1))

    # Kernel scale is fixed once for all noise levels/seeds.
    R0 = cdist(Xobs, Xobs)
    K0 = R0**3
    tri = np.triu_indices(NOBS, k=1)
    kernel_scale = float(np.median(K0[tri]))

    print(f"Nobs             = {NOBS}")
    print(f"obsSeed          = {OBS_SEED}")
    print(f"kernel scale     = {kernel_scale:.8e}")
    print(f"std(u_obs exact) = {std_u:.8e}")
    print(f"std(v_obs exact) = {std_v:.8e}")
    print()

    # --------------------------------------------------------
    # Independent development validation set.
    # No virgin-test point is used for smoothing selection.
    # --------------------------------------------------------
    rng_val = np.random.RandomState(DEV_EVAL_SEED)

    Xval = rng_val.uniform(
        LOWER,
        UPPER,
        size=(NVAL, 3),
    )

    Uval = exact_field(Xval)
    UVval = Uval[:, :2]

    # --------------------------------------------------------
    # Pre-generate noisy observation data.
    # --------------------------------------------------------
    noisy_obs = {}

    for alpha in NOISE_LEVELS:
        for seed in NOISE_SEEDS:
            rng = np.random.RandomState(seed)

            noise = np.empty_like(UVobs_exact)
            noise[:, 0] = alpha * std_u * rng.randn(NOBS)
            noise[:, 1] = alpha * std_v * rng.randn(NOBS)

            noisy_obs[(alpha, seed)] = UVobs_exact + noise

    # --------------------------------------------------------
    # Validation sweep: choose ONE tau per noise level
    # from mean validation MSE(u,v) over noise seeds.
    # --------------------------------------------------------
    validation_rows = []
    selected_rows = []
    selected_tau = {}

    for alpha in NOISE_LEVELS:
        print()
        print("-" * 88)
        print(f"Noise level = {100.0*alpha:.2f}%")
        print("-" * 88)

        mean_by_tau = []

        for tau in TAU_GRID:
            vals = []

            for seed in NOISE_SEEDS:
                spline = RegularizedCubicRBFSplineUV(
                    Xobs,
                    noisy_obs[(alpha, seed)],
                    tau=tau,
                    kernel_scale=kernel_scale,
                )

                UVpred_val = spline.evaluate_uv(Xval)
                val_mse = float(np.mean((UVpred_val - UVval)**2))
                vals.append(val_mse)

                validation_rows.append({
                    "noise_fraction": alpha,
                    "noise_percent": 100.0*alpha,
                    "noise_seed": seed,
                    "tau": tau,
                    "lambda_abs": spline.lambda_abs,
                    "kernel_scale": kernel_scale,
                    "val_mse_uv": val_mse,
                    "fit_seconds": spline.fit_info.fit_seconds,
                })

            m, s = mean_std(vals)
            mean_by_tau.append((tau, m, s))

            print(
                f"tau={tau:9.1e} | "
                f"mean val MSEuv={m:.8e} ± {s:.2e}"
            )

        # Selection uses only the observable validation metric.
        best_tau, best_mean, best_std = min(
            mean_by_tau,
            key=lambda row: row[1]
        )

        selected_tau[alpha] = best_tau

        selected_rows.append({
            "noise_fraction": alpha,
            "noise_percent": 100.0*alpha,
            "selected_tau": best_tau,
            "selected_lambda_abs": best_tau * kernel_scale,
            "mean_val_mse_uv": best_mean,
            "std_val_mse_uv": best_std,
            "n_noise_seeds": len(NOISE_SEEDS),
        })

        print(
            f"[SELECT] noise={100.0*alpha:.2f}% -> "
            f"tau={best_tau:.3e}, "
            f"lambda={best_tau*kernel_scale:.3e}, "
            f"val={best_mean:.8e}"
        )

    # Save validation sweep + selected values before opening test.
    with open(OUT_VALIDATION, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(validation_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(validation_rows)

    with open(OUT_SELECTED, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(selected_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(selected_rows)

    print()
    print("=" * 88)
    print("SMOOTHING PARAMETERS FROZEN FROM VALIDATION")
    print("=" * 88)
    for row in selected_rows:
        print(
            f"noise={row['noise_percent']:5.2f}% | "
            f"tau={row['selected_tau']:.3e} | "
            f"lambda={row['selected_lambda_abs']:.3e} | "
            f"val MSEuv={row['mean_val_mse_uv']:.8e}"
        )

    # --------------------------------------------------------
    # Virgin test is generated only after tau values are frozen.
    # Same seed used by final stationary proposed-method test.
    # --------------------------------------------------------
    rng_test = np.random.RandomState(VIRGIN_TEST_SEED)

    Xtest = rng_test.uniform(
        LOWER,
        UPPER,
        size=(NTEST, 3),
    )

    Utest = exact_field(Xtest)

    # --------------------------------------------------------
    # Final test
    # --------------------------------------------------------
    test_rows = []

    print()
    print("=" * 88)
    print("FINAL VIRGIN-TEST EVALUATION")
    print("=" * 88)

    for alpha in NOISE_LEVELS:
        tau = selected_tau[alpha]

        for seed in NOISE_SEEDS:
            t0 = time.time()

            spline = RegularizedCubicRBFSplineUV(
                Xobs,
                noisy_obs[(alpha, seed)],
                tau=tau,
                kernel_scale=kernel_scale,
            )

            Upred = spline.evaluate_full(
                Xtest,
                chunk=CHUNK,
            )

            eval_seconds = time.time() - t0

            row = {
                "noise_fraction": alpha,
                "noise_percent": 100.0*alpha,
                "noise_seed": seed,
                "selected_tau": tau,
                "selected_lambda_abs": tau * kernel_scale,
                "mse_uv": mse_uv(Upred, Utest),
                "mse_w": mse_w(Upred, Utest),
                "mse_uvw": mse_uvw(Upred, Utest),
                "relL2_uvw": relative_l2(Upred, Utest),
                # w(.,.,0)=0 exactly because reconstruction integrates from z=0
                "rms_bottom": 0.0,
                "fit_seconds": spline.fit_info.fit_seconds,
                "fit_plus_eval_seconds": eval_seconds,
            }

            test_rows.append(row)

            print(
                f"noise={100.0*alpha:5.2f}% "
                f"seed={seed} "
                f"tau={tau:.1e} | "
                f"MSEuv={row['mse_uv']:.6e} "
                f"MSEw={row['mse_w']:.6e} "
                f"MSEuvw={row['mse_uvw']:.6e}"
            )

    with open(OUT_TEST_RUNS, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(test_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(test_rows)

    # --------------------------------------------------------
    # Mean ± sample std over noise seeds.
    # --------------------------------------------------------
    mean_rows = []

    metrics = [
        "mse_uv",
        "mse_w",
        "mse_uvw",
        "relL2_uvw",
        "fit_plus_eval_seconds",
    ]

    for alpha in NOISE_LEVELS:
        subset = [
            r for r in test_rows
            if abs(r["noise_fraction"] - alpha) < 1.0e-15
        ]

        out = {
            "noise_fraction": alpha,
            "noise_percent": 100.0*alpha,
            "selected_tau": selected_tau[alpha],
            "selected_lambda_abs": selected_tau[alpha] * kernel_scale,
            "n_noise_seeds": len(subset),
        }

        for key in metrics:
            m, s = mean_std([r[key] for r in subset])
            out[key + "_mean"] = m
            out[key + "_std"] = s

        mean_rows.append(out)

    with open(OUT_TEST_MEAN, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(mean_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(mean_rows)

    print()
    print("=" * 112)
    print("REGULARIZED RBF + DIRECT CONTINUITY: FINAL SUMMARY")
    print("=" * 112)
    print(
        f"{'noise %':>8} "
        f"{'tau':>10} "
        f"{'MSEuv mean':>16} "
        f"{'MSEw mean':>16} "
        f"{'MSEuvw mean':>16} "
        f"{'relL2 mean':>14}"
    )

    for r in mean_rows:
        print(
            f"{r['noise_percent']:8.2f} "
            f"{r['selected_tau']:10.1e} "
            f"{r['mse_uv_mean']:16.6e} "
            f"{r['mse_w_mean']:16.6e} "
            f"{r['mse_uvw_mean']:16.6e} "
            f"{r['relL2_uvw_mean']:14.6e}"
        )

    print()
    print("Generated:")
    print(f"  {OUT_VALIDATION}")
    print(f"  {OUT_SELECTED}")
    print(f"  {OUT_TEST_RUNS}")
    print(f"  {OUT_TEST_MEAN}")
    print("=" * 112)


if __name__ == "__main__":
    main()
