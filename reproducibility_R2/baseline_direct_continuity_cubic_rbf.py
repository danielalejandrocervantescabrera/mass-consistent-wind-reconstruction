#!/usr/bin/env python3

"""
Direct continuity-integration baseline for synthetic Example I.

Pipeline
--------
1. Generate exactly the same fixed LHS observation layout used by the
   neural experiment:
       Nobs = 1024, obsSeed = 12345.

2. Use ONLY observed horizontal components (u,v).

3. Construct global cubic RBF splines

       u_h(x,y,z), v_h(x,y,z),

   with phi(r) = r^3 and a degree-1 polynomial tail.

4. Recover vertical velocity directly from continuity:

       w_h(x,y,z)
         = - int_0^z [du_h/dx + dv_h/dy](x,y,s) ds.

   Since the cubic RBF derivative can be integrated analytically in z,
   no finite-difference derivative and no numerical quadrature are used
   in the reconstruction.

5. Evaluate on 50,000 independently generated test points using
   evalSeed = 260926, matching the final stationary virgin-test protocol.

IMPORTANT:
- exact w is NEVER used for constructing the spline or reconstructing w.
- exact (u,v,w) is used only after reconstruction to compute metrics.
"""

import csv
import time

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist


# ============================================================
# Configuration
# ============================================================

NOBS = 1024
OBS_SEED = 12345

NTEST = 50000
NBOTTOM = 10000
EVAL_SEED = 260926

EPSILON = 0.1

LOWER = np.array(
    [-7.0, -7.0, 0.0],
    dtype=np.float64,
)

UPPER = np.array(
    [7.0, 7.0, 7.0],
    dtype=np.float64,
)

# Evaluation chunk size.
# Decrease if RAM is limited.
CHUNK = 1000

# Independent numerical divergence check.
NDIV_CHECK = 5000
HZ_DIV_CHECK = 1.0e-3

OUTPUT = "continuity_cubic_rbf_summary.csv"


# ============================================================
# Same dependency-free LHS used by the neural code
# ============================================================

def sample_latin_hypercube(
    n,
    lower,
    upper,
    seed,
):

    lower = np.asarray(
        lower,
        dtype=np.float64,
    )

    upper = np.asarray(
        upper,
        dtype=np.float64,
    )

    rng = np.random.RandomState(
        seed
    )

    dim = lower.size

    unit = np.empty(
        (n, dim),
        dtype=np.float64,
    )

    for j in range(dim):

        strata = rng.permutation(
            n
        )

        jitter = rng.rand(
            n
        )

        unit[:, j] = (
            strata + jitter
        ) / float(n)

    return (
        lower
        +
        unit
        *
        (upper - lower)
    )


# ============================================================
# Exact synthetic field
# ============================================================

def exact_field(
    xyz,
    epsilon=EPSILON,
):

    xyz = np.asarray(
        xyz,
        dtype=np.float64,
    )

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    ga = np.exp(
        -(
            x*x
            +
            y*y
            +
            z*z
        )
        / 49.0
    )

    out = np.empty(
        (xyz.shape[0], 3),
        dtype=np.float64,
    )

    out[:, 0] = (
        2.0*y*ga
        -
        0.5*epsilon*x*z
    )

    out[:, 1] = (
        -2.0*x*ga
        -
        0.5*epsilon*y*z
    )

    out[:, 2] = (
        0.5
        *
        epsilon
        *
        z*z
    )

    return out


# ============================================================
# Cubic RBF spline
#
# f(x) = sum_j lambda_j ||x-x_j||^3
#        + c0 + cx*x + cy*y + cz*z
#
# The polynomial tail is required for the conditionally
# positive-definite cubic RBF.
# ============================================================

class CubicRBFSplineUV:

    def __init__(
        self,
        centers,
        uv_data,
    ):

        self.centers = np.asarray(
            centers,
            dtype=np.float64,
        )

        self.uv_data = np.asarray(
            uv_data,
            dtype=np.float64,
        )

        n = self.centers.shape[0]

        print(
            f"[FIT] Building cubic RBF system "
            f"with {n} centers ..."
        )

        t0 = time.time()

        # Cubic RBF matrix
        R = cdist(
            self.centers,
            self.centers,
        )

        K = R**3

        # Degree-1 polynomial:
        # 1, x, y, z
        P = np.column_stack(
            [
                np.ones(
                    n,
                    dtype=np.float64,
                ),
                self.centers,
            ]
        )

        Z = np.zeros(
            (4, 4),
            dtype=np.float64,
        )

        A = np.block(
            [
                [K, P],
                [P.T, Z],
            ]
        )

        rhs = np.vstack(
            [
                self.uv_data,
                np.zeros(
                    (4, 2),
                    dtype=np.float64,
                ),
            ]
        )

        # Symmetric indefinite augmented RBF system.
        coeff = solve(
            A,
            rhs,
            assume_a="sym",
        )

        self.lam = coeff[:n, :]
        self.poly = coeff[n:, :]

        self.fit_seconds = (
            time.time() - t0
        )

        print(
            f"[FIT] Done in "
            f"{self.fit_seconds:.3f} s"
        )


    # --------------------------------------------------------
    # Evaluate u_h, v_h
    # --------------------------------------------------------

    def evaluate_uv(
        self,
        xyz,
        chunk=CHUNK,
    ):

        xyz = np.asarray(
            xyz,
            dtype=np.float64,
        )

        out = np.empty(
            (xyz.shape[0], 2),
            dtype=np.float64,
        )

        for start in range(
            0,
            xyz.shape[0],
            chunk,
        ):

            stop = min(
                start + chunk,
                xyz.shape[0],
            )

            q = xyz[
                start:stop
            ]

            R = cdist(
                q,
                self.centers,
            )

            Phi = R**3

            Pq = np.column_stack(
                [
                    np.ones(
                        q.shape[0],
                        dtype=np.float64,
                    ),
                    q,
                ]
            )

            out[
                start:stop
            ] = (
                Phi @ self.lam
                +
                Pq @ self.poly
            )

        return out


    # --------------------------------------------------------
    # Horizontal divergence:
    #
    # d_h = du_h/dx + dv_h/dy
    #
    # For phi(r)=r^3:
    #
    # d phi / dx = 3 r (x-x_j)
    # --------------------------------------------------------

    def horizontal_divergence(
        self,
        xyz,
        chunk=CHUNK,
    ):

        xyz = np.asarray(
            xyz,
            dtype=np.float64,
        )

        out = np.empty(
            xyz.shape[0],
            dtype=np.float64,
        )

        lam_u = self.lam[:, 0]
        lam_v = self.lam[:, 1]

        # Polynomial derivative contribution:
        #
        # u_x -> cx_u
        # v_y -> cy_v
        cdiv = (
            self.poly[1, 0]
            +
            self.poly[2, 1]
        )

        for start in range(
            0,
            xyz.shape[0],
            chunk,
        ):

            stop = min(
                start + chunk,
                xyz.shape[0],
            )

            q = xyz[
                start:stop
            ]

            dx = (
                q[:, 0, None]
                -
                self.centers[
                    None, :, 0
                ]
            )

            dy = (
                q[:, 1, None]
                -
                self.centers[
                    None, :, 1
                ]
            )

            dz = (
                q[:, 2, None]
                -
                self.centers[
                    None, :, 2
                ]
            )

            r = np.sqrt(
                dx*dx
                +
                dy*dy
                +
                dz*dz
            )

            du_dx = (
                3.0
                *
                (
                    r*dx
                )
                @ lam_u
                +
                self.poly[1, 0]
            )

            dv_dy = (
                3.0
                *
                (
                    r*dy
                )
                @ lam_v
                +
                self.poly[2, 1]
            )

            out[
                start:stop
            ] = (
                du_dx
                +
                dv_dy
            )

        return out


    # --------------------------------------------------------
    # Primitive:
    #
    # integral sqrt(rho^2+t^2) dt
    #
    # = 1/2 [
    #       t sqrt(t^2+rho^2)
    #       + rho^2 asinh(t/rho)
    #   ]
    #
    # For rho -> 0, the limiting expression is
    #
    #   1/2 t |t|.
    # --------------------------------------------------------

    @staticmethod
    def _primitive(
        t,
        rho2,
    ):

        t, rho2 = np.broadcast_arrays(
            t,
            rho2,
        )

        root = np.sqrt(
            t*t
            +
            rho2
        )

        result = (
            0.5
            *
            t
            *
            root
        )

        rho = np.sqrt(
            rho2
        )

        mask = (
            rho
            >
            1.0e-14
        )

        if np.any(mask):

            temp = np.zeros_like(
                result
            )

            temp[mask] = (
                np.arcsinh(
                    t[mask]
                    /
                    rho[mask]
                )
            )

            result += (
                0.5
                *
                rho2
                *
                temp
            )

        return result


    # --------------------------------------------------------
    # Direct reconstruction of w
    #
    # w(x,y,z)
    #
    # = - int_0^z
    #       [u_x + v_y](x,y,s)
    #     ds
    #
    # The integral is evaluated ANALYTICALLY for the
    # cubic RBF interpolants.
    # --------------------------------------------------------

    def reconstruct_w(
        self,
        xyz,
        chunk=CHUNK,
    ):

        xyz = np.asarray(
            xyz,
            dtype=np.float64,
        )

        out = np.empty(
            xyz.shape[0],
            dtype=np.float64,
        )

        lam_u = self.lam[:, 0]
        lam_v = self.lam[:, 1]

        cx = self.centers[:, 0]
        cy = self.centers[:, 1]
        cz = self.centers[:, 2]

        cdiv = (
            self.poly[1, 0]
            +
            self.poly[2, 1]
        )

        for start in range(
            0,
            xyz.shape[0],
            chunk,
        ):

            stop = min(
                start + chunk,
                xyz.shape[0],
            )

            q = xyz[
                start:stop
            ]

            x = q[:, 0]
            y = q[:, 1]
            z = q[:, 2]

            dx = (
                x[:, None]
                -
                cx[None, :]
            )

            dy = (
                y[:, None]
                -
                cy[None, :]
            )

            rho2 = (
                dx*dx
                +
                dy*dy
            )

            # t = s-z_j
            #
            # upper limit: s=z
            # lower limit: s=0
            t_upper = (
                z[:, None]
                -
                cz[None, :]
            )

            t_lower = (
                -cz[None, :]
            )

            F_upper = (
                self._primitive(
                    t_upper,
                    rho2,
                )
            )

            F_lower = (
                self._primitive(
                    t_lower,
                    rho2,
                )
            )

            integral_r = (
                F_upper
                -
                F_lower
            )

            # Coefficient multiplying r_j(s)
            # inside horizontal divergence.
            coeff = (
                dx
                *
                lam_u[
                    None, :
                ]
                +
                dy
                *
                lam_v[
                    None, :
                ]
            )

            # Integral of horizontal divergence
            integral_div = (
                3.0
                *
                np.sum(
                    coeff
                    *
                    integral_r,
                    axis=1,
                )
                +
                cdiv*z
            )

            # g_b = 0 at z=0
            out[
                start:stop
            ] = (
                -integral_div
            )

        return out


    # --------------------------------------------------------
    # Full reconstructed field
    # --------------------------------------------------------

    def evaluate_full(
        self,
        xyz,
        chunk=CHUNK,
    ):

        uv = self.evaluate_uv(
            xyz,
            chunk=chunk,
        )

        w = self.reconstruct_w(
            xyz,
            chunk=chunk,
        )

        return np.column_stack(
            [
                uv,
                w,
            ]
        )


# ============================================================
# Metrics
# ============================================================

def mse_uv(
    pred,
    exact,
):

    return float(
        np.mean(
            (
                pred[:, :2]
                -
                exact[:, :2]
            )**2
        )
    )


def mse_w(
    pred,
    exact,
):

    return float(
        np.mean(
            (
                pred[:, 2]
                -
                exact[:, 2]
            )**2
        )
    )


def mse_uvw(
    pred,
    exact,
):

    return float(
        np.mean(
            (
                pred
                -
                exact
            )**2
        )
    )


def relative_l2(
    pred,
    exact,
):

    num = np.sum(
        (
            pred
            -
            exact
        )**2
    )

    den = np.sum(
        exact**2
    )

    return float(
        np.sqrt(
            num / den
        )
    )


# ============================================================
# Main
# ============================================================

def main():

    print()
    print("=" * 78)
    print("DIRECT CONTINUITY-INTEGRATION BASELINE")
    print("Cubic RBF spline + analytic vertical integration")
    print("=" * 78)

    print(
        f"Nobs       = {NOBS}"
    )

    print(
        f"obsSeed    = {OBS_SEED}"
    )

    print(
        f"Ntest      = {NTEST}"
    )

    print(
        f"evalSeed   = {EVAL_SEED}"
    )

    print(
        "kernel      = cubic RBF, phi(r)=r^3"
    )

    print(
        "poly degree = 1"
    )

    print()


    # ========================================================
    # Fixed observations
    # ========================================================

    Xobs = sample_latin_hypercube(
        NOBS,
        LOWER,
        UPPER,
        OBS_SEED,
    )

    # IMPORTANT:
    # only u,v are used as observations.
    Uobs_full = exact_field(
        Xobs
    )

    UVobs = Uobs_full[:, :2].copy()


    # ========================================================
    # Fit horizontal spline
    # ========================================================

    spline = CubicRBFSplineUV(
        Xobs,
        UVobs,
    )


    # Check interpolation at observation locations
    UVobs_fit = spline.evaluate_uv(
        Xobs
    )

    obs_residual = (
        UVobs_fit
        -
        UVobs
    )

    obs_rms = float(
        np.sqrt(
            np.mean(
                obs_residual**2
            )
        )
    )

    obs_max = float(
        np.max(
            np.abs(
                obs_residual
            )
        )
    )

    print(
        f"[CHECK] observation RMS interpolation error = "
        f"{obs_rms:.6e}"
    )

    print(
        f"[CHECK] observation max interpolation error = "
        f"{obs_max:.6e}"
    )


    # ========================================================
    # Virgin test set
    # ========================================================

    rng_test = np.random.RandomState(
        EVAL_SEED
    )

    Xtest = rng_test.uniform(
        LOWER,
        UPPER,
        size=(
            NTEST,
            3,
        ),
    )

    Uexact = exact_field(
        Xtest
    )


    # ========================================================
    # Reconstruction
    # ========================================================

    print()
    print(
        "[EVAL] Reconstructing test field ..."
    )

    t_eval = time.time()

    Upred = spline.evaluate_full(
        Xtest,
        chunk=CHUNK,
    )

    eval_seconds = (
        time.time()
        -
        t_eval
    )

    print(
        f"[EVAL] Done in "
        f"{eval_seconds:.3f} s"
    )


    # ========================================================
    # Errors
    # ========================================================

    MSE_UV = mse_uv(
        Upred,
        Uexact,
    )

    MSE_W = mse_w(
        Upred,
        Uexact,
    )

    MSE_UVW = mse_uvw(
        Upred,
        Uexact,
    )

    REL_UV = relative_l2(
        Upred[:, :2],
        Uexact[:, :2],
    )

    REL_UVW = relative_l2(
        Upred,
        Uexact,
    )


    # ========================================================
    # Bottom condition diagnostic
    # ========================================================

    rng_bottom = np.random.RandomState(
        EVAL_SEED + 1
    )

    Xbottom = np.empty(
        (NBOTTOM, 3),
        dtype=np.float64,
    )

    Xbottom[:, 0] = rng_bottom.uniform(
        LOWER[0],
        UPPER[0],
        NBOTTOM,
    )

    Xbottom[:, 1] = rng_bottom.uniform(
        LOWER[1],
        UPPER[1],
        NBOTTOM,
    )

    Xbottom[:, 2] = 0.0

    Wbottom = spline.reconstruct_w(
        Xbottom
    )

    RMS_BOTTOM = float(
        np.sqrt(
            np.mean(
                Wbottom**2
            )
        )
    )


    # ========================================================
    # Independent divergence check
    #
    # Reconstruction enforces
    #
    #     w_z = -(u_x + v_y)
    #
    # analytically by construction.
    #
    # Here we verify it independently by central finite
    # differences applied to the reconstructed w.
    # ========================================================

    mask = (
        (Xtest[:, 2] > HZ_DIV_CHECK)
        &
        (
            Xtest[:, 2]
            <
            UPPER[2]
            -
            HZ_DIV_CHECK
        )
    )

    Xdiv = Xtest[
        mask
    ][
        :NDIV_CHECK
    ].copy()

    dh = spline.horizontal_divergence(
        Xdiv
    )

    Xplus = Xdiv.copy()
    Xminus = Xdiv.copy()

    Xplus[:, 2] += (
        HZ_DIV_CHECK
    )

    Xminus[:, 2] -= (
        HZ_DIV_CHECK
    )

    Wplus = spline.reconstruct_w(
        Xplus
    )

    Wminus = spline.reconstruct_w(
        Xminus
    )

    wz_fd = (
        Wplus
        -
        Wminus
    ) / (
        2.0
        *
        HZ_DIV_CHECK
    )

    div_fd = (
        dh
        +
        wz_fd
    )

    RMS_DIV_FD = float(
        np.sqrt(
            np.mean(
                div_fd**2
            )
        )
    )

    MAX_DIV_FD = float(
        np.max(
            np.abs(
                div_fd
            )
        )
    )


    # ========================================================
    # Console report
    # ========================================================

    print()
    print("=" * 78)
    print("RESULTS")
    print("=" * 78)

    print(
        f"MSE_uv       = {MSE_UV:.12e}"
    )

    print(
        f"MSE_w        = {MSE_W:.12e}"
    )

    print(
        f"MSE_uvw      = {MSE_UVW:.12e}"
    )

    print(
        f"relL2_uv     = {REL_UV:.12e}"
    )

    print(
        f"relL2_uvw    = {REL_UVW:.12e}"
    )

    print(
        f"RMS_div_FD   = {RMS_DIV_FD:.12e}"
    )

    print(
        f"max|div|_FD  = {MAX_DIV_FD:.12e}"
    )

    print(
        f"RMS_bottom   = {RMS_BOTTOM:.12e}"
    )

    print(
        f"fit_seconds  = {spline.fit_seconds:.3f}"
    )

    print(
        f"eval_seconds = {eval_seconds:.3f}"
    )

    print("=" * 78)


    # ========================================================
    # CSV summary
    # ========================================================

    row = {

        "method":
            "cubic_rbf_direct_continuity",

        "kernel":
            "r^3",

        "polynomial_degree":
            1,

        "nObs":
            NOBS,

        "obsSeed":
            OBS_SEED,

        "nTest":
            NTEST,

        "evalSeed":
            EVAL_SEED,

        "nBottom":
            NBOTTOM,

        "epsilon":
            EPSILON,

        "mse_uv":
            MSE_UV,

        "mse_w":
            MSE_W,

        "mse_uvw":
            MSE_UVW,

        "relL2_uv":
            REL_UV,

        "relL2_uvw":
            REL_UVW,

        "rms_div_fd":
            RMS_DIV_FD,

        "max_abs_div_fd":
            MAX_DIV_FD,

        "div_check_hz":
            HZ_DIV_CHECK,

        "nDivCheck":
            Xdiv.shape[0],

        "rms_bottom":
            RMS_BOTTOM,

        "obs_interp_rms":
            obs_rms,

        "obs_interp_max_abs":
            obs_max,

        "fit_seconds":
            spline.fit_seconds,

        "eval_seconds":
            eval_seconds,
    }


    with open(
        OUTPUT,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                row.keys()
            ),
        )

        writer.writeheader()

        writer.writerow(
            row
        )


    print()
    print(
        f"Wrote: {OUTPUT}"
    )

    print()


if __name__ == "__main__":
    main()
