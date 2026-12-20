#!/usr/bin/env python3
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch

LOWER = np.array([-7.0, -7.0, 0.0], dtype=np.float64)
UPPER = np.array([ 7.0,  7.0, 7.0], dtype=np.float64)

WIDTH = 60
DEPTH = 2

NTEST = 50000
NBOTTOM = 10000
COMMON_EVAL_SEED = 260926

NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05]
NOISE_LABELS = ["p000", "p005", "p010", "p020", "p050"]
PAIRED_SEEDS = list(range(10))

PRED_CHUNK = 10000
DIV_CHUNK = 5000


def load_module(path):
    spec = importlib.util.spec_from_file_location("proposed_noise_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def predict_in_chunks(model, x_np, device, chunk=PRED_CHUNK):
    out = np.empty((x_np.shape[0], 3), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for start in range(0, x_np.shape[0], chunk):
            stop = min(start + chunk, x_np.shape[0])
            xt = torch.from_numpy(x_np[start:stop]).to(device)
            out[start:stop] = model(xt).detach().cpu().numpy()
    return out


def divergence_rms_in_chunks(mod, model, x_np, device, chunk=DIV_CHUNK):
    sum_sq = 0.0
    n = 0
    was_training = model.training
    model.eval()

    with torch.enable_grad():
        for start in range(0, x_np.shape[0], chunk):
            stop = min(start + chunk, x_np.shape[0])
            xt = torch.from_numpy(x_np[start:stop]).to(device)
            _, div = mod.physical_divergence_autograd(
                model=model,
                x_phys=xt,
                create_graph=False,
            )
            d = div.detach()
            sum_sq += float(torch.sum(d*d).cpu())
            n += d.numel()

    if was_training:
        model.train()

    return float(np.sqrt(sum_sq / n))


def bottom_rms(model, x_bottom, device, chunk=PRED_CHUNK):
    vals = []
    model.eval()
    with torch.no_grad():
        for start in range(0, x_bottom.shape[0], chunk):
            stop = min(start + chunk, x_bottom.shape[0])
            xt = torch.from_numpy(x_bottom[start:stop]).to(device)
            vals.append(model(xt)[:, 2].detach().cpu().numpy())
    w = np.concatenate(vals)
    return float(np.sqrt(np.mean(w*w)))


def mean_std(values):
    x = np.asarray(values, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="proposed_method_noise_robustness.py")
    ap.add_argument("--outdir", default="out_noise_proposed")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runsCsv", default="proposed_noise_common_test_runs_n10.csv")
    ap.add_argument("--meanCsv", default="proposed_noise_common_test_mean_n10.csv")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    mod = load_module(Path(args.module).resolve())
    device = torch.device(args.device)

    rng = np.random.RandomState(COMMON_EVAL_SEED)
    Xtest = rng.uniform(LOWER, UPPER, size=(NTEST, 3))
    Utest = mod.uexact_np(Xtest, 0.1)

    rng_bottom = np.random.RandomState(COMMON_EVAL_SEED + 1)
    Xbottom = np.empty((NBOTTOM, 3), dtype=np.float64)
    Xbottom[:, 0] = rng_bottom.uniform(LOWER[0], UPPER[0], NBOTTOM)
    Xbottom[:, 1] = rng_bottom.uniform(LOWER[1], UPPER[1], NBOTTOM)
    Xbottom[:, 2] = 0.0

    bounds = (
        LOWER[0], UPPER[0],
        LOWER[1], UPPER[1],
        LOWER[2], UPPER[2],
    )

    rows = []

    for alpha, label in zip(NOISE_LEVELS, NOISE_LABELS):
        for seed in PAIRED_SEEDS:
            tag = f"proposed_noise_{label}_pair{seed}"
            ckpt_path = Path(args.outdir) / "checkpoints" / f"{tag}_best.pt"

            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Missing checkpoint: {ckpt_path}\n"
                    "Run complete_proposed_noise_n10.sh first."
                )

            model = mod.RitzNet(
                in_dim=3,
                out_dim=3,
                width=WIDTH,
                depth=DEPTH,
                bounds=bounds,
            ).to(device)

            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])

            Upred = predict_in_chunks(model, Xtest, device)

            mse_uv = float(np.mean((Upred[:, :2] - Utest[:, :2])**2))
            mse_w = float(np.mean((Upred[:, 2] - Utest[:, 2])**2))
            mse_uvw = float(np.mean((Upred - Utest)**2))
            rel_l2 = float(np.linalg.norm(Upred - Utest) / np.linalg.norm(Utest))
            rms_div = divergence_rms_in_chunks(mod, model, Xtest, device)
            rms_bottom = bottom_rms(model, Xbottom, device)

            row = {
                "noise_fraction": alpha,
                "noise_percent": 100.0 * alpha,
                "paired_seed": seed,
                "network_seed": seed,
                "noise_seed": seed,
                "best_epoch": int(ckpt["epoch"]),
                "best_val_mse_uv": float(ckpt["val_mse_uv"]),
                "mse_uv": mse_uv,
                "mse_w": mse_w,
                "mse_uvw": mse_uvw,
                "relL2_uvw": rel_l2,
                "rms_div": rms_div,
                "rms_bottom": rms_bottom,
                "checkpoint": str(ckpt_path),
            }
            rows.append(row)

            print(
                f"noise={100*alpha:5.2f}% seed={seed} | "
                f"MSEuv={mse_uv:.6e} "
                f"MSEw={mse_w:.6e} "
                f"MSEuvw={mse_uvw:.6e}"
            )

    with open(args.runsCsv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = [
        "best_val_mse_uv",
        "mse_uv",
        "mse_w",
        "mse_uvw",
        "relL2_uvw",
        "rms_div",
        "rms_bottom",
    ]

    summary = []

    for alpha in NOISE_LEVELS:
        subset = [r for r in rows if abs(r["noise_fraction"] - alpha) < 1e-15]

        out = {
            "noise_fraction": alpha,
            "noise_percent": 100.0 * alpha,
            "n_pairs": len(subset),
        }

        for key in metrics:
            m, s = mean_std([r[key] for r in subset])
            out[key + "_mean"] = m
            out[key + "_std"] = s

        epochs = np.asarray([r["best_epoch"] for r in subset], dtype=np.float64)
        out["best_epoch_mean"] = float(epochs.mean())
        out["best_epoch_std"] = float(epochs.std(ddof=1))
        summary.append(out)

    with open(args.meanCsv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print()
    print("=" * 118)
    print("PROPOSED METHOD -- N=10 PAIRED NOISE ROBUSTNESS")
    print("=" * 118)
    print(
        f"{'noise %':>8} "
        f"{'MSEuv mean±std':>26} "
        f"{'MSEw mean±std':>26} "
        f"{'MSEuvw mean±std':>26}"
    )

    for r in summary:
        print(
            f"{r['noise_percent']:8.2f} "
            f"{r['mse_uv_mean']:.6e}±{r['mse_uv_std']:.2e} "
            f"{r['mse_w_mean']:.6e}±{r['mse_w_std']:.2e} "
            f"{r['mse_uvw_mean']:.6e}±{r['mse_uvw_std']:.2e}"
        )

    print()
    print(f"Wrote: {args.runsCsv}")
    print(f"Wrote: {args.meanCsv}")


if __name__ == "__main__":
    main()
