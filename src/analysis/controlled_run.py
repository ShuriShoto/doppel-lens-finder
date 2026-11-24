"""
Controlled measurement run: inferred lens mass versus axis ratio.

The matched design. At every condition the SAME thirty sky stamps are used,
with the SAME source positions, source profiles, brightnesses and random
seeds. External shear is set to zero and the lens position angle is fixed.
The only quantity that differs between conditions is the axis ratio q.

Why matched rather than independently sampled: the astroid caustic grows as q
falls, so an independently drawn source position samples a different part of
the caustic at each condition, and the between-condition difference would mix
"q changed" with "the source distribution relative to the caustic changed".
Reusing the same realisations makes each system its own control and lets the
per-realisation error be followed across the grid.

Mass is computed from the AREA-EQUIVALENT Einstein radius, theta_eff =
theta_E / sqrt(q). Using the simulator's theta_E directly would understate the
enclosed mass by a factor of q -- about -5% at q = 0.95 and -50% at q = 0.5.

The q grid stops at 0.95 rather than 1.0 because the training set spans
q in [0.400, 0.950]; q = 1.0 would place the control condition outside the
range the instrument was calibrated on, and any degradation there could not be
distinguished from extrapolation.

Usage:
    python -m src.analysis.controlled_run
    python -m src.analysis.controlled_run --skip-generate   # reuse images
"""

import argparse
import os

import numpy as np
import pandas as pd

from src import config
from src.analysis.cosmology import einstein_mass_sie
from src.analysis.evaluate_regression import load_model, predict_theta
from src.dataset.lens_simulation import (effective_einstein_radius,
                                         inject_lens, sample_lens_params)
from src.dataset.stamps import load_stamp, save_stamp

Q_GRID = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
N_REALISATIONS = 30
THETA_E_FIDUCIAL = 1.135        # arcsec; sigma = 250 km/s at z_l=0.20, z_s=0.60
THETA_EFF_TARGET = 1.135        # arcsec; the equal-area radius held fixed by --fixed-mass
Z_LENS, Z_SOURCE = 0.20, 0.60
LENS_PA = 0.0
BASE_SEED = 20260921

OUT_DIR = os.path.join(config.PROJECT_ROOT, "data", "controlled")


def sim_theta_e(q, fixed_mass):
    """
    The theta_e handed to the simulator at a given axis ratio.

    Default: theta_e is held constant. Because theta_e is the SEMI-MINOR axis
    of the critical curve, the equal-area radius theta_eff = theta_e/sqrt(q)
    then GROWS as q falls, and so does the true enclosed mass -- by a factor
    1.9 across the grid. Ring size is therefore confounded with axis ratio.

    --fixed-mass: theta_e = theta_eff_target * sqrt(q), so theta_eff and the
    true enclosed mass are the SAME at every condition and only the shape of
    the ring changes. This is the controlled version of the experiment; the
    difference between the two runs isolates the effect of ring size.
    """
    return THETA_EFF_TARGET * np.sqrt(q) if fixed_mass else THETA_E_FIDUCIAL


def pick_stamps(n):
    """The same n real sky cutouts at every condition, chosen deterministically."""
    files = sorted(f for f in os.listdir(config.GALAXY_CUTOUT_DIR)
                   if f.lower().endswith((".npy", ".png", ".jpg", ".jpeg")))
    if len(files) < n:
        raise RuntimeError(f"only {len(files)} cutouts in {config.GALAXY_CUTOUT_DIR}")
    idx = np.random.default_rng(BASE_SEED).choice(len(files), size=n, replace=False)
    return [os.path.join(config.GALAXY_CUTOUT_DIR, files[i]) for i in sorted(idx)]


def generate(stamps, fixed_mass, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, n_failed = [], 0

    for q in Q_GRID:
        theta_e_q = float(sim_theta_e(q, fixed_mass))
        for i, stamp_path in enumerate(stamps):
            # Seeded on the realisation index ONLY, so every draw that is not
            # forced below is identical across the six conditions.
            rng = np.random.default_rng(BASE_SEED + 1000 + i)
            params = sample_lens_params(
                rng,
                theta_e=theta_e_q,
                lens_q=q,
                shear=0.0,
                lens_pa=LENS_PA,
            )

            composite, achieved = inject_lens(load_stamp(stamp_path), params)
            if composite is None:
                n_failed += 1
                continue

            out_path = os.path.join(out_dir, f"q{q:.2f}_r{i:02d}.npy")
            save_stamp(out_path, composite)

            rows.append({
                "image_id": f"q{q:.2f}_r{i:02d}",
                "path": out_path,
                "lens_q": q,
                "ellipticity": 1.0 - q,
                "realisation": i,
                "stamp": os.path.basename(stamp_path),
                "seed": BASE_SEED + 1000 + i,
                "theta_e_true": theta_e_q,
                "theta_eff_true": float(effective_einstein_radius(theta_e_q, q)),
                "src_x": params.src_x, "src_y": params.src_y,
                "src_re": params.src_re, "src_n": params.src_n,
                "arc_contrast": params.arc_contrast,
                "peak_snr": achieved,
            })

    if n_failed:
        print(f"  WARNING: {n_failed} configurations failed to render")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "images.csv"), index=False)
    print(f"  generated {len(df)} images into {out_dir}")
    return df


def measure(df, checkpoint):
    model, ckpt = load_model(checkpoint)
    tag = ckpt.get("tag", os.path.basename(checkpoint))
    print(f"  checkpoint: {tag}")

    theta, sigma = predict_theta(model, list(df["path"]))
    df["theta_pred"] = np.asarray(theta)
    df["sigma_pred"] = np.asarray(sigma)

    df["mass_true"] = einstein_mass_sie(df["theta_e_true"], df["lens_q"], Z_LENS, Z_SOURCE)
    df["mass_pred"] = einstein_mass_sie(df["theta_pred"], df["lens_q"], Z_LENS, Z_SOURCE)
    df["theta_frac_err"] = (df["theta_pred"] - df["theta_e_true"]) / df["theta_e_true"]
    df["mass_frac_err"] = (df["mass_pred"] - df["mass_true"]) / df["mass_true"]
    return df, tag


def aggregate(df):
    out = []
    for q, g in df.groupby("lens_q", sort=False):
        n = len(g)
        d = g["theta_frac_err"].to_numpy()
        m = g["mass_frac_err"].to_numpy()
        # Symmetric scatter in theta produces a POSITIVE mass bias, because
        # E[(1+d)^2] = 1 + d_rms^2. Reported so it can be separated from any
        # genuine ellipticity-driven bias.
        d_rms = float(np.sqrt(np.mean(d ** 2)))
        out.append({
            "q": q, "e": round(1 - q, 2), "n": n,
            "mean_M_pred_1e11": g["mass_pred"].mean() / 1e11,
            "SD_M_pred_1e11": g["mass_pred"].std(ddof=1) / 1e11,
            "SE_M_pred_1e11": g["mass_pred"].std(ddof=1) / np.sqrt(n) / 1e11,
            "M_true_1e11": g["mass_true"].iloc[0] / 1e11,
            "mass_bias_pct": 100 * m.mean(),
            "mass_bias_SE_pct": 100 * m.std(ddof=1) / np.sqrt(n),
            "mass_scatter_SD_pct": 100 * m.std(ddof=1),
            "mass_RMSE_pct": 100 * float(np.sqrt(np.mean(m ** 2))),
            "theta_bias_pct": 100 * d.mean(),
            "theta_SD_pct": 100 * d.std(ddof=1),
            "convexity_bias_pct": 100 * d_rms ** 2,
            "mean_sigma_pred": g["sigma_pred"].mean(),
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--fixed-mass", action="store_true",
                    help="hold the true enclosed mass constant instead of the simulator theta_e")
    args = ap.parse_args()

    mode = "fixed-mass" if args.fixed_mass else "fixed-theta_e"
    suffix = "_fixedmass" if args.fixed_mass else ""
    out_dir = OUT_DIR + suffix

    print("Controlled run: matched design, only q varies")
    print(f"  grid {Q_GRID}, {N_REALISATIONS} realisations, shear=0, PA fixed")
    print(f"  mode: {mode}")
    if args.fixed_mass:
        print(f"  theta_eff held at {THETA_EFF_TARGET}\" -> true enclosed mass identical at every q")
        print("  simulator theta_e per condition: " +
              ", ".join(f"q={q:.2f}:{sim_theta_e(q, True):.4f}\"" for q in Q_GRID))
    else:
        print(f"  simulator theta_e held at {THETA_E_FIDUCIAL}\" -> true mass rises as q falls")

    if args.skip_generate:
        df = pd.read_csv(os.path.join(out_dir, "images.csv"))
    else:
        df = generate(pick_stamps(N_REALISATIONS), args.fixed_mass, out_dir)

    df, tag = measure(df, args.checkpoint)
    os.makedirs(config.REPORT_DIR, exist_ok=True)
    per = os.path.join(config.REPORT_DIR, f"controlled_per_image{suffix}.csv")
    agg = os.path.join(config.REPORT_DIR, f"controlled_aggregated{suffix}.csv")
    df.to_csv(per, index=False)

    table = aggregate(df)
    table.to_csv(agg, index=False)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n" + "=" * 100)
    print(table.round(3).to_string(index=False))
    print("=" * 100)
    if args.fixed_mass:
        print("\n  M_true is the SAME at every condition, so only the SHAPE of the ring changes.")
        print("  Any remaining trend in bias is attributable to ellipticity, not to ring size.")
    else:
        print("\n  M_true varies with q because theta_eff = theta_E/sqrt(q) at fixed theta_E.")
    print("  bias = mean signed error (accuracy); SD = scatter (precision). Kept separate.")
    print("  convexity_bias_pct is the positive mass bias implied by theta scatter alone.")
    print(f"\n  wrote {os.path.basename(per)} and {os.path.basename(agg)}")


if __name__ == "__main__":
    main()
