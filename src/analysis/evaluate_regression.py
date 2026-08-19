"""
Einstein-radius recovery, and how it depends on lens ellipticity.

This is the analysis for the question:

    To what extent can a convolutional neural network recover the Einstein
    radius of simulated gravitational lens systems, and how does the accuracy
    of that recovery vary with the ellipticity of the lens mass distribution?

Measured on the held-out simulated test split, where the true Einstein radius
is known exactly because it was the input to the simulation. Ellipticity
e = 1 - q is sampled uniformly (see ``config.SAMPLING``) so every bin holds a
comparable number of systems and a trend across bins is not an artefact of
uneven coverage.

Why ellipticity might matter, physically. For a circular lens the Einstein
radius is unambiguous: the ring has one radius and the image separation is
2*theta_E. As the mass distribution flattens, the tangential critical curve
stops being a circle, the images move to a range of radii that depends on
position angle, and the observable separation no longer maps onto theta_E in
one fixed way. Additional configurations appear -- naked cusps, quads -- whose
appearance depends on both theta_E and q. So there is a genuine reason to
expect recovery to degrade with ellipticity, and a genuine degeneracy for the
network to contend with rather than a mere loss of image quality.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config
from src.analysis.uncertainty import bootstrap_statistic, format_pm, rms
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval
from src.model.lens_cnn import (LensCNN, denormalise_scale,
                               denormalise_theta, predict_tta)


def load_model(checkpoint_path=config.CHECKPOINT_PATH, device="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = LensCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_theta(model, paths, device="cpu", batch_size=64, tta=True):
    """
    Predicted Einstein radius and its uncertainty, arcsec, for each stamp.

    Returns (theta, sigma). With ``tta`` the prediction is averaged over the
    eight dihedral views and their spread is folded into sigma.
    """
    thetas, sigmas = [], []
    for i in range(0, len(paths), batch_size):
        batch = [prepare_eval(load_stamp(p)) for p in paths[i:i + batch_size]]
        x = torch.stack(batch).to(device)

        if tta:
            _, theta, sigma = predict_tta(model, x)
        else:
            _, mu, logvar = model.forward_all(x)
            theta = denormalise_theta(mu.squeeze(-1))
            sigma = denormalise_scale(torch.exp(0.5 * logvar.squeeze(-1)))

        thetas.append(theta.cpu().numpy())
        sigmas.append(sigma.cpu().numpy())

    if not thetas:
        return np.array([]), np.array([])
    return np.concatenate(thetas), np.concatenate(sigmas)


def calibration_report(residual, sigma):
    """
    Is the predicted error bar honest?

    A sigma the model made up is worse than no sigma at all, so this checks it
    against the residuals it is supposed to describe. If sigma is right, the
    standardised residual z = residual / sigma is a unit Gaussian, so:

      * std(z) should be 1 -- above means overconfident, below means hedging
      * 68.3% of points should fall inside 1 sigma, 95.4% inside 2

    Coverage is the more robust of the two: it does not assume the errors are
    Gaussian, only that the quoted interval means what it says.
    """
    z = residual / np.maximum(sigma, 1e-9)
    coverage = {k: float(np.mean(np.abs(z) <= k)) for k in (1, 2, 3)}
    expected = {1: 0.683, 2: 0.954, 3: 0.997}

    print("\nUncertainty calibration:")
    print(f"  std of standardised residual  {np.std(z):.3f}   (1.00 = perfectly calibrated)")
    print(f"  median predicted sigma        {np.median(sigma):.4f} arcsec")
    for k in (1, 2, 3):
        print(f"  within {k} sigma: {coverage[k]:6.1%}   (expect {expected[k]:.1%})")

    z_std = float(np.std(z))
    if z_std > 1.15:
        verdict = "OVERCONFIDENT -- quoted errors are too small"
    elif z_std < 0.85:
        verdict = "conservative -- quoted errors are larger than needed"
    else:
        verdict = "well calibrated"
    print(f"  => {verdict}")

    return {"z_std": z_std, "coverage": coverage, "expected": expected,
            "verdict": verdict,
            "median_sigma": float(np.median(sigma))}


def binned_rmse(df, column, bins, label):
    """RMSE of the theta_E residual in bins of ``column``, with bootstrap CIs."""
    idx = np.digitize(df[column], bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        sel = idx == b
        if sel.sum() < 8:                     # too few to say anything useful
            continue
        residuals = df["residual"][sel].to_numpy()
        point, lo, hi = bootstrap_statistic(residuals, rms)
        rows.append({
            "bin_centre": 0.5 * (bins[b] + bins[b + 1]),
            "bin_lo": bins[b], "bin_hi": bins[b + 1],
            "n": int(sel.sum()),
            "rmse": point, "rmse_lo": lo, "rmse_hi": hi,
            "bias": float(residuals.mean()),
        })
    return pd.DataFrame(rows)


def confound_check(df):
    """
    Test whether the ellipticity trend is real or an artefact of regression
    toward the mean.

    Any regressor trained on a bounded range pulls its predictions toward the
    centre, producing a residual that depends on the *true* value. If high
    ellipticity happened to correlate with extreme theta_E, that alone would
    manufacture an apparent ellipticity trend. Three checks:

      1. Are the two variables independent in the test sample?
      2. Which does the residual track more strongly?
      3. Does the ellipticity trend survive *inside* narrow theta_E bands?

    (3) is the decisive one -- inside a narrow band the regression-to-the-mean
    pull is nearly constant, so any remaining spread across ellipticity cannot
    be caused by it.
    """
    resid = df["theta_pred"] - df["theta_e"]

    r_ellip_theta = float(np.corrcoef(df["ellipticity"], df["theta_e"])[0, 1])
    r_resid_theta = float(np.corrcoef(resid, df["theta_e"])[0, 1])
    r_resid_ellip = float(np.corrcoef(resid, df["ellipticity"])[0, 1])

    # Joint linear fit separates the two contributions.
    X = np.c_[df["theta_e"], df["ellipticity"], np.ones(len(df))]
    coef, *_ = np.linalg.lstsq(X, resid, rcond=None)

    bands = []
    edges = np.quantile(df["theta_e"], [0, 1 / 3, 2 / 3, 1.0])
    for i in range(3):
        band = df[(df["theta_e"] >= edges[i]) & (df["theta_e"] <= edges[i + 1])]
        b_resid = band["theta_pred"] - band["theta_e"]
        low = b_resid[band["ellipticity"] < 0.30]
        high = b_resid[band["ellipticity"] >= 0.40]
        if len(low) > 5 and len(high) > 5:
            bands.append({
                "theta_lo": float(edges[i]), "theta_hi": float(edges[i + 1]),
                "bias_low_e": float(low.mean()), "n_low": int(len(low)),
                "bias_high_e": float(high.mean()), "n_high": int(len(high)),
                "difference": float(high.mean() - low.mean()),
            })

    survives = bool(bands) and all(b["difference"] > 0 for b in bands)

    print("\nConfound check -- is the ellipticity trend real?")
    print(f"  r(ellipticity, theta_E)  {r_ellip_theta:+.4f}   "
          f"(sampled independently, so this should be ~0)")
    print(f"  r(residual, theta_E)     {r_resid_theta:+.4f}   (regression to the mean)")
    print(f"  r(residual, ellipticity) {r_resid_ellip:+.4f}   (the effect of interest)")
    print(f"  joint fit: d(residual)/d(theta_E) = {coef[0]:+.4f}, "
          f"d(residual)/d(ellipticity) = {coef[1]:+.4f}")
    print("  bias at low vs high ellipticity, within narrow theta_E bands:")
    for b in bands:
        print(f"    theta_E {b['theta_lo']:.2f}-{b['theta_hi']:.2f}\": "
              f"{b['bias_low_e']:+.3f}\" (n={b['n_low']}) -> "
              f"{b['bias_high_e']:+.3f}\" (n={b['n_high']}), "
              f"difference {b['difference']:+.3f}\"")
    print(f"  => trend {'SURVIVES' if survives else 'does NOT survive'} "
          f"controlling for theta_E")

    return {
        "r_ellipticity_theta": r_ellip_theta,
        "r_residual_theta": r_resid_theta,
        "r_residual_ellipticity": r_resid_ellip,
        "slope_theta": float(coef[0]),
        "slope_ellipticity": float(coef[1]),
        "within_theta_bands": bands,
        "survives_control": survives,
    }


def figure_recovery(df, out_path):
    """Predicted vs true, and the residual distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    sc = axes[0].scatter(df["theta_e"], df["theta_pred"], c=df["ellipticity"],
                         cmap="viridis", s=14, alpha=0.75, edgecolors="none")
    lims = [config.THETA_E_MIN - 0.1, config.THETA_E_MAX + 0.1]
    axes[0].plot(lims, lims, "--", color="crimson", lw=1.2, label="perfect recovery")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_xlabel(r"True $\theta_E$ (arcsec)")
    axes[0].set_ylabel(r"Predicted $\theta_E$ (arcsec)")
    axes[0].set_title("Einstein radius recovery")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[0], label=r"ellipticity $e = 1 - q$")

    axes[1].hist(df["residual"], bins=40, color="steelblue", edgecolor="white")
    axes[1].axvline(0, color="crimson", ls="--", lw=1.2)
    axes[1].set_xlabel(r"Residual $\theta_E^{\rm pred} - \theta_E^{\rm true}$ (arcsec)")
    axes[1].set_ylabel("Number of systems")
    axes[1].set_title(f"Residuals: RMSE = {rms(df['residual']):.3f}\", "
                      f"bias = {df['residual'].mean():+.3f}\"")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_vs_ellipticity(table, out_path, n_total):
    """The RQ1 headline: recovery error against lens ellipticity."""
    fig, ax = plt.subplots(figsize=(7, 5))

    yerr = [table["rmse"] - table["rmse_lo"], table["rmse_hi"] - table["rmse"]]
    ax.errorbar(table["bin_centre"], table["rmse"], yerr=yerr,
                fmt="o-", lw=2, capsize=4, elinewidth=1.2, color="steelblue")

    for _, r in table.iterrows():
        ax.annotate(f"n={r['n']:.0f}", (r["bin_centre"], r["rmse"]),
                    textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=8, color="dimgrey")

    ax.set_xlabel(r"Lens ellipticity $e = 1 - q$")
    ax.set_ylabel(r"RMSE of recovered $\theta_E$ (arcsec)")
    ax.set_title(f"Einstein-radius recovery error vs lens ellipticity\n"
                 f"({n_total} held-out simulated systems; bars are 68% bootstrap CIs)")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_vs_other(df, out_path):
    """Supporting dependences: theta_E itself, and arc brightness."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for ax, (col, label, bins) in zip(axes, [
        ("theta_e", r"True $\theta_E$ (arcsec)",
         np.linspace(config.THETA_E_MIN, config.THETA_E_MAX, 8)),
        ("peak_snr", r"Arc peak brightness (multiples of sky $\sigma$)",
         np.geomspace(5, 500, 8)),
    ]):
        table = binned_rmse(df, col, bins, label)
        if table.empty:
            continue
        yerr = [table["rmse"] - table["rmse_lo"], table["rmse_hi"] - table["rmse"]]
        ax.errorbar(table["bin_centre"], table["rmse"], yerr=yerr,
                    fmt="o-", lw=2, capsize=3, color="darkorange")
        ax.set_xlabel(label)
        ax.set_ylabel(r"RMSE of $\theta_E$ (arcsec)")
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
        if col == "peak_snr":
            ax.set_xscale("log")

    fig.suptitle("Supporting dependences")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    os.makedirs(config.REPORT_DIR, exist_ok=True)
    model, ckpt = load_model(args.checkpoint, args.device)

    manifest = pd.read_csv(config.MANIFEST_PATH)
    df = manifest[(manifest["split"] == args.split)
                  & (manifest["source"] == "sim")].reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"no simulated positives in split={args.split!r}")

    df["theta_pred"], df["theta_sigma"] = predict_theta(
        model, df["path"].tolist(), args.device)
    df["residual"] = df["theta_pred"] - df["theta_e"]

    # ---- overall ---------------------------------------------------------
    overall_rmse, rmse_lo, rmse_hi = bootstrap_statistic(df["residual"], rms)
    bias, bias_lo, bias_hi = bootstrap_statistic(df["residual"], np.mean)
    r = float(np.corrcoef(df["theta_e"], df["theta_pred"])[0, 1])
    ss_res = float((df["residual"] ** 2).sum())
    ss_tot = float(((df["theta_e"] - df["theta_e"].mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot

    # Null baseline: a model that ignores the image and always predicts the
    # mean. Its RMSE is just the standard deviation of the true values -- for a
    # uniform distribution, range/sqrt(12). Quoting an RMSE without this is
    # meaningless, because "0.3 arcsec" is excellent against a 2.1 arcsec range
    # and worthless against a 0.2 arcsec one.
    null_rmse = float(df["theta_e"].std(ddof=0))
    skill = 1.0 - overall_rmse / null_rmse

    print(f"Einstein-radius recovery on {len(df)} held-out simulated systems")
    print(f"  checkpoint      epoch {ckpt.get('epoch')}")
    print(f"  RMSE            {format_pm(overall_rmse, rmse_lo, rmse_hi)} arcsec")
    print(f"  mean bias       {format_pm(bias, bias_lo, bias_hi)} arcsec")
    print(f"  MAE             {float(df['residual'].abs().mean()):.4f} arcsec")
    print(f"  Pearson r       {r:.4f}")
    print(f"  R^2             {r2:.4f}")
    print(f"  true range      {df['theta_e'].min():.2f} - {df['theta_e'].max():.2f} arcsec")
    print()
    print(f"  null model (always predict the mean): RMSE {null_rmse:.4f} arcsec")
    print(f"  skill vs null                       : {skill:+.1%} "
          f"({'better' if skill > 0 else 'NO BETTER'} than ignoring the image)")
    print()

    # ---- the RQ1 dependence ----------------------------------------------
    e_bins = np.linspace(1.0 - config.LENS_Q_MAX, 1.0 - config.LENS_Q_MIN, 7)
    table = binned_rmse(df, "ellipticity", e_bins, "ellipticity")

    print("RMSE vs lens ellipticity (68% bootstrap CIs):")
    print(f"  {'e range':>14}  {'n':>4}  {'RMSE (arcsec)':>26}  {'bias':>8}")
    for _, row in table.iterrows():
        interval = format_pm(row["rmse"], row["rmse_lo"], row["rmse_hi"], 4)
        print(f"  {row['bin_lo']:.2f} - {row['bin_hi']:.2f}  {row['n']:4.0f}  "
              f"{interval:>26}  {row['bias']:+8.4f}")

    # Is the trend real? Compare the extreme bins.
    if len(table) >= 2:
        first, last = table.iloc[0], table.iloc[-1]
        separated = last["rmse_lo"] > first["rmse_hi"] or first["rmse_lo"] > last["rmse_hi"]
        print(f"\n  lowest-e bin  {first['rmse']:.4f} arcsec")
        print(f"  highest-e bin {last['rmse']:.4f} arcsec")
        print(f"  ratio         {last['rmse'] / first['rmse']:.2f}x")
        print(f"  68% intervals {'do NOT overlap' if separated else 'overlap'}"
              f" -- trend is {'resolved' if separated else 'NOT resolved'} at this sample size")

    # ---- is the quoted uncertainty honest? --------------------------------
    calibration = calibration_report(df["residual"].to_numpy(),
                                     df["theta_sigma"].to_numpy())

    # ---- is the ellipticity trend real, or a confound? --------------------
    confound = confound_check(df)

    # ---- figures ----------------------------------------------------------
    figure_recovery(df, os.path.join(config.REPORT_DIR, "theta_recovery.png"))
    figure_vs_ellipticity(table, os.path.join(config.REPORT_DIR,
                                              "theta_rmse_vs_ellipticity.png"), len(df))
    figure_vs_other(df, os.path.join(config.REPORT_DIR, "theta_rmse_vs_other.png"))

    report = {
        "n_systems": int(len(df)),
        "checkpoint_epoch": ckpt.get("epoch"),
        "rmse_arcsec": overall_rmse, "rmse_lo": rmse_lo, "rmse_hi": rmse_hi,
        "bias_arcsec": bias, "bias_lo": bias_lo, "bias_hi": bias_hi,
        "mae_arcsec": float(df["residual"].abs().mean()),
        "pearson_r": r, "r_squared": r2,
        "null_rmse_arcsec": null_rmse, "skill_vs_null": skill,
        "vs_ellipticity": table.to_dict("records"),
        "confound_check": confound,
        "calibration": calibration,
    }
    path = os.path.join(config.REPORT_DIR, "regression_evaluation.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)

    df[["path", "theta_e", "theta_pred", "theta_sigma", "residual",
        "ellipticity", "peak_snr", "src_offset", "shear"]].to_csv(
        os.path.join(config.REPORT_DIR, "theta_predictions.csv"), index=False)

    print(f"\nReport  -> {path}")
    print(f"Figures -> {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
