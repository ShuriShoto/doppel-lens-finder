"""
Lens mass inferred from the recovered Einstein radius, versus ellipticity.

The analysis for:

    How does the ellipticity of a simulated gravitational lens mass
    distribution affect the mass of the lensing object inferred from its
    Einstein radius, as measured by a convolutional neural network?

Mass is *derived* from the predicted Einstein radius rather than regressed
directly. That is the more defensible choice: it keeps one measured quantity,
makes the propagation from angle to mass explicit and checkable, and means any
dependence on ellipticity can be traced to a specific step rather than
disappearing into a second opaque network output.

Two distinct effects are separated here, and keeping them apart is the
substance of the question:

**Statistical.** Scatter in the recovered Einstein radius propagates into mass
as dM/M = 2 dtheta/theta. If recovery degrades with ellipticity, mass precision
degrades roughly twice as fast in fractional terms.

**Systematic.** For a non-circular lens the Einstein radius is itself
convention-dependent -- the intermediate-axis and major-axis normalisations
differ by factors of sqrt(q). A network trained on one convention inherits it.
Any *bias* in mass that grows with ellipticity, as opposed to scatter, is this
effect rather than measurement noise, and no amount of extra data removes it.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.analysis.cosmology import (
    assign_redshifts, assign_redshifts_from_catalog, einstein_mass,
    einstein_mass_sie,
    verify_error_amplification,
)
from src.analysis.evaluate_regression import load_model, predict_theta
from src.analysis.uncertainty import bootstrap_statistic, format_pm, rms


def binned(df, column, bins, value_col):
    """Bootstrap RMS and mean of ``value_col`` in bins of ``column``."""
    idx = np.digitize(df[column], bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        sel = idx == b
        if sel.sum() < 8:
            continue
        vals = df[value_col][sel].to_numpy()
        scatter, s_lo, s_hi = bootstrap_statistic(vals, rms)
        bias, b_lo, b_hi = bootstrap_statistic(vals, np.mean)
        rows.append({
            "bin_centre": 0.5 * (bins[b] + bins[b + 1]),
            "bin_lo": bins[b], "bin_hi": bins[b + 1], "n": int(sel.sum()),
            "scatter": scatter, "scatter_lo": s_lo, "scatter_hi": s_hi,
            "bias": bias, "bias_lo": b_lo, "bias_hi": b_hi,
        })
    return pd.DataFrame(rows)


def figure_mass(df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    sc = axes[0].scatter(df["mass_true"] / 1e11, df["mass_pred"] / 1e11,
                         c=df["ellipticity"], cmap="viridis", s=14,
                         alpha=0.75, edgecolors="none")
    top = max(df["mass_true"].max(), df["mass_pred"].max()) / 1e11 * 1.05
    axes[0].plot([0, top], [0, top], "--", color="crimson", lw=1.2,
                 label="perfect recovery")
    axes[0].set_xlim(0, top)
    axes[0].set_ylim(0, top)
    axes[0].set_xlabel(r"True $M_E$  ($10^{11}\,M_\odot$)")
    axes[0].set_ylabel(r"Inferred $M_E$  ($10^{11}\,M_\odot$)")
    axes[0].set_title("Lens mass recovery")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=axes[0], label=r"ellipticity $e = 1 - q$")

    axes[1].hist(df["frac_mass_err"] * 100, bins=40, color="steelblue",
                 edgecolor="white")
    axes[1].axvline(0, color="crimson", ls="--", lw=1.2)
    axes[1].set_xlabel(r"Fractional mass error $(M_{\rm pred}-M_{\rm true})/M_{\rm true}$  (%)")
    axes[1].set_ylabel("Number of systems")
    axes[1].set_title(f"RMS = {rms(df['frac_mass_err']) * 100:.1f}%, "
                      f"median bias = {np.median(df['frac_mass_err']) * 100:+.1f}%")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_vs_ellipticity(table, out_path, n_total):
    """The headline: mass scatter and mass bias against ellipticity."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True)

    yerr = [(table["scatter"] - table["scatter_lo"]) * 100,
            (table["scatter_hi"] - table["scatter"]) * 100]
    axes[0].errorbar(table["bin_centre"], table["scatter"] * 100, yerr=yerr,
                     fmt="o-", lw=2, capsize=4, color="steelblue")
    axes[0].set_ylabel("RMS fractional mass error (%)")
    axes[0].set_title("Precision (statistical)")
    axes[0].set_ylim(bottom=0)

    yerr = [(table["bias"] - table["bias_lo"]) * 100,
            (table["bias_hi"] - table["bias"]) * 100]
    axes[1].errorbar(table["bin_centre"], table["bias"] * 100, yerr=yerr,
                     fmt="s-", lw=2, capsize=4, color="darkorange")
    axes[1].axhline(0, color="grey", ls="--", lw=1)
    axes[1].set_ylabel("Mean fractional mass error (%)")
    axes[1].set_title("Accuracy (systematic)")

    for ax in axes:
        ax.set_xlabel(r"Lens ellipticity $e = 1 - q$")
        ax.grid(alpha=0.3)

    for _, r in table.iterrows():
        axes[0].annotate(f"n={r['n']:.0f}", (r["bin_centre"], r["scatter"] * 100),
                         textcoords="offset points", xytext=(0, 11),
                         ha="center", fontsize=8, color="dimgrey")

    fig.suptitle(f"Inferred lens mass vs ellipticity "
                 f"({n_total} held-out simulated systems; 68% bootstrap CIs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split", default="test")
    ap.add_argument("--synthetic-redshifts", action="store_true",
                    help="draw z_lens and z_source from ranges instead of "
                         "using observed SLACS pairs")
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

    # Redshifts are an analysis-time parameter: the images do not depend on
    # them, only the angle-to-mass conversion does. Pairs are taken whole from
    # observed SLACS systems so that every lens/source geometry is one that
    # actually occurs, which puts the absolute mass scale on the same footing
    # as the published values.
    if args.synthetic_redshifts:
        df["z_lens"], df["z_source"] = assign_redshifts(df["path"])
        z_source_label = "synthetic"
    else:
        df["z_lens"], df["z_source"] = assign_redshifts_from_catalog(df["path"])
        z_source_label = "real SLACS pairs"

    # The simulator's theta_e is the SEMI-MINOR axis of the critical curve, so
    # it must be converted to the area-equivalent radius before the circular
    # mass formula is applied. Without the conversion both masses below are
    # low by a factor of q -- -10% at q = 0.9, -50% at q = 0.5.
    #
    # Note carefully WHAT this does and does not change. It does NOT change
    # frac_mass_err: the conversion multiplies theta_pred and theta_e by the
    # same 1/sqrt(q), which cancels in the ratio. What it changes is whether
    # "mass_true" is the actual projected mass of the simulated lens or merely
    # a relabelling of the input angle. Only the corrected version can be
    # compared with a published SLACS mass, or honestly called a mass at all.
    df["lens_q"] = 1.0 - df["ellipticity"]
    df["mass_true"] = einstein_mass_sie(df["theta_e"], df["lens_q"],
                                        df["z_lens"], df["z_source"])
    df["mass_pred"] = einstein_mass_sie(df["theta_pred"], df["lens_q"],
                                        df["z_lens"], df["z_source"])
    df["frac_mass_err"] = (df["mass_pred"] - df["mass_true"]) / df["mass_true"]
    df["frac_theta_err"] = (df["theta_pred"] - df["theta_e"]) / df["theta_e"]

    # Kept for the write-up: the mass you would have reported without the
    # conversion, so the size of the correction can be stated as a number
    # rather than asserted.
    df["mass_true_uncorrected"] = einstein_mass(df["theta_e"], df["z_lens"],
                                                df["z_source"])

    # ---- overall -----------------------------------------------------------
    scatter, s_lo, s_hi = bootstrap_statistic(df["frac_mass_err"], rms)
    bias, b_lo, b_hi = bootstrap_statistic(df["frac_mass_err"], np.mean)
    theta_scatter = rms(df["frac_theta_err"])

    print(f"Lens mass inferred from recovered Einstein radius")
    print(f"  {len(df)} held-out simulated systems, checkpoint epoch {ckpt.get('epoch')}")
    print(f"  true mass range   {df['mass_true'].min() / 1e11:.2f} - "
          f"{df['mass_true'].max() / 1e11:.2f} x 10^11 Msun")
    print(f"  redshifts         {z_source_label}")
    print(f"  z_lens            {df['z_lens'].min():.2f} - {df['z_lens'].max():.2f} "
          f"(median {df['z_lens'].median():.2f})")
    print(f"  z_source          {df['z_source'].min():.2f} - {df['z_source'].max():.2f} "
          f"(median {df['z_source'].median():.2f})")
    print()
    print(f"  RMS fractional mass error   {format_pm(scatter, s_lo, s_hi)} "
          f"({scatter * 100:.1f}%)")
    print(f"  mean fractional mass error  {format_pm(bias, b_lo, b_hi)} "
          f"({bias * 100:+.1f}%)")
    print(f"  RMS fractional theta error  {theta_scatter:.4f} ({theta_scatter * 100:.1f}%)")

    # ---- the dM/M = 2 dtheta/theta check ------------------------------------
    slope, expected = verify_error_amplification(
        df["theta_e"].to_numpy(), df["theta_pred"].to_numpy(),
        df["z_lens"].to_numpy(), df["z_source"].to_numpy())
    print(f"\n  error amplification  measured {slope:.3f}x, first-order prediction "
          f"{expected:.1f}x")
    print(f"  ratio of RMS errors  {scatter / theta_scatter:.3f}x")
    print("  (mass error is an amplified view of the Einstein-radius error,")
    print("   not an independent measurement -- worth stating explicitly)")

    # ---- the research question ----------------------------------------------
    e_bins = np.linspace(1.0 - config.LENS_Q_MAX, 1.0 - config.LENS_Q_MIN, 7)
    table = binned(df, "ellipticity", e_bins, "frac_mass_err")

    print(f"\nFractional mass error vs lens ellipticity:")
    print(f"  {'e range':>14}  {'n':>4}  {'RMS (%)':>9}  {'bias (%)':>10}")
    for _, r in table.iterrows():
        print(f"  {r['bin_lo']:.2f} - {r['bin_hi']:.2f}  {r['n']:4.0f}  "
              f"{r['scatter'] * 100:9.1f}  {r['bias'] * 100:+10.1f}")

    verdict = {}
    if len(table) >= 2:
        first, last = table.iloc[0], table.iloc[-1]
        sc_sep = (last["scatter_lo"] > first["scatter_hi"]
                  or first["scatter_lo"] > last["scatter_hi"])
        bi_sep = (last["bias_lo"] > first["bias_hi"]
                  or first["bias_lo"] > last["bias_hi"])
        print(f"\n  precision: {first['scatter'] * 100:.1f}% at e={first['bin_centre']:.2f} "
              f"-> {last['scatter'] * 100:.1f}% at e={last['bin_centre']:.2f} "
              f"({last['scatter'] / first['scatter']:.2f}x); "
              f"intervals {'separated' if sc_sep else 'overlap'}")
        print(f"  accuracy:  {first['bias'] * 100:+.1f}% -> {last['bias'] * 100:+.1f}%; "
              f"intervals {'separated' if bi_sep else 'overlap'}")
        print(f"\n  => ellipticity {'DOES' if sc_sep else 'does not measurably'} "
              f"degrade mass precision at this sample size")
        print(f"  => ellipticity {'DOES' if bi_sep else 'does not measurably'} "
              f"introduce a mass bias at this sample size")
        verdict = {"precision_trend_resolved": bool(sc_sep),
                   "bias_trend_resolved": bool(bi_sep),
                   "scatter_ratio": float(last["scatter"] / first["scatter"])}

    figure_mass(df, os.path.join(config.REPORT_DIR, "mass_recovery.png"))
    figure_vs_ellipticity(table, os.path.join(
        config.REPORT_DIR, "mass_error_vs_ellipticity.png"), len(df))

    report = {
        "n_systems": int(len(df)),
        "checkpoint_epoch": ckpt.get("epoch"),
        "frac_mass_rms": scatter, "frac_mass_rms_lo": s_lo, "frac_mass_rms_hi": s_hi,
        "frac_mass_bias": bias, "frac_mass_bias_lo": b_lo, "frac_mass_bias_hi": b_hi,
        "frac_theta_rms": theta_scatter,
        "amplification_measured": slope, "amplification_expected": expected,
        "vs_ellipticity": table.to_dict("records"),
        "verdict": verdict,
        "redshift_source": z_source_label,
    }
    path = os.path.join(config.REPORT_DIR, "mass_evaluation.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)

    df[["path", "theta_e", "theta_pred", "ellipticity", "lens_q",
        "z_lens", "z_source", "mass_true", "mass_true_uncorrected",
        "mass_pred", "frac_mass_err", "frac_theta_err"]].to_csv(
        os.path.join(config.REPORT_DIR, "mass_predictions.csv"), index=False)

    print(f"\nReport  -> {path}")
    print(f"Figures -> {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
