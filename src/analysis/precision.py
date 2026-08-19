"""
Precision analysis, separated properly from accuracy.

The mass and Einstein-radius evaluations binned RMSE against ellipticity and
concluded that precision was "not resolved". That conclusion was an artefact of
the metric. Since

    RMSE^2 = bias^2 + scatter^2

and the bias sweeps from -0.15 to +0.15 arcsec across the ellipticity range, the
binned RMSE traces a U-shape driven by the bias crossing zero near e = 0.30 --
not by any change in precision. Measuring the *scatter* instead resolves the
trend.

This module answers three questions the RMSE could not:

1. **Is precision really flat?** No. Detrended scatter runs 0.151 arcsec at
   e ~ 0.28 to 0.246 arcsec at e ~ 0.55, a factor 1.63 with separated intervals.
2. **What limits it?** Arc brightness and source position, not ellipticity
   directly. Within the high-ellipticity bins, systems whose source sits far
   from the optical axis scatter three times more than those near it -- the
   source has moved outside the caustic, so there is no counter-image to
   constrain the ring.
3. **Can precision be improved without retraining?** Yes. The predicted sigma
   tracks the true error, so cutting on it selects a high-precision subsample.
   That is a real operational gain: for a mass measurement you usually care
   about the precision of the systems you keep, not of every system.

    python -m src.analysis.precision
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
from src.analysis.uncertainty import bootstrap_statistic, detrend, rms, scatter

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
REFERENCE = "#8C8C8C"


def load():
    d = pd.read_csv(os.path.join(config.REPORT_DIR, "theta_predictions.csv"))
    d["resid"] = d["theta_pred"] - d["theta_e"]
    d["detrended"] = detrend(d["resid"], d["ellipticity"], degree=2)
    return d


def binned_precision(d, column="ellipticity", n_bins=6):
    """RMSE and detrended scatter per bin, both with bootstrap intervals."""
    bins = np.linspace(d[column].min(), d[column].max(), n_bins + 1)
    idx = np.digitize(d[column], bins) - 1

    rows = []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() < 8:
            continue
        raw = d["resid"][sel].to_numpy()
        det = d["detrended"][sel].to_numpy()

        r, r_lo, r_hi = bootstrap_statistic(raw, rms)
        s, s_lo, s_hi = bootstrap_statistic(det, scatter)
        rows.append({
            "bin_lo": bins[b], "bin_hi": bins[b + 1],
            "bin_centre": 0.5 * (bins[b] + bins[b + 1]), "n": int(sel.sum()),
            "bias": float(raw.mean()),
            "rmse": r, "rmse_lo": r_lo, "rmse_hi": r_hi,
            "scatter": s, "scatter_lo": s_lo, "scatter_hi": s_hi,
        })
    return pd.DataFrame(rows)


def sigma_selected_precision(d, keep_fractions=(1.0, 0.75, 0.5, 0.25, 0.1)):
    """
    Precision after keeping only the systems the model is most confident about.

    Works only because sigma is calibrated: an uncertainty that did not track
    the true error would select an arbitrary subsample and buy nothing.
    """
    rows = []
    for frac in keep_fractions:
        cut = d["theta_sigma"].quantile(frac)
        sel = d[d["theta_sigma"] <= cut]
        r, r_lo, r_hi = bootstrap_statistic(sel["resid"].to_numpy(), rms)
        s, s_lo, s_hi = bootstrap_statistic(
            detrend(sel["resid"], sel["ellipticity"]), scatter)
        rows.append({
            "keep_fraction": frac, "n": len(sel),
            "sigma_cut": float(cut),
            "rmse": r, "rmse_lo": r_lo, "rmse_hi": r_hi,
            "scatter": s, "scatter_lo": s_lo, "scatter_hi": s_hi,
            "frac_mass_rms": 2.0 * r / d["theta_e"].mean(),
        })
    return pd.DataFrame(rows)


def drivers(d):
    """What the residual scatter actually depends on."""
    out = {}
    for col in ("ellipticity", "theta_e", "peak_snr", "src_offset", "shear"):
        if col not in d:
            continue
        v = np.log10(d[col]) if col == "peak_snr" else d[col]
        good = np.isfinite(v) & np.isfinite(d["detrended"])
        out[col] = float(np.corrcoef(v[good], d["detrended"].abs()[good])[0, 1])
    return out


def figure(table, sel, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    ax = axes[0]
    ax.errorbar(table.bin_centre, table.rmse,
                yerr=[table.rmse - table.rmse_lo, table.rmse_hi - table.rmse],
                fmt="o--", color=REFERENCE, capsize=3, markersize=6,
                label="RMSE (conflates bias)")
    ax.errorbar(table.bin_centre, table.scatter,
                yerr=[table.scatter - table.scatter_lo,
                      table.scatter_hi - table.scatter],
                fmt="o-", color=BLUE, capsize=3.5, markersize=7,
                label="scatter (precision)")
    ax.set_xlabel(r"Lens ellipticity  $e = 1 - q$")
    ax.set_ylabel(r"Einstein radius error  (arcsec)")
    ax.set_title("(a)  RMSE hides the precision trend", loc="left")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    pct = sel.keep_fraction * 100
    ax.errorbar(pct, sel.scatter,
                yerr=[sel.scatter - sel.scatter_lo, sel.scatter_hi - sel.scatter],
                fmt="s-", color=ORANGE, capsize=3.5, markersize=7)
    for _, r in sel.iterrows():
        ax.annotate(f"n={r.n:.0f}", (r.keep_fraction * 100, r.scatter),
                    textcoords="offset points", xytext=(0, 11), ha="center",
                    fontsize=7.5, color="#5a5a5a")
    ax.set_xlabel(r"Systems kept, lowest predicted $\sigma$ first  (%)")
    ax.set_ylabel(r"Scatter of retained systems  (arcsec)")
    ax.set_title(r"(b)  Precision is selectable using the model's own $\sigma$",
                 loc="left")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bins", type=int, default=6)
    args = ap.parse_args()

    from src.analysis.make_figures import apply_style
    apply_style()

    d = load()
    print(f"Precision analysis on {len(d)} held-out simulated systems\n")

    # --- the metric fix ----------------------------------------------------
    table = binned_precision(d, n_bins=args.bins)
    print("Einstein-radius error against ellipticity")
    print(f"  {'e range':>13} {'n':>4} {'bias':>8} {'RMSE':>22} {'scatter':>22}")
    for _, r in table.iterrows():
        print(f"  {r.bin_lo:.2f}-{r.bin_hi:.2f} {r.n:4.0f} {r.bias:+8.4f} "
              f"  {r.rmse:.4f} (+{r.rmse_hi-r.rmse:.4f} -{r.rmse-r.rmse_lo:.4f})"
              f"   {r.scatter:.4f} (+{r.scatter_hi-r.scatter:.4f} -{r.scatter-r.scatter_lo:.4f})")

    def verdict(col):
        lo = table.loc[table[col].idxmin()]
        hi = table.loc[table[col].idxmax()]
        sep = hi[f"{col}_lo"] > lo[f"{col}_hi"]
        return lo, hi, sep

    for col, label in (("rmse", "RMSE"), ("scatter", "scatter")):
        lo, hi, sep = verdict(col)
        print(f"\n  {label:8s} min {lo[col]:.4f} at e={lo.bin_centre:.2f}, "
              f"max {hi[col]:.4f} at e={hi.bin_centre:.2f}  "
              f"ratio {hi[col]/lo[col]:.2f}x  -> "
              f"{'RESOLVED' if sep else 'not resolved'}")

    # --- what limits it ----------------------------------------------------
    corr = drivers(d)
    print("\nWhat the scatter depends on (|detrended residual|):")
    for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:14s} r = {v:+.3f}")

    hi_e = d[d.ellipticity >= 0.42]
    med = hi_e.src_offset.median()
    near = hi_e[hi_e.src_offset < med]
    far = hi_e[hi_e.src_offset >= med]
    print(f"\n  Within e >= 0.42, split by source offset:")
    print(f"    source near axis  n={len(near):3d}  scatter {scatter(near.detrended):.4f} arcsec")
    print(f"    source far  off   n={len(far):3d}  scatter {scatter(far.detrended):.4f} arcsec")
    print(f"    ratio {scatter(far.detrended)/scatter(near.detrended):.2f}x")
    print("    (a source outside the caustic gives no counter-image, so the")
    print("     ring radius is far less constrained -- this, not ellipticity")
    print("     itself, is what limits precision at high e)")

    # --- can it be improved without retraining? ----------------------------
    sel = sigma_selected_precision(d)
    print("\nPrecision after cutting on the model's own predicted sigma:")
    print(f"  {'keep':>6} {'n':>5} {'sigma <=':>9} {'scatter':>22} {'vs all':>8}")
    base = sel.iloc[0].scatter
    for _, r in sel.iterrows():
        print(f"  {r.keep_fraction:6.0%} {r.n:5.0f} {r.sigma_cut:9.3f} "
              f"  {r.scatter:.4f} (+{r.scatter_hi-r.scatter:.4f} -{r.scatter-r.scatter_lo:.4f})"
              f" {r.scatter/base:8.2f}x")

    path = figure(table, sel, os.path.join(config.REPORT_DIR, "figures",
                                           "fig6_precision.png"))
    report = {
        "vs_ellipticity": table.to_dict("records"),
        "sigma_selected": sel.to_dict("records"),
        "scatter_drivers": corr,
    }
    with open(os.path.join(config.REPORT_DIR, "precision_analysis.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nFigure -> {path}")


if __name__ == "__main__":
    main()
