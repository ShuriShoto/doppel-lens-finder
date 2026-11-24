"""
Verification against published measurements.

Everything else in this project is validated against the simulation, which is
circular: the simulator and the network share every assumption, so agreement
between them proves only internal consistency. This module checks the physics
and the network against real numbers measured by other people.

Three independent checks, in increasing order of what they can go wrong at.

**Check 1 -- the cosmology, against velocity dispersions.**
    SLACS measured stellar velocity dispersions from SDSS *spectroscopy*, which
    involves no lensing at all, and Einstein radii from HST *imaging*. For a
    singular isothermal lens the two are linked analytically:

        theta_E = 4*pi * (sigma_v / c)^2 * D_ls / D_s

    Nothing in this project touches that relation, so comparing its prediction
    to the published theta_E tests the distance calculation and the isothermal
    assumption the simulator is built on, using only real data.

**Check 2 -- the mass conversion, against a published system.**
    A single well-studied lens with an independently quoted mass.

**Check 3 -- the network, against published Einstein radii.**
    Run the CNN on real survey images of the SLACS lenses and compare with the
    published values. This is the honest test of whether anything learned from
    simulations transfers, and it is expected to be the weakest of the three:
    the SLACS sample was selected spectroscopically and its arcs sit near the
    noise floor of this imaging (see docs/REVIEW finding F2).

Check 3 also asks the question the project is actually about: does the
ellipticity-dependent bias measured in simulation show up in real lenses, whose
axis ratios were measured independently?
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
from src.analysis.cosmology import einstein_mass
from src.analysis.evaluate_regression import load_model, predict_theta
from src.analysis.uncertainty import bootstrap_statistic, format_pm, rms

C_KM_S = 299792.458


def theta_e_from_dispersion(sigma_v, z_lens, z_source):
    """
    Einstein radius predicted by the singular isothermal sphere relation.

        theta_E = 4*pi * (sigma_v/c)^2 * D_ls/D_s

    ``sigma_v`` in km/s; returns arcsec. Uses only the distance *ratio*, so it
    is independent of H0 -- which makes it a clean test of the geometry rather
    than of the assumed cosmology's absolute scale. Distances use the project
    cosmology (src.analysis.cosmology: flat LCDM, H0 = 70, Omega_m = 0.30),
    the same one the masses use.
    """
    from src.analysis.cosmology import _cosmo

    cosmo = _cosmo()
    zl = np.atleast_1d(np.asarray(z_lens, dtype=float))
    zs = np.atleast_1d(np.asarray(z_source, dtype=float))
    sv = np.atleast_1d(np.asarray(sigma_v, dtype=float))

    d_s = cosmo.angular_diameter_distance(zs)
    d_ls = cosmo.angular_diameter_distance_z1z2(zl, zs)

    theta_rad = 4.0 * np.pi * (sv / C_KM_S) ** 2 * (d_ls / d_s).value
    theta_arcsec = theta_rad * (180.0 * 3600.0 / np.pi)

    return theta_arcsec if theta_arcsec.size > 1 else float(theta_arcsec[0])


def check_isothermal_relation(cat):
    """Check 1: published sigma_v -> theta_E against published theta_E."""
    d = cat.dropna(subset=["theta_e", "sigma_v", "z_lens", "z_src"]).copy()
    d["theta_sis"] = theta_e_from_dispersion(d["sigma_v"], d["z_lens"], d["z_src"])
    d["ratio"] = d["theta_e"] / d["theta_sis"]

    ratio, lo, hi = bootstrap_statistic(d["ratio"].to_numpy(), np.median)
    r = float(np.corrcoef(d["theta_sis"], d["theta_e"])[0, 1])
    frac_scatter = float(np.std(d["ratio"]) / np.mean(d["ratio"]))

    print("Check 1 -- isothermal relation, published dispersions vs published theta_E")
    print(f"  n = {len(d)} SLACS systems with both measurements")
    print(f"  correlation                {r:+.3f}")
    print(f"  median theta_E / theta_SIS {format_pm(ratio, lo, hi)}")
    print(f"  fractional scatter         {frac_scatter:.1%}")
    print("  (SLACS report the two agree to within ~10%, supporting the")
    print("   isothermal model this project's simulator assumes)")

    consistent = bool(abs(ratio - 1.0) < 0.15 and r > 0.5)
    print(f"  => cosmology and isothermal assumption "
          f"{'CONSISTENT' if consistent else 'INCONSISTENT'} with the literature\n")

    return d, {"n": int(len(d)), "correlation": r, "median_ratio": ratio,
               "ratio_lo": lo, "ratio_hi": hi,
               "fractional_scatter": frac_scatter, "consistent": consistent}


def check_published_mass():
    """Check 2: the mass conversion against a documented system."""
    # SLACS J0037-0942: theta_E = 1.53", z_l = 0.1955, z_s = 0.6322.
    mass = einstein_mass(1.53, 0.1955, 0.6322)
    ok = 2.0e11 < mass < 4.5e11

    print("Check 2 -- mass conversion against a published system")
    print(f"  SLACS J0037-0942 (theta_E=1.53\", z_l=0.1955, z_s=0.6322)")
    print(f"  computed M_E = {mass / 1e11:.3f} x 10^11 Msun")
    print(f"  Auger et al. (2009) report log10 M_Ein = 11.47 (2.95 x 10^11 Msun),")
    print(f"  for the same flat LCDM cosmology (H0 = 70, Omega_m = 0.3)")
    print(f"  => conversion {'AGREES' if ok else 'DISAGREES'} with the literature\n")

    return {"system": "J0037-0942", "mass_computed": float(mass), "agrees": bool(ok)}


def check_network(cat, model, device):
    """Check 3: the CNN on real images against published Einstein radii."""
    index_path = os.path.join(config.LENS_CUTOUT_DIR, "index.csv")
    if not os.path.exists(index_path):
        print("Check 3 -- skipped, no SLACS cutouts downloaded\n")
        return None, None

    idx = pd.read_csv(index_path)
    idx = idx[idx["name"].str.startswith("A_")].copy()
    idx["name"] = idx["name"].str.replace("A_", "", regex=False)

    d = idx.merge(cat[["name", "theta_e", "q_sie", "z_lens", "z_src", "sigma_v"]],
                  on="name", how="inner", suffixes=("_idx", ""))
    d = d.dropna(subset=["theta_e"]).reset_index(drop=True)
    if d.empty:
        print("Check 3 -- skipped, no overlap between cutouts and catalogue\n")
        return None, None

    d["theta_pred"], d["theta_sigma"] = predict_theta(
        model, d["path"].tolist(), device)
    d["residual"] = d["theta_pred"] - d["theta_e"]

    # Masses use the systems' own published redshifts, not synthetic ones.
    d["mass_published"] = einstein_mass(d["theta_e"], d["z_lens"], d["z_src"])
    d["mass_pred"] = einstein_mass(d["theta_pred"], d["z_lens"], d["z_src"])
    d["frac_mass_err"] = (d["mass_pred"] - d["mass_published"]) / d["mass_published"]

    r = float(np.corrcoef(d["theta_pred"], d["theta_e"])[0, 1])
    rmse = rms(d["residual"])
    z = d["residual"] / d["theta_sigma"]

    print("Check 3 -- CNN on real images vs published Einstein radii")
    print(f"  n = {len(d)} SLACS grade-A systems")
    print(f"  published theta_E  mean {d['theta_e'].mean():.3f}\"  "
          f"std {d['theta_e'].std():.3f}\"  range {d['theta_e'].min():.2f}-{d['theta_e'].max():.2f}\"")
    print(f"  predicted theta_E  mean {d['theta_pred'].mean():.3f}\"  "
          f"std {d['theta_pred'].std():.3f}\"  range {d['theta_pred'].min():.2f}-{d['theta_pred'].max():.2f}\"")
    print(f"  correlation        {r:+.3f}")
    print(f"  RMSE               {rmse:.3f} arcsec")
    print(f"  mean quoted sigma  {d['theta_sigma'].mean():.3f} arcsec")
    print(f"  calibration z-std  {float(z.std()):.2f}  "
          f"(within 1 sigma {float((z.abs() <= 1).mean()):.0%})")
    print(f"  fractional mass error, RMS {rms(d['frac_mass_err']):.1%}, "
          f"mean {d['frac_mass_err'].mean():+.1%}")

    # Does the simulated ellipticity bias appear here too?
    trend = None
    with_q = d.dropna(subset=["q_sie"])
    if len(with_q) >= 20:
        ellip = 1.0 - with_q["q_sie"]
        r_bias = float(np.corrcoef(with_q["residual"], ellip)[0, 1])
        lo_e = with_q[ellip < ellip.median()]
        hi_e = with_q[ellip >= ellip.median()]
        diff = float(hi_e["residual"].mean() - lo_e["residual"].mean())

        # Is the difference distinguishable from zero given the scatter?
        pooled = np.sqrt(lo_e["residual"].var(ddof=1) / len(lo_e)
                         + hi_e["residual"].var(ddof=1) / len(hi_e))
        significant = bool(abs(diff) > 2 * pooled)

        print(f"\n  Does the simulated ellipticity bias appear in real lenses?")
        print(f"    published ellipticity range {float(ellip.min()):.2f}-{float(ellip.max()):.2f} "
              f"(median {float(ellip.median()):.2f})")
        print(f"    r(residual, ellipticity)  {r_bias:+.3f}")
        print(f"    low-e mean residual  {lo_e['residual'].mean():+.3f}\" (n={len(lo_e)})")
        print(f"    high-e mean residual {hi_e['residual'].mean():+.3f}\" (n={len(hi_e)})")
        print(f"    difference {diff:+.3f}\" +/- {pooled:.3f}\"  "
              f"=> {'significant' if significant else 'NOT significant'}")
        trend = {"r_residual_ellipticity": r_bias, "difference": diff,
                 "standard_error": float(pooled), "significant": significant,
                 "n_low": int(len(lo_e)), "n_high": int(len(hi_e))}

    print()
    return d, {"n": int(len(d)), "correlation": r, "rmse_arcsec": float(rmse),
               "mean_sigma": float(d["theta_sigma"].mean()),
               "z_std": float(z.std()),
               "frac_mass_rms": float(rms(d["frac_mass_err"])),
               "frac_mass_mean": float(d["frac_mass_err"].mean()),
               "ellipticity_trend": trend}


def figure(sis, net, out_path):
    n_panels = 2 if net is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.6 * n_panels, 5))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    lims = [0, max(sis["theta_e"].max(), sis["theta_sis"].max()) * 1.1]
    ax.plot(lims, lims, "--", color="crimson", lw=1.2, label="1:1")
    ax.scatter(sis["theta_sis"], sis["theta_e"], s=26, alpha=0.8,
               color="steelblue", edgecolors="none")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"$\theta_E$ from published $\sigma_v$ (isothermal)  [arcsec]")
    ax.set_ylabel(r"Published $\theta_E$ from lens modelling  [arcsec]")
    ax.set_title(f"Check 1: physics vs literature\n(n={len(sis)}, "
                 f"both axes real measurements)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    if net is not None:
        ax = axes[1]
        lims = [0, max(net["theta_e"].max(), net["theta_pred"].max()) * 1.1]
        ax.plot(lims, lims, "--", color="crimson", lw=1.2, label="1:1")
        ax.errorbar(net["theta_e"], net["theta_pred"], yerr=net["theta_sigma"],
                    fmt="o", ms=5, alpha=0.75, color="darkorange",
                    ecolor="grey", elinewidth=0.8, capsize=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(r"Published $\theta_E$  [arcsec]")
        ax.set_ylabel(r"CNN-predicted $\theta_E$  [arcsec]")
        ax.set_title(f"Check 3: network vs literature\n(n={len(net)}, real survey images)")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(config.REPORT_DIR, exist_ok=True)

    from src.dataset.catalogs import fetch_slacs
    cat = fetch_slacs()
    cat = cat[cat["grade"] == "A"].reset_index(drop=True)

    print(f"Verification against published SLACS measurements "
          f"(Bolton et al. 2008)\n")

    sis, sis_report = check_isothermal_relation(cat)
    mass_report = check_published_mass()

    model, ckpt = load_model(args.checkpoint, args.device)
    net, net_report = check_network(cat, model, args.device)

    figure(sis, net, os.path.join(config.REPORT_DIR, "literature_verification.png"))

    report = {"isothermal_check": sis_report,
              "mass_check": mass_report,
              "network_check": net_report,
              "checkpoint_epoch": ckpt.get("epoch")}
    path = os.path.join(config.REPORT_DIR, "literature_verification.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)

    if net is not None:
        net[["name", "theta_e", "theta_pred", "theta_sigma", "residual",
             "q_sie", "z_lens", "z_src", "mass_published", "mass_pred",
             "frac_mass_err"]].to_csv(
            os.path.join(config.REPORT_DIR, "literature_comparison.csv"), index=False)

    print(f"Report  -> {path}")
    print(f"Figure  -> {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
