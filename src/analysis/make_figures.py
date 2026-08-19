"""
Publication figure set.

Regenerates every figure for the write-up in one consistent style, from the
prediction CSVs the evaluation scripts already wrote. No model is loaded, so
this is fast and can be re-run freely while tuning presentation.

    python -m src.analysis.make_figures

Design choices, and why:

**Colour is assigned by the job it does.** Ellipticity is a *magnitude*, so it
gets a sequential ramp -- ``cividis``, which is perceptually uniform and built
for colour-vision deficiency, rather than a rainbow (a rainbow implies ordering
that its hues do not carry, and turns to mud in greyscale). Where two series
share an axis they use the Okabe-Ito blue/orange pair, the standard
CVD-safe two-colour choice for scientific figures; validated against the
lightness band, chroma floor, CVD separation and contrast checks.

**Reference lines are neutral grey, never a series colour** -- a 1:1 line is
not data and should not compete with it.

**One axis per panel, never two y-scales.** Where two quantities need showing
they get adjacent panels sharing an x-axis, which keeps both readable without
implying a false correspondence between their scales.

**Grid and spines are recessive**; the marks carry the ink.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.analysis.uncertainty import bootstrap_statistic, rms

# Okabe-Ito, validated: lightness band PASS, chroma floor PASS,
# normal-vision separation dE 24.2 PASS.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
REFERENCE = "#8C8C8C"        # neutral: reference lines are not a series
SEQUENTIAL = "cividis"       # magnitude ramp, CVD-safe, greyscale-safe

INK = "#1a1a1a"
MUTED = "#5a5a5a"

# Display-only stretch ceiling, in units of sky noise. Quoted in the figure
# caption, so it is defined once here rather than duplicated as a literal.
DISPLAY_MAX_SIGMA = 28.0


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#d8d8d8",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "text.color": INK,
    })


def _save(fig, name):
    path = os.path.join(config.REPORT_DIR, "figures", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  {name}")
    return path


# ---------------------------------------------------------------------------

def display_stretch(stamp, max_sigma=None):
    """
    Harder asinh stretch, for human eyes only.

    The network sees ``transforms.asinh_stretch`` with max_sigma = 60, which
    keeps a bright galaxy core well inside the range. That is right for
    training and wrong for a printed figure: a compact galaxy then renders as a
    few bright pixels on black and the extended structure -- the part a reader
    needs to see -- disappears. Saturating the core at DISPLAY_MAX_SIGMA brings
    the wings up. Purely presentational; no analysis uses this.
    """
    from src.config import STRETCH_SOFTENING

    max_sigma = DISPLAY_MAX_SIGMA if max_sigma is None else max_sigma
    x = np.asarray(stamp, dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])
    sky = np.median(flat, axis=0)
    sigma = np.maximum(1.4826 * np.median(np.abs(flat - sky), axis=0), 1e-9)

    z = (x - sky) / sigma
    out = np.arcsinh(z / STRETCH_SOFTENING) / np.arcsinh(max_sigma / STRETCH_SOFTENING)
    return np.clip(out, 0, 1)



def fig_examples():
    """Figure 1 -- what the network is shown."""
    from src.dataset.stamps import load_stamp
    from src.dataset.transforms import center_crop

    man = pd.read_csv(config.MANIFEST_PATH)
    sims = man[(man.source == "sim") & (man.split == "test")]

    # Span the theta_E range rather than taking the four largest, which are all
    # within 0.01" of each other and say nothing about the range covered. Pair
    # each simulated lens with the companion negative built on the *same*
    # parent galaxy, so the two rows differ only in lensing morphology -- which
    # is the whole point of the matched-pair design.
    comps = man[man.source == "companion"].set_index("parent")
    chosen = []
    for q in (0.05, 0.35, 0.65, 0.95):
        cand = sims.iloc[(sims.theta_e - sims.theta_e.quantile(q)).abs().argsort()]
        for _, row in cand.iterrows():
            if row.parent in comps.index and row.parent not in [c.parent for c in chosen]:
                chosen.append(row)
                break

    # Pick clean SLACS stamps. Sorting by central_sigma alone selects the
    # *brightest* central source, which preferentially picks stamps
    # contaminated by a saturated star -- the artifact check rejects those.
    # Then take mid-range brightness rather than the extremes, so the panel
    # shows typical systems.
    from src.analysis.search import artifact_flags

    slacs = pd.read_csv(os.path.join(config.LENS_CUTOUT_DIR, "index.csv"))
    slacs = slacs[slacs.name.str.startswith("A_")].copy()
    slacs["clean"] = [not artifact_flags(p)["rejected"] for p in slacs.path]
    clean = slacs[slacs["clean"]].sort_values("central_sigma")
    if len(clean) >= 4:
        lo = int(len(clean) * 0.55)
        slacs = clean.iloc[lo:lo + 4]
    else:
        slacs = slacs.head(4)

    rows = [
        ("Simulated lens",
         [c.path for c in chosen],
         [rf'$\theta_E$={c.theta_e:.2f}", $e$={c.ellipticity:.2f}' for c in chosen]),
        ("Same galaxy,\nunlensed companion",
         [comps.loc[c.parent, "path"] for c in chosen],
         ["matched negative"] * len(chosen)),
        ("Real SLACS lens",
         slacs.path.tolist(),
         [n.replace("A_", "") for n in slacs.name]),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(7.6, 6.2))
    for r, (label, paths, captions) in enumerate(rows):
        for c in range(4):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#c8c8c8")
            if c < len(paths):
                ax.imshow(display_stretch(center_crop(load_stamp(paths[c]))),
                          origin="lower")
                ax.text(0.04, 0.95, captions[c], transform=ax.transAxes,
                        fontsize=7, color="white", va="top")
        axes[r, 0].set_ylabel(label, fontsize=9, color=INK)

    fov = config.IMAGE_SIZE * config.PIXEL_SCALE
    fig.suptitle(
        "Training examples and real lenses, identically processed\n"
        f"{config.IMAGE_SIZE} px = {fov:.1f}" + r"$^{\prime\prime}$"
        f" · display stretch saturates at {DISPLAY_MAX_SIGMA:.0f}" + r"$\sigma$",
        fontsize=10)
    fig.tight_layout()
    return _save(fig, "fig1_examples.png")


def fig_theta_recovery():
    """Figure 2 -- Einstein radius recovery."""
    d = pd.read_csv(os.path.join(config.REPORT_DIR, "theta_predictions.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    ax = axes[0]
    # Limits must contain every point. The regression head is an unbounded
    # linear layer, so a prediction can sit slightly outside the sampled
    # theta_E range -- padding to the config range alone silently clipped one.
    span = [min(config.THETA_E_MIN, d.theta_pred.min(), d.theta_e.min()),
            max(config.THETA_E_MAX, d.theta_pred.max(), d.theta_e.max())]
    pad = 0.05 * (span[1] - span[0])
    lims = [span[0] - pad, span[1] + pad]
    ax.plot(lims, lims, ls="--", lw=1.2, color=REFERENCE, zorder=1,
            label="perfect recovery")
    sc = ax.scatter(d.theta_e, d.theta_pred, c=d.ellipticity, cmap=SEQUENTIAL,
                    s=13, alpha=0.85, edgecolors="none", zorder=2)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel(r"True $\theta_E$  (arcsec)")
    ax.set_ylabel(r"Predicted $\theta_E$  (arcsec)")
    ax.set_title("(a)  Einstein radius recovery", loc="left")
    ax.legend(loc="upper left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"lens ellipticity $e = 1 - q$", fontsize=9)
    cb.outline.set_visible(False)

    ax = axes[1]
    resid = d.theta_pred - d.theta_e
    ax.hist(resid, bins=36, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(0, ls="--", lw=1.2, color=REFERENCE)
    ax.set_xlabel(r"Residual  $\theta_E^{\rm pred} - \theta_E^{\rm true}$  (arcsec)")
    ax.set_ylabel("Number of systems")
    ax.set_title(f"(b)  RMSE {rms(resid):.3f}\", bias {resid.mean():+.3f}\"",
                 loc="left")

    fig.tight_layout()
    return _save(fig, "fig2_theta_recovery.png")


def fig_mass_vs_ellipticity():
    """Figure 3 -- the result."""
    rep = json.load(open(os.path.join(config.REPORT_DIR, "mass_evaluation.json")))
    t = pd.DataFrame(rep["vs_ellipticity"])

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharex=True)

    ax = axes[0]
    ax.errorbar(t.bin_centre, t.scatter * 100,
                yerr=[(t.scatter - t.scatter_lo) * 100,
                      (t.scatter_hi - t.scatter) * 100],
                fmt="o-", color=BLUE, capsize=3.5, elinewidth=1.1, markersize=7)
    ax.set_ylabel("RMS fractional mass error  (%)")
    ax.set_title("(a)  Precision — statistical", loc="left")
    ax.set_ylim(bottom=0)
    for _, r in t.iterrows():
        ax.annotate(f"{r.n:.0f}", (r.bin_centre, r.scatter * 100),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=7.5, color=MUTED)

    ax = axes[1]
    ax.axhline(0, ls="--", lw=1.2, color=REFERENCE, zorder=1)
    ax.errorbar(t.bin_centre, t.bias * 100,
                yerr=[(t.bias - t.bias_lo) * 100, (t.bias_hi - t.bias) * 100],
                fmt="s-", color=ORANGE, capsize=3.5, elinewidth=1.1,
                markersize=7, zorder=2)
    ax.set_ylabel("Mean fractional mass error  (%)")
    ax.set_title("(b)  Accuracy — systematic", loc="left")

    for ax in axes:
        ax.set_xlabel(r"Lens ellipticity  $e = 1 - q$")

    fig.suptitle(f"Inferred lens mass against ellipticity  "
                 f"({rep['n_systems']} held-out simulated systems, "
                 f"68% bootstrap intervals)", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig3_mass_vs_ellipticity.png")


def fig_calibration():
    """Figure 4 -- are the quoted uncertainties honest?"""
    d = pd.read_csv(os.path.join(config.REPORT_DIR, "theta_predictions.csv"))
    z = ((d.theta_pred - d.theta_e) / d.theta_sigma).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    ax = axes[0]
    ax.hist(z, bins=36, density=True, color=BLUE, edgecolor="white",
            linewidth=0.6, label="observed")
    grid = np.linspace(-4, 4, 200)
    ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi),
            color=REFERENCE, ls="--", label="unit Gaussian")
    ax.set_xlim(-4, 4)
    ax.set_xlabel(r"Standardised residual  $z = (\theta^{\rm pred}-\theta^{\rm true})/\sigma$")
    ax.set_ylabel("Density")
    ax.set_title(f"(a)  std(z) = {z.std():.3f}   (1.000 = calibrated)", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    nominal = np.linspace(0.05, 0.99, 40)
    # Fraction of systems inside the interval the model claims at each level.
    from scipy.stats import norm
    observed = [np.mean(np.abs(z) <= norm.ppf(0.5 + p / 2)) for p in nominal]
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color=REFERENCE,
            label="perfect calibration")
    ax.plot(nominal, observed, color=ORANGE, label="observed coverage")
    for p, style in ((0.683, "1$\\sigma$"), (0.954, "2$\\sigma$")):
        obs = np.mean(np.abs(z) <= norm.ppf(0.5 + p / 2))
        ax.plot([p], [obs], "o", color=ORANGE, markersize=8)
        ax.annotate(f"{style}: {obs:.1%}", (p, obs), textcoords="offset points",
                    xytext=(-6, 10), ha="right", fontsize=8, color=MUTED)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Nominal confidence level")
    ax.set_ylabel("Observed fraction inside interval")
    ax.set_title("(b)  Coverage", loc="left")
    ax.legend(loc="lower right")

    fig.suptitle("Calibration of the predicted Einstein-radius uncertainty",
                 fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "fig4_calibration.png")


def fig_literature():
    """Figure 5 -- verification against published measurements."""
    from src.analysis.verify_literature import theta_e_from_dispersion
    from src.dataset.catalogs import fetch_slacs

    cat = fetch_slacs()
    cat = cat[cat.grade == "A"].dropna(subset=["theta_e", "sigma_v", "z_lens", "z_src"])
    cat = cat.assign(theta_sis=theta_e_from_dispersion(
        cat.sigma_v, cat.z_lens, cat.z_src))

    net_path = os.path.join(config.REPORT_DIR, "literature_comparison.csv")
    net = pd.read_csv(net_path) if os.path.exists(net_path) else None

    n_panels = 2 if net is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4.9 * n_panels, 4.6))
    axes = np.atleast_1d(axes)

    ax = axes[0]
    lims = [0, max(cat.theta_e.max(), cat.theta_sis.max()) * 1.12]
    ax.plot(lims, lims, ls="--", lw=1.2, color=REFERENCE, label="1:1")
    ax.scatter(cat.theta_sis, cat.theta_e, s=26, color=BLUE, alpha=0.85,
               edgecolors="none")
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
    ax.set_xlabel(r"$\theta_E$ from published $\sigma_v$  (arcsec)")
    ax.set_ylabel(r"Published $\theta_E$ from lens modelling  (arcsec)")
    ratio, lo, hi = bootstrap_statistic((cat.theta_e / cat.theta_sis).to_numpy(),
                                        np.median)
    ax.set_title(f"(a)  Physics vs literature\n"
                 f"n={len(cat)}, median ratio {ratio:.3f}", loc="left")
    ax.legend(loc="upper left")

    if net is not None:
        ax = axes[1]
        lims = [0, max(net.theta_e.max(), net.theta_pred.max()) * 1.12]
        ax.plot(lims, lims, ls="--", lw=1.2, color=REFERENCE, label="1:1")
        ax.errorbar(net.theta_e, net.theta_pred, yerr=net.theta_sigma,
                    fmt="o", markersize=5, color=ORANGE, alpha=0.85,
                    ecolor="#cfcfcf", elinewidth=0.9, capsize=0)
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        ax.set_xlabel(r"Published $\theta_E$  (arcsec)")
        ax.set_ylabel(r"CNN-predicted $\theta_E$  (arcsec)")
        r = np.corrcoef(net.theta_pred, net.theta_e)[0, 1]
        ax.set_title(f"(b)  Network vs literature\n"
                     f"n={len(net)}, r = {r:+.3f}", loc="left")
        ax.legend(loc="upper left")

    fig.tight_layout()
    return _save(fig, "fig5_literature.png")


def main():
    apply_style()
    print(f"Writing figures to {os.path.join(config.REPORT_DIR, 'figures')}")
    for fn in (fig_examples, fig_theta_recovery, fig_mass_vs_ellipticity,
               fig_calibration, fig_literature):
        try:
            fn()
        except Exception as exc:
            print(f"  {fn.__name__} FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
