"""
Training trajectories of the controlled arms (PROTOCOL_controlled.md), from the validation
histories logged at every epoch (reports/glass/history_ctl_<arm>_s<seed>.json).

Top row: simulated-validation selection score (mean of simulated AUC against all validation
negatives and simulated TPR at 1% FPR); the only signal a simulation-only run may stop on.
Bottom row: matched AUC of the real validation lenses (training-catalogue lenses, disjoint
from every evaluation set), logged for monitoring only in the simulation-only arms.

Left: simulation-only arms (A, A20, A_cal) with the rev-4 simulation-only runs (dashed grey,
2 seeds, 35 epochs). Right: the 2x2 (A, AW, B, BnoW). Lines are the 3-seed mean; bands span
the seed minimum and maximum (3 seeds bound the variability, they do not estimate it).

The simulated-validation score of A_cal is measured on its own bank's simulations (bluer-calibrated
arcs and matching negatives) and is not comparable with the other arms' scores.

Colours are the dataviz reference palette's light steps, validated with validate_palette.py
(adjacent and all-pairs pass); each line is labelled directly as contrast relief.

    python docs/paper_rev5/scripts/fig_trajectories.py -> docs/paper_rev5/figs/trajectories.{png,pdf}
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.join("reports", "glass")
OUT = os.path.join("docs", "paper_rev5", "figs")
COL = {"A": "#2a78d6", "AW": "#eb6834", "B": "#1baf7a", "BnoW": "#eda100",
       "A20": "#e87ba4", "A_cal": "#008300", "rev4": "#7a7a75"}
LABEL = {"A": "A: sim only", "AW": "AW: + re-weighting", "B": "B: + real lenses, re-weighted",
         "BnoW": "BnoW: + real lenses", "A20": "A20: 20-epoch budget",
         "A_cal": "A_cal: colours from training lenses", "rev4": "earlier sim-only runs (2 seeds)"}
SEEDS = (1234, 7, 42)


def sel_sim(r):
    if "selection_sim" in r:
        return r["selection_sim"]
    return float(np.nanmean([r.get("auc_sim_vs_all_neg", np.nan), r.get("tpr@0.01_sim", np.nan)]))


def series(files, key):
    hs = [json.load(open(f)) for f in files if os.path.exists(f)]
    if not hs:
        return None
    n = min(len(h) for h in hs)
    y = np.array([[sel_sim(r) if key == "sel_sim" else r.get(key, np.nan) for r in h[:n]] for h in hs])
    return np.arange(1, n + 1), np.nanmean(y, 0), np.nanmin(y, 0), np.nanmax(y, 0), len(hs)


def draw(ax, arm, key, files, dashed=False):
    s = series(files, key)
    if s is None:
        return
    x, m, lo, hi, n = s
    if not dashed:
        ax.fill_between(x, lo, hi, color=COL[arm], alpha=0.15, lw=0)
    ax.plot(x, m, color=COL[arm], lw=1.8, ls="--" if dashed else "-", label=f"{LABEL[arm]} (n={n})")
    ax._end_labels = getattr(ax, "_end_labels", []) + [(x[-1] + 0.4, m[-1], arm if arm != "rev4" else "earlier")]


def place_labels(ax, min_gap=0.035, window=6):
    """Direct end labels. Labels whose lines end within `window` epochs of each other are
    spread vertically so they never overlap; others stay at their line's end."""
    gap = min_gap * np.subtract(*ax.get_ylim()[::-1])
    remaining = sorted(getattr(ax, "_end_labels", []), key=lambda t: t[0])
    while remaining:
        x0 = remaining[0][0]
        cluster = sorted([t for t in remaining if t[0] - x0 <= window], key=lambda t: t[1])
        remaining = [t for t in remaining if t not in cluster]
        y_prev = None
        for x, y, txt in cluster:
            y = y if y_prev is None else max(y, y_prev + gap)
            ax.text(x, y, txt, color="#33322f", fontsize=7.5, va="center")
            y_prev = y


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex="col")
    for row, (key, ylab) in enumerate((("sel_sim", "simulated-validation score"),
                                       ("auc_real_matched", "real-validation matched AUC"))):
        for col, arms in enumerate((("A", "A20", "A_cal"), ("A", "AW", "B", "BnoW"))):
            a = ax[row, col]
            for arm in arms:
                draw(a, arm, key, [os.path.join(H, f"history_ctl_{arm}_s{s}.json") for s in SEEDS])
            if col == 0:
                draw(a, "rev4", key, [os.path.join(H, f"history_glass_sim_s{s}.json") for s in (1234, 7)], dashed=True)
            a.grid(axis="y", color="#e6e5e0", lw=0.6)
            a.set_ylabel(ylab)
            if row == 1:
                a.set_xlabel("epoch")
            a.set_xlim(0, 44)
            place_labels(a)
    ax[0, 0].set_title("Simulation-only training", fontsize=10)
    ax[0, 1].set_title("Real positives and deflector re-weighting (2×2)", fontsize=10)
    for col in (0, 1):
        ax[1, col].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"trajectories.{ext}"), dpi=200)
    print("saved", os.path.join(OUT, "trajectories.png"))


if __name__ == "__main__":
    main()
