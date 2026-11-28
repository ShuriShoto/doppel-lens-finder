"""Headline figure: matched AUC of model S, the deflector-only model and Doppel (v2.3)
for each real-lens sample, with 95 per cent bootstrap intervals.

Reads only stored outputs (no model is run):
    reports/paper_rev5/headline_ci95.json          (model S and Doppel)
    reports/paper_rev5/deflector_only_matched.json (deflector-only model and Doppel)
Writes docs/paper_rev5/source/figs/fig_headline_baseline.png

    python docs/paper_rev5/scripts/fig_headline_baseline.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = json.load(open(os.path.join("reports", "paper_rev5", "headline_ci95.json")))
D = json.load(open(os.path.join("reports", "paper_rev5", "deflector_only_matched.json")))

SAMPLES = [("huang", "Huang+21 candidates (407)"), ("slacs_a", "SLACS grade A (68)"),
           ("castles", "CASTLES quasars (12)"), ("bells", "BELLS (24, independent)")]
BLUE, ORANGE, GREEN, INK = "#2b78d8", "#ec6a35", "#12a66a", "#333333"

fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.5), sharey=True, facecolor="#fdfdfb")
for ax, (key, title) in zip(axes, SAMPLES):
    series = [
        ("model S", H[key]["v1_auc_matched"], H[key]["v1_auc_matched_ci95"], ORANGE, "o"),
        ("deflector only", D[key]["deflector_only_auc_matched"], D[key]["deflector_only_auc_matched_ci95"], GREEN, "D"),
        ("Doppel", D[key]["v2_auc_matched"], D[key]["v2_auc_matched_ci95"], BLUE, "s"),
    ]
    ax.set_facecolor("#fdfdfb")
    ax.axhline(0.5, color=INK, lw=0.9, ls=":", zorder=1)
    base = series[1][1]
    ax.axhline(base, color=GREEN, lw=1.3, ls="--", alpha=0.85, zorder=1)
    for x, (name, v, ci, col, mk) in enumerate(series):
        ax.errorbar([x], [v], yerr=[[v - ci[0]], [ci[1] - v]], fmt=mk, color=col, ecolor=col,
                    ms=7.5, lw=1.8, capsize=4, zorder=3)
        dy = 0.035 if name != "model S" else -0.035
        va = "bottom" if name != "model S" else "top"
        ax.text(x, (ci[1] + 0.012) if va == "bottom" else (ci[0] - 0.012), f"{v:.2f}", ha="center", va=va,
                fontsize=9, color=col, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["model S", "deflector\nonly", "Doppel"], fontsize=9)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0.2, 1.02)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#e4e4e0", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("matched ROC AUC (95% interval)", fontsize=9.5)
fig.text(0.5, 0.005, "Dashed line: the deflector-only model, the reference for a matched AUC.  Dotted line: chance.",
         ha="center", fontsize=8.5, color="#555555")
fig.tight_layout(rect=[0, 0.04, 1, 1])
out = os.path.join("docs", "paper_rev5", "source", "figs", "fig_headline_baseline.png")
fig.savefig(out, dpi=200)
print("wrote", out)
for key, _ in SAMPLES:
    print(key, round(H[key]["v1_auc_matched"], 3), round(D[key]["deflector_only_auc_matched"], 3), round(D[key]["v2_auc_matched"], 3))
