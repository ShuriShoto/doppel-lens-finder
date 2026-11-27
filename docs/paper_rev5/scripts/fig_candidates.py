"""
Figure of the round-2 search objects that both graders rated A or B (unconfirmed candidates),
at the two stretches the graders saw (28 sigma and 8 sigma), with a 5-arcsec bar.

    python docs/paper_rev5/scripts/fig_candidates.py -> reports/grading/round2_candidates.png
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analysis.make_figures import display_stretch


def main():
    g = pd.read_csv("reports/grading/round2_search_graded.csv")
    rk = pd.read_csv("reports/search/ranked.csv").set_index("name")
    c = g[g["candidate_rule"]].sort_values("rank")
    fig, ax = plt.subplots(2, len(c), figsize=(3.1 * len(c), 6.6))
    ax = np.atleast_2d(ax).reshape(2, len(c))
    for j, (_, r) in enumerate(c.iterrows()):
        path = rk.loc[r["source"], "path"].replace("\\", "/")
        st = np.load(path).astype(np.float32)
        for i, (sig, lab) in enumerate(((None, "28σ stretch"), (8.0, "8σ stretch"))):
            a = ax[i, j]
            a.imshow(np.flipud(display_stretch(st, max_sigma=sig)), origin="lower")
            a.set_xticks([])
            a.set_yticks([])
            if i == 0:
                a.set_title(f"{r['source']}\nrank {int(r['rank'])}, v2.3 score {r['score']:.3f}\n"
                            f"grades {r['manan']} / {r['vihaan']}, predicted θE ≈ {rk.loc[r['source'], 'theta_e']:.1f}″",
                            fontsize=8.5)
            a.text(3, 90, lab, color="w", fontsize=8, va="top")
            a.plot([6, 6 + 5 / 0.262], [6, 6], color="w", lw=1.5)
            a.text(6, 9, "5″", color="w", fontsize=7)
    fig.suptitle("Round-2 search objects graded A or B by both authors (unconfirmed candidates)", fontsize=10)
    fig.tight_layout()
    out = os.path.join("reports", "grading", "round2_candidates.png")
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
