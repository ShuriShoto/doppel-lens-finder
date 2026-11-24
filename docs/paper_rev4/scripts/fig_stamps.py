"""
Paper Fig. "fig:stamps": simulated lenses, their matched negatives, and real lenses, identically
processed. Same selection rules as src/analysis/make_figures.fig_examples, plus a row of Huang et al.
(2021) lenses chosen by the rule used for SLACS (clean stamps, mid-range central brightness).
Open item P12 asked for that row. Writes only docs/paper_rev4/source/figs/fig3.png.

    python docs/paper_rev4/scripts/fig_stamps.py      (from the repository root)
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.analysis.make_figures import DISPLAY_MAX_SIGMA, INK, apply_style, display_stretch
from src.analysis.search import artifact_flags
from src.dataset.stamps import load_stamp
from src.dataset.transforms import center_crop

OUT = os.path.join("docs", "paper_rev4", "source", "figs", "fig3.png")


def typical(index_csv, prefix=None):
    d = pd.read_csv(index_csv)
    if prefix:
        d = d[d["name"].str.startswith(prefix)].copy()
    d["clean"] = [not artifact_flags(p)["rejected"] for p in d["path"]]
    clean = d[d["clean"]].sort_values("central_sigma")
    lo = int(len(clean) * 0.55)
    return clean.iloc[lo:lo + 4]


def main():
    apply_style()
    man = pd.read_csv(config.MANIFEST_PATH)
    sims = man[(man.source == "sim") & (man.split == "test")]
    comps = man[man.source == "companion"].set_index("parent")
    chosen = []
    for q in (0.05, 0.35, 0.65, 0.95):
        cand = sims.iloc[(sims.theta_e - sims.theta_e.quantile(q)).abs().argsort()]
        for _, row in cand.iterrows():
            if row.parent in comps.index and row.parent not in [c.parent for c in chosen]:
                chosen.append(row)
                break
    slacs = typical(os.path.join(config.LENS_CUTOUT_DIR, "index.csv"), "A_")
    huang = typical(os.path.join("data", "cutouts", "huang", "index.csv"))

    rows = [
        ("Simulated lens", [c.path for c in chosen],
         [rf'$\theta_E$={c.theta_e:.2f}", $e$={c.ellipticity:.2f}' for c in chosen]),
        ("Same galaxy,\nunlensed companion", [comps.loc[c.parent, "path"] for c in chosen],
         ["matched negative"] * len(chosen)),
        ("Real SLACS lens", slacs.path.tolist(), [n.replace("A_", "") for n in slacs.name]),
        ("Real Huang+21 lens", huang.path.tolist(),
         [os.path.basename(p)[4:-4] for p in huang.path]),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(7.6, 8.2))
    for r, (label, paths, captions) in enumerate(rows):
        for c in range(4):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#c8c8c8")
            if c < len(paths):
                ax.imshow(display_stretch(center_crop(load_stamp(paths[c]))), origin="lower")
                ax.text(0.04, 0.95, captions[c], transform=ax.transAxes, fontsize=6.5,
                        color="white", va="top")
        axes[r, 0].set_ylabel(label, fontsize=9, color=INK)
    fov = config.IMAGE_SIZE * config.PIXEL_SCALE
    fig.suptitle("Training examples and real lenses, identically processed\n"
                 f"{config.IMAGE_SIZE} px = {fov:.1f}" + r"$^{\prime\prime}$"
                 f" · display stretch saturates at {DISPLAY_MAX_SIGMA:.0f}" + r"$\sigma$", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT, "| SLACS:", list(slacs.name), "| Huang:", [os.path.basename(p) for p in huang.path])


if __name__ == "__main__":
    main()
