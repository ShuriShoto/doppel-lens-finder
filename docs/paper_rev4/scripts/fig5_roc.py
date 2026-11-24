"""
Paper Fig. 5 (fig:roc): ROC curves of model S (shipped detection checkpoint, no TTA)
for the simulated test split, the Huang+21 lenses and the SLACS grade-A lenses, each
against the 226 test-split negatives (217 companion-injected galaxies + 9 SLACS grade X).

Rev. 4 changes only the panel titles, which previously said "vs real galaxies" (open
item P12). The AUCs must reproduce the published 0.9510 / 0.7399 / 0.5636.

    python docs/paper_rev4/scripts/fig5_roc.py      (from the repository root)
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src import config  # noqa: E402
from src.glass.evaluate import V1Scorer, load_dir  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

OUT = os.path.join("docs", "paper_rev4", "source", "figs", "fig5.png")

man = pd.read_csv(config.MANIFEST_PATH)
test = man[man["split"] == "test"]


def load(paths):
    return [np.load(os.path.join(config.PROJECT_ROOT, p)).astype(np.float32) for p in paths]


neg = load(test.loc[test["label"] == 0, "path"])
sim = load(test.loc[test["label"] == 1, "path"])
huang, _ = load_dir(os.path.join(config.PROJECT_ROOT, "data/cutouts/huang/*.npy"))
slacs, _ = load_dir(os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy"))

v1 = V1Scorer(reg_ckpt=None)
s_neg = v1.score(neg, tta=False)[0]
panels = [("simulated test lenses (651)", sim),
          ("Huang+2021 lenses (407)", huang),
          ("SLACS grade-A lenses (68)", slacs)]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (title, pos) in zip(axes, panels):
    s_pos = v1.score(pos, tta=False)[0]
    y = np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))]
    s = np.r_[s_pos, s_neg]
    f, t, _ = roc_curve(y, s)
    auc = roc_auc_score(y, s)
    print(f"{title}: AUC {auc:.4f} (n_pos {len(s_pos)}, n_neg {len(s_neg)})")
    ax.plot(f, t, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}\nvs the 226 test negatives (injected companions + SLACS X)", fontsize=11)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
