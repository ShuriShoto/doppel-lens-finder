"""
Model G against ordinary and deflector-matched galaxies (open item P3 of the paper).

Uses the checkpoints of reproduce_ablation_g.py and exactly the negatives, matching weights
and D4 averaging of the paper's section 8, so the numbers sit beside model S's 0.518 (plain)
and 0.500 (matched). The shipped model-S checkpoint is scored first as a check.

    python docs/paper_rev4/scripts/evaluate_g_real_galaxies.py      (from the repository root)

Writes reports/reproduction/g_real_galaxies.json.
"""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from reproduce_ablation_g import FLOORS, MODELS, REPORTS, set_floor
from src import config
from src.glass import metrics as MT
from src.glass.data import load_bank
from src.glass.evaluate import V1Scorer, desc_matrix, detection_block, load_dir, matching_weights

torch.set_num_threads(8)


def main():
    t = pd.read_csv(os.path.join("reports", "glass", "scored_test.csv"))
    X, _ = load_bank()
    plain = [np.asarray(X[r], dtype=np.float32) for r in t.loc[t["group"] == "plain", "row"]]
    plain_d = desc_matrix(plain)
    sets = {"huang": load_dir("data/cutouts/huang/*.npy")[0],
            "castles": load_dir("data/cutouts/castles/*.npy")[0],
            "slacs": load_dir(os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy"))[0]}
    weights = {k: matching_weights(desc_matrix(v), plain_d)[0] for k, v in sets.items()}

    runs = [("S_shipped", 0.5, config.DETECTION_CHECKPOINT_PATH)]
    for arm, seed in (("baseline", 1234), ("baseline", 7), ("G", 1234), ("G", 7)):
        runs.append((f"{arm}_{seed}", FLOORS[arm], os.path.join(MODELS, f"lens_cnn_repro_{arm}_{seed}.pt")))

    out = {}
    for name, floor, ckpt in runs:
        set_floor(floor)
        scorer = V1Scorer(ckpt=ckpt, reg_ckpt=None)
        sn = scorer.score(plain, batch=64)[0]
        out[name] = {}
        for k, stamps in sets.items():
            sp = scorer.score(stamps, batch=64)[0]
            p = detection_block(sp, sn, boot=False)
            m = detection_block(sp, sn, weights[k])
            out[name][k] = dict(plain=p["auc"], matched=m["auc"], matched_lo=m["auc_lo"], matched_hi=m["auc_hi"],
                                found_at_1pct=float((sp > MT.threshold_at_fpr(sn, 0.01)).mean()))
            r = out[name][k]
            print(f"{name:14s} {k:8s} plain {r['plain']:.3f}  matched {r['matched']:.3f} "
                  f"({r['matched_lo']:.3f}-{r['matched_hi']:.3f})  found at 1% {100 * r['found_at_1pct']:.1f}%", flush=True)
    set_floor(0.5)
    with open(os.path.join(REPORTS, "g_real_galaxies.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
