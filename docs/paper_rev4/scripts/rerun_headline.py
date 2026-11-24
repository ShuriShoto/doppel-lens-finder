"""
Headline metrics (paper Table "tab:head", Section 5) for the re-run baseline and model G, and the
validation-vs-test check of open item P7 for the shipped model S. No TTA, the 226 test negatives.

    python docs/paper_rev4/scripts/rerun_headline.py      (from the repository root)

Writes reports/reproduction/headline.json.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from reproduce_ablation_g import FLOORS, MODELS, REPORTS, set_floor
from src import config
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval
from src.model.lens_cnn import LensCNN

torch.set_num_threads(8)
man = pd.read_csv(config.MANIFEST_PATH)
TEST, VAL = man[man["split"] == "test"], man[man["split"] == "val"]


@torch.no_grad()
def score(model, paths):
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([prepare_eval(load_stamp(p)) for p in paths[i:i + 64]])
        out.append(torch.sigmoid(model(x).squeeze(-1)).numpy())
    return np.concatenate(out)


def roc_read(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= f].max())


def boot_auc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                       np.r_[s[rng.choice(pos, len(pos))], s[rng.choice(neg, len(neg))]]) for _ in range(n)]
    return np.percentile(v, [2.5, 16, 84, 97.5]).tolist()


def main():
    sets = {"huang": sorted(glob.glob("data/cutouts/huang/*.npy")),
            "castles": sorted(glob.glob("data/cutouts/castles/*.npy")),
            "slacs": sorted(glob.glob("data/cutouts/slacs/A_*.npy"))}
    runs = [("S_shipped", 0.5, config.DETECTION_CHECKPOINT_PATH)]
    runs += [(f"{a}_{s}", FLOORS[a], os.path.join(MODELS, f"lens_cnn_repro_{a}_{s}.pt"))
             for a in ("baseline", "G") for s in (1234, 7)]
    yt = TEST["label"].to_numpy()
    out = {}
    for name, floor, ckpt in runs:
        set_floor(floor)
        m = LensCNN()
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
        m.eval()
        st = score(m, TEST["path"].tolist())
        sv = score(m, VAL["path"].tolist())
        yv = VAL["label"].to_numpy()
        thr = float(np.quantile(sv[yv == 0], 0.99))
        neg = st[yt == 0]
        r = dict(sim=dict(auc=float(roc_auc_score(yt, st)), ap=float(average_precision_score(yt, st)),
                          tpr1=roc_read(yt, st, .01), tpr10=roc_read(yt, st, .10),
                          val_auc=float(roc_auc_score(yv, sv)),
                          test_auc_ci=boot_auc(yt, st), val_auc_ci=boot_auc(yv, sv),
                          val_threshold=thr, found=int((st[yt == 1] >= thr).sum()),
                          n_pos=int((yt == 1).sum()), flagged=int((neg >= thr).sum()), n_neg=int(len(neg))))
        for k, paths in sets.items():
            sp = score(m, paths)
            y = np.r_[np.ones(len(sp)), np.zeros(len(neg))]
            s = np.r_[sp, neg]
            r[k] = dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)),
                        tpr1=roc_read(y, s, .01), tpr10=roc_read(y, s, .10),
                        found_at_val_threshold=float((sp >= thr).mean()))
        out[name] = r
        print(name, json.dumps({k: {q: (round(v, 4) if isinstance(v, float) else v) for q, v in d.items()
                                    if not q.endswith("_ci")} for k, d in r.items()}), flush=True)
    set_floor(0.5)
    with open(os.path.join(REPORTS, "headline.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
