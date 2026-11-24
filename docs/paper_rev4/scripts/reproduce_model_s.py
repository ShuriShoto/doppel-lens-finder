"""
Reproduce the paper's model-S catalogue run, invariance probes and calibration figures
from the code, stamps and shipped checkpoints in this repository (no training, CPU).

    python docs/paper_rev4/scripts/reproduce_model_s.py        (from the repository root)

The paper's draft cited scripts that are not in this repository for these results. The
definitions it left unstated were recovered on 22 Nov 2026 by matching its printed values:

  * catalogue run: the first 120 rows of data/cutouts/huang/index.csv, plus the SLACS stamps;
  * colour probes: channels are (z, r, g); redden = z x 1.3, g x 0.7; bluen = z x 0.7, g x 1.3;
  * shifts: the crop moves by the stated number of pixels along both axes;
  * noise: Gaussian, in units of each band's MAD sky noise.

Writes reports/reproduction/model_s.json, with the paper's value beside each one computed here.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src import config
from src.dataset.stamps import load_stamp
from src.dataset.transforms import center_crop, to_tensor
from src.predict import LensPredictor

torch.set_num_threads(2)  # light enough to run beside a training job
BATCH = 32
OUT = os.path.join("reports", "reproduction", "model_s.json")

TABLE = [("031.7778-27.4457", .995, 2.93, .36), ("151.1424+41.2121", .700, 2.37, .49),
         ("J2225+1259", .686, 2.06, .40), ("073.5286-10.2227", .685, 2.14, .45),
         ("043.6660-04.3071", .681, 2.09, .37), ("055.7976-28.4777", .678, 1.69, .34),
         ("032.4765-35.7990", .649, 1.94, .42), ("J0808+4706", .626, 1.68, .14),
         ("J0955+0101", .613, 1.72, .30), ("025.9952+12.9370", .577, 2.03, .41),
         ("060.9953-26.0348", .577, 1.79, .38)]

rows = []


def check(group, what, paper, here, tol):
    ok = bool(abs(here - paper) <= tol + 1e-9)
    rows.append(dict(group=group, quantity=what, paper=paper, here=float(here), agrees=ok))
    print(f"{'ok ' if ok else 'DIFF'} {group:10s} {what:44s} paper {paper:8.3f}  here {here:8.4f}")


def sky_sigma(x):
    f = x.reshape(-1, 3)
    return 1.4826 * np.median(np.abs(f - np.median(f, 0)), 0)


def shifted_crop(x, d):
    t = (x.shape[0] - config.IMAGE_SIZE) // 2 + d
    return x[t:t + config.IMAGE_SIZE, t:t + config.IMAGE_SIZE]


RED = np.array([1.3, 1.0, 0.7], dtype=np.float32)
BLUE = np.array([0.7, 1.0, 1.3], dtype=np.float32)
# name: (input crop for stamp i, paper's change in AUC, paper's mean |change in score| and its precision)
# The paper prints some values in the text and shows the rest only as bars in its probe figure.
PROBES = {
    "brightness x0.5": (lambda x, i: center_crop(x * 0.5), -0.018, 0.098),
    "brightness x2": (lambda x, i: center_crop(x * 2), -0.016, 0.101),
    "redden colours": (lambda x, i: center_crop(x * RED), -0.073, 0.161),
    "bluen colours": (lambda x, i: center_crop(x * BLUE), -0.033, 0.122),
    "noise +0.5 sigma": (lambda x, i: center_crop(
        x + 0.5 * sky_sigma(x) * np.random.default_rng(i).normal(0, 1, x.shape)), 0.0, 0.003),
    "noise +1 sigma": (lambda x, i: center_crop(
        x + sky_sigma(x) * np.random.default_rng(i).normal(0, 1, x.shape)), 0.0, 0.008),
    "sky pedestal +2 sigma": (lambda x, i: center_crop(x + 2 * sky_sigma(x)), 0.0, 0.0),
    "shift 3 px": (lambda x, i: shifted_crop(x, 3), -0.002, 0.030),
    "shift 6 px": (lambda x, i: shifted_crop(x, 6), -0.002, 0.043),
}


@torch.no_grad()
def main():
    P = LensPredictor(config.CHECKPOINT_PATH, "cpu", tta=True)

    # ------------------------------------------------------------- catalogue run
    huang = pd.read_csv("data/cutouts/huang/index.csv")["path"].tolist()[:120]
    slacs_a = sorted(glob.glob("data/cutouts/slacs/A_*.npy"))
    slacs_x = sorted(glob.glob("data/cutouts/slacs/X_*.npy"))
    paths = [p.replace("\\", "/") for p in huang + slacs_a + slacs_x]
    parts = [P._run([load_stamp(p) for p in paths[i:i + BATCH]]) for i in range(0, len(paths), BATCH)]
    prob, theta, sigma = [np.concatenate([p[k] for p in parts]) for k in range(3)]
    n, m = len(huang), len(slacs_a)
    check("catalogue", "Huang median score", 0.24, np.median(prob[:n]), 0.005)
    check("catalogue", "SLACS A median score", 0.17, np.median(prob[n:n + m]), 0.006)
    check("catalogue", "SLACS X median score", 0.16, np.median(prob[n + m:]), 0.005)
    check("catalogue", "Huang above candidate threshold", 8, (prob[:n] >= 0.517).sum(), 0)
    check("catalogue", "SLACS A above candidate threshold", 2, (prob[n:n + m] >= 0.517).sum(), 0)
    check("catalogue", "SLACS X above candidate threshold", 1, (prob[n + m:] >= 0.517).sum(), 0)
    for key, p, t, s in TABLE:
        i = next(i for i, x in enumerate(paths) if key in x)
        check("catalogue", f"{key} score", p, prob[i], 0.0006)
        check("catalogue", f"{key} theta_E", t, theta[i], 0.006)
        check("catalogue", f"{key} theta_E error", s, sigma[i], 0.006)

    # ----------------------------------------------- probes and calibration
    te = pd.read_csv(config.MANIFEST_PATH).query("split == 'test'").reset_index(drop=True)
    y = te["label"].to_numpy()
    fns = {"base": lambda x, i: center_crop(x), **{k: v[0] for k, v in PROBES.items()}}
    got = {k: [] for k in fns}
    for i in range(0, len(te), BATCH):
        xs = [np.asarray(load_stamp(p), dtype=np.float32) for p in te["path"][i:i + BATCH]]
        for k, fn in fns.items():
            t = torch.stack([to_tensor(fn(x, i + j).astype(np.float32)) for j, x in enumerate(xs)])
            got[k].append(torch.sigmoid(P.detector(t).squeeze(-1)).numpy())
    got = {k: np.concatenate(v) for k, v in got.items()}
    base = got["base"]
    auc = roc_auc_score(y, base)
    check("probes", "unperturbed AUC", 0.951, auc, 0.0005)
    for k, (_, d_auc, d_score) in PROBES.items():
        check("probes", f"{k}: change in AUC", d_auc, roc_auc_score(y, got[k]) - auc, 0.0006)
        check("probes", f"{k}: mean |change in score|", d_score, np.abs(got[k] - base).mean(), 0.0008)

    b = np.clip(np.digitize(base, np.linspace(0, 1, 11)) - 1, 0, 9)
    ece = sum((b == k).mean() * abs(y[b == k].mean() - base[b == k].mean())
              for k in range(10) if (b == k).any())
    check("calibration", "expected calibration error", 0.12, ece, 0.005)
    check("calibration", "lens fraction in the 0.3-0.4 bin", 0.57, y[b == 3].mean(), 0.005)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(dict(n_huang=n, n_slacs_a=m, n_slacs_x=len(slacs_x),
                       n_agree=sum(r["agrees"] for r in rows), n_checks=len(rows), checks=rows), f, indent=1)
    print(f"\n{sum(r['agrees'] for r in rows)} of {len(rows)} agree; wrote {OUT}")


if __name__ == "__main__":
    main()
