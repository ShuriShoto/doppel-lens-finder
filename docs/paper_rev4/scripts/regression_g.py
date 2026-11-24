"""
Section 6.4's regression analysis repeated for the re-run model G (open item P10).

The paper's analysis.py, applied to model S's saved predictions, gives theta_E RMSE 0.226",
shrinkage lambda = 0.52 +- 0.06, z-std 0.890 and mass RMS 41%. Here the same statistics are computed
for the two re-run model-G checkpoints (detection-selected, lambda_theta = 1, D4 averaging, as for
model S's regression checkpoint) on the same 651 simulated test lenses. Fractional mass errors use
(theta_pred / theta_true)^2 - 1, exactly as reports/mass_predictions.csv does for model S.

    python docs/paper_rev4/scripts/regression_g.py      (from the repository root)

Writes reports/reproduction/regression_g.json.
"""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from reproduce_ablation_g import MODELS, REPORTS, set_floor
from src import config
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval
from src.model.lens_cnn import LensCNN, predict_tta

torch.set_num_threads(8)


def stats(t):
    q = 1 - t.ellipticity
    f = t.residual / t.theta_e
    x = (q ** 0.5).mean() / q ** 0.5 - 1
    A = np.c_[np.ones(len(x)), x]
    coef = np.linalg.lstsq(A, f, rcond=None)[0]
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        bs.append(np.linalg.lstsq(A[i], f.values[i], rcond=None)[0][1])
    s = t.sort_values("theta_sigma")
    z = t.residual / t.theta_sigma
    fm = (t.theta_pred / t.theta_e) ** 2 - 1
    bins = np.linspace(0.05, 0.6, 7)
    b = np.digitize(t.ellipticity, bins)
    binned = [(float(t.ellipticity[b == k].mean()), float(f[b == k].mean())) for k in sorted(set(b))]
    return dict(n=int(len(t)), rmse=float(np.sqrt((t.residual ** 2).mean())), bias=float(t.residual.mean()),
                lam=float(coef[1]), lam_sd=float(np.std(bs)), lam_r=float(np.corrcoef(x, f)[0, 1]),
                retention={str(fr): float(np.sqrt((s.iloc[:int(round(fr * len(s)))].residual ** 2).mean()))
                           for fr in (0.25, 0.5, 0.8, 1.0)},
                z_std=float(z.std()), cov1=float((abs(z) < 1).mean()), cov2=float((abs(z) < 2).mean()),
                mass_rms=float(np.sqrt((fm ** 2).mean())), mass_mean=float(fm.mean()),
                binned_frac_bias=binned)


def main():
    t0 = pd.read_csv(os.path.join(config.REPORT_DIR, "theta_predictions.csv"))
    man = pd.read_csv(config.MANIFEST_PATH).set_index("path")
    out = {"S_saved_predictions": stats(t0)}
    set_floor(1e-6)
    for seed in (1234, 7):
        m = LensCNN()
        m.load_state_dict(torch.load(os.path.join(MODELS, f"lens_cnn_repro_G_{seed}.pt"), map_location="cpu",
                                     weights_only=False)["state_dict"])
        m.eval()
        th, sg = [], []
        with torch.no_grad():
            for i in range(0, len(t0), 64):
                x = torch.stack([prepare_eval(load_stamp(p)) for p in t0.path[i:i + 64]])
                _, a, b = predict_tta(m, x)
                th.append(a.numpy()); sg.append(b.numpy())
        t = t0[["path", "theta_e", "ellipticity"]].copy()
        t["theta_pred"], t["theta_sigma"] = np.concatenate(th), np.concatenate(sg)
        t["residual"] = t.theta_pred - t.theta_e
        out[f"G_{seed}"] = stats(t)
        print(f"G_{seed}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[f'G_{seed}'].items()
                            if k not in ("binned_frac_bias", "retention")}, flush=True)
    set_floor(0.5)
    print("S check", {k: round(v, 4) for k, v in out["S_saved_predictions"].items() if isinstance(v, float)})
    with open(os.path.join(REPORTS, "regression_g.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
