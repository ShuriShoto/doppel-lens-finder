"""
Re-run the paper's controlled comparison "baseline -> model G" with this repository's code.

Model G is described as model S with one constant changed: the stretch noise floor 0.5
becomes 1e-6. The draft's ablation runner is not in this repository, so this script trains
both arms itself with the paper's settings (70 epochs, patience 18, theta_E loss weight 1,
selected on validation AUC, seeds 1234 and 7).

It changes nothing in v1: the floor is replaced inside this process only, checkpoints go to
models/reproduction/ and results to reports/reproduction/. Finished runs are skipped, so
the same command can be repeated after an interruption.

    python docs/paper_rev4/scripts/reproduce_ablation_g.py --check    (shipped checkpoint only)
    python docs/paper_rev4/scripts/reproduce_ablation_g.py            (four training runs)

Not reproducible from the paper's description: runs A, B, C1 and C2, and the set of 415
Huang stamps (this repository has the 407 that pass the quality gates).
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from src import config
from src.dataset import transforms
from src.dataset.stamps import load_stamp
from src.model.lens_cnn import LensCNN, denormalise_theta

MODELS = os.path.join("models", "reproduction")
REPORTS = os.path.join("reports", "reproduction")
ORIGINAL_STRETCH = transforms.asinh_stretch
FLOORS = {"baseline": 0.5, "G": 1e-6}
PAPER = {"baseline_1234": dict(sim_auc=0.943, tpr=0.633, slacs=0.501, castles=0.519, theta_rmse=0.247),
         "baseline_7": dict(sim_auc=0.947, tpr=0.656, slacs=0.608, huang=0.682, castles=0.652, theta_rmse=0.234),
         "G_1234": dict(sim_auc=0.990, tpr=0.879, slacs=0.540, huang=0.858, castles=0.662, theta_rmse=0.167),
         "G_7": dict(sim_auc=0.988, tpr=0.848, slacs=0.626, huang=0.826, castles=0.572, theta_rmse=0.157)}


def set_floor(floor):
    """Replace the stretch's hard-coded 0.5 floor, in this process only."""
    if floor == 0.5:
        transforms.asinh_stretch = ORIGINAL_STRETCH
        return

    def stretch(stamp, softening=config.STRETCH_SOFTENING, max_sigma=config.STRETCH_MAX_SIGMA):
        x = np.asarray(stamp, dtype=np.float32)
        flat = x.reshape(-1, x.shape[-1])
        sky = np.median(flat, axis=0)
        mad = np.median(np.abs(flat - sky), axis=0)
        sigma = np.maximum(1.4826 * mad, floor).astype(np.float32)
        out = np.arcsinh((x - sky) / sigma / softening) / np.arcsinh(max_sigma / softening)
        return np.clip(out, -0.25, 1.25).astype(np.float32)

    transforms.asinh_stretch = stretch


@torch.no_grad()
def score(model, paths):
    ps, ts = [], []
    for i in range(0, len(paths), 32):
        x = torch.stack([transforms.prepare_eval(load_stamp(p)) for p in paths[i:i + 32]])
        logit, mu, _ = model.forward_all(x)
        ps.append(torch.sigmoid(logit.squeeze(-1)).numpy())
        ts.append(denormalise_theta(mu.squeeze(-1)).numpy())
    return np.concatenate(ps), np.concatenate(ts)


def evaluate(ckpt):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = LensCNN()
    model.load_state_dict(c["state_dict"])
    model.eval()
    man = pd.read_csv(config.MANIFEST_PATH)
    te, va = man[man["split"] == "test"], man[man["split"] == "val"]
    s, th = score(model, te["path"].tolist())
    y = te["label"].to_numpy()
    neg = s[y == 0]
    fpr, tpr, _ = roc_curve(y, s)
    thr = np.quantile(score(model, va.loc[va["label"] == 0, "path"].tolist())[0], 0.99)
    true = te["theta_e"].to_numpy(dtype=float)
    has = np.isfinite(true) & (y == 1)
    out = dict(epoch=int(c["epoch"]), sim_auc=float(roc_auc_score(y, s)),
               tpr_roc_read=float(tpr[fpr <= 0.01].max()), tpr_val_fixed=float((s[y == 1] >= thr).mean()),
               theta_rmse=float(np.sqrt(np.mean((th[has] - true[has]) ** 2))))
    for key, pattern in (("huang", "data/cutouts/huang/*.npy"), ("castles", "data/cutouts/castles/*.npy"),
                         ("slacs", "data/cutouts/slacs/A_*.npy")):
        pos = score(model, sorted(glob.glob(pattern)))[0]
        out[key] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only evaluate the shipped detection checkpoint")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()

    if a.check:
        torch.set_num_threads(2)
        set_floor(0.5)
        print(json.dumps(evaluate(config.DETECTION_CHECKPOINT_PATH), indent=1))
        return

    torch.set_num_threads(a.threads)
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    config.REPORT_DIR = os.path.abspath(REPORTS)  # train() writes its history here, not over v1's
    from src.training.train import train

    out_path = os.path.join(REPORTS, "ablation_g.json")
    results = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            results = json.load(f)
    for arm, seed in (("baseline", 1234), ("G", 1234), ("baseline", 7), ("G", 7)):
        key = f"{arm}_{seed}"
        if key in results:
            print(f"{key}: already done")
            continue
        print(f"===== {key}: floor {FLOORS[arm]}, seed {seed}", flush=True)
        set_floor(FLOORS[arm])
        ckpt = os.path.join(MODELS, f"lens_cnn_repro_{key}.pt")
        train(epochs=70, patience=18, seed=seed, theta_weight=1.0, select_on="auc", device="cpu",
              checkpoint_path=ckpt)
        results[key] = dict(floor=FLOORS[arm], here=evaluate(ckpt), paper=PAPER[key])
        with open(out_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(out_path + ".tmp", out_path)
        print(json.dumps(results[key]), flush=True)
    print("ABLATION DONE")


if __name__ == "__main__":
    main()
