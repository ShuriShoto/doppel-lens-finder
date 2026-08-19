"""
Training.

Changes from the original loop:

  * There is a validation set, and it is used. The old script trained for a
    fixed 15 epochs on ``data/processed/train`` and saved whatever came out of
    the last one. ``make_splits.py`` did build a 70/15/15 split, but nothing
    ever read it, so there was no signal at any point about overfitting.
  * Model selection and early stopping on validation ROC AUC, with the best
    checkpoint kept rather than the last.
  * BCEWithLogitsLoss instead of sigmoid + BCELoss (stable at the tails, which
    is where a rare-object search operates).
  * AdamW with weight decay and a cosine schedule, instead of bare Adam at a
    constant 1e-3.
  * Deterministic seeding of Python, NumPy and Torch.
  * The checkpoint stores the geometry and stretch parameters it was trained
    under, so inference cannot silently use a different preprocessing.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src import config
from src.dataset.lens_dataset import LensDataset
from src.model.lens_cnn import (LensCNN, count_parameters,
                               denormalise_scale, denormalise_theta)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tpr_at_fpr(y_true, y_score, target_fpr):
    """
    Completeness at a fixed false-positive rate.

    This is the number that matters for a search: sweeping millions of
    galaxies at a 10% false-positive rate produces an unreviewable candidate
    list, so what counts is how many real lenses survive once the threshold is
    tight enough for the contamination to be manageable.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    neg = np.sort(y_score[y_true == 0])
    if len(neg) == 0 or (y_true == 1).sum() == 0:
        return float("nan"), float("nan")

    idx = int(np.ceil((1.0 - target_fpr) * len(neg))) - 1
    threshold = neg[min(max(idx, 0), len(neg) - 1)]

    tpr = float((y_score[y_true == 1] > threshold).mean())
    return tpr, float(threshold)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores, targets, th_pred, th_true, th_sigma = [], [], [], [], []

    for x, y, theta, mask in loader:
        logits, mu, logvar = model.forward_all(x.to(device))
        scores.append(torch.sigmoid(logits.squeeze(-1)).cpu().numpy())
        targets.append(y.numpy())

        if mu is not None:
            keep = mask.numpy() > 0
            if keep.any():
                th_pred.append(denormalise_theta(
                    mu.squeeze(-1).cpu().numpy())[keep])
                th_true.append(denormalise_theta(theta.numpy())[keep])
                th_sigma.append(denormalise_scale(
                    np.exp(0.5 * logvar.squeeze(-1).cpu().numpy()))[keep])

    y_score = np.concatenate(scores)
    y_true = np.concatenate(targets)

    metrics = {
        "auc": roc_auc_score(y_true, y_score),
        "ap": average_precision_score(y_true, y_score),
        "tpr_at_fpr1": tpr_at_fpr(y_true, y_score, 0.01)[0],
        "tpr_at_fpr10": tpr_at_fpr(y_true, y_score, 0.10)[0],
    }

    if th_pred:
        pred = np.concatenate(th_pred)
        true = np.concatenate(th_true)
        sigma = np.concatenate(th_sigma)
        residual = pred - true

        metrics["theta_rmse"] = float(np.sqrt(np.mean(residual ** 2)))
        metrics["theta_bias"] = float(np.mean(residual))
        metrics["theta_mae"] = float(np.mean(np.abs(residual)))
        metrics["theta_sigma_mean"] = float(np.mean(sigma))

        # Calibration: if the predicted sigma is honest, the standardised
        # residual z = (pred - true)/sigma has unit spread. Above 1 means the
        # model is overconfident, below 1 that it is hedging. Tracked every
        # epoch because an error bar nobody checked is worse than none at all.
        metrics["theta_z_std"] = float(np.std(residual / np.maximum(sigma, 1e-6)))
    else:
        metrics["theta_rmse"] = float("nan")
        metrics["theta_bias"] = float("nan")
        metrics["theta_z_std"] = float("nan")

    return metrics


def train(epochs=60, batch_size=64, lr=3e-4, weight_decay=1e-4, patience=12,
          seed=config.RANDOM_SEED, device="cpu", theta_weight=10.0,
          select_on="theta_rmse", checkpoint_path=None, model_factory=None):
    """
    ``select_on`` decides which checkpoint is kept:
      "theta_rmse" -- lowest validation Einstein-radius error (RQ1)
      "auc"        -- highest validation ROC AUC (detection)

    ``model_factory`` swaps the network for an ablation variant; it must expose
    the same ``forward_all`` contract. Defaults to the current model.
    """
    checkpoint_path = checkpoint_path or config.CHECKPOINT_PATH
    set_seed(seed)
    device = torch.device(device)

    train_ds = LensDataset("train")
    val_ds = LensDataset("val")
    print(train_ds.describe())
    print(val_ds.describe())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0)

    model = (model_factory or LensCNN)().to(device)
    print(f"\nmodel: {count_parameters(model):,} trainable parameters")

    criterion = nn.BCEWithLogitsLoss(pos_weight=train_ds.pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    # RMSE is lower-is-better, AUC higher-is-better. Fold both into one
    # always-maximised score so the selection logic stays a single branch.
    def selection_score(m):
        return -m["theta_rmse"] if select_on == "theta_rmse" else m["auc"]

    best = {"score": -np.inf, "epoch": -1}
    history = []
    since_improved = 0

    print(f"\nselecting on {select_on}; theta_E loss weight {theta_weight}")
    print(f"\n{'epoch':>5} {'loss':>8} {'val AUC':>9} {'RMSE':>8} "
          f"{'bias':>8} {'sigma':>8} {'z std':>7} {'TPR@1%':>8} {'sec':>6}",
          flush=True)
    print("-" * 80, flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        n_batches = 0

        for x, y, theta, mask in train_loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)
            theta = theta.to(device).unsqueeze(1)
            mask = mask.to(device).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model.forward_all(x)

            loss = criterion(logits, y)
            if mu is not None and mask.sum() > 0:
                # Gaussian negative log-likelihood, masked to the lenses --
                # only they have an Einstein radius, and training negatives
                # toward a filler value would corrupt the head.
                #
                #   NLL = 0.5 * [ (mu - t)^2 / var  +  log var ]
                #
                # The first term is MSE weighted by the model's own confidence;
                # the second penalises claiming confidence. Together they force
                # the predicted sigma to match the actual error, which is what
                # makes the error bar trustworthy rather than decorative.
                nll = 0.5 * (torch.exp(-logvar) * (mu - theta) ** 2 + logvar)
                loss = loss + theta_weight * (nll * mask).sum() / mask.sum()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running += loss.item()
            n_batches += 1

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running / max(n_batches, 1)
        history.append(metrics)

        marker = ""
        if selection_score(metrics) > best["score"]:
            best = {**metrics, "score": selection_score(metrics)}
            since_improved = 0
            marker = "  *"
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_metrics": metrics,
                "geometry": {
                    "image_size": config.IMAGE_SIZE,
                    "cutout_size": config.CUTOUT_SIZE,
                    "pixel_scale": config.PIXEL_SCALE,
                    "layer": config.CUTOUT_LAYER,
                },
                "stretch": {
                    "softening": config.STRETCH_SOFTENING,
                    "max_sigma": config.STRETCH_MAX_SIGMA,
                },
            }, checkpoint_path)
        else:
            since_improved += 1

        # flush: without it Python buffers stdout when not attached to a
        # terminal, so a long background run looks identical to a dead one.
        print(f"{epoch:5d} {metrics['train_loss']:8.4f} {metrics['auc']:9.4f} "
              f"{metrics['theta_rmse']:8.4f} {metrics['theta_bias']:8.4f} "
              f"{metrics.get('theta_sigma_mean', float('nan')):8.4f} "
              f"{metrics.get('theta_z_std', float('nan')):7.2f} "
              f"{metrics['tpr_at_fpr1']:8.3f} {time.time() - t0:6.1f}{marker}",
              flush=True)

        if since_improved >= patience:
            print(f"\nno improvement for {patience} epochs -- stopping early")
            break

    print(f"\nbest epoch {best['epoch']}: val AUC {best['auc']:.4f}, "
          f"theta_E RMSE {best['theta_rmse']:.4f} arcsec, "
          f"bias {best['theta_bias']:+.4f} arcsec, "
          f"mean sigma {best.get('theta_sigma_mean', float('nan')):.4f} arcsec, "
          f"calibration z-std {best.get('theta_z_std', float('nan')):.2f}, "
          f"TPR@1%FPR {best['tpr_at_fpr1']:.3f}")
    print(f"checkpoint -> {checkpoint_path}")

    os.makedirs(config.REPORT_DIR, exist_ok=True)
    tag = os.path.splitext(os.path.basename(checkpoint_path))[0]
    with open(os.path.join(config.REPORT_DIR, f"history_{tag}.json"), "w") as f:
        json.dump(history, f, indent=2)

    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--theta-weight", type=float, default=10.0,
                    help="weight on the Einstein-radius regression loss")
    ap.add_argument("--select-on", default="theta_rmse",
                    choices=["theta_rmse", "auc"])
    ap.add_argument("--checkpoint", default=None,
                    help="where to write the best model "
                         "(default: config.CHECKPOINT_PATH)")
    args = ap.parse_args()

    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          weight_decay=args.weight_decay, patience=args.patience,
          seed=args.seed, device=args.device, theta_weight=args.theta_weight,
          select_on=args.select_on, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
