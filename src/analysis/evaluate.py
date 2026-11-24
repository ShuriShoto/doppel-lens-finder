"""
Evaluation.

Replaces evaluate.py / evaluate_realset.py / evaluate_sdss_realset.py, which
disagreed with each other: one used sklearn, one reimplemented ROC and AUC by
hand with a 500-point threshold sweep and a trapezoid over unsorted points, and
one compared Hubble images of lenses against SDSS images of non-lenses.

Reports here:

  1. Simulated test split -- held-out parents, matched positive/negative pairs.
     Measures arc sensitivity with every other variable controlled.
  2. Real SLACS grade-A lenses against held-out real galaxies. The only number
     that says whether training on simulations transfers to the sky. The
     operating threshold is taken from the *validation* split so this set is
     never used to tune anything.
  3. Completeness as a function of Einstein radius and arc brightness. A single
     scalar hides the fact that performance on a 0.8" system and a 1.7" one
     differ enormously, and that difference is what decides whether a survey
     search is worth running.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

from src import config
from src.analysis.uncertainty import bootstrap_auc, format_pm, wilson_interval
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval
from src.model.lens_cnn import LensCNN
from src.training.train import tpr_at_fpr


def load_model(checkpoint_path=config.CHECKPOINT_PATH, device="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    geom = ckpt.get("geometry", {})
    if geom.get("image_size") not in (None, config.IMAGE_SIZE):
        raise RuntimeError(
            f"checkpoint was trained at image_size={geom['image_size']} but "
            f"config says {config.IMAGE_SIZE}; preprocessing would not match")

    model = LensCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def score_paths(model, paths, device="cpu", batch_size=64):
    scores = []
    for i in range(0, len(paths), batch_size):
        batch = [prepare_eval(load_stamp(p)) for p in paths[i:i + batch_size]]
        x = torch.stack(batch).to(device)
        scores.append(torch.sigmoid(model(x).squeeze(-1)).cpu().numpy())
    return np.concatenate(scores) if scores else np.array([])


def _curves(y_true, y_score, title, out_prefix):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1, label="random")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"ROC -- {title}")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(recall, precision, lw=2, label=f"AP = {ap:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-recall -- {title}")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(config.REPORT_DIR, f"{out_prefix}_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    _, auc_lo, auc_hi = bootstrap_auc(y_true, y_score)
    return {"auc": float(auc), "auc_lo": auc_lo, "auc_hi": auc_hi,
            "auc_str": format_pm(auc, auc_lo, auc_hi),
            "ap": float(ap), "n_pos": int((y_true == 1).sum()),
            "n_neg": int((y_true == 0).sum()), "figure": path}


def completeness_curves(rows, scores, threshold, out_prefix):
    """Recall of simulated positives binned by Einstein radius and by arc SNR."""
    pos = rows["label"] == 1
    df = rows[pos].copy()
    df["score"] = scores[pos.to_numpy()]
    df["detected"] = df["score"] >= threshold

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    summary = {}

    # Bin edges are derived from the data rather than hard-coded. Fixed edges
    # silently drop everything outside them, and both of these ranges have
    # already moved once (theta_E when the upper limit went to 2.8", arc
    # brightness when injection moved to linear flux).
    for ax, (col, label, log) in zip(axes, [
        ("theta_e", r'Einstein radius $\theta_E$ (arcsec)', False),
        ("peak_snr", r"Arc peak brightness (multiples of sky noise $\sigma$)", True),
    ]):
        valid = df[df[col].notna()]
        if len(valid) == 0:
            continue

        lo, hi = np.percentile(valid[col], [2, 98])
        if log:
            bins = np.geomspace(max(lo, 1e-3), max(hi, lo * 10), 8)
        else:
            bins = np.linspace(lo, hi, 8)

        idx = np.digitize(valid[col], bins) - 1
        centres, recalls, counts, lo_err, hi_err = [], [], [], [], []
        for b in range(len(bins) - 1):
            sel = idx == b
            if sel.sum() < 5:
                continue
            k = int(valid["detected"][sel].sum())
            n = int(sel.sum())
            p_hat, lo, hi = wilson_interval(k, n)

            centres.append(0.5 * (bins[b] + bins[b + 1]))
            recalls.append(p_hat)
            counts.append(n)
            lo_err.append(p_hat - lo)
            hi_err.append(hi - p_hat)

        # Wilson 68% interval: the right error bar for "k detections out of n",
        # and unlike sqrt(p(1-p)/n) it does not collapse to zero at p = 0 or 1.
        ax.errorbar(centres, recalls, yerr=[lo_err, hi_err], fmt="o-", lw=2,
                    capsize=3, elinewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel(f"Completeness at p $\\geq$ {threshold:.3f}")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        if log:
            ax.set_xscale("log")

        summary[col] = {"centres": centres, "completeness": recalls, "n": counts,
                        "err_lo": lo_err, "err_hi": hi_err}

    fig.suptitle("Completeness vs lens properties (simulated test split)")
    fig.tight_layout()
    path = os.path.join(config.REPORT_DIR, f"{out_prefix}_completeness.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    summary["figure"] = path
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    # Detection is a different trade-off from Einstein-radius regression, so it
    # gets its own checkpoint. Using the regression model here understates
    # detection badly -- it is selected on theta_E RMSE and its classification
    # head is swamped by a heavily weighted NLL term.
    ap.add_argument("--checkpoint", default=config.DETECTION_CHECKPOINT_PATH)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(config.REPORT_DIR, exist_ok=True)
    model, ckpt = load_model(args.checkpoint, args.device)
    manifest = pd.read_csv(config.MANIFEST_PATH)

    report = {"checkpoint_epoch": ckpt.get("epoch"),
              "val_metrics_at_selection": ckpt.get("val_metrics")}

    # -- operating threshold, fixed on validation only ----------------------
    val = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_scores = score_paths(model, val["path"].tolist(), args.device)
    _, threshold = tpr_at_fpr(val["label"].to_numpy(), val_scores, 0.01)
    report["threshold_at_1pct_fpr_on_val"] = float(threshold)
    print(f"Operating threshold (1% FPR on validation): {threshold:.4f}\n")

    # -- 1. simulated test split -------------------------------------------
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    test_scores = score_paths(model, test["path"].tolist(), args.device)
    y_true = test["label"].to_numpy()

    sim = _curves(y_true, test_scores, "simulated test split", "test")
    sim["tpr_at_fpr_1pct"] = tpr_at_fpr(y_true, test_scores, 0.01)[0]
    sim["tpr_at_fpr_10pct"] = tpr_at_fpr(y_true, test_scores, 0.10)[0]
    sim["recall_at_val_threshold"] = float((test_scores[y_true == 1] >= threshold).mean())
    report["simulated_test"] = sim

    print("1. Simulated test split (held-out parents, matched pairs)")
    print(f"   n = {sim['n_pos']} positive / {sim['n_neg']} negative")
    print(f"   ROC AUC          {sim['auc_str']}")
    print(f"   Average precision {sim['ap']:.4f}")
    print(f"   TPR @ 1% FPR     {sim['tpr_at_fpr_1pct']:.3f}")
    print(f"   TPR @ 10% FPR    {sim['tpr_at_fpr_10pct']:.3f}\n")

    # -- 2. real lenses ------------------------------------------------------
    real = manifest[manifest["split"] == "real_holdout"].reset_index(drop=True)
    if len(real):
        real_scores = score_paths(model, real["path"].tolist(), args.device)
        neg = test[test["label"] == 0].reset_index(drop=True)
        neg_scores = test_scores[(test["label"] == 0).to_numpy()]

        y = np.concatenate([np.ones(len(real)), np.zeros(len(neg))])
        s = np.concatenate([real_scores, neg_scores])

        rep = _curves(y, s, "real SLACS lenses vs test negatives (injected companions + SLACS X)", "real")
        rep["tpr_at_fpr_1pct"] = tpr_at_fpr(y, s, 0.01)[0]
        rep["tpr_at_fpr_10pct"] = tpr_at_fpr(y, s, 0.10)[0]
        rep["recall_at_val_threshold"] = float((real_scores >= threshold).mean())
        rep["median_score_real_lens"] = float(np.median(real_scores))
        rep["median_score_galaxy"] = float(np.median(neg_scores))
        report["real_lenses"] = rep

        print("2. Real SLACS grade-A lenses vs held-out test negatives (galaxies with injected companions + SLACS grade X)")
        print(f"   n = {rep['n_pos']} lenses / {rep['n_neg']} galaxies")
        print(f"   ROC AUC          {rep['auc_str']}")
        print(f"   Average precision {rep['ap']:.4f}")
        print(f"   TPR @ 10% FPR    {rep['tpr_at_fpr_10pct']:.3f}")
        print(f"   Recall at the validation threshold: "
              f"{rep['recall_at_val_threshold']:.3f}")
        print(f"   median score: lens {rep['median_score_real_lens']:.3f}, "
              f"galaxy {rep['median_score_galaxy']:.3f}\n")

        # Recall broken down by the lenses' measured Einstein radius.
        if real["theta_e"].notna().any():
            r = real.copy()
            r["score"] = real_scores
            r["detected"] = r["score"] >= threshold
            big = r[r["theta_e"] >= 1.2]
            small = r[r["theta_e"] < 1.2]
            print(f"   by Einstein radius: "
                  f"theta_e >= 1.2\" -> {big['detected'].mean():.2f} ({len(big)} systems), "
                  f"< 1.2\" -> {small['detected'].mean():.2f} ({len(small)} systems)\n")
            report["real_lenses"]["recall_theta_e_ge_1.2"] = float(big["detected"].mean())
            report["real_lenses"]["recall_theta_e_lt_1.2"] = float(small["detected"].mean())

    # -- 2b. CASTLES lensed quasars ------------------------------------------
    # A second real-lens set with a different selection function. SLACS was
    # found spectroscopically and is biased toward systems too small to
    # resolve; CASTLES systems are lensed *quasars* -- point sources, bright,
    # often 1-3" separations -- so they are the kind of lens an imaging search
    # can actually see. Small sample, but visible, which SLACS is not.
    castles_index = os.path.join(os.path.dirname(config.LENS_CUTOUT_DIR),
                                 "castles", "index.csv")
    if os.path.exists(castles_index):
        castles = pd.read_csv(castles_index)
        castles_scores = score_paths(model, castles["path"].tolist(), args.device)
        neg = test[test["label"] == 0]
        neg_scores = test_scores[(test["label"] == 0).to_numpy()]

        y = np.concatenate([np.ones(len(castles)), np.zeros(len(neg))])
        s = np.concatenate([castles_scores, neg_scores])

        rep = _curves(y, s, "CASTLES lensed quasars vs test negatives (injected companions + SLACS X)", "castles")
        rep["tpr_at_fpr_10pct"] = tpr_at_fpr(y, s, 0.10)[0]
        rep["recall_at_val_threshold"] = float((castles_scores >= threshold).mean())
        rep["median_score"] = float(np.median(castles_scores))
        rep["per_object"] = {n: round(float(v), 4)
                             for n, v in zip(castles["name"], castles_scores)}
        report["castles_quasars"] = rep

        print("2b. CASTLES lensed quasars vs held-out test negatives (galaxies with injected companions + SLACS grade X)")
        print(f"   n = {rep['n_pos']} lenses / {rep['n_neg']} galaxies")
        print(f"   ROC AUC          {rep['auc_str']}")
        print(f"   Recall at the validation threshold: "
              f"{rep['recall_at_val_threshold']:.3f}")
        print(f"   median score {rep['median_score']:.3f}")
        for name, score in sorted(rep["per_object"].items(), key=lambda kv: -kv[1]):
            print(f"      {name:20s} {score:.4f}")
        print()

    # -- 2c. Huang+2021 imaging-selected lenses -------------------------------
    # The benchmark that actually matters. These were found by a neural network
    # looking at Legacy images -- the same survey, the same depth, the same
    # pixel scale -- so unlike SLACS they are visible in the data by
    # construction. Human inspection score >= 3.0 ("grade A").
    huang_index = os.path.join(os.path.dirname(config.LENS_CUTOUT_DIR),
                               "huang", "index.csv")
    if os.path.exists(huang_index):
        huang = pd.read_csv(huang_index)
        huang_scores = score_paths(model, huang["path"].tolist(), args.device)
        neg = test[test["label"] == 0]
        neg_scores = test_scores[(test["label"] == 0).to_numpy()]

        y = np.concatenate([np.ones(len(huang)), np.zeros(len(neg))])
        s_all = np.concatenate([huang_scores, neg_scores])

        rep = _curves(y, s_all, "Huang+2021 lenses vs test negatives (injected companions + SLACS X)", "huang")
        rep["tpr_at_fpr_1pct"] = tpr_at_fpr(y, s_all, 0.01)[0]
        rep["tpr_at_fpr_10pct"] = tpr_at_fpr(y, s_all, 0.10)[0]
        k = int((huang_scores >= threshold).sum())
        p_hat, lo, hi = wilson_interval(k, len(huang_scores))
        rep["recall_at_val_threshold"] = p_hat
        rep["recall_str"] = format_pm(p_hat, lo, hi)
        rep["median_score"] = float(np.median(huang_scores))
        report["huang_lenses"] = rep

        print("2c. Huang+2021 imaging-selected lenses vs held-out test negatives (galaxies with injected companions + SLACS grade X)")
        print(f"   n = {rep['n_pos']} lenses / {rep['n_neg']} galaxies")
        print(f"   ROC AUC          {rep['auc_str']}")
        print(f"   Average precision {rep['ap']:.4f}")
        print(f"   TPR @ 1% FPR     {rep['tpr_at_fpr_1pct']:.3f}")
        print(f"   TPR @ 10% FPR    {rep['tpr_at_fpr_10pct']:.3f}")
        print(f"   Recall at the validation threshold: {rep['recall_str']}")
        print(f"   median score {rep['median_score']:.3f}\n")

    # -- 3. completeness diagnostics ----------------------------------------
    report["completeness"] = completeness_curves(test, test_scores, threshold, "test")

    path = os.path.join(config.REPORT_DIR, "evaluation.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"Report -> {path}")
    print(f"Figures -> {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
