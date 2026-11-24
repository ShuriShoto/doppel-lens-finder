"""
Calibrate an ensemble on the validation split and write ``ensemble.json``.

    python -m src.glass.calibrate models/glass/glass_s*.pt

Everything here uses validation data only -- never an evaluation set:

* **Platt scaling** of the ensemble's mean logit, fitted with class-balanced
  weights, so ``score`` is P(lens) for equal priors. v1 reported raw sigmoid
  outputs whose expected calibration error was 0.12 (draft paper 5.6.1).
  ``p_lens_sky`` then applies Bayes' rule for any stated prevalence.
* **Survival tables**: for every score, the fraction of validation plain
  galaxies (and of all validation negatives, hard ones included) scoring at
  least that high, and the fraction of simulated and real validation lenses
  that do. A candidate's ``fpr_plain`` is read off these.
* **Operating thresholds** at 10%, 1% and 0.1% FPR over all validation
  negatives, each flagged resolvable or not (>= 10 negatives above it). v1's
  241 validation negatives could not resolve 0.1% at all.
* **Out-of-distribution reference**: mean and shrunk covariance of member 0's
  pooled features over real validation stamps, and the sorted Mahalanobis
  distances, so a new stamp can be placed as a percentile.
"""

import argparse
import json
import os

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from src.glass.data import BankDataset, load_bank
from src.glass.metrics import resolvable, threshold_at_fpr
from src.glass.predict import ENSEMBLE_PATH, MODEL_DIR, GlassPredictor


def calibrate(members, out=ENSEMBLE_PATH, batch=256, tta="d4", sim_only=False):
    """
    ``sim_only``: leave the real validation lenses out, so a simulation-only
    model is calibrated without seeing a real lens either.
    """
    gp = GlassPredictor(members, tta=tta)
    X, meta = load_bank()
    groups = None
    if sim_only:
        from src.glass.data import GROUP_SHARES
        groups = [k for k in GROUP_SHARES if k != "real_lens"]
    va = BankDataset("val", train_mode=False, bank=(X, meta), input_size=gp.profile.input_size,
                     groups=groups)
    stamps = [np.asarray(X[r], dtype=np.float32) for r in va.rows]
    print(f"scoring {len(stamps)} validation stamps with {len(members)} member(s), tta={tta}",
          flush=True)
    raw = gp.raw(stamps, batch_size=batch, want_features=True)
    logit = raw["logit"].mean(0)
    y = va.labels.astype(int)
    g = va.meta["group"].to_numpy()

    # Platt scaling with class-balanced sample weights (equal-prior probability).
    lr = LogisticRegression(C=1e4, class_weight="balanced", max_iter=1000)
    lr.fit(logit[:, None], y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    p = 1 / (1 + np.exp(-(a * logit + b)))

    grid = np.linspace(0, 1, 2001)

    def surv(sel):
        s = np.sort(p[sel])
        if len(s) == 0:
            return [float("nan")] * len(grid)
        return (1.0 - np.searchsorted(s, grid, side="left") / len(s)).tolist()

    neg = y == 0
    plain = g == "plain"
    sim = g == "sim"
    real = g == "real_lens"
    survival = {"scores": grid.tolist(), "fpr_plain": surv(plain), "fpr_all_neg": surv(neg),
                "completeness_sim": surv(sim), "completeness_real": surv(real)}

    thresholds = {}
    for name, f in (("candidate", 0.10), ("high", 0.01), ("very_high", 0.001)):
        thr = threshold_at_fpr(p[neg], f)
        thresholds[name] = {"fpr": f, "score": thr,
                            "resolvable": bool(resolvable(int(neg.sum()), f)),
                            "fpr_plain_at_threshold": float((p[plain] > thr).mean()),
                            "completeness_sim": float((p[sim] > thr).mean()),
                            "completeness_real": float((p[real] > thr).mean()) if real.any() else None}

    # OOD reference on real validation stamps (member 0's feature space).
    feats = raw["features"][0]
    ref = np.isin(g, ["plain", "real_lens", "real_contaminant", "real_artefact"])
    lw = LedoitWolf().fit(feats[ref])
    d = feats[ref] - lw.location_
    d2 = np.sort(np.einsum("ij,jk,ik->i", d, lw.precision_, d))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ood_path = os.path.join(os.path.dirname(out), "ood_reference.npz")
    np.savez(ood_path, mean=lw.location_, precision=lw.precision_, d2_sorted=d2)

    from src.glass.metrics import expected_calibration_error, safe_auc
    # ECE on a class-balanced resample of the validation split.
    rng = np.random.default_rng(0)
    pos, negi = np.where(y == 1)[0], np.where(y == 0)[0]
    k = min(len(pos), len(negi))
    bal = np.concatenate([rng.choice(pos, k, False), rng.choice(negi, k, False)])
    ece_raw, _ = expected_calibration_error(y[bal], 1 / (1 + np.exp(-logit[bal])))
    ece_cal, rel = expected_calibration_error(y[bal], p[bal])

    ens = {"members": [os.path.relpath(m, os.path.dirname(out)) for m in members],
           "survey": gp.profile.name, "tta": tta, "sim_only": bool(sim_only),
           "calibration": {"platt": {"a": a, "b": b}, "thresholds": thresholds,
                           "survival": survival,
                           "ood_path": os.path.relpath(ood_path, os.path.dirname(out)),
                           "ece_balanced_raw": ece_raw, "ece_balanced_calibrated": ece_cal,
                           "reliability_balanced": rel,
                           "val_counts": {k: int(v) for k, v in
                                          zip(*np.unique(g, return_counts=True))},
                           "val_auc": safe_auc(y, p)}}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ens, f, indent=1)
    print(json.dumps({"platt": ens["calibration"]["platt"], "thresholds": thresholds,
                      "ece_raw": ece_raw, "ece_calibrated": ece_cal}, indent=1))
    return ens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("members", nargs="+")
    ap.add_argument("--out", default=ENSEMBLE_PATH)
    ap.add_argument("--tta", default="d4", choices=["d4", "none"])
    ap.add_argument("--sim-only", action="store_true",
                    help="calibrate without the real validation lenses")
    args = ap.parse_args()
    calibrate([os.path.abspath(m) for m in args.members], args.out, tta=args.tta,
              sim_only=args.sim_only)


if __name__ == "__main__":
    main()
