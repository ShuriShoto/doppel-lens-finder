"""
Build the training manifest.

Fixes two structural problems with the old split scripts.

Leakage. ``LensDataset`` mapped the folder ``lens_real_sdss`` to label 1, and
that folder existed under both ``data/processed/train/`` and
``data/processed/test_real/``. All 19 files were byte-identical between the
two (verified by checksum), so every "real lens" the model was evaluated on
was an image it had already been trained on. Separately, ``split_train_test.py``
called ``random.shuffle`` before ``random.seed`` had any effect on the class
loop ordering and moved files in place, so re-running it reshuffled an already
split dataset.

Confounding. ``evaluate_realset.py`` compared CASTLES lenses against SDSS
non-lenses. CASTLES is Hubble: ~0.05"/px, different PSF, different noise,
different detector. A classifier can separate those two populations perfectly
without ever looking at a lens. That number measured telescope, not lensing.

The scheme here:

  * Each parent galaxy is assigned to exactly one split, by a stable hash of
    its name. Nothing about a parent can appear in two splits.
  * Within its split a parent contributes a matched pair: one negative (the
    galaxy as observed) and one positive (the same stamp with a simulated arc
    injected). Because the pair shares a background, noise field, neighbours
    and deflector, the *only* difference is the arc -- so the network cannot
    reach the label through any shortcut.
  * SLACS grade-X systems (spectroscopic lens candidates that imaging
    refuted) are added as hard negatives.
  * SLACS grade-A systems are held out entirely as a real-lens test set. They
    are never trained on, never validated on, and never used to pick a
    threshold.
"""

import argparse
import hashlib
import os

import numpy as np
import pandas as pd

from src.config import (
    GALAXY_CUTOUT_DIR, LENS_CUTOUT_DIR, SIM_DIR, MANIFEST_PATH, RANDOM_SEED,
)
from src.dataset.lens_simulation import simulate, inject_companion
from src.dataset.stamps import load_stamp, save_stamp

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_split(name):
    """
    Deterministic split assignment from a stable hash of the parent name.

    Hashing rather than shuffling means the assignment does not change when
    stamps are added or removed, so a model trained last week is still being
    evaluated on data it has not seen.
    """
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()
    u = int(digest[:8], 16) / 0xFFFFFFFF

    cumulative = 0.0
    for split, frac in SPLIT_FRACTIONS.items():
        cumulative += frac
        if u < cumulative:
            return split
    return "test"


def _load_index(directory):
    path = os.path.join(directory, "index.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run `python -m src.dataset.download_cutouts` first")
    return pd.read_csv(path)


def build(sims_per_galaxy=1, companion_fraction=0.5, seed=RANDOM_SEED):
    os.makedirs(SIM_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)

    galaxies = _load_index(GALAXY_CUTOUT_DIR)
    rows = []

    n_failed = 0
    for rec in galaxies.to_dict("records"):
        name = rec["name"]
        split = assign_split(name)
        stamp = load_stamp(rec["path"])

        # Negative. Half are the galaxy exactly as observed; half get an
        # unlensed blue companion matched to the positives in colour and
        # brightness, so that "blue flux near a red galaxy" carries no
        # information about the label and only lensing morphology does.
        if rng.random() < companion_fraction:
            composite, achieved = inject_companion(stamp, rng)
        else:
            composite, achieved = None, None

        if composite is not None:
            neg_path = os.path.join(SIM_DIR, f"{name}_companion.npy")
            save_stamp(neg_path, composite)
            rows.append({
                "path": os.path.relpath(neg_path), "label": 0, "split": split,
                "source": "companion", "parent": name,
                "central_sigma": rec.get("central_sigma", np.nan),
                "theta_e": np.nan, "lens_q": np.nan, "ellipticity": np.nan,
                "shear": np.nan, "src_offset": np.nan, "src_re": np.nan,
                "arc_contrast": np.nan, "peak_snr": round(achieved, 2),
            })
        else:
            rows.append({
                "path": rec["path"], "label": 0, "split": split,
                "source": "galaxy", "parent": name,
                "central_sigma": rec.get("central_sigma", np.nan),
                "theta_e": np.nan, "peak_snr": np.nan,
            })

        # Positive(s): the same stamp with a ray-traced arc added.
        for k in range(sims_per_galaxy):
            composite, params, achieved = simulate(stamp, rng)
            if composite is None:
                n_failed += 1
                continue

            sim_path = os.path.join(SIM_DIR, f"{name}_sim{k}.npy")
            save_stamp(sim_path, composite)

            # Record every generated parameter, not just theta_E. RQ1 needs to
            # bin recovery accuracy by lens ellipticity, and the covariates
            # (shear, source offset, source size) are what a reviewer will ask
            # about when a trend appears.
            rows.append({
                "path": os.path.relpath(sim_path), "label": 1, "split": split,
                "source": "sim", "parent": name,
                "central_sigma": rec.get("central_sigma", np.nan),
                "theta_e": round(params.theta_e, 4),
                "lens_q": round(params.lens_q, 4),
                "ellipticity": round(1.0 - params.lens_q, 4),
                "shear": round(float(np.hypot(params.shear_g1, params.shear_g2)), 4),
                "src_offset": round(float(np.hypot(params.src_x, params.src_y)), 4),
                "src_re": round(params.src_re, 4),
                "arc_contrast": round(params.arc_contrast, 4),
                "peak_snr": round(achieved, 2),
            })

    # Hard negatives: imaging-refuted SLACS candidates.
    try:
        lenses = _load_index(LENS_CUTOUT_DIR)
    except FileNotFoundError:
        lenses = pd.DataFrame(columns=["name", "path"])

    for rec in lenses.to_dict("records"):
        name = str(rec["name"])
        if name.startswith("X_"):
            rows.append({
                "path": rec["path"], "label": 0, "split": assign_split(name),
                "source": "slacs_rejected", "parent": name,
                "central_sigma": rec.get("central_sigma", np.nan),
                "theta_e": np.nan, "peak_snr": np.nan,
            })
        elif name.startswith("A_"):
            # Held out completely: this is the only honest measure of whether
            # anything learned from simulations transfers to real lenses.
            rows.append({
                "path": rec["path"], "label": 1, "split": "real_holdout",
                "source": "slacs_confirmed", "parent": name,
                "central_sigma": rec.get("central_sigma", np.nan),
                "theta_e": rec.get("theta_e", np.nan), "peak_snr": np.nan,
            })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_PATH, index=False)

    # --- integrity checks -------------------------------------------------
    parents = manifest[manifest["split"] != "real_holdout"].groupby("parent")["split"].nunique()
    assert (parents <= 1).all(), "a parent leaked across splits"

    paths = manifest["path"]
    assert paths.is_unique, "duplicate paths in manifest"

    print(f"Manifest -> {MANIFEST_PATH}")
    if n_failed:
        print(f"  {n_failed} simulations failed to render and were skipped")
    print()
    summary = (manifest.groupby(["split", "label"]).size()
               .unstack(fill_value=0).rename(columns={0: "negative", 1: "positive"}))
    print(summary.to_string())
    print()
    print("sources:")
    print(manifest["source"].value_counts().to_string())

    sims = manifest[manifest["source"] == "sim"]
    if len(sims):
        print(f"\nsimulated arcs: theta_e {sims.theta_e.min():.2f}-{sims.theta_e.max():.2f}\" "
              f"(median {sims.theta_e.median():.2f}\"), "
              f"peak SNR {sims.peak_snr.min():.1f}-{sims.peak_snr.max():.1f} "
              f"(median {sims.peak_snr.median():.1f})")

    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sims-per-galaxy", type=int, default=1)
    ap.add_argument("--companion-fraction", type=float, default=0.5,
                    help="share of negatives given an unlensed blue companion")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()
    build(sims_per_galaxy=args.sims_per_galaxy,
          companion_fraction=args.companion_fraction, seed=args.seed)


if __name__ == "__main__":
    main()
