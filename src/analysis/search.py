"""
Rank a set of cutouts for lens candidates.

Replaces rank_unlabeled.py and rank_folder.py. Three things were wrong with
the old search, in descending order of severity.

1. It searched blank sky. ``data/unlabeled`` was produced by
   ``download_unlabeled.py``, which draws uniformly random RA/Dec:

       ra  = random.uniform(120, 240)
       dec = random.uniform(-1, 60)

   The stored coordinates confirm it -- perfectly flat histograms across the
   full range. Stacking those 1500 stamps shows no central source at all, so
   there was nothing at the centre of any of them to classify. A companion
   script, ``download_unlabeled_specobj.py``, did query real galaxy positions,
   but it wrote to the same directory with the same filename pattern and was
   evidently never the one that ran. This is why the search returned a maximum
   probability of 0.71 and zero candidates above threshold, and why the
   spectroscopic follow-up found no spectra for the top hits.

2. The quasar veto was dead code:

       u_mag = None; g_mag = None; r_mag = None
       if quasar_color_veto(u_mag, g_mag, r_mag): prob *= 0.5

   ``quasar_color_veto`` returns False whenever any input is None, so the
   branch could never be taken. Photometry is now taken from the target
   catalogue where available, and the veto only applies when colours exist.

3. The thresholds (0.95 strong, 0.85 weak) were picked by eye with no
   reference to any measured false-positive rate. They are now derived from
   the validation split at a stated FPR.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch

from src import config
from src.analysis.evaluate import load_model, score_paths
from src.dataset.stamps import load_stamp
from src.training.train import tpr_at_fpr


def operating_threshold(model, target_fpr, device="cpu"):
    """Score threshold giving ``target_fpr`` on the validation split."""
    manifest = pd.read_csv(config.MANIFEST_PATH)
    val = manifest[manifest["split"] == "val"].reset_index(drop=True)
    scores = score_paths(model, val["path"].tolist(), device)
    tpr, threshold = tpr_at_fpr(val["label"].to_numpy(), scores, target_fpr)
    return float(threshold), float(tpr)


def artifact_flags(path, saturated_fraction=0.02):
    """
    Cheap rejection of stamps dominated by a saturated star or a bad column.

    The old check was ``tensor.max() > 0.98`` on a [0,1] image, i.e. "does any
    single pixel hit 250/255". A single hot pixel triggered it, while a stamp
    half-covered by a diffraction spike at 200 DN passed. Here we look at the
    *fraction* of very bright pixels and the fraction of exactly-zero (masked
    or uncovered) pixels.

    Linear flux has no fixed saturation value, so "very bright" is defined
    relative to the stamp's own sky noise.
    """
    stamp = load_stamp(path)
    grey = stamp.mean(axis=-1)

    med = np.median(grey)
    sigma = 1.4826 * np.median(np.abs(grey - med))
    frac_bright = float(np.mean(grey - med > 200 * sigma)) if sigma > 0 else 1.0
    frac_dead = float(np.mean(np.all(stamp == 0.0, axis=-1)))

    return {
        "frac_saturated": frac_bright,
        "frac_dead": frac_dead,
        "rejected": bool(frac_bright > saturated_fraction or frac_dead > 0.2),
    }


def quasar_like(row):
    """
    Quasar colour cut, applied only when photometry is actually present.

    Unresolved quasars and blue point sources are the dominant contaminant in
    any blue-excess lens search. Returns None when colours are unavailable so
    the caller can distinguish "not a quasar" from "we do not know".
    """
    if not all(c in row and pd.notna(row[c]) for c in ("u_mag", "g_mag", "r_mag")):
        return None
    return bool((row["u_mag"] - row["g_mag"]) < 0.6 and (row["g_mag"] - row["r_mag"]) < 0.4)


def search(index_path, target_fpr=0.01, top_n=100, device="cpu",
           checkpoint=None):
    checkpoint = checkpoint or config.DETECTION_CHECKPOINT_PATH
    model, _ = load_model(checkpoint, device)

    threshold, val_tpr = operating_threshold(model, target_fpr, device)
    print(f"Operating point: threshold {threshold:.4f} "
          f"(= {target_fpr:.1%} FPR on validation, {val_tpr:.1%} completeness)\n")

    targets = pd.read_csv(index_path)
    if "path" not in targets.columns:
        raise ValueError(f"{index_path} needs a 'path' column")

    print(f"Scoring {len(targets)} stamps from {index_path}")
    scores = score_paths(model, targets["path"].tolist(), device)
    targets = targets.assign(score=scores)

    flags = pd.DataFrame([artifact_flags(p) for p in targets["path"]])
    targets = pd.concat([targets.reset_index(drop=True), flags], axis=1)

    targets["quasar_like"] = [quasar_like(r) for _, r in targets.iterrows()]

    targets["candidate"] = (
        (targets["score"] >= threshold)
        & (~targets["rejected"])
        & (targets["quasar_like"] != True)  # noqa: E712 -- None must not match
    )

    ranked = targets.sort_values("score", ascending=False).reset_index(drop=True)

    os.makedirs(config.REPORT_DIR, exist_ok=True)
    out = os.path.join(config.REPORT_DIR, "ranked_candidates.csv")
    ranked.to_csv(out, index=False)

    n_cand = int(ranked["candidate"].sum())
    print(f"\nscore range {ranked['score'].min():.4f} - {ranked['score'].max():.4f}")
    print(f"above threshold:      {int((ranked['score'] >= threshold).sum())}")
    print(f"  rejected as artifact: {int(ranked['rejected'].sum())}")
    print(f"  rejected as quasar:   {int((ranked['quasar_like'] == True).sum())}")
    print(f"surviving candidates: {n_cand}")
    print(f"\nranked list -> {out}")

    cols = [c for c in ("name", "ra", "dec", "score", "candidate") if c in ranked.columns]
    print(f"\nTop {min(top_n, 15)}:")
    print(ranked[cols].head(min(top_n, 15)).to_string(index=False))

    contact_sheet(ranked.head(min(top_n, 36)),
                  os.path.join(config.REPORT_DIR, "top_candidates.png"))
    return ranked


def contact_sheet(rows, out_path, cols=6, thumb=96):
    """Grid of the highest-scoring stamps, for eyeballing."""
    from src.dataset.transforms import asinh_stretch

    if len(rows) == 0:
        return

    n_rows = (len(rows) + cols - 1) // cols
    sheet = np.zeros((n_rows * thumb, cols * thumb, 3), dtype=np.uint8)

    from PIL import Image

    for i, path in enumerate(rows["path"]):
        vis = (np.clip(asinh_stretch(load_stamp(path)), 0, 1) * 255).astype(np.uint8)
        vis = np.asarray(Image.fromarray(vis).resize((thumb, thumb), Image.LANCZOS))
        r, c = divmod(i, cols)
        sheet[r * thumb:(r + 1) * thumb, c * thumb:(c + 1) * thumb] = vis

    Image.fromarray(sheet).save(out_path)
    print(f"contact sheet -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index", nargs="?", default=os.path.join(config.SEARCH_CUTOUT_DIR, "index.csv"),
                    help="index.csv produced by download_cutouts")
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint", default=config.DETECTION_CHECKPOINT_PATH)
    args = ap.parse_args()

    search(args.index, target_fpr=args.fpr, top_n=args.top_n,
           device=args.device, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
