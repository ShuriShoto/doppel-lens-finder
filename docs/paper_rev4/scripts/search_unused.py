"""
Search the SDSS-selected parent galaxies that GLASS has never seen.

The parent catalogue (data/catalogs/glass/parents.csv) holds 18,294 galaxies. GLASS v2
trained on 5,553 of them and v1 used another set; the 227 held-out search galaxies of
the paper are among v1's. Everything within 3 arcsec of any of those is excluded here,
which leaves about 12,600 galaxies no model has trained on.

Known lenses and candidates are NOT removed (acquire.py removes them from negatives).
They stay in, flagged, because a search that ranks them highly is working, and because
a known lens must never be reported as a new candidate.

Three steps, each resumable:

    python docs/paper_rev4/scripts/search_unused.py targets    (seconds; no download)
    python -u docs/paper_rev4/scripts/search_unused.py download (hours; ~1.4 GB)
    python docs/paper_rev4/scripts/search_unused.py score       (minutes on a GPU)

Outputs: reports/search/targets.csv, data/glass/cutouts/search_unused/ (stamps, index),
reports/search/ranked.csv and reports/search/top_sheet.png.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src import config

PARENTS = os.path.join("data", "catalogs", "glass", "parents.csv")
V2_PARENTS = os.path.join("data", "glass", "cutouts", "parents", "index.csv")
STAMPS = os.path.join("data", "glass", "cutouts", "search_unused")
OUT = os.path.join("reports", "search")
TARGETS = os.path.join(OUT, "targets.csv")


def build_targets():
    from src.glass import acquire
    from src.glass.tables import crossmatch
    p = pd.read_csv(PARENTS)
    v2 = pd.read_csv(V2_PARENTS)
    v1 = pd.concat([pd.read_csv(os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv")),
                    pd.read_csv(os.path.join(config.SEARCH_CUTOUT_DIR, "index.csv"))])
    i2, _ = crossmatch(p["ra"], p["dec"], v2["ra"], v2["dec"], 3.0)
    i1, _ = crossmatch(p["ra"], p["dec"], v1["ra"], v1["dec"], 3.0)
    t = p[(i2 < 0) & (i1 < 0)].copy()
    kra, kdec = acquire.known_lens_positions()
    ik, sep = crossmatch(t["ra"], t["dec"], kra, kdec, 10.0)
    t["known_lens"] = ik >= 0
    t["known_sep_arcsec"] = np.where(ik >= 0, sep, np.nan)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(TARGETS, index=False)
    print(f"{len(p)} parents; {(i2 >= 0).sum()} used by v2, {(i1 >= 0).sum()} by v1; "
          f"{len(t)} never used ({int(t['known_lens'].sum())} within 10 arcsec of a known lens)"
          f" -> {TARGETS}")
    return t


def download(workers):
    from src.glass.download import download_set
    t = pd.read_csv(TARGETS) if os.path.exists(TARGETS) else build_targets()
    _, summary = download_set(
        t, STAMPS, "legacy_dr9", min_significance=8.0, max_workers=workers,
        label="unused parents", extra_columns=["z", "r_mag", "g_mag", "z_mag", "regime",
                                               "objID", "known_lens", "known_sep_arcsec"])
    with open(os.path.join(OUT, "download_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


def score(top):
    import torch
    from src.glass.figures import gallery
    from src.glass.predict import ENSEMBLE_PATH, GlassPredictor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # TF32 off: the stored thresholds come from CPU scores, and TF32 convolutions move
    # scores by up to 6e-4 (enough to cross a threshold); with it off the GPU matches the
    # CPU to 3e-7 (tests/test_frozen.py, 25 Nov 2026).
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gp = GlassPredictor.load(ENSEMBLE_PATH, device=device, tta="d4")
    idx = pd.read_csv(os.path.join(STAMPS, "index.csv"))
    print(f"model {gp.model_id} on {device}; {len(idx)} usable stamps", flush=True)
    parts = []
    for s in range(0, len(idx), 512):
        chunk = idx.iloc[s:s + 512]
        stamps = [np.load(p) for p in chunk["path"]]
        extra = chunk.drop(columns=["name"]).reset_index(drop=True)
        parts.append(gp.score_stamps(stamps, chunk["name"], extra=extra))
        print(f"  scored {min(s + 512, len(idx))}/{len(idx)}", flush=True)
    df = gp.rank(pd.concat(parts, ignore_index=True))
    df.insert(1, "model", gp.model_id)

    # Every published lens and candidate (known_lenses.py), not only the training catalogues.
    from src.glass.tables import crossmatch
    kl_path = os.path.join("data", "catalogs", "glass", "known_lenses.csv")
    if os.path.exists(kl_path):
        kl = pd.read_csv(kl_path)
        ik, sep = crossmatch(df["ra"], df["dec"], kl["ra"], kl["dec"], 5.0)
        df["published_match"] = np.where(ik >= 0, kl["catalog"].to_numpy()[np.clip(ik, 0, None)], "")
        df["published_sep_arcsec"] = np.where(ik >= 0, sep, np.nan)
        df["known_lens"] = df["known_lens"].astype(bool) | (ik >= 0)

    # Conformal p-value against the validation plain galaxies, and the number of plain
    # galaxies of this search expected at or above each score by chance.
    n_cal = int(gp.cal.get("val_counts", {}).get("plain", 0))
    if n_cal:
        df["p_conformal"] = (1 + np.rint(df["fpr_plain"] * n_cal)) / (n_cal + 1)
        df["expected_false_at_or_above"] = df["fpr_plain"] * len(df)
    df.to_csv(os.path.join(OUT, "ranked.csv"), index=False)
    bands = df["band"].value_counts().to_dict()
    known = df[df["known_lens"].astype(bool)]
    print(f"bands: {bands}")
    print(f"known lenses in sample: {len(known)}; their ranks: {known['rank'].tolist()}")
    show = ["rank", "name", "score", "fpr_plain", "band", "theta_e", "configuration",
            "known_lens", "artefact_reason"]
    print(df[[c for c in show if c in df]].head(top).to_string(index=False))
    head = df.head(top).copy()
    head["stamp_index"] = range(len(head))
    gallery([np.load(p) for p in head["path"]], head, os.path.join(OUT, "top_sheet.png"),
            f"GLASS {gp.model_id}: top {len(head)} of {len(df)} unused SDSS galaxies")
    print(f"-> {OUT}/ranked.csv, top_sheet.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["targets", "download", "score"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--top", type=int, default=60)
    a = ap.parse_args()
    {"targets": build_targets, "download": lambda: download(a.workers),
     "score": lambda: score(a.top)}[a.step]()


if __name__ == "__main__":
    main()
