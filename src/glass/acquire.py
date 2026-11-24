"""
Fetch catalogues and download every stamp set GLASS v2 trains or evaluates on.

    python -m src.glass.acquire                 # everything, resumable
    python -m src.glass.acquire --parents 6000  # how many new parents to try

Sets, in download order (most valuable first, so a partial run is useful):

  lenses_train   real lens candidates disjoint from every evaluation set
  contaminants   Galaxy Zoo DECaLS spirals, edge-on discs, mergers, artefacts
  parents        massive galaxies across the sky: backgrounds for simulated
                 lenses and, unmodified, the bulk of the negative class

Evaluation stamps already on disk from v1 (Huang+21 grade >= 3, SLACS,
CASTLES, the held-out search galaxies) are reused as they are: same survey,
same size, same units.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src import config
from src.glass import catalogs
from src.glass.download import download_set
from src.glass.tables import crossmatch

DATA_DIR = os.path.join(config.PROJECT_ROOT, "data", "glass")
CUTOUT_DIR = os.path.join(DATA_DIR, "cutouts")


def known_lens_positions():
    """Every lens or candidate we know of, to keep them out of the negatives."""
    from src.dataset.catalogs import fetch_slacs
    frames = [catalogs.huang2021()[["ra", "dec"]],
              catalogs.fetch_huang2020()[["ra", "dec"]],
              catalogs.fetch_jacobs2019()[["ra", "dec"]],
              fetch_slacs()[["ra", "dec"]],
              pd.read_csv(os.path.join(config.CATALOG_DIR, "castles_lensed_quasars.csv"))[["ra", "dec"]]]
    allpos = pd.concat(frames, ignore_index=True).dropna()
    return allpos["ra"].to_numpy(float), allpos["dec"].to_numpy(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survey", default="legacy_dr9")
    ap.add_argument("--parents", type=int, default=6000,
                    help="new parent galaxies to attempt (about half survive QC)")
    ap.add_argument("--contaminants-per-class", type=int, default=450)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["lenses_train", "contaminants", "parents"])
    args = ap.parse_args()

    os.makedirs(CUTOUT_DIR, exist_ok=True)
    summaries = {}
    kra, kdec = known_lens_positions()

    if "lenses_train" not in args.skip:
        lenses = catalogs.training_lenses()
        print(f"training-lens pool after exclusions: {len(lenses)}", flush=True)
        _, summaries["lenses_train"] = download_set(
            lenses, os.path.join(CUTOUT_DIR, "lenses_train"), args.survey,
            min_significance=5.0, max_workers=args.workers, label="training lenses",
            extra_columns=["grade", "catalog", "weight", "z_lens"])

    if "contaminants" not in args.skip:
        cont = catalogs.fetch_contaminants(per_class=args.contaminants_per_class)
        idx, _ = crossmatch(cont["ra"], cont["dec"], kra, kdec, 10.0)
        cont = cont[idx < 0].reset_index(drop=True)
        _, summaries["contaminants"] = download_set(
            cont, os.path.join(CUTOUT_DIR, "contaminants"), args.survey,
            min_significance=5.0, max_workers=args.workers, label="contaminants",
            extra_columns=["contaminant", "z"])

    if "parents" not in args.skip:
        parents = catalogs.fetch_parents()
        # Never let a known lens or candidate become a "negative".
        idx, _ = crossmatch(parents["ra"], parents["dec"], kra, kdec, 10.0)
        parents = parents[idx < 0]
        # Nor duplicate a v1 parent or a held-out search galaxy.
        v1 = pd.concat([pd.read_csv(os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv")),
                        pd.read_csv(os.path.join(config.SEARCH_CUTOUT_DIR, "index.csv"))])
        idx, _ = crossmatch(parents["ra"], parents["dec"], v1["ra"], v1["dec"], 3.0)
        parents = parents[idx < 0]
        # Balance the two redshift regimes, then sample across the sky.
        rng = np.random.default_rng(config.RANDOM_SEED)
        per = args.parents // 2
        pick = []
        for _, grp in parents.groupby("regime"):
            pick.append(grp.sample(n=min(per, len(grp)), random_state=int(rng.integers(1e6))))
        parents = pd.concat(pick).sample(frac=1.0, random_state=1).reset_index(drop=True)
        print(f"parents to attempt: {len(parents)} "
              f"({parents['regime'].value_counts().to_dict()})", flush=True)
        _, summaries["parents"] = download_set(
            parents, os.path.join(CUTOUT_DIR, "parents"), args.survey,
            min_significance=8.0, max_workers=args.workers, label="parents",
            extra_columns=["z", "r_mag", "g_mag", "z_mag", "regime"])

    with open(os.path.join(DATA_DIR, "acquire_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2, default=str)
    print(json.dumps(summaries, indent=2, default=str))


if __name__ == "__main__":
    main()
