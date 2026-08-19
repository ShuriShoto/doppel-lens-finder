"""
Cutout downloader with verification.

Replaces eight near-duplicate download_*.py scripts that differed only in
hard-coded paths and pixel scales, and that all shared the same fatal
acceptance test:

    if r.status_code != 200 or len(r.content) < 3000:
        skip

"Is the JPEG bigger than 3 kB" says nothing about whether the object we asked
for is in the frame. Blank sky compresses to more than 3 kB once noise is
included, so every blank field passed. Here a stamp is only kept if there is
an actual detected source within 2" of the centre, and the measured central
significance is written to the index so downstream code can cut on it.
"""

import argparse
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from scipy.ndimage import gaussian_filter

from src.dataset.stamps import fits_to_stamp, is_usable, load_stamp, save_stamp
from src.config import (
    CUTOUT_BASE_URL,
    CUTOUT_LAYER,
    PIXEL_SCALE,
    CUTOUT_SIZE,
    GALAXY_CUTOUT_DIR,
    LENS_CUTOUT_DIR,
    SEARCH_CUTOUT_DIR,
)

# Be polite: the Legacy viewer is a shared public service.
MAX_WORKERS = 6
RETRIES = 3
BACKOFF = 1.5
TIMEOUT = 90


def cutout_url(ra, dec, layer=CUTOUT_LAYER, pixscale=PIXEL_SCALE, size=CUTOUT_SIZE,
               bands="grz"):
    """
    FITS cutout URL.

    The JPEG endpoint (``jpeg-cutout``) returns 8-bit RGB that the service has
    already asinh-stretched, which throws away the dynamic range a faint-arc
    search needs. ``fits-cutout`` returns float32 nanomaggies per band at the
    same position and scale.
    """
    return (f"{CUTOUT_BASE_URL}?ra={ra:.6f}&dec={dec:.6f}"
            f"&layer={layer}&pixscale={pixscale}&size={size}&bands={bands}")


def central_significance(stamp, radius_arcsec=2.0):
    """
    Detection significance of whatever sits at the stamp centre, in units of
    the sky noise.

    This is the acceptance test the original scripts were missing -- they kept
    any response over 3 kB, which blank sky passes. Returns (significance,
    dead_fraction), where dead_fraction is the share of exactly-zero pixels.
    Legacy returns those for uncovered sky, and in linear units that is
    unambiguous: real sky always carries noise, so an exactly-zero pixel is
    missing data rather than a faint one.
    """
    grey = np.asarray(stamp, dtype=np.float64).mean(axis=-1)

    dead_fraction = float(np.mean(np.all(np.asarray(stamp) == 0.0, axis=-1)))

    med = np.median(grey)
    mad = np.median(np.abs(grey - med))
    sigma = 1.4826 * mad
    if sigma <= 0:
        return 0.0, dead_fraction

    smoothed = gaussian_filter(grey, 1.0)
    n = grey.shape[0]
    r = int(round(radius_arcsec / PIXEL_SCALE))
    c = n // 2
    core = smoothed[max(c - r, 0):c + r + 1, max(c - r, 0):c + r + 1]

    return float((core.max() - med) / sigma), dead_fraction


def fetch_one(ra, dec, layer=CUTOUT_LAYER):
    """Return an (H, W, 3) float32 stamp, or None if no usable one came back."""
    from astropy.io import fits

    expected = CUTOUT_SIZE * CUTOUT_SIZE * 3 * 4
    for attempt in range(RETRIES):
        try:
            r = requests.get(cutout_url(ra, dec, layer=layer), timeout=TIMEOUT)
            # A 429 means we are pushing the shared service too hard; back off
            # rather than burning the retry budget.
            if r.status_code == 429:
                time.sleep(BACKOFF * 4 * (attempt + 1))
                continue
            if r.status_code == 200 and len(r.content) >= expected:
                cube = fits.open(io.BytesIO(r.content))[0].data
                if cube is not None and cube.shape == (3, CUTOUT_SIZE, CUTOUT_SIZE):
                    return fits_to_stamp(cube)
        except Exception:                              # network flake, retry
            pass
        time.sleep(BACKOFF * (attempt + 1))
    return None


def download_set(targets, out_dir, min_significance=8.0, max_significance=None,
                 max_dead_fraction=0.2, layer=CUTOUT_LAYER, label="targets"):
    """
    Download one stamp per row of ``targets`` (needs name/ra/dec columns).

    Writes .npy float32 stamps plus an index.csv recording the quality
    measurements, so downstream code can cut on central significance without
    re-measuring it.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = targets.to_dict("records")
    results = []

    def work(rec):
        name = str(rec["name"]).strip().replace("/", "_").replace(" ", "_")
        path = os.path.join(out_dir, f"{name}.npy")

        if os.path.exists(path):
            stamp = load_stamp(path)
        else:
            stamp = fetch_one(float(rec["ra"]), float(rec["dec"]), layer=layer)
            if stamp is None:
                return None
            save_stamp(path, stamp)

        sig, dead = central_significance(stamp)
        keep = (sig >= min_significance and dead <= max_dead_fraction
                and is_usable(stamp, max_dead_fraction)
                and (max_significance is None or sig <= max_significance))
        if not keep:
            os.remove(path)
            return None

        out = {"name": name, "path": os.path.relpath(path),
               "ra": float(rec["ra"]), "dec": float(rec["dec"]),
               "central_sigma": round(sig, 2), "dead_fraction": round(dead, 3)}
        for extra in ("z", "z_lens", "theta_e", "q_sie", "grade", "r_mag"):
            if extra in rec and pd.notna(rec[extra]):
                out[extra] = rec[extra]
        return out

    print(f"Downloading {len(rows)} {label} -> {out_dir}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for i, res in enumerate(pool.map(work, rows), 1):
            if res is not None:
                results.append(res)
            if i % 100 == 0 or i == len(rows):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  [{i}/{len(rows)}] kept={len(results)} "
                      f"({rate:.1f}/s)", flush=True)

    index = pd.DataFrame(results)
    index_path = os.path.join(out_dir, "index.csv")
    index.to_csv(index_path, index=False)

    rejected = len(rows) - len(index)
    print(f"  kept {len(index)}, rejected {rejected} "
          f"({rejected / max(len(rows), 1):.0%}) -> {index_path}")
    return index


def main():
    from src.dataset.catalogs import (
        fetch_slacs, slacs_confirmed, slacs_rejected, fetch_deflector_like_galaxies,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--galaxies", type=int, default=3000,
                    help="number of deflector-like galaxies to attempt")
    ap.add_argument("--search-set", type=int, default=0,
                    help="additionally download N galaxies disjoint from the "
                         "training sample, to search over")
    ap.add_argument("--layer", default=CUTOUT_LAYER)
    ap.add_argument("--skip-lenses", action="store_true")
    ap.add_argument("--skip-galaxies", action="store_true")
    args = ap.parse_args()

    if not args.skip_lenses:
        slacs = fetch_slacs()
        confirmed = slacs_confirmed(slacs)
        rejected = slacs_rejected(slacs)

        confirmed = confirmed.assign(name="A_" + confirmed["name"].astype(str))
        rejected = rejected.assign(name="X_" + rejected["name"].astype(str))
        lens_targets = pd.concat([confirmed, rejected], ignore_index=True)

        # Confirmed lenses are precious and few: accept a lower central
        # significance rather than throw away a real system over a marginal
        # detection of its deflector.
        download_set(lens_targets, LENS_CUTOUT_DIR, min_significance=5.0,
                     layer=args.layer, label="SLACS systems")

    all_gals = fetch_deflector_like_galaxies(n=max(args.galaxies * 2, 6000))
    training_sample = all_gals.sample(n=min(args.galaxies, len(all_gals)), random_state=0)

    if not args.skip_galaxies:
        # Upper cut as well as a lower one: a saturated star at the centre is
        # not a deflector, and because arc brightness is scaled to the central
        # object it would generate an absurdly bright simulated "arc".
        download_set(training_sample, GALAXY_CUTOUT_DIR, min_significance=8.0,
                     max_significance=800.0,
                     layer=args.layer, label="deflector-like galaxies")

    if args.search_set:
        # Strictly disjoint from the training sample: a search run over objects
        # the model has already seen tells you nothing about how it will behave
        # on new sky.
        held_out = all_gals.drop(index=training_sample.index)
        held_out = held_out.sample(n=min(args.search_set, len(held_out)), random_state=1)
        download_set(held_out, SEARCH_CUTOUT_DIR, min_significance=8.0,
                     max_significance=800.0,
                     layer=args.layer, label="held-out search targets")


if __name__ == "__main__":
    main()
