"""
Survey-profile-aware cutout downloader.

Differences from ``src/dataset/download_cutouts.py`` (which stays, for v1):

* the survey is a ``SurveyProfile``, so DR10, DES or SDSS cutouts come from
  the same code with the right pixel scale and band order;
* every stamp is QC'd with ``quality.assess`` and its artefact flags are
  written to the index -- artefact stamps are kept and flagged, because they
  are useful negatives and because dropping them hides real objects;
* the download rate is logged (stamps/s). The draft paper noted it was never
  recorded although it, not inference, sets the cost of a survey-scale search;
* runs resume: stamps already on disk are QC'd, not re-fetched;
* ``fetch_stamp`` is reusable on its own, so scoring by coordinates streams
  stamps straight into the network without writing them first.
"""

import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from src.glass.quality import assess
from src.glass.surveys import get_profile
from src.glass.tables import safe_name

MAX_WORKERS = 6       # the Legacy viewer is a shared public service
RETRIES = 4
BACKOFF = 1.5
TIMEOUT = 90

_session_local = threading.local()


def _session():
    s = getattr(_session_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "GLASS-v2 lens finder (research; contact via repo)"
        _session_local.s = s
    return s


def fits_cube_to_stamp(cube, profile):
    """(bands, H, W) FITS cube -> (H, W, C) float32 in network channel order."""
    cube = np.asarray(cube, dtype=np.float32)
    nb = len(profile.fits_band_order)
    if cube.ndim == 2 and nb == 1:
        cube = cube[None]
    if cube.ndim != 3 or cube.shape[0] != nb:
        raise ValueError(f"expected ({nb}, H, W) cube for {profile.name}, got {cube.shape}")
    return np.stack([cube[i] for i in profile.channel_index()], axis=-1)


def fetch_stamp(ra, dec, profile="legacy_dr9", size=None):
    """
    Download one stamp. Returns (H, W, C) float32 or None.

    Handles HTTP 429 (rate limiting) by backing off rather than burning
    retries, and validates the cube shape before accepting it.
    """
    from astropy.io import fits

    profile = get_profile(profile)
    size = profile.stamp_size if size is None else size
    url = profile.url(ra, dec, size=size)
    for attempt in range(RETRIES):
        try:
            r = _session().get(url, timeout=TIMEOUT)
            if r.status_code == 429:
                time.sleep(BACKOFF * 4 * (attempt + 1))
                continue
            if r.status_code == 200 and len(r.content) > 2880:
                with fits.open(io.BytesIO(r.content)) as hdul:
                    cube = hdul[0].data
                if cube is not None:
                    stamp = fits_cube_to_stamp(cube, profile)
                    if stamp.shape[:2] == (size, size):
                        return stamp
        except Exception:
            pass
        time.sleep(BACKOFF * (attempt + 1))
    return None


def download_set(targets, out_dir, profile="legacy_dr9", min_significance=5.0,
                 max_dead_fraction=0.2, max_workers=MAX_WORKERS, label="targets",
                 keep_unusable=False, extra_columns=None, progress_every=100):
    """
    Download a stamp per row of ``targets`` (``name``, ``ra``, ``dec``) into
    ``out_dir`` and write ``index.csv`` with QC results.

    Rows that fail the hard gate (not covered, no central source) are deleted
    from disk unless ``keep_unusable``; their reason is still recorded in
    ``index_rejected.csv`` so coverage losses can be quantified.
    """
    profile = get_profile(profile)
    os.makedirs(out_dir, exist_ok=True)
    rows = targets.to_dict("records")
    extra_columns = list(extra_columns or [])
    kept, rejected = [], []
    lock = threading.Lock()
    # Rejected stamps are deleted, so without a record a resumed run fetches
    # every one of them again. Remember them across runs.
    cache_path = os.path.join(out_dir, "rejected_cache.txt")
    known_bad = set()
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            known_bad = {ln.strip() for ln in f if ln.strip()}
    rows = [r for r in rows if safe_name(r["name"]) not in known_bad]
    counters = {"done": 0, "fetched": 0}
    t0 = time.time()

    def work(rec):
        name = safe_name(rec["name"])
        path = os.path.join(out_dir, f"{name}.npy")
        fetched = False
        if os.path.exists(path):
            try:
                stamp = np.load(path)
            except Exception:
                stamp = None
        else:
            stamp = None
        if stamp is None:
            stamp = fetch_stamp(float(rec["ra"]), float(rec["dec"]), profile)
            fetched = True
            if stamp is None:
                return None, {"name": name, "ra": rec["ra"], "dec": rec["dec"],
                              "reject_reason": "download_failed"}
            np.save(path, stamp.astype(np.float32))
        qc = assess(stamp, profile.pixel_scale, min_significance=min_significance,
                    max_dead_fraction=max_dead_fraction)
        out = {"name": name, "path": os.path.relpath(path), "ra": float(rec["ra"]),
               "dec": float(rec["dec"]), **{k: v for k, v in qc.items()
                                             if k not in ("finite",)}}
        for c in extra_columns:
            if c in rec and pd.notna(rec[c]):
                out[c] = rec[c]
        with lock:
            counters["fetched"] += int(fetched)
        if not qc["usable"]:
            with lock:
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(name + "\n")
            if not keep_unusable:
                try:
                    os.remove(path)
                except OSError:
                    pass
            return None, out
        return out, None

    print(f"[{profile.name}] {len(rows)} {label} -> {out_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for good, bad in pool.map(work, rows):
            if good is not None:
                kept.append(good)
            if bad is not None:
                rejected.append(bad)
            counters["done"] += 1
            i = counters["done"]
            if i % progress_every == 0 or i == len(rows):
                dt = max(time.time() - t0, 1e-6)
                print(f"  [{i}/{len(rows)}] kept={len(kept)} "
                      f"fetch rate {counters['fetched'] / dt:.2f} stamps/s", flush=True)

    index = pd.DataFrame(kept)
    index.to_csv(os.path.join(out_dir, "index.csv"), index=False)
    pd.DataFrame(rejected).to_csv(os.path.join(out_dir, "index_rejected.csv"), index=False)
    dt = time.time() - t0
    summary = {"label": label, "requested": len(rows), "kept": len(index),
               "rejected": len(rejected), "seconds": round(dt, 1),
               "fetched": counters["fetched"],
               "fetch_rate_per_s": round(counters["fetched"] / max(dt, 1e-6), 3)}
    if rejected:
        summary["reject_reasons"] = (pd.DataFrame(rejected)["reject_reason"]
                                     .value_counts().to_dict())
    print(f"  done: {summary}", flush=True)
    return index, summary
