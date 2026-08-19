"""
Spectroscopic cross-match for ranked candidates.

Replaces spec_check_top_candidates.py, which queried
``skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SpectroSearch``. That host is
currently unreachable (read timeouts across DR16/17/18), and the old script had
no fallback: every request raised, every row was recorded as "no spectra", and
the summary reported 0 matches as though that were a measurement. Here the
cross-match goes through VizieR, and a failed query is reported as a failure
rather than as a negative result.

What a match buys you: a lensed system has two redshifts. If the fibre
spectrum of a candidate shows emission lines at a redshift well behind the
absorption-line redshift of the galaxy itself, that is the signature SLACS was
built on. A single-redshift match does not refute the candidate -- SDSS fibres
are 3" across and the arc may fall outside -- but a match to a known quasar or
star usually does.
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd

from src import config

SDSS_SPEC_VIZIER = "V/154/sdss16"
MATCH_RADIUS_ARCSEC = 3.0


def crossmatch(ra, dec, radius_arcsec=MATCH_RADIUS_ARCSEC):
    """
    Look for a spectroscopic object within ``radius_arcsec`` of (ra, dec).

    Returns a dict of the best match, or {"status": "none"} / {"status":
    "error", ...}. The status field is what stops a network outage from being
    silently recorded as "no spectrum here".
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    warnings.filterwarnings("ignore")
    v = Vizier(columns=["RA_ICRS", "DE_ICRS", "zsp", "class", "subClass", "e_zsp"])
    v.TIMEOUT = 120

    try:
        res = v.query_region(
            SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs"),
            radius=radius_arcsec * u.arcsec,
            catalog=SDSS_SPEC_VIZIER,
        )
    except Exception as exc:
        return {"status": "error", "error": type(exc).__name__}

    if not res or len(res[0]) == 0:
        return {"status": "none"}

    table = res[0].to_pandas()
    with_z = table[table["zsp"].notna()] if "zsp" in table else table
    if len(with_z) == 0:
        return {"status": "no_redshift"}

    best = with_z.iloc[0]
    return {
        "status": "matched",
        "z": float(best.get("zsp", np.nan)),
        "class": best.get("class"),
        "subclass": best.get("subClass"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ranked", nargs="?",
                    default=os.path.join(config.REPORT_DIR, "ranked_candidates.csv"))
    ap.add_argument("--top-n", type=int, default=50)
    ap.add_argument("--candidates-only", action="store_true",
                    help="only cross-match rows flagged as candidates")
    args = ap.parse_args()

    ranked = pd.read_csv(args.ranked)
    if args.candidates_only and "candidate" in ranked:
        ranked = ranked[ranked["candidate"]]
    if not {"ra", "dec"}.issubset(ranked.columns):
        raise SystemExit(f"{args.ranked} has no ra/dec columns to cross-match")

    top = ranked.head(args.top_n)
    print(f"Cross-matching {len(top)} candidates within {MATCH_RADIUS_ARCSEC}\"\n")

    out = []
    for i, row in enumerate(top.to_dict("records"), 1):
        match = crossmatch(float(row["ra"]), float(row["dec"]))
        out.append({**row, **{f"spec_{k}": v for k, v in match.items()}})
        print(f"[{i}/{len(top)}] {row.get('name', '')} score={row['score']:.3f} "
              f"-> {match['status']}"
              + (f" z={match['z']:.4f} ({match.get('class')})"
                 if match["status"] == "matched" else ""))

    df = pd.DataFrame(out)
    path = os.path.join(config.REPORT_DIR, "candidates_with_spectra.csv")
    df.to_csv(path, index=False)

    counts = df["spec_status"].value_counts()
    print(f"\n{counts.to_string()}")
    if "error" in counts:
        print(f"\n{counts['error']} queries failed -- those are unknown, not negatives.")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
