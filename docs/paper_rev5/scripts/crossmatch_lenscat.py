"""
Cross-match of the search targets and the 40 graded round-2 objects against lenscat
(Vujeva et al. 2024; github.com/lenscat/lenscat), a public compilation of 32,838 known lenses
and candidates. Added on 26 Nov 2026 (D-23 amendment) to cover the Master Lens Database
(Moustakas 2012): lenscat carries the MLD content, whose entries cite "Moustakas et al. (2012)"
in its ref column. It also carries Stein et al. (2022), which was not obtainable directly (D-21).
SLED (sled.amnh.org) requires a login and is not covered.

The catalogue is read from a pinned commit, so the result is reproducible; nothing is saved
except the outputs below.

Rules (PROTOCOL_search.md, unchanged): a graded object within 20 arcsec of a catalogue entry is
reported as a recovered known lens or candidate, never as new. Search targets are listed
within 10 arcsec.

    python docs/paper_rev5/scripts/crossmatch_lenscat.py
      -> reports/search/crossmatch_lenscat.csv, reports/grading/round2_lenscat.json
"""
import io
import json
import os
import urllib.request

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

COMMIT = "4c844aab286a4b7464c288a9a9d8802e70dbf658"   # last change to catalog.csv, 2025-05-13
URL = f"https://raw.githubusercontent.com/lenscat/lenscat/{COMMIT}/lenscat/data/catalog.csv"


def main():
    req = urllib.request.Request(URL, headers={"User-Agent": "lens-crossmatch/1.0"})
    c = pd.read_csv(io.StringIO(urllib.request.urlopen(req, timeout=120).read().decode("utf-8")))
    c = c.rename(columns={"RA [deg]": "RA", "DEC [deg]": "DEC"}).dropna(subset=["RA", "DEC"])
    ref = c["ref"].astype(str)
    c["mld"] = ref.str.contains(r"Moustakas et al\. \(2012\)", regex=True)
    c["stein22"] = ref.str.contains(r"Stein et al\. \(2021\)", regex=True)
    cat = SkyCoord(c["RA"].to_numpy() * u.deg, c["DEC"].to_numpy() * u.deg)

    rk = pd.read_csv(os.path.join("reports", "search", "ranked.csv"))
    j, d, _ = SkyCoord(rk["ra"].to_numpy() * u.deg, rk["dec"].to_numpy() * u.deg).match_to_catalog_sky(cat)
    m = d.arcsec < 10
    out = rk.loc[m, ["name", "rank", "score", "band"]].assign(
        sep_arcsec=np.round(d.arcsec[m], 1), lenscat_name=c["name"].to_numpy()[j[m]],
        grading=c["grading"].to_numpy()[j[m]], type=c["type"].to_numpy()[j[m]],
        mld=c["mld"].to_numpy()[j[m]], stein22=c["stein22"].to_numpy()[j[m]],
        ref=ref.to_numpy()[j[m]])
    out.sort_values("rank").to_csv(os.path.join("reports", "search", "crossmatch_lenscat.csv"), index=False)

    g = pd.read_csv(os.path.join("reports", "grading", "round2_search_graded.csv"))
    i, dg, _ = SkyCoord(g["ra"].to_numpy() * u.deg, g["dec"].to_numpy() * u.deg).match_to_catalog_sky(cat)
    g["lenscat_sep"] = dg.arcsec
    hits = g[g["lenscat_sep"] < 20]
    rep = {"lenscat_commit": COMMIT, "n_catalogue": int(len(c)), "n_mld_referenced": int(c["mld"].sum()),
           "n_stein22": int(c["stein22"].sum()),
           "graded_within_20arcsec": [
               {"id": r["id"], "source": r["source"], "rank": int(r["rank"]), "manan": r["manan"],
                "vihaan": r["vihaan"], "candidate_rule": bool(r["candidate_rule"]),
                "sep_arcsec": round(float(r["lenscat_sep"]), 1),
                "lenscat_name": str(c["name"].to_numpy()[i[k]]), "grading": str(c["grading"].to_numpy()[i[k]]),
                "ref": str(ref.to_numpy()[i[k]])}
               for k, r in hits.iterrows()],
           "candidates_nearest_arcsec": {r["id"]: round(float(r["lenscat_sep"]), 1)
                                         for _, r in g[g["candidate_rule"]].iterrows()},
           "search_targets_within_10arcsec": int(m.sum()),
           "search_targets_within_10arcsec_high_band": int((m & (rk["band"].isin(["high", "very_high", "very high"]))).sum())}
    with open(os.path.join("reports", "grading", "round2_lenscat.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    print(out.sort_values("rank").head(12).to_string())


if __name__ == "__main__":
    main()
