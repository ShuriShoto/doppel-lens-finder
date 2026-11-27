"""
Build one table of every published lens and lens candidate we can reach on VizieR, so that
no GLASS candidate is reported as new when it is already known.

Positions only (catalogue, name, RA, Dec); confirmed lenses and candidates are not
distinguished, because a match to either means the object is not a new discovery.
Catalogues outside the SDSS/Legacy Surveys footprint are harmless: they simply match nothing.

    python -I docs/paper_rev4/scripts/known_lenses.py
      -> data/catalogs/glass/known_lenses.csv

Not on VizieR, so not included: Storfer et al. (2024), Inchausti et al. (2025), the DESI
Single Fiber Lens Search (2025) and SLED. Check those by hand for any candidate.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

CATALOGS = {
    "J/ApJ/682/964": "SLACS (Bolton+ 2008)",
    "J/ApJ/851/48": "S4TM (Shu+ 2017)",
    "J/ApJ/824/86": "BELLS GALLERY (Shu+ 2016)",
    "J/ApJ/864/91": "128-lens compilation (Shu+ 2018)",
    "J/ApJ/894/78": "DECaLS (Huang+ 2020)",
    "J/ApJ/909/27": "Legacy Surveys (Huang+ 2021)",
    "J/ApJS/269/61": "DESI lensed quasars (Dawes+ 2023)",
    "J/MNRAS/477/L70": "SDSS lensed quasars (Williams+ 2018)",
    "J/A+A/644/A163": "Pan-STARRS (Canameras+ 2020)",
    "J/A+A/666/A1": "UNIONS (Savary+ 2022)",
    "J/MNRAS/484/3879": "KiDS (Petrillo+ 2019)",
    "J/ApJ/867/107": "SuGOHI II (Wong+ 2018)",
    "J/PASJ/74/1209": "SuGOHI VIII (Wong+ 2022)",
    "J/A+A/662/A4": "HSC PDR2 (Shu+ 2022)",
    "J/A+A/653/L6": "HSC (Canameras+ 2021)",
    "J/ApJS/243/17": "DES (Jacobs+ 2019)",
    "J/MNRAS/484/5330": "DES high-z (Jacobs+ 2019)",
    "J/A+A/668/A73": "DES (Rojas+ 2022)",
    "J/ApJ/777/97": "SL2S (Sonnenfeld+ 2013)",
    "J/ApJ/785/144": "SL2S candidates (Gavazzi+ 2014)",
    "J/A+A/712/A207": "Euclid Q1 (Euclid Coll. 2026)",
}
OUT = os.path.join("data", "catalogs", "glass", "known_lenses.csv")
SERVER = os.environ.get("VIZIER_SERVER", "vizier.idia.ac.za")


def main():
    from astroquery.vizier import Vizier
    # The CDS server and several mirrors were unreachable or empty on 24 Nov 2026.
    v = Vizier(columns=["_RAJ2000", "_DEJ2000", "*"], row_limit=-1, vizier_server=SERVER)
    v.TIMEOUT = 300
    frames, report = [], []
    for cid, label in CATALOGS.items():
        try:
            tabs = v.get_catalogs(cid)
        except Exception as e:
            report.append((cid, label, f"error: {str(e)[:60]}"))
            continue
        n = 0
        for t in tabs:
            if "_RAJ2000" not in t.colnames:
                continue
            df = t.to_pandas()
            ra = pd.to_numeric(df["_RAJ2000"], errors="coerce")
            de = pd.to_numeric(df["_DEJ2000"], errors="coerce")
            name_col = next((c for c in df.columns if c.lower() in
                             ("name", "id", "sname", "simbadname", "lens", "jname", "object")), None)
            names = df[name_col].astype(str) if name_col else pd.Series([""] * len(df))
            f = pd.DataFrame({"catalog": label, "vizier": t.meta.get("name", cid),
                              "name": names.values, "ra": ra.values, "dec": de.values}).dropna(
                subset=["ra", "dec"])
            frames.append(f)
            n += len(f)
        report.append((cid, label, n))
    for r in report:
        print(*r, sep=" | ", flush=True)
    if not frames:
        sys.exit(f"nothing retrieved from {SERVER}; set VIZIER_SERVER to another mirror")
    allk = pd.concat(frames, ignore_index=True)
    # one row per position per catalogue (some catalogues list a system in several tables)
    allk["key"] = allk["catalog"] + (allk["ra"].round(4)).astype(str) + (allk["dec"].round(4)).astype(str)
    allk = allk.drop_duplicates("key").drop(columns="key")
    allk.to_csv(OUT, index=False)
    print(f"{len(allk)} positions from {allk['catalog'].nunique()} catalogues -> {OUT}")


if __name__ == "__main__":
    main()
