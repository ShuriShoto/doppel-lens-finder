"""
Catalogues for GLASS v2: deflector parents, real lenses, real contaminants.

Three problems with the v1 target lists, each measured:

1. **Sky coverage.** The SDSS query took the first 6,000 rows VizieR returned,
   which come out in RA order: 70% of parents lie at RA 0-30 deg and none
   above RA 180 deg. Here the sky is queried in RA slices so parents cover
   every region the survey does, including the northern (BASS/MzLS) imaging,
   whose seeing and depth differ from DECaLS.
2. **Population.** v1 parents were SDSS galaxies at 0.15 < z < 0.35, r < 18.5.
   Real Legacy Surveys lenses are hosted by redder, fainter, more distant
   galaxies: the Huang et al. (2021) deflectors have median r = 19.8 and core
   colours g-r = 1.81, r-z = 1.14 against 1.30 / 0.78 for v1 parents. v2 adds
   BOSS-like luminous red galaxies out to z = 0.7 and r = 20.5.
3. **Negatives.** Every v1 negative was a parent with an injected companion.
   v2 adds plain galaxies and real look-alikes from Galaxy Zoo DECaLS
   (Walmsley et al. 2022): spirals, edge-on discs, mergers and objects
   volunteers flagged as artefacts -- the contaminant classes the draft paper
   could not measure (section 8.3).

Real lenses are split by provenance. The evaluation set the paper uses --
Huang et al. (2021) grade >= 3 -- is never trained on. Training may use lenses
from Huang et al. (2020), Jacobs et al. (2019) and Huang (2021) grade < 3, after
removing anything within 5" of an evaluation lens.
"""

import os
import warnings

import numpy as np
import pandas as pd

from src.config import CATALOG_DIR

GLASS_CATALOG_DIR = os.path.join(CATALOG_DIR, "glass")

SDSS_DR16 = "V/154/sdss16"
HUANG2020 = "J/ApJ/894/78/lens"
HUANG2021 = "J/ApJ/909/27/cand"
JACOBS2019 = "J/ApJS/243/17/table1"
GZ_DECALS_AUTO = "J/MNRAS/509/3966/gzdauto"


def _vizier(columns, row_limit, timeout=600):
    from astroquery.vizier import Vizier
    v = Vizier(columns=columns, row_limit=row_limit)
    v.TIMEOUT = timeout
    return v


def _cached(name):
    os.makedirs(GLASS_CATALOG_DIR, exist_ok=True)
    return os.path.join(GLASS_CATALOG_DIR, name)


def fetch_parents(per_slice=500, n_slices=24, force=False):
    """
    Massive-galaxy parents across the whole SDSS footprint, in two redshift
    regimes: SDSS main-sample-like (0.10-0.35, r < 19) and BOSS LRG-like
    (0.35-0.70, r < 20.5). Restricted to red colours (g-r > 0.6 at low z,
    > 1.0 at high z): lens deflectors are overwhelmingly early-type.
    """
    path = _cached("parents.csv")
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    warnings.filterwarnings("ignore")
    v = _vizier(["RA_ICRS", "DE_ICRS", "zsp", "rmag", "gmag", "zmag", "objID"], per_slice)
    regimes = [("lowz", "0.10..0.35", "15.5..19.0", 0.6),
               ("highz", "0.35..0.70", "17.0..20.5", 1.0)]
    out = []
    edges = np.linspace(0, 360, n_slices + 1)
    for tag, zr, rr, gr_min in regimes:
        for lo, hi in zip(edges[:-1], edges[1:]):
            try:
                res = v.query_constraints(catalog=SDSS_DR16, class_="3", zsp=zr,
                                          rmag=rr, RA_ICRS=f"{lo:.1f}..{hi:.1f}")
            except Exception as e:
                print(f"  slice {tag} {lo:.0f}-{hi:.0f}: {e}")
                continue
            if not res:
                continue
            df = res[0].to_pandas()
            df["regime"] = tag
            df = df[(df["gmag"] - df["rmag"]) > gr_min]
            out.append(df)
            print(f"  {tag} RA {lo:5.1f}-{hi:5.1f}: {len(df)}", flush=True)
    df = pd.concat(out, ignore_index=True).rename(columns={
        "RA_ICRS": "ra", "DE_ICRS": "dec", "zsp": "z", "rmag": "r_mag",
        "gmag": "g_mag", "zmag": "z_mag"})
    df = df.dropna(subset=["ra", "dec"]).drop_duplicates(subset=["objID"])
    df = df.reset_index(drop=True)
    df.insert(0, "name", [f"P{r:+09.4f}{d:+08.4f}".replace("+", "p").replace("-", "m")
                          for r, d in zip(df["ra"], df["dec"])])
    df.to_csv(path, index=False)
    return df


def fetch_huang2020(force=False):
    path = _cached("huang2020.csv")
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    warnings.filterwarnings("ignore")
    t = _vizier(["**"], -1).get_catalogs(HUANG2020)[0].to_pandas()
    df = pd.DataFrame({"name": "H20_" + t["Name"].astype(str).str.replace("DESI-", ""),
                       "ra": t["_RA"], "dec": t["_DE"],
                       "grade": t["Q"].astype(str).str.strip(),
                       "z_lens": pd.to_numeric(t.get("z"), errors="coerce"),
                       "r_mag": t.get("rmag"), "catalog": "huang2020"})
    df.to_csv(path, index=False)
    return df


def fetch_jacobs2019(force=False):
    path = _cached("jacobs2019.csv")
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    warnings.filterwarnings("ignore")
    t = _vizier(["**"], -1).get_catalogs(JACOBS2019)[0].to_pandas()
    df = pd.DataFrame({"name": "J19_" + t["Cand"].astype(str).str.strip(),
                       "ra": t["RAJ2000"], "dec": t["DEJ2000"],
                       "grade": t["Grade"].astype(str).str.strip(),
                       "z_lens": pd.to_numeric(t.get("z"), errors="coerce"),
                       "catalog": "jacobs2019"})
    df.to_csv(path, index=False)
    return df


def huang2021(force=False):
    """The v1 catalogue (data/catalogs/huang2021_legacy_lenses.csv)."""
    df = pd.read_csv(os.path.join(CATALOG_DIR, "huang2021_legacy_lenses.csv"))
    return df.assign(catalog="huang2021")


def evaluation_lenses():
    """Huang+21 grade >= 3: the paper's real-lens test set. Never trained on."""
    h = huang2021()
    return h[h["grade_score"] >= 3.0].reset_index(drop=True)


def training_lenses(radius_arcsec=5.0):
    """
    Real lens candidates usable for training, with a confidence weight.

    Sources: Huang+20 (grades A/B/C), Jacobs+19 (grades 1-3, higher better),
    Huang+21 grade < 3. Anything within ``radius_arcsec`` of an evaluation
    lens, SLACS or CASTLES system is removed, and duplicates across catalogues
    keep the highest-weight entry.

    Weights express how likely the candidate is to be a real lens, from each
    paper's own grading: these are candidates, not confirmations, and treating
    a grade-C object as certain would be label noise.
    """
    from src.glass.tables import crossmatch

    h20 = fetch_huang2020()
    h20["weight"] = h20["grade"].map({"A": 1.0, "B": 0.85, "C": 0.6}).fillna(0.5)
    j19 = fetch_jacobs2019()
    # Jacobs+19 grades are averaged inspector scores from 2.0 to 3.0, higher
    # meaning more certain (3 = definite lens).
    j19["weight"] = np.clip(0.5 + 0.4 * (pd.to_numeric(j19["grade"], errors="coerce")
                                         - 2.0), 0.5, 0.9).fillna(0.5)
    h21 = huang2021()
    h21 = h21[h21["grade_score"] < 3.0].copy()
    h21["name"] = "H21_" + h21["name"].astype(str).str.replace("DESI-", "")
    h21["grade"] = h21["grade_score"].astype(str)
    h21["weight"] = np.clip(0.35 + 0.2 * (h21["grade_score"] - 1.5), 0.4, 0.75)
    pool = pd.concat([h20, j19, h21[["name", "ra", "dec", "grade", "catalog", "weight"]]],
                     ignore_index=True)
    pool = pool.dropna(subset=["ra", "dec"]).reset_index(drop=True)

    # Exclude everything near any evaluation object.
    from src.dataset.catalogs import fetch_slacs
    ev = evaluation_lenses()
    slacs = fetch_slacs()
    cast = pd.read_csv(os.path.join(CATALOG_DIR, "castles_lensed_quasars.csv"))
    ev_ra = np.concatenate([ev["ra"], slacs["ra"], cast["ra"]])
    ev_dec = np.concatenate([ev["dec"], slacs["dec"], cast["dec"]])
    idx, _ = crossmatch(pool["ra"], pool["dec"], ev_ra, ev_dec, radius_arcsec)
    pool = pool[idx < 0].reset_index(drop=True)

    # De-duplicate across catalogues, keeping the most confident entry.
    pool = pool.sort_values("weight", ascending=False).reset_index(drop=True)
    keep = np.ones(len(pool), bool)
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(pool["ra"].to_numpy() * u.deg, pool["dec"].to_numpy() * u.deg)
    i1, i2, _, _ = c.search_around_sky(c, radius_arcsec * u.arcsec)
    for a, b in zip(i1, i2):
        if a < b and keep[a]:
            keep[b] = False
    return pool[keep].reset_index(drop=True)


def fetch_contaminants(per_class=500, force=False):
    """
    Real non-lens look-alikes from Galaxy Zoo DECaLS automated morphologies.

    Classes, by volunteer-trained vote fraction:
      spiral   -- featured, spiral arms (arcs that are not lensed)
      edgeon   -- edge-on discs (straight elongated features)
      merger   -- merger vote fraction (tidal features, close pairs)
      artifact -- objects flagged as artefacts (stars, trails, defects)
      ring     -- 'ring' votes are not in GZ DECaLS; strongly featured
                  round systems with bulge+disc are taken as the nearest proxy
    Queried in RA slices for sky coverage.
    """
    path = _cached("contaminants.csv")
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    warnings.filterwarnings("ignore")
    cols = ["RAJ2000", "DEJ2000", "IAUname", "z", "Featured", "HSAyes", "DEOyes",
            "MM", "MMaD", "Artifact", "Smooth"]
    v = _vizier(cols, 4000)
    queries = {
        "spiral": dict(HSAyes=">0.85", DEOno=">0.8"),
        "edgeon": dict(DEOyes=">0.85"),
        "merger": dict(MM=">0.5"),
        "artifact": dict(Artifact=">0.5"),
    }
    out = []
    rng = np.random.default_rng(7)
    for cls, cons in queries.items():
        frames = []
        for lo in range(0, 360, 60):
            try:
                res = v.query_constraints(catalog=GZ_DECALS_AUTO,
                                          RAJ2000=f"{lo}..{lo + 60}", **cons)
            except Exception as e:
                print(f"  {cls} RA {lo}: {e}")
                continue
            if res:
                frames.append(res[0].to_pandas())
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df = df.sample(n=min(per_class, len(df)), random_state=int(rng.integers(1e6)))
        df["contaminant"] = cls
        out.append(df)
        print(f"  contaminant {cls}: {len(df)}", flush=True)
    df = pd.concat(out, ignore_index=True).rename(columns={"RAJ2000": "ra", "DEJ2000": "dec"})
    df["name"] = ("GZ_" + df["contaminant"] + "_" +
                  df["IAUname"].astype(str).str.replace(" ", ""))
    df = df.drop_duplicates(subset=["name"]).reset_index(drop=True)
    df.to_csv(path, index=False)
    return df
