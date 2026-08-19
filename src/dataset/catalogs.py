"""
Authoritative target lists, fetched from VizieR and cached to CSV.

The repository previously carried three hand-written coordinate files:

    data/catalogs/real_lenses_slacs_bells.csv   3 rows of obvious placeholders
                                                (161.1234, 12.5678, ...)
    data/lens_coords.csv                        3 rows, likewise
    data/real_lenses.csv                        20 rows, positions wrong by
                                                tens to hundreds of arcsec

Checked against Bolton et al. (2008) the hand-written SLACS positions are off
by 20" to 700". Since the cutouts were only 101" wide, most "confirmed lens"
training and test images did not contain the lens at all -- which is why a
stack of them shows no central source. Every downstream accuracy number in the
repo was computed against that broken ground truth.

Pulling the catalogue programmatically fixes the positions, raises the
confirmed-lens sample from 20 to 70 grade-A systems, and additionally gives us
the measured Einstein radii and axis ratios used to calibrate the simulator.
"""

import os
import warnings

import pandas as pd

from src.config import CATALOG_DIR, SLACS_CATALOG, GALAXY_CATALOG

SLACS_VIZIER_ID = "J/ApJ/682/964"      # Bolton et al. 2008, SLACS V
SDSS_VIZIER_ID = "V/154/sdss16"        # SDSS DR16 photometric+spectroscopic


def _vizier(columns, row_limit, timeout=600):
    from astroquery.vizier import Vizier

    v = Vizier(columns=columns, row_limit=row_limit)
    v.TIMEOUT = timeout
    return v


def fetch_slacs(force=False):
    """
    Grade-A (secure) SLACS lenses with positions and SIE model parameters.

    Returns a DataFrame with columns: name, ra, dec, z_lens, z_src, grade,
    theta_e, q_sie. theta_e/q_sie are NaN for systems without a published
    lens model.
    """
    if os.path.exists(SLACS_CATALOG) and not force:
        return pd.read_csv(SLACS_CATALOG)

    warnings.filterwarnings("ignore")
    v = _vizier(["**"], -1)
    tables = v.get_catalogs(SLACS_VIZIER_ID)

    by_name = {t.meta.get("name", ""): t for t in tables}
    t4 = by_name[f"{SLACS_VIZIER_ID}/table4"]
    t5 = by_name[f"{SLACS_VIZIER_ID}/table5"]

    # sigma (stellar velocity dispersion) is measured from SDSS spectroscopy,
    # entirely independently of the lensing. For an isothermal lens it predicts
    # the Einstein radius directly, so keeping it gives a check of the physics
    # against real published measurements rather than against the simulation.
    systems = t4["Name", "zFG", "zBG", "Lens", "sigma", "e_sigma",
                 "b/a", "Re", "_RA", "_DE"].to_pandas()
    systems = systems.rename(columns={
        "Name": "name", "zFG": "z_lens", "zBG": "z_src",
        "Lens": "grade", "sigma": "sigma_v", "e_sigma": "sigma_v_err",
        "b/a": "light_axis_ratio", "Re": "r_eff_arcsec",
        "_RA": "ra", "_DE": "dec",
    })

    models = t5["Name", "bSIE", "qSIE"].to_pandas()
    models = models.rename(columns={"Name": "name", "bSIE": "theta_e", "qSIE": "q_sie"})

    df = systems.merge(models, on="name", how="left")
    df["grade"] = df["grade"].astype(str).str.strip()

    os.makedirs(CATALOG_DIR, exist_ok=True)
    df.to_csv(SLACS_CATALOG, index=False)
    return df


def slacs_confirmed(df=None):
    """Grade A only: systems Bolton et al. call secure lenses."""
    df = fetch_slacs() if df is None else df
    return df[df["grade"] == "A"].reset_index(drop=True)


def slacs_rejected(df=None):
    """
    Grade X: spectroscopically selected lens candidates that imaging showed
    are NOT lenses.

    These are the most valuable negatives in the whole project. They were
    picked out by the same selection function as the real lenses, so they look
    like lenses in every respect except the one that matters.
    """
    df = fetch_slacs() if df is None else df
    return df[df["grade"] == "X"].reset_index(drop=True)


def fetch_deflector_like_galaxies(n=6000, force=False):
    """
    A sample of galaxies matched to the SLACS deflector population: bright,
    early-type-ish, spectroscopic redshift in the SLACS lens range.

    These serve as both the negatives and the backgrounds onto which simulated
    arcs are painted. Drawing them from the same population as the real
    deflectors is what stops the network from solving the task with "is there
    a big red galaxy here" instead of "is there an arc around it".

    The old pipeline used uniformly random sky positions for both the negatives
    and the search set, so ~all of them were blank sky.
    """
    if os.path.exists(GALAXY_CATALOG) and not force:
        return pd.read_csv(GALAXY_CATALOG)

    warnings.filterwarnings("ignore")
    v = _vizier(["RA_ICRS", "DE_ICRS", "zsp", "rmag", "gmag"], n)
    res = v.query_constraints(
        catalog=SDSS_VIZIER_ID,
        zsp="0.15..0.35",     # SLACS deflectors span z ~ 0.06-0.51, peak ~0.2
        class_="3",           # 3 = GALAXY
        rmag="<18.5",         # bright enough to be a plausible deflector
    )
    if not res:
        raise RuntimeError("VizieR returned no galaxies")

    df = res[0].to_pandas().rename(columns={
        "RA_ICRS": "ra", "DE_ICRS": "dec", "zsp": "z", "rmag": "r_mag", "gmag": "g_mag",
    })
    df = df.dropna(subset=["ra", "dec"]).reset_index(drop=True)
    df.insert(0, "name", [f"gal_{i:05d}" for i in range(len(df))])

    os.makedirs(CATALOG_DIR, exist_ok=True)
    df.to_csv(GALAXY_CATALOG, index=False)
    return df


def main():
    slacs = fetch_slacs(force=True)
    print(f"SLACS systems: {len(slacs)}")
    print(slacs["grade"].value_counts().to_string())

    conf = slacs_confirmed(slacs)
    print(f"\nGrade-A lenses: {len(conf)}")
    te = conf["theta_e"].dropna()
    print(f"  Einstein radius: n={len(te)} median={te.median():.2f}\" "
          f"range={te.min():.2f}-{te.max():.2f}\"")

    gals = fetch_deflector_like_galaxies(force=True)
    print(f"\nDeflector-like galaxies: {len(gals)}")
    print(f"  z range {gals['z'].min():.3f}-{gals['z'].max():.3f}, "
          f"r_mag median {gals['r_mag'].median():.2f}")


if __name__ == "__main__":
    main()
