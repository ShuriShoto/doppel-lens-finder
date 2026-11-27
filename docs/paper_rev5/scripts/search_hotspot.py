"""
Why does one sky region (RA 50-64, Dec -7.5..1.5) get ten times v2.3's high-band flag rate
in the frozen search? Depth was ruled out (search_depth.py: the excess persists at matched
depth). Tested here: environment, as (1) the number of other SDSS parents within 2 arcmin
(catalogue clustering) and (2) the number of separate sources detected in the stamp beyond
2 arcsec of the centre (r band, > 5 sigma, >= 4 pixels). Run on every galaxy in the region and
on 1,500 random galaxies elsewhere.

    python docs/paper_rev5/scripts/search_hotspot.py -> reports/paper_rev5/search_hotspot.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy import ndimage

from src.glass.quality import robust_sky

OUT = os.path.join("reports", "paper_rev5")
BOX = dict(ra=(50.0, 64.0), dec=(-7.5, 1.5))


def neighbours(path):
    s = np.load(path).astype(np.float32)
    sky, sig = robust_sky(s)
    r = (s[..., 1] - np.atleast_1d(sky)[1]) / max(float(np.atleast_1d(sig)[1]), 1e-9)
    mask = r > 5
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    com = np.array(ndimage.center_of_mass(mask, lab, range(1, n + 1)))
    dist = np.hypot(com[:, 1] - (s.shape[1] - 1) / 2, com[:, 0] - (s.shape[0] - 1) / 2) * 0.262
    sizes = np.asarray(ndimage.sum(mask, lab, range(1, n + 1)))
    return int(((dist > 2.0) & (sizes >= 4)).sum())


def rates(g):
    return {"n": int(len(g)), "high_pct": float(100 * g["band"].eq("high").mean()),
            "cand_or_high_pct": float(100 * g["band"].isin(["high", "candidate"]).mean())}


def main():
    d = pd.read_csv("reports/search/ranked.csv")
    box = d["ra"].between(*BOX["ra"]) & d["dec"].between(*BOX["dec"])
    p = pd.read_csv("data/catalogs/glass/parents.csv")
    cp = SkyCoord(p["ra"].to_numpy() * u.deg, p["dec"].to_numpy() * u.deg)
    cd = SkyCoord(d["ra"].to_numpy() * u.deg, d["dec"].to_numpy() * u.deg)
    _, i_d, _, _ = cd.search_around_sky(cp, 120 * u.arcsec)
    d["n_parents_2arcmin"] = np.clip(np.bincount(i_d, minlength=len(d)) - 1, 0, None)
    samp = pd.concat([d[box], d[~box].sample(1500, random_state=0)])
    samp["in_box"] = samp.index.isin(d[box].index)
    samp["n_neigh"] = [neighbours(x.replace("\\", "/")) for x in samp["path"]]
    rep = {"box": BOX}
    for lab, g in (("box", samp[samp["in_box"]]), ("elsewhere_random1500", samp[~samp["in_box"]])):
        rep[lab] = {**rates(g), "parents_within_2arcmin_mean": float(g["n_parents_2arcmin"].mean()),
                    "stamp_neighbours_median": float(g["n_neigh"].median()),
                    "stamp_neighbours_mean": float(g["n_neigh"].mean())}
    samp["nq"] = pd.cut(samp["n_neigh"], [-1, 3, 6, 10, 1000], labels=["0-3", "4-6", "7-10", ">10"])
    rep["by_neighbour_count"] = {str(k): rates(g) for k, g in samp.groupby("nq", observed=True)}
    rep["by_neighbours_and_region"] = {f"{k[0]}|{'box' if k[1] else 'elsewhere'}": rates(g)
                                       for k, g in samp.groupby(["nq", "in_box"], observed=True)}
    samp[["name", "ra", "dec", "score", "band", "n_neigh", "n_parents_2arcmin", "in_box"]].to_csv(
        os.path.join(OUT, "search_hotspot_sample.csv"), index=False)
    with open(os.path.join(OUT, "search_hotspot.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
