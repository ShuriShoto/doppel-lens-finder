"""
Build the independent evaluation set from DESI Strong Lens Foundry I, exactly as frozen in
docs/paper_rev5/PROTOCOL_independent.md: catalogue de-duplication at 20 arcsec, stamp
cross-correlation against nearby training/evaluation stamps, quality gates. Nothing is
scored here.

    python docs/paper_rev5/scripts/build_independent_set.py [slf1|bells]
      -> data/glass/cutouts/slf1_indep/ (stamps + index.csv)
         reports/paper_rev5/independent_set.json (every exclusion with its reason)
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src import config
from src.glass.download import download_set
from src.glass.quality import robust_sky
from src.glass.tables import crossmatch

SETS = {"slf1": ("data/catalogs/glass/slf1_hst_systems.csv", "data/glass/cutouts/slf1_indep",
                 "reports/paper_rev5/independent_set.json"),
        "bells": ("data/catalogs/glass/bells_confirmed_shu2018.csv", "data/glass/cutouts/bells_indep",
                  "reports/paper_rev5/independent_set_bells.json")}
OUT_DIR = REPORT = None
R_CAT, R_STAMP, NCC_MAX = 20.0, 60.0, 0.8


def reference_positions():
    """Every position the independent set must not overlap, with its origin."""
    refs = []

    def add(df, origin, path_col=None):
        d = pd.DataFrame({"ra": df["ra"].astype(float), "dec": df["dec"].astype(float),
                          "origin": origin,
                          "path": df[path_col] if path_col and path_col in df else ""})
        refs.append(d)

    add(pd.read_csv("data/glass/cutouts/lenses_train/index.csv"), "v2 training lens", "path")
    kl = pd.read_csv("data/catalogs/glass/known_lenses.csv")
    for cat in ("DECaLS (Huang+ 2020)", "Legacy Surveys (Huang+ 2021)", "DES (Jacobs+ 2019)",
                "DES high-z (Jacobs+ 2019)", "SLACS (Bolton+ 2008)",
                "SDSS lensed quasars (Williams+ 2018)"):
        add(kl[kl["catalog"] == cat], f"catalogue: {cat}")
    add(pd.read_csv("data/cutouts/huang/index.csv"), "Huang test lens", "path")
    add(pd.read_csv("data/catalogs/castles_lensed_quasars.csv"), "CASTLES")
    add(pd.read_csv("data/glass/cutouts/parents/index.csv"), "v2 parent", "path")
    for idx in (os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv"),
                os.path.join(config.SEARCH_CUTOUT_DIR, "index.csv")):
        if os.path.exists(idx):
            df = pd.read_csv(idx)
            if "path" not in df:
                df["path"] = [os.path.join(os.path.dirname(idx), f"{n}.npy") for n in df["name"]]
            add(df, "v1 parent or held-out galaxy", "path")
    add(pd.read_csv("reports/search/targets.csv"), "search target")
    return pd.concat(refs, ignore_index=True).dropna(subset=["ra", "dec"])


def ncc_peak(a, b):
    """Peak normalised cross-correlation of two r-band stamps over all shifts."""
    from scipy.signal import fftconvolve
    x = a[..., 1] - robust_sky(a)[0][1] if np.ndim(robust_sky(a)[0]) else a[..., 1]
    y = b[..., 1] - robust_sky(b)[0][1] if np.ndim(robust_sky(b)[0]) else b[..., 1]
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    cc = fftconvolve(x, y[::-1, ::-1], mode="full")
    ones = fftconvolve(np.ones_like(x), np.ones_like(y), mode="full")
    cc = cc / np.maximum(ones, 1.0)
    valid = ones >= 0.3 * x.size        # require at least 30% overlap
    return float(cc[valid].max())


def main():
    global OUT_DIR, REPORT
    which = sys.argv[1] if len(sys.argv) > 1 else "slf1"
    src, OUT_DIR, REPORT = SETS[which]
    slf = pd.read_csv(src)
    if "name" not in slf:
        slf["name"] = slf["Name"].astype(str).str.strip()
    refs = reference_positions()
    rep = {"n_source": int(len(slf)), "excluded": [], "rules": {
        "catalogue_radius_arcsec": R_CAT, "stamp_radius_arcsec": R_STAMP, "ncc_max": NCC_MAX}}

    idx, sep = crossmatch(slf["ra"], slf["dec"], refs["ra"], refs["dec"], R_CAT)
    keep = []
    for i, rec in slf.iterrows():
        if idx[i] >= 0:
            rep["excluded"].append({"name": rec["name"], "step": "catalogue",
                                    "reason": refs["origin"].iloc[idx[i]],
                                    "sep_arcsec": round(float(sep[i]), 2)})
        else:
            keep.append(i)
    surv = slf.loc[keep].reset_index(drop=True)
    rep["after_catalogue"] = int(len(surv))
    if not len(surv):
        with open(REPORT, "w") as f:
            json.dump({**rep, "final": 0}, f, indent=1, default=str)
        print("no system survives the catalogue step"); return

    _, summ = download_set(surv, OUT_DIR, "legacy_dr9", min_significance=5.0, max_workers=4,
                           label="SLF I independent")
    rep["download"] = summ
    ix = pd.read_csv(os.path.join(OUT_DIR, "index.csv"))
    rej = os.path.join(OUT_DIR, "index_rejected.csv")
    if os.path.exists(rej) and os.path.getsize(rej) > 5:
        for r in pd.read_csv(rej).to_dict("records"):
            rep["excluded"].append({"name": r["name"], "step": "quality",
                                    "reason": r.get("reject_reason", "")})

    stamped = refs[refs["path"].astype(str).str.len() > 0].reset_index(drop=True)
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    cs = SkyCoord(stamped["ra"].to_numpy() * u.deg, stamped["dec"].to_numpy() * u.deg)
    final = []
    for r in ix.to_dict("records"):
        c = SkyCoord(r["ra"] * u.deg, r["dec"] * u.deg)
        near = np.where(c.separation(cs).arcsec < R_STAMP)[0]
        a = np.load(r["path"]).astype(np.float32)
        worst = (0.0, "")
        for j in near:
            p = str(stamped["path"].iloc[j]).replace("\\", "/")
            if not os.path.exists(p):
                continue
            v = ncc_peak(a, np.load(p).astype(np.float32))
            if v > worst[0]:
                worst = (v, stamped["origin"].iloc[j])
        r["ncc_max_nearby"], r["ncc_origin"] = worst
        if worst[0] > NCC_MAX:
            rep["excluded"].append({"name": r["name"], "step": "stamp", "reason": worst[1],
                                    "ncc": round(worst[0], 3)})
        else:
            final.append(r)
    fin = pd.DataFrame(final)
    fin.to_csv(os.path.join(OUT_DIR, "index_final.csv"), index=False)
    rep["final"] = int(len(fin))
    rep["final_names"] = fin["name"].tolist() if len(fin) else []
    with open(REPORT, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("excluded", "final_names")}, indent=1, default=str))
    print(pd.DataFrame(rep["excluded"]).groupby(["step", "reason"]).size().to_string() if rep["excluded"] else "no exclusions")


if __name__ == "__main__":
    main()
