"""
Per-band depth in the search hotspot (RA 50-64, Dec -7.5..1.5) against elsewhere.

v2.3 normalises each band by its own sky noise, so colour reaches the network as a ratio of
significances. If one band is much shallower in a region, every object there shifts in that
space. Measured: robust sky noise per band (channels z, r, g) and the band ratios, for every
hotspot galaxy and 1,500 random galaxies elsewhere, plus the flag rate against the z/r ratio.

    python docs/paper_rev5/scripts/search_bands.py -> reports/paper_rev5/search_bands.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src.glass.quality import robust_sky


def main():
    d = pd.read_csv("reports/search/ranked.csv")
    box = d["ra"].between(50, 64) & d["dec"].between(-7.5, 1.5)
    samp = pd.concat([d[box], d[~box].sample(1500, random_state=0)]).copy()
    samp["in_box"] = samp.index.isin(d[box].index)
    sig = []
    for p in samp["path"]:
        _, s = robust_sky(np.load(p.replace("\\", "/")).astype(np.float32))
        sig.append(np.atleast_1d(s)[:3])
    sig = np.array(sig, dtype=float)
    samp["sig_z"], samp["sig_r"], samp["sig_g"] = sig[:, 0], sig[:, 1], sig[:, 2]
    samp["log_z_over_r"] = np.log10(samp["sig_z"] / samp["sig_r"])
    samp["log_g_over_r"] = np.log10(samp["sig_g"] / samp["sig_r"])
    rep = {}
    for lab, g in (("box", samp[samp["in_box"]]), ("elsewhere", samp[~samp["in_box"]])):
        rep[lab] = {c: {"median": float(g[c].median()), "p16": float(g[c].quantile(.16)),
                        "p84": float(g[c].quantile(.84))}
                    for c in ("log_z_over_r", "log_g_over_r", "sig_z", "sig_r", "sig_g")}
    samp["zq"] = pd.qcut(samp["log_z_over_r"], 5, labels=False, duplicates="drop")
    rep["flag_by_z_over_r_quintile"] = [
        {"quintile": int(k), "log_z_over_r_median": float(g["log_z_over_r"].median()),
         "n": int(len(g)), "n_box": int(g["in_box"].sum()),
         "high_pct": float(100 * g["band"].eq("high").mean()),
         "cand_or_high_pct": float(100 * g["band"].isin(["high", "candidate"]).mean())}
        for k, g in samp.groupby("zq")]
    samp[["name", "in_box", "score", "band", "sig_z", "sig_r", "sig_g"]].to_csv(
        "reports/paper_rev5/search_bands_sample.csv", index=False)
    with open("reports/paper_rev5/search_bands.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
