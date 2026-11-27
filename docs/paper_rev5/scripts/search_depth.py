"""
Is v2.3's flag rate on unseen galaxies driven by imaging depth?

In the frozen search (reports/search/ranked.csv) the high-band flag rate is ten times higher
in one sky region (RA 50-64, Dec -7.5..1.5) than elsewhere. That region is close to where DR9
switches to deeper DES imaging, and v2.3's real training positives include 467 Jacobs et al.
(2019) lenses from DES. If deep imaging appears among positives more often than among
negatives, depth itself can become a shortcut.

Measured here, per stamp, as the robust sky noise in each band (nanomaggies; lower = deeper):
the search galaxies (with their v2.3 score), the real training lenses by catalogue, the
training parents, and the test-split real lenses and plain galaxies. The bank is not loaded;
cutouts are streamed from disk.

    python docs/paper_rev5/scripts/search_depth.py  ->  reports/paper_rev5/search_depth.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src.glass.quality import robust_sky

OUT = os.path.join("reports", "paper_rev5")


def depth(paths):
    """log10 r-band sky noise (channel order z, r, g: index 1) for each stamp."""
    out = np.full(len(paths), np.nan)
    for i, p in enumerate(paths):
        try:
            _, sig = robust_sky(np.load(p).astype(np.float32))
            out[i] = np.log10(max(float(np.atleast_1d(sig)[1]), 1e-6))
        except Exception:
            pass
    return out


def summ(x):
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": float(np.median(x)), "p16": float(np.percentile(x, 16)),
            "p84": float(np.percentile(x, 84))}


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv("reports/search/ranked.csv")
    d["log_sky_r"] = depth([p.replace("\\", "/") for p in d["path"]])
    d[["name", "ra", "dec", "score", "band", "log_sky_r"]].to_csv(
        os.path.join(OUT, "search_depth.csv"), index=False)

    rep = {"search_all": summ(d["log_sky_r"].to_numpy())}
    hi = d["band"].eq("high")
    cand = d["band"].isin(["high", "candidate"])
    q = pd.qcut(d["log_sky_r"], 10, labels=False, duplicates="drop")
    rows = []
    for k, g in d.groupby(q):
        rows.append({"decile": int(k), "log_sky_r_median": float(g["log_sky_r"].median()),
                     "n": int(len(g)), "high": int(g["band"].eq("high").sum()),
                     "cand_or_high": int(g["band"].isin(["high", "candidate"]).sum())})
    rep["flag_rate_by_depth_decile"] = rows
    from scipy.stats import spearmanr
    rep["spearman_score_vs_log_sky"] = dict(zip(("rho", "p"), map(float, spearmanr(
        d["score"], d["log_sky_r"], nan_policy="omit"))))

    tr = pd.read_csv("data/glass/cutouts/lenses_train/index.csv")
    for cat, g in tr.groupby("catalog"):
        rep[f"train_lenses_{cat}"] = summ(depth([p.replace("\\", "/") for p in g["path"]]))
    par = pd.read_csv("data/glass/cutouts/parents/index.csv")
    rep["train_parents_all_splits"] = summ(depth([p.replace("\\", "/") for p in par["path"]]))
    rep["test_huang_407"] = summ(depth(sorted(glob.glob("data/cutouts/huang/*.npy"))))

    with open(os.path.join(OUT, "search_depth.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "flag_rate_by_depth_decile"}, indent=1))
    print(pd.DataFrame(rows).assign(high_pct=lambda t: (100 * t.high / t.n).round(2),
                                    cand_pct=lambda t: (100 * t.cand_or_high / t.n).round(1)).to_string(index=False))


if __name__ == "__main__":
    main()
