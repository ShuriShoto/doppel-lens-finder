"""
Diagnosis of the search hotspot (RA 50-64 deg, Dec -7.5 to +1.5 deg; review round 3, item A3),
from catalogue values only. Inference-free: it uses the stored v2.3 search scores
(reports/search/ranked.csv) and no model is run on the search galaxies.

Per target, from the DR9 brick summary tables (survey-bricks-dr9-{south,north}.fits.gz, the
official per-brick medians of the Legacy Surveys; downloaded 26 Nov 2026 into
data/raw/ls_dr9_bricks/): PSF FWHM per band, PSF depth per band, E(B-V), number of exposures per
band, which imaging (DECaLS/DES "south" or BASS/MzLS "north"), and distance to the nearest brick
edge.

Then:
1. Realised flag rates at the three frozen thresholds (0.681, 0.895, 0.965), overall, inside
   and outside the box, with Wilson 95% intervals (review A2).
2. Inside-box against outside medians of each property.
3. High-band rate stratified by each property, and a logistic regression of the high-band flag
   on the box indicator with and without the catalogue covariates: if the box effect vanishes
   once PSF, depth, E(B-V) and exposures are controlled, those explain it.
4. Density of real training lenses (by catalogue) and of training parents in the box, per
   search target, against elsewhere.

    python docs/paper_rev5/scripts/hotspot_diagnosis.py -> reports/paper_rev5/hotspot_diagnosis.json
"""
import json
import math
import os

import numpy as np
import pandas as pd
from astropy.io import fits

THR = {"candidate": 0.6811977624893188, "high": 0.8954854607582092, "very_high": 0.9647926688194275}
BOX = dict(ra=(50.0, 64.0), dec=(-7.5, 1.5))
COLS = ["psfsize_g", "psfsize_r", "psfsize_z", "psfdepth_g", "psfdepth_r", "psfdepth_z",
        "galdepth_r", "ebv", "nexp_g", "nexp_r", "nexp_z"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def logit_fit(X, y, iters=50):
    """Unpenalised logistic regression by Newton's method: (coefficients, covariance, log-likelihood)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-(X @ b))), 1e-12, 1 - 1e-12)
    W = p * (1 - p)
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    return b, cov, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def in_box(ra, dec):
    return (ra >= BOX["ra"][0]) & (ra <= BOX["ra"][1]) & (dec >= BOX["dec"][0]) & (dec <= BOX["dec"][1])


def bricks(hemi):
    t = fits.getdata(os.path.join("data", "raw", "ls_dr9_bricks", f"survey-bricks-dr9-{hemi}.fits.gz"), 1)
    d = pd.DataFrame({c: np.asarray(t[c]).astype(float) for c in COLS + ["ra1", "ra2", "dec1", "dec2"]})
    d["survey_primary"] = np.asarray(t["survey_primary"]).astype(bool)
    d["brickname"] = np.asarray(t["brickname"]).astype(str)
    d["hemi"] = hemi
    return d


def assign(targets, B):
    """Brick containing each target: bricks are 0.25 deg in Dec; within a Dec row, RA intervals."""
    out = pd.DataFrame(index=targets.index, columns=COLS + ["hemi", "brickname", "edge_arcsec"], dtype=object)
    B = B.sort_values(["dec1", "ra1"])
    for (d1, d2), row in B.groupby(["dec1", "dec2"]):
        m = (targets["dec"] >= d1) & (targets["dec"] < d2)
        if not m.any():
            continue
        r1, r2 = row["ra1"].to_numpy(), row["ra2"].to_numpy()
        ra = targets.loc[m, "ra"].to_numpy()
        j = np.searchsorted(r1, ra, side="right") - 1
        ok = (j >= 0) & (ra < r2[np.clip(j, 0, None)])
        idx = targets.index[m][ok]
        sel = row.iloc[j[ok]]
        for c in COLS + ["hemi", "brickname"]:
            out.loc[idx, c] = sel[c].to_numpy()
        dec = targets.loc[idx, "dec"].to_numpy()
        cosd = np.cos(np.radians(dec))
        e = np.minimum.reduce([(ra[ok] - sel["ra1"].to_numpy()) * cosd, (sel["ra2"].to_numpy() - ra[ok]) * cosd,
                               dec - d1, d2 - dec]) * 3600
        out.loc[idx, "edge_arcsec"] = e
    return out


def main():
    rk = pd.read_csv(os.path.join("reports", "search", "ranked.csv"))
    rk["box"] = in_box(rk["ra"], rk["dec"])
    rep = {"box": BOX, "n_targets": int(len(rk)), "n_box": int(rk["box"].sum())}

    # 1. realised flag rates
    rates = {}
    for name, thr in THR.items():
        for lab, m in (("all", np.ones(len(rk), bool)), ("box", rk["box"].to_numpy()), ("outside", ~rk["box"].to_numpy())):
            k, n = int((rk.loc[m, "score"] > thr).sum()), int(m.sum())
            rates[f"{name}|{lab}"] = {"k": k, "n": n, "rate": k / n, "wilson95": wilson(k, n)}
    rep["flag_rates"] = rates

    # 2. catalogue properties
    S, N = bricks("south"), bricks("north")
    a_s = assign(rk, S[S["survey_primary"]])
    a_n = assign(rk, N[N["survey_primary"]])
    a = a_s.copy()
    miss = a["hemi"].isna()
    a.loc[miss] = a_n.loc[miss]
    for c in COLS + ["edge_arcsec"]:
        rk[c] = pd.to_numeric(a[c], errors="coerce")
    rk["hemi"] = a["hemi"]
    rk["brickname"] = a["brickname"]
    rk["high"] = rk["score"] > THR["high"]
    rep["unassigned"] = int(rk["hemi"].isna().sum())
    rep["hemisphere_counts"] = {f"{h}|{'box' if b else 'outside'}": int(v) for (h, b), v in rk.groupby(["hemi", "box"]).size().items()}
    south_out = rk[(rk["hemi"] == "south") & ~rk["box"]]
    comp = {}
    for c in COLS + ["edge_arcsec"]:
        comp[c] = {"box_median": float(rk.loc[rk["box"], c].median()),
                   "outside_median": float(rk.loc[~rk["box"], c].median()),
                   "outside_south_median": float(south_out[c].median()),
                   "box_p16_p84": [float(rk.loc[rk["box"], c].quantile(q)) for q in (0.16, 0.84)],
                   "outside_p16_p84": [float(rk.loc[~rk["box"], c].quantile(q)) for q in (0.16, 0.84)]}
    rep["properties"] = comp

    # 3a. stratified high-band rates (quartiles over all targets)
    strat = {}
    for c in ["psfsize_g", "psfsize_r", "psfsize_z", "psfdepth_r", "psfdepth_z", "ebv", "nexp_r", "edge_arcsec"]:
        q = pd.qcut(rk[c], 4, duplicates="drop")
        g = rk.groupby([q, "box"], observed=True)["high"].agg(["sum", "count"])
        strat[c] = {f"{iv}|{'box' if b else 'outside'}": [int(r["sum"]), int(r["count"])] for (iv, b), r in g.iterrows()}
    rep["high_rate_by_quartile"] = strat

    # 3b. logistic regression: does the box effect survive the covariates?
    d = rk.dropna(subset=COLS).copy()
    y = d["high"].to_numpy(float)
    Xc = d[["psfsize_g", "psfsize_r", "psfsize_z", "psfdepth_g", "psfdepth_r", "psfdepth_z", "ebv",
            "nexp_g", "nexp_r", "nexp_z"]]
    Xc = ((Xc - Xc.mean()) / Xc.std()).to_numpy(float)
    names = ["psfsize_g", "psfsize_r", "psfsize_z", "psfdepth_g", "psfdepth_r", "psfdepth_z", "ebv",
             "nexp_g", "nexp_r", "nexp_z"]
    box_i = d["box"].to_numpy(float)[:, None]
    ll0 = logit_fit(np.ones((len(y), 1)), y)[2]
    b0, c0, _ = logit_fit(np.hstack([np.ones((len(y), 1)), box_i]), y)
    b1, c1, ll1 = logit_fit(np.hstack([np.ones((len(y), 1)), box_i, Xc]), y)
    _, _, ll2 = logit_fit(np.hstack([np.ones((len(y), 1)), Xc]), y)
    se0, se1 = math.sqrt(c0[1, 1]), math.sqrt(c1[1, 1])
    rep["logit"] = {
        "n": int(len(d)), "method": "maximum likelihood (Newton), Wald 95% intervals",
        "box_only_odds_ratio": float(np.exp(b0[1])),
        "box_only_or_ci95": [float(np.exp(b0[1] - 1.96 * se0)), float(np.exp(b0[1] + 1.96 * se0))],
        "box_adjusted_odds_ratio": float(np.exp(b1[1])),
        "box_adjusted_or_ci95": [float(np.exp(b1[1] - 1.96 * se1)), float(np.exp(b1[1] + 1.96 * se1))],
        "covariates_only_pseudo_r2": float(1 - ll2 / ll0), "with_box_pseudo_r2": float(1 - ll1 / ll0),
        "covariate_odds_ratios_per_sd": {k: float(np.exp(v)) for k, v in zip(names, b1[2:])}}

    # 4. training-lens and parent density in the box, per search target
    lt = pd.read_csv(os.path.join("data", "glass", "cutouts", "lenses_train", "index.csv"))
    par = pd.read_csv(os.path.join("data", "glass", "cutouts", "parents", "index.csv"))
    lt["box"] = in_box(lt["ra"], lt["dec"])
    par["box"] = in_box(par["ra"], par["dec"])
    cat = None
    for c in ("catalog", "catalogue", "source", "origin"):
        if c in lt.columns:
            cat = c
            break
    if cat is None:
        lt["catalog_guess"] = lt["name"].astype(str).str.split("_").str[0]
        cat = "catalog_guess"
    dens = {"training_lenses_box": int(lt["box"].sum()), "training_lenses_total": int(len(lt)),
            "training_parents_box": int(par["box"].sum()), "training_parents_total": int(len(par)),
            "search_targets_box": rep["n_box"], "search_targets_total": int(len(rk))}
    dens["lenses_per_target_box"] = dens["training_lenses_box"] / max(1, dens["search_targets_box"])
    dens["lenses_per_target_outside"] = (dens["training_lenses_total"] - dens["training_lenses_box"]) / (len(rk) - rep["n_box"])
    dens["parents_per_target_box"] = dens["training_parents_box"] / max(1, dens["search_targets_box"])
    dens["parents_per_target_outside"] = (dens["training_parents_total"] - dens["training_parents_box"]) / (len(rk) - rep["n_box"])
    dens["lenses_per_parent_box"] = dens["training_lenses_box"] / max(1, dens["training_parents_box"])
    dens["lenses_per_parent_outside"] = (dens["training_lenses_total"] - dens["training_lenses_box"]) / max(1, dens["training_parents_total"] - dens["training_parents_box"])
    dens["training_lenses_box_by_catalog"] = lt.loc[lt["box"], cat].astype(str).value_counts().to_dict()
    dens["training_lenses_all_by_catalog"] = lt[cat].astype(str).value_counts().to_dict()
    rep["training_density"] = dens

    rk[["name", "ra", "dec", "score", "band", "box", "hemi", "brickname", "edge_arcsec"] + COLS].to_csv(
        os.path.join("reports", "paper_rev5", "hotspot_diagnosis_targets.csv"), index=False)
    with open(os.path.join("reports", "paper_rev5", "hotspot_diagnosis.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("n_targets", "n_box", "unassigned", "hemisphere_counts")}, indent=0))
    for k, v in rates.items():
        print(f"{k:22s} {v['k']:4d}/{v['n']:5d} = {100 * v['rate']:.2f}% [{100 * v['wilson95'][0]:.2f}, {100 * v['wilson95'][1]:.2f}]")
    for c, v in comp.items():
        print(f"{c:12s} box {v['box_median']:.3f}  outside {v['outside_median']:.3f}  outside-south {v['outside_south_median']:.3f}")
    print(json.dumps(rep["logit"], indent=0))
    print(json.dumps(dens, indent=0))


if __name__ == "__main__":
    main()
