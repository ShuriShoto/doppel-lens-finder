"""
Diagnostics for the deflector-matched evaluation of GLASS v2.3 (blocker MJ-1), and the headline
recomputed without the training/test duplicate H21_024.5974-28.7358 (D-07).

For each real sample (Huang 407 and 406 without the duplicate, SLACS 68, CASTLES 12, BELLS 24)
against the 998 plain test galaxies:

1. **Balance.** Standardised mean differences of the four descriptors before and after
   weighting, and variance ratios; weight distribution (max, share of total weight in the top
   1%, number at the cap) and the Kish effective sample size.
2. **Uncertainty.** Matched AUC with a 95% bootstrap interval (2,000 resamples) computed two
   ways: weights held fixed (as in the paper) and weights re-fitted inside every resample.
3. **Sensitivity.** Weights trimmed at their 99th and 95th percentiles; each descriptor
   dropped in turn; colours dropped (core magnitude and significance only); 5-nearest-neighbour
   matching in standardised descriptor space as an alternative to weighting.
4. **Arc light in the descriptors.** For simulated test lenses and their own plain parent
   galaxy (same stamp before injection): the shift of each descriptor, and the AUC of a
   descriptor-only classifier that separates lenses from their own parents. 0.5 would mean the
   descriptors do not see the arc.

    python docs/paper_rev5/scripts/matching_diagnostics.py -> reports/paper_rev5/matching_diagnostics.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config
from src.glass.data import load_bank
from src.glass.evaluate import desc_matrix, matching_weights

OUT = os.path.join("reports", "paper_rev5")
NAMES = ["core_mag", "core_col_rb", "core_col_rm", "log_central_sigma"]
DUP = "H21_024.5974-28.7358"
THR_HIGH = 0.8954854607582092
rng = np.random.default_rng(0)


def wauc(pos, neg, w=None):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    ww = None if w is None else np.r_[np.ones(len(pos)), w * len(neg) / w.sum()]
    return float(roc_auc_score(y, s, sample_weight=ww))


def smd(a, b, wb=None):
    wb = np.ones(len(b)) if wb is None else wb
    mb = np.average(b, axis=0, weights=wb)
    vb = np.average((b - mb) ** 2, axis=0, weights=wb)
    ma, va = a.mean(0), a.var(0)
    return ((ma - mb) / np.sqrt((va + vb) / 2)).tolist(), (va / np.maximum(vb, 1e-12)).tolist()


def knn_auc(Dp, Dn, sp, sn, k=5):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(np.vstack([Dp, Dn]))
    P, N = sc.transform(Dp), sc.transform(Dn)
    d = ((P[:, None, :] - N[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :k]
    w = np.bincount(idx.ravel(), minlength=len(Dn)).astype(float)
    return wauc(sp, sn[w > 0], w[w > 0]), int((w > 0).sum())


def analyse(Dp, sp, Dn, sn, n_boot=2000):
    w, ess = matching_weights(Dp, Dn)
    s_before, vr_before = smd(Dp, Dn)
    s_after, vr_after = smd(Dp, Dn, w)
    top = np.sort(w)[::-1]
    res = {"n_pos": int(len(sp)), "auc_plain": wauc(sp, sn), "auc_matched": wauc(sp, sn, w),
           "ess": float(ess), "weight_max": float(w.max()),
           "weight_share_top1pct": float(top[:max(1, len(w) // 100)].sum() / w.sum()),
           "n_at_cap": int((w >= w.max() - 1e-9).sum()),
           "smd_before": dict(zip(NAMES, s_before)), "smd_after": dict(zip(NAMES, s_after)),
           "var_ratio_before": dict(zip(NAMES, vr_before)), "var_ratio_after": dict(zip(NAMES, vr_after)),
           "recall_high": float((sp >= THR_HIGH).mean())}
    fixed, refit = [], []
    for _ in range(n_boot):
        ip = rng.integers(0, len(sp), len(sp))
        ineg = rng.integers(0, len(sn), len(sn))
        fixed.append(wauc(sp[ip], sn[ineg], w[ineg]))
        w2, _ = matching_weights(Dp[ip], Dn[ineg])
        refit.append(wauc(sp[ip], sn[ineg], w2))
    res["ci95_weights_fixed"] = [float(np.percentile(fixed, 2.5)), float(np.percentile(fixed, 97.5))]
    res["ci95_weights_refit"] = [float(np.percentile(refit, 2.5)), float(np.percentile(refit, 97.5))]
    sens = {}
    for q in (99, 95):
        wt = np.minimum(w, np.percentile(w, q))
        sens[f"trim_p{q}"] = wauc(sp, sn, wt)
    for j, nm in enumerate(NAMES):
        keep = [i for i in range(4) if i != j]
        wj, _ = matching_weights(Dp[:, keep], Dn[:, keep])
        sens[f"drop_{nm}"] = wauc(sp, sn, wj)
    wc, essc = matching_weights(Dp[:, [0, 3]], Dn[:, [0, 3]])
    sens["no_colours"] = wauc(sp, sn, wc)
    sens["no_colours_ess"] = float(essc)
    sens["knn5"], sens["knn5_unique_negatives"] = knn_auc(Dp, Dn, sp, sn)
    res["sensitivity"] = sens
    return res


def arc_leakage(meta):
    t = meta[meta["split"] == "test"]
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    plain = t[t["kind"] == "plain"].drop_duplicates("parent").set_index("parent")
    sims = t[t["kind"] == "sim_galaxy"]
    sims = sims[sims["parent"].isin(plain.index)]
    A = np.array(sims[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)  # writable copy (pandas 3)
    B = np.array(plain.loc[sims["parent"], cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    A[:, 3], B[:, 3] = np.log10(np.clip(A[:, 3], 1, None)), np.log10(np.clip(B[:, 3], 1, None))
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A, B = A[ok], B[ok]
    th = pd.to_numeric(sims["theta_e"], errors="coerce").to_numpy(float)[ok]
    delta = A - B
    out = {"n_pairs": int(len(A)),
           "median_shift": dict(zip(NAMES, np.median(delta, 0).tolist())),
           "p84_abs_shift": dict(zip(NAMES, np.percentile(np.abs(delta), 84, axis=0).tolist()))}
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([A, B])
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    p = cross_val_predict(LogisticRegression(max_iter=2000), StandardScaler().fit_transform(X), y,
                          cv=5, method="predict_proba")[:, 1]
    out["descriptor_auc_lens_vs_own_parent"] = float(roc_auc_score(y, p))
    bins = [0, 1.0, 1.5, 2.0, 2.5, 5]
    out["median_colour_shift_by_theta_e"] = {
        f"{lo}-{hi}": float(np.median(delta[(th >= lo) & (th < hi), 1])) for lo, hi in zip(bins[:-1], bins[1:])
        if ((th >= lo) & (th < hi)).sum() > 20}
    return out


def main():
    X, meta = load_bank()
    st = pd.read_csv("reports/glass/scored_test.csv")
    plain = st[st["group"] == "plain"]
    Dn = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain["row"]])
    sn = plain["v2_score"].to_numpy()

    def sample(scored_csv, pattern):
        sc = pd.read_csv(scored_csv)
        paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(pattern)}
        sc = sc[sc["name"].isin(paths)]
        D = desc_matrix([np.load(paths[n]).astype(np.float32) for n in sc["name"]])
        return sc, D

    rep = {"negatives": "998 plain test galaxies (v2 test split), stored v2.3 scores"}
    hu, Dh = sample("reports/glass/scored_huang.csv", "data/cutouts/huang/*.npy")
    rep["huang"] = analyse(Dh, hu["score"].to_numpy(), Dn, sn)
    keep = (hu["name"] != DUP).to_numpy()
    rep["huang_without_duplicate"] = analyse(Dh[keep], hu["score"].to_numpy()[keep], Dn, sn)
    sa, Ds = sample("reports/glass/scored_slacs_a.csv", os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy"))
    rep["slacs_a"] = analyse(Ds, sa["score"].to_numpy(), Dn, sn)
    ca, Dc = sample("reports/glass/scored_castles.csv", "data/cutouts/castles/*.npy")
    rep["castles"] = analyse(Dc, ca["score"].to_numpy(), Dn, sn, n_boot=1000)
    bi = pd.read_csv("reports/paper_rev5/independent_scored_bells.csv")
    bix = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv").set_index("name")
    Db = desc_matrix([np.load(bix.loc[n, "path"].replace("\\", "/")).astype(np.float32) for n in bi["name"]])
    rep["bells_independent"] = analyse(Db, bi["score"].to_numpy(), Dn, sn)
    rep["arc_light_in_descriptors"] = arc_leakage(meta)
    with open(os.path.join(OUT, "matching_diagnostics.json"), "w") as f:
        json.dump(rep, f, indent=1)
    for k in ("huang", "huang_without_duplicate", "slacs_a", "castles", "bells_independent"):
        r = rep[k]
        print(f"{k:24s} n={r['n_pos']:3d} plain {r['auc_plain']:.3f} matched {r['auc_matched']:.3f} "
              f"fixed{[round(x, 3) for x in r['ci95_weights_fixed']]} refit{[round(x, 3) for x in r['ci95_weights_refit']]} "
              f"ESS {r['ess']:.0f} wmax {r['weight_max']:.1f} top1% {r['weight_share_top1pct']:.2f} "
              f"recall@0.895 {r['recall_high']:.3f}")
        print("    SMD before", {k2: round(v, 2) for k2, v in r["smd_before"].items()},
              "after", {k2: round(v, 2) for k2, v in r["smd_after"].items()})
        print("    sensitivity", {k2: round(v, 3) for k2, v in r["sensitivity"].items()})
    print("arc light:", json.dumps(rep["arc_light_in_descriptors"]))


if __name__ == "__main__":
    main()
