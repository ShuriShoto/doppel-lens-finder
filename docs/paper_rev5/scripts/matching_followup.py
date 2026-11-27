"""
Two follow-ups to matching_diagnostics.py.

1. Arc light in the deflector descriptors, measured on pixels. The bank's stored descriptors
   are the parent's for every derived stamp (that is what the training re-weighting needs),
   so the first test compared identical numbers. Here the descriptors are recomputed from
   each simulated test lens's own stamp and from its plain parent's stamp.
2. Balance achieved by 5-nearest-neighbour matching (with replacement, standardised
   descriptors) compared with the weighting used in the paper, for Huang and BELLS.

    python docs/paper_rev5/scripts/matching_followup.py -> reports/paper_rev5/matching_followup.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.glass.data import load_bank
from src.glass.evaluate import desc_matrix, matching_weights

NAMES = ["core_mag", "core_col_rb", "core_col_rm", "log_central_sigma"]


def smd(a, b, wb=None):
    wb = np.ones(len(b)) if wb is None else wb
    mb = np.average(b, axis=0, weights=wb)
    vb = np.average((b - mb) ** 2, axis=0, weights=wb)
    return dict(zip(NAMES, ((a.mean(0) - mb) / np.sqrt((a.var(0) + vb) / 2)).round(3).tolist()))


def knn_weights(Dp, Dn, k=5):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(np.vstack([Dp, Dn]))
    P, N = sc.transform(Dp), sc.transform(Dn)
    d = ((P[:, None, :] - N[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :k]
    return np.bincount(idx.ravel(), minlength=len(Dn)).astype(float)


def main():
    X, meta = load_bank()
    t = meta[meta["split"] == "test"]
    plain = t[t["kind"] == "plain"].drop_duplicates("parent").set_index("parent")
    sims = t[(t["kind"] == "sim_galaxy") & t["parent"].isin(plain.index)]
    A = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in sims["row"]])
    B = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain.loc[sims["parent"], "row"]])
    delta = A - B
    th = pd.to_numeric(sims["theta_e"], errors="coerce").to_numpy(float)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    Xd, y = np.vstack([A, B]), np.r_[np.ones(len(A)), np.zeros(len(B))]
    p = cross_val_predict(LogisticRegression(max_iter=3000), StandardScaler().fit_transform(Xd), y,
                          cv=5, method="predict_proba")[:, 1]
    bins = [0, 1.0, 1.5, 2.0, 2.5, 5]
    arc = {"n_pairs": int(len(A)),
           "median_shift": dict(zip(NAMES, np.median(delta, 0).round(4).tolist())),
           "p84_abs_shift": dict(zip(NAMES, np.percentile(np.abs(delta), 84, axis=0).round(4).tolist())),
           "descriptor_auc_lens_vs_own_parent": float(roc_auc_score(y, p)),
           "median_shift_by_theta_e": {f"{lo}-{hi}": dict(zip(NAMES, np.median(delta[(th >= lo) & (th < hi)], 0).round(4).tolist()))
                                       for lo, hi in zip(bins[:-1], bins[1:]) if ((th >= lo) & (th < hi)).sum() > 20}}

    st = pd.read_csv("reports/glass/scored_test.csv")
    pl = st[st["group"] == "plain"]
    Dn = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in pl["row"]])
    out = {"arc_light_in_descriptors_from_pixels": arc}
    hu = pd.read_csv("reports/glass/scored_huang.csv")
    paths = {os.path.splitext(os.path.basename(q))[0]: q for q in glob.glob("data/cutouts/huang/*.npy")}
    hu = hu[hu["name"].isin(paths)]
    Dh = desc_matrix([np.load(paths[n]).astype(np.float32) for n in hu["name"]])
    bix = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv")
    Db = desc_matrix([np.load(q.replace("\\", "/")).astype(np.float32) for q in bix["path"]])
    for name, Dp in (("huang", Dh), ("bells", Db)):
        w, ess = matching_weights(Dp, Dn)
        wk = knn_weights(Dp, Dn)
        out[name] = {"smd_unweighted": smd(Dp, Dn), "smd_weighting": smd(Dp, Dn, w),
                     "smd_knn5": smd(Dp, Dn[wk > 0], wk[wk > 0]),
                     "ess_weighting": float(ess), "ess_knn5": float(wk.sum() ** 2 / (wk ** 2).sum())}
    with open("reports/paper_rev5/matching_followup.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
