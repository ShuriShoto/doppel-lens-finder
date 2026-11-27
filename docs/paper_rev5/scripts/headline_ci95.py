"""
The paper's real-lens headline table (v4 Table 7) with 95% intervals for every entry, so that
one table carries one confidence level (blocker MJ-4).

For each real sample against the 998 plain test galaxies of the v2 test split:
  * model S ("v1") and GLASS v2.3: AUC against plain galaxies and against deflector-matched
    plain galaxies (src.glass.evaluate.matching_weights, fitted once per sample and held fixed,
    which D-22 showed gives the same intervals as re-fitting inside each resample);
  * stratified bootstrap, 2,000 resamples of lenses and negatives, 95% percentile intervals;
  * v2.3 completeness at its validation-fixed high threshold (0.895), with Wilson 95% intervals.

Stored scores are used throughout (reports/glass/scored_*.csv, scored_test.csv,
reports/paper_rev5/independent_scored_bells.csv). Model S has no stored score for the
independent BELLS sample, so it is scored here with its own preprocessing and D4 averaging
(src.glass.evaluate.V1Scorer, as in the v2 evaluation).

    python docs/paper_rev5/scripts/headline_ci95.py -> reports/paper_rev5/headline_ci95.json
"""
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config
from src.glass.data import load_bank
from src.glass.evaluate import V1Scorer, desc_matrix, matching_weights

THR_HIGH = 0.8954854607582092
THR_V1_1PCT = 0.739   # model S, D4 averaging, 1% FPR on its validation split (paper Section 4.5)
N_BOOT = 2000


def wauc(pos, neg, w=None):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    ww = None if w is None else np.r_[np.ones(len(pos)), w * len(neg) / w.sum()]
    return float(roc_auc_score(y, np.r_[pos, neg], sample_weight=ww))


def boot(pos, neg, w, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(pos), len(pos))
        j = rng.integers(0, len(neg), len(neg))
        out.append(wauc(pos[i], neg[j], None if w is None else w[j]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def main():
    X, _ = load_bank()
    st = pd.read_csv("reports/glass/scored_test.csv")
    plain = st[st["group"] == "plain"]
    Dn = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain["row"]])
    neg = {"v2": plain["v2_score"].to_numpy(), "v1": plain["v1_score"].to_numpy()}

    def stored(csv, pattern):
        sc = pd.read_csv(csv)
        paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(pattern)}
        sc = sc[sc["name"].isin(paths)]
        stamps = [np.load(paths[n]).astype(np.float32) for n in sc["name"]]
        return {"v2": sc["score"].to_numpy(), "v1": sc["v1_score"].to_numpy()}, desc_matrix(stamps)

    samples = {
        "huang": stored("reports/glass/scored_huang.csv", "data/cutouts/huang/*.npy"),
        "castles": stored("reports/glass/scored_castles.csv", "data/cutouts/castles/*.npy"),
        "slacs_a": stored("reports/glass/scored_slacs_a.csv", os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy")),
    }
    bi = pd.read_csv("reports/paper_rev5/independent_scored_bells.csv")
    bix = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv").set_index("name")
    bstamps = [np.load(bix.loc[n, "path"].replace("\\", "/")).astype(np.float32) for n in bi["name"]]
    v1_bells, _ = V1Scorer().score(bstamps)
    samples["bells"] = ({"v2": bi["score"].to_numpy(), "v1": np.asarray(v1_bells)}, desc_matrix(bstamps))

    rep = {"negatives": "998 plain test galaxies; 2,000 stratified bootstrap resamples; 95% intervals",
           "v1_plain_fpr_at_valfixed_1pct": float((neg["v1"] > THR_V1_1PCT).mean()),
           "v2_plain_fpr_at_high": float((neg["v2"] > THR_HIGH).mean())}
    for k, (scores, Dp) in samples.items():
        w, ess = matching_weights(Dp, Dn)
        r = {"n": int(len(scores["v2"])), "kish_ess": float(ess)}
        for m in ("v1", "v2"):
            r[f"{m}_auc_plain"] = wauc(scores[m], neg[m])
            r[f"{m}_auc_plain_ci95"] = boot(scores[m], neg[m], None, 1)
            r[f"{m}_auc_matched"] = wauc(scores[m], neg[m], w)
            r[f"{m}_auc_matched_ci95"] = boot(scores[m], neg[m], w, 2)
        kk = int((scores["v2"] > THR_HIGH).sum())
        r["v2_recall_high"] = [kk, r["n"], kk / r["n"], wilson(kk, r["n"])]
        k1 = int((scores["v1"] > THR_V1_1PCT).sum())
        r["v1_recall_valfixed_1pct"] = [k1, r["n"], k1 / r["n"], wilson(k1, r["n"])]
        rep[k] = r
        print(f"{k:8s} n={r['n']:3d} ESS {ess:5.0f} | S plain {r['v1_auc_plain']:.3f} "
              f"{np.round(r['v1_auc_plain_ci95'], 3)} matched {r['v1_auc_matched']:.3f} "
              f"{np.round(r['v1_auc_matched_ci95'], 3)} | v2 plain {r['v2_auc_plain']:.3f} "
              f"{np.round(r['v2_auc_plain_ci95'], 3)} matched {r['v2_auc_matched']:.3f} "
              f"{np.round(r['v2_auc_matched_ci95'], 3)} | recall {kk}/{r['n']}")
    with open(os.path.join("reports", "paper_rev5", "headline_ci95.json"), "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
