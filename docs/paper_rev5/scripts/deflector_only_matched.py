"""
The deflector-only baseline against plain and against deflector-matched plain galaxies, beside
v2.3, for every real sample (review round 4: the BELLS plain-galaxy AUC must not be read at
face value).

The deflector-only model is the one of score_independent.py and src/glass/evaluate.py: a
quadratic logistic regression on the four deflector descriptors, trained on train-split plain
galaxies against the real training lenses. It is evaluated against the 998 plain test galaxies,
unweighted and with the matching weights of each sample (src.glass.evaluate.matching_weights,
held fixed), with 95% stratified bootstrap intervals (2,000 resamples). If matching removed the
population difference completely, its matched AUC would be 0.5; how far it stays above 0.5
measures what the matching leaves.

    python docs/paper_rev5/scripts/deflector_only_matched.py -> reports/paper_rev5/deflector_only_matched.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src import config
from src.glass.data import load_bank
from src.glass.evaluate import desc_matrix, matching_weights

sys.path.insert(0, os.path.join("docs", "paper_rev5", "scripts"))
from headline_ci95 import boot, wauc          # noqa: E402
from score_independent import deflector_only  # noqa: E402


def main():
    X, meta = load_bank()
    st = pd.read_csv("reports/glass/scored_test.csv")
    plain = st[st["group"] == "plain"]
    Dn = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain["row"]])
    sn = plain["v2_score"].to_numpy()
    base = deflector_only(meta)
    bn = base(Dn)

    def stored(csv, pattern):
        sc = pd.read_csv(csv)
        paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(pattern)}
        sc = sc[sc["name"].isin(paths)]
        return sc["score"].to_numpy(), desc_matrix([np.load(paths[n]).astype(np.float32) for n in sc["name"]])

    samples = {
        "huang": stored("reports/glass/scored_huang.csv", "data/cutouts/huang/*.npy"),
        "slacs_a": stored("reports/glass/scored_slacs_a.csv", os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy")),
        "castles": stored("reports/glass/scored_castles.csv", "data/cutouts/castles/*.npy"),
    }
    bi = pd.read_csv("reports/paper_rev5/independent_scored_bells.csv")
    bix = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv").set_index("name")
    samples["bells"] = (bi["score"].to_numpy(),
                        desc_matrix([np.load(bix.loc[n, "path"].replace("\\", "/")).astype(np.float32) for n in bi["name"]]))

    rep = {"negatives": "998 plain test galaxies; 95% stratified bootstrap, 2,000 resamples; weights held fixed"}
    for k, (s, D) in samples.items():
        w, ess = matching_weights(D, Dn)
        b = base(D)
        r = {"n": int(len(s)), "kish_ess": float(ess),
             "v2_auc_plain": wauc(s, sn), "v2_auc_plain_ci95": boot(s, sn, None, 1),
             "v2_auc_matched": wauc(s, sn, w), "v2_auc_matched_ci95": boot(s, sn, w, 2),
             "deflector_only_auc_plain": wauc(b, bn), "deflector_only_auc_plain_ci95": boot(b, bn, None, 3),
             "deflector_only_auc_matched": wauc(b, bn, w), "deflector_only_auc_matched_ci95": boot(b, bn, w, 4)}
        rng = np.random.default_rng(5)
        diffs = []
        for _ in range(2000):            # paired: the same lenses and negatives for both models
            i = rng.integers(0, len(s), len(s))
            j = rng.integers(0, len(sn), len(sn))
            diffs.append(wauc(s[i], sn[j], w[j]) - wauc(b[i], bn[j], w[j]))
        r["matched_diff_v2_minus_deflector"] = r["v2_auc_matched"] - r["deflector_only_auc_matched"]
        r["matched_diff_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        rep[k] = r
        print(f"   matched v2.3 - deflector-only {r['matched_diff_v2_minus_deflector']:+.3f} {np.round(r['matched_diff_ci95'], 3)}")
        print(f"{k:8s} n={r['n']:3d} ESS {ess:5.0f} | v2.3 plain {r['v2_auc_plain']:.3f} "
              f"{np.round(r['v2_auc_plain_ci95'], 3)} matched {r['v2_auc_matched']:.3f} "
              f"{np.round(r['v2_auc_matched_ci95'], 3)} | deflector-only plain {r['deflector_only_auc_plain']:.3f} "
              f"{np.round(r['deflector_only_auc_plain_ci95'], 3)} matched {r['deflector_only_auc_matched']:.3f} "
              f"{np.round(r['deflector_only_auc_matched_ci95'], 3)}")
    with open(os.path.join("reports", "paper_rev5", "deflector_only_matched.json"), "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
