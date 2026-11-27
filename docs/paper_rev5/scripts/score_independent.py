"""
Score the frozen independent set (PROTOCOL_independent.md) once with GLASS v2.3, and report
the HST-confirmed subset of the Huang test sample.

The method is identical to src/glass/evaluate.py:
* negatives: the 998 plain test galaxies, with their stored v2.3 scores (reports/glass/scored_test.csv);
* matching weights: src.glass.evaluate.matching_weights on the deflector descriptors;
* deflector-only baseline: logistic regression on train-split plain galaxies vs training lenses.

GPU scoring runs with TF32 off, which reproduces the CPU scores to 3e-7 (D-18).

    python docs/paper_rev5/scripts/score_independent.py
      -> reports/paper_rev5/independent_scores.json, independent_scored_bells.csv
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch

from src.glass.data import load_bank
from src.glass.evaluate import desc_matrix, detection_block, matching_weights
from src.glass.predict import ENSEMBLE_PATH, GlassPredictor

OUT = os.path.join("reports", "paper_rev5")
THR = {"candidate": 0.6811977624893188, "high": 0.8954854607582092, "very_high": 0.9647926688194275}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def recall(scores):
    s = np.asarray(scores)
    return {b: {"k": int((s >= t).sum()), "n": int(len(s)), "recall": float((s >= t).mean()),
                "wilson95": wilson(int((s >= t).sum()), len(s))} for b, t in THR.items()}


def deflector_only(meta):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    trm = meta[(meta["split"] == "train") & meta["kind"].isin(["plain", "lenses_train"])]
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    D = np.array(trm[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    D[:, 3] = np.log10(np.clip(D[:, 3], 1, None))
    ok = np.isfinite(D).all(1)
    y = (trm["kind"] == "lenses_train").to_numpy().astype(int)
    sc = StandardScaler().fit(D[ok])
    pf = PolynomialFeatures(2, include_bias=False)
    clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(
        pf.fit_transform(sc.transform(D[ok])), y[ok])
    return lambda X: clf.predict_proba(pf.transform(sc.transform(X)))[:, 1]


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rep = {"model": "GLASS v2.3 (models/glass/ensemble.json)", "device": device, "tf32": False}

    X, meta = load_bank()
    st = pd.read_csv("reports/glass/scored_test.csv")
    plain = st[st["group"] == "plain"]
    plain_stamps = [np.asarray(X[r], dtype=np.float32) for r in plain["row"]]
    plain_D = desc_matrix(plain_stamps)
    plain_s = plain["v2_score"].to_numpy()
    base = deflector_only(meta)
    base_plain = base(plain_D)

    ix = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv")
    stamps = [np.load(p.replace("\\", "/")).astype(np.float32) for p in ix["path"]]
    gp = GlassPredictor.load(ENSEMBLE_PATH, device=device, tta="d4")
    df = gp.score_stamps(stamps, ix["name"], qc=True)
    s = df["score"].to_numpy()
    D = desc_matrix(stamps)
    w, ess = matching_weights(D, plain_D)
    rep["bells"] = {
        "n": int(len(s)),
        "recall_at_frozen_thresholds": recall(s),
        "auc_plain": detection_block(s, plain_s)["auc"],
        "auc_matched": detection_block(s, plain_s, w)["auc"],
        "matched_effective_n": float(ess),
        "deflector_only_auc_plain": detection_block(base(D), base_plain)["auc"],
        "artefact_flags": int(df["artefact"].astype(str).str.lower().eq("true").sum()) if "artefact" in df else None,
        "note": "frozen independent set; scored once",
    }
    out = ix[["name", "ra", "dec"]].copy()
    out["score"] = s
    out["band"] = df["band"].to_numpy()
    out["theta_e_pred"] = df["theta_e"].to_numpy()
    out.to_csv(os.path.join(OUT, "independent_scored_bells.csv"), index=False)

    sub = pd.read_csv(os.path.join(OUT, "slf1_confirmed_huang_test_subset.csv"))
    hu = pd.read_csv("reports/glass/scored_huang.csv")
    names = {os.path.splitext(os.path.basename(str(p).replace("\\", "/")))[0] for p in sub["path"]}
    conf = hu[hu["name"].isin(names)]
    rest = hu[~hu["name"].isin(names)]
    rep["huang_confirmed_subset"] = {
        "n": int(len(conf)), "n_rest": int(len(rest)),
        "recall_confirmed": recall(conf["score"]), "recall_rest": recall(rest["score"]),
        "note": "subset of the reused Huang test benchmark that SLF I confirmed with HST; not independent"}
    with open(os.path.join(OUT, "independent_scores.json"), "w") as f:
        json.dump(rep, f, indent=1)
    b = rep["bells"]
    print(f"BELLS n={b['n']}: AUC plain {b['auc_plain']:.3f}, matched {b['auc_matched']:.3f} "
          f"(ESS {b['matched_effective_n']:.0f}), deflector-only {b['deflector_only_auc_plain']:.3f}")
    for k, v in b["recall_at_frozen_thresholds"].items():
        print(f"  {k:9s} {v['k']}/{v['n']} = {v['recall']:.3f}  95% [{v['wilson95'][0]:.3f}, {v['wilson95'][1]:.3f}]")
    h = rep["huang_confirmed_subset"]
    for k in THR:
        c, r = h["recall_confirmed"][k], h["recall_rest"][k]
        print(f"Huang HST-confirmed {k:9s} {c['k']}/{c['n']} = {c['recall']:.3f} [{c['wilson95'][0]:.2f},{c['wilson95'][1]:.2f}]"
              f"   rest {r['k']}/{r['n']} = {r['recall']:.3f}")


if __name__ == "__main__":
    main()
