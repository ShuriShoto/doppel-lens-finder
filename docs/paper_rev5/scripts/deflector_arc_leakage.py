"""
Post hoc (review round 5): does the deflector-only model respond to arc light that leaks into
its 7x7-pixel core descriptors?

Inference only. Every simulated lens of the v2 test split (galaxy sources and quasar sources)
is paired with its own plain parent galaxy, the same real stamp before injection. Both are
described from pixels with src.glass.evaluate.desc_matrix and scored with the deflector-only
model of score_independent.py (quadratic logistic regression on the four descriptors, trained
on train-split plain galaxies against the real training lenses). If the lens scores reliably
higher than its own parent, arc light reaches the descriptors and part of the deflector-only
matched AUC on real lenses is lens signal, so the model-minus-deflector-only differences of
Section 8 understate the lens signal.

Statistics, overall and in bins of the simulated Einstein radius (area-equivalent; < 1.3",
1.3-2", > 2"):
* mean and median paired score difference (lens minus parent);
* fraction of pairs in which the lens scores higher (ties counted as one half), which is the
  AUC of the deflector-only model for a lens against its own parent;
* 95% intervals from a cluster bootstrap over parent galaxies (2,000 resamples), because
  several simulated lenses share one parent.

Also reported: the post-matching standardised mean differences of the four descriptors for the
Huang and BELLS samples (from matching_diagnostics.json).

    python docs/paper_rev5/scripts/deflector_arc_leakage.py              -> reports/paper_rev5/deflector_arc_leakage.json
    python docs/paper_rev5/scripts/deflector_arc_leakage.py --auc-effect -> adds the AUC effect to the same file
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join("docs", "paper_rev5", "scripts"))

import numpy as np
import pandas as pd

from score_independent import deflector_only  # noqa: E402
from src.glass.data import load_bank  # noqa: E402
from src.glass.evaluate import desc_matrix  # noqa: E402

BINS = [("<1.3", 0.0, 1.3), ("1.3-2", 1.3, 2.0), (">2", 2.0, 99.0)]
N_BOOT = 2000


def stats(d, groups, seed):
    """d: paired differences; groups: parent id per pair (cluster bootstrap)."""
    win = (d > 0) + 0.5 * (d == 0)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    bm, bmed, bw = [], [], []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bm.append(d[sel].mean())
        bmed.append(np.median(d[sel]))
        bw.append(win[sel].mean())
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_pairs": int(len(d)), "n_parents": int(len(ug)),
            "mean_diff": float(d.mean()), "mean_diff_ci95": ci(bm),
            "median_diff": float(np.median(d)), "median_diff_ci95": ci(bmed),
            "frac_lens_higher": float(win.mean()), "frac_lens_higher_ci95": ci(bw)}


def main():
    X, meta = load_bank()
    t = meta[meta["split"] == "test"]
    plain = t[t["kind"].astype(str) == "plain"].drop_duplicates("parent").set_index("parent")
    sims = t[t["kind"].astype(str).isin(["sim_galaxy", "sim_quasar"]) & t["parent"].isin(plain.index)]
    base = deflector_only(meta)
    A = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in sims["row"]])
    B = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain.loc[sims["parent"], "row"]])
    sa, sb = base(A), base(B)
    d = sa - sb
    th = pd.to_numeric(sims["theta_e"], errors="coerce").to_numpy(float)
    kind = sims["kind"].astype(str).to_numpy()
    par = sims["parent"].astype(str).to_numpy()

    # scale: spread of the deflector-only score among plain test galaxies
    rep = {"post_hoc": True, "model": "deflector-only (score_independent.deflector_only)",
           "plain_parent_score_sd": float(np.std(sb)), "plain_parent_score_median": float(np.median(sb))}
    for lab, m in (("all", np.ones(len(d), bool)), ("sim_galaxy", kind == "sim_galaxy"),
                   ("sim_quasar", kind == "sim_quasar")):
        r = {"overall": stats(d[m], par[m], 1)}
        for name, lo, hi in BINS:
            mm = m & (th >= lo) & (th < hi)
            if mm.sum() >= 20:
                r[f"theta_e {name}"] = stats(d[mm], par[mm], 2)
        rep[lab] = r

    md = json.load(open(os.path.join("reports", "paper_rev5", "matching_diagnostics.json")))
    rep["smd_after_matching"] = {k: md[src]["smd_after"] for k, src in (("huang", "huang"), ("bells", "bells_independent"))}
    rep["smd_before_matching"] = {k: md[src]["smd_before"] for k, src in (("huang", "huang"), ("bells", "bells_independent"))}

    with open(os.path.join("reports", "paper_rev5", "deflector_arc_leakage.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(f"plain parents: deflector-only score median {rep['plain_parent_score_median']:.3f}, SD {rep['plain_parent_score_sd']:.3f}")
    for lab in ("all", "sim_galaxy", "sim_quasar"):
        for k, v in rep[lab].items():
            print(f"{lab:10s} {k:16s} n={v['n_pairs']:5d} ({v['n_parents']} parents) "
                  f"mean {v['mean_diff']:+.4f} {np.round(v['mean_diff_ci95'], 4)} "
                  f"median {v['median_diff']:+.4f} {np.round(v['median_diff_ci95'], 4)} "
                  f"P(lens>parent) {v['frac_lens_higher']:.3f} {np.round(v['frac_lens_higher_ci95'], 3)}")
    print("SMD after matching:", json.dumps(rep["smd_after_matching"]))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def auc_effect():
    """How much the leakage moves a deflector-only AUC: the AUC of the simulated lenses against
    the 998 plain test galaxies, minus the same AUC with each lens replaced by its own parent
    (cluster bootstrap over parents, 95%)."""
    from sklearn.metrics import roc_auc_score
    X, meta = load_bank()
    t = meta[meta["split"] == "test"]
    plain = t[t["kind"].astype(str) == "plain"].drop_duplicates("parent").set_index("parent")
    sims = t[t["kind"].astype(str).isin(["sim_galaxy", "sim_quasar"]) & t["parent"].isin(plain.index)]
    base = deflector_only(meta)
    sa = base(desc_matrix([np.asarray(X[r], dtype=np.float32) for r in sims["row"]]))
    sb = base(desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain.loc[sims["parent"], "row"]]))
    sn = base(desc_matrix([np.asarray(X[r], dtype=np.float32) for r in plain["row"]]))
    par = sims["parent"].astype(str).to_numpy()
    auc = lambda p: float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(sn))], np.r_[p, sn]))
    ug = np.unique(par)
    idx = {g: np.flatnonzero(par == g) for g in ug}
    rng = np.random.default_rng(3)
    bd = []
    for _ in range(1000):
        sel = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bd.append(auc(sa[sel]) - auc(sb[sel]))
    out = {"auc_lenses_vs_plain": auc(sa), "auc_own_parents_vs_plain": auc(sb), "delta": auc(sa) - auc(sb),
           "delta_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
    p = os.path.join("reports", "paper_rev5", "deflector_arc_leakage.json")
    rep = json.load(open(p))
    rep["auc_effect"] = out
    json.dump(rep, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--auc-effect":
    auc_effect()
