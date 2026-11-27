"""
Each controlled arm (three-seed ensemble, LAST rule) against the deflector-only baseline, both
evaluated against the same deflector-matched plain test galaxies, with a paired bootstrap of the
difference (2,000 resamples of lenses and negatives, 95% intervals). Added in review round 4:
matching leaves part of the population difference (deflector_only_matched.py), so a matched AUC
is compared with what the deflector alone achieves on the same weighted negatives, not with 0.5.

Uses the logits cached by eval_controlled.py (no model is re-run) and the deflector-only model
of score_independent.py. The arms were pre-registered with 0.5 as the reference; this
comparison is an added, post-hoc analysis and is labelled as such.

    python docs/paper_rev5/scripts/controlled_vs_deflector.py -> reports/glass/exp_controlled/controlled_vs_deflector.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join("docs", "paper_rev5", "scripts"))

import numpy as np

from eval_controlled import ARMS, CACHE, SEEDS, epoch_for, load_chunk, stamp_sets, wauc  # noqa: E402
from score_independent import deflector_only  # noqa: E402
from src.glass.data import load_bank  # noqa: E402
from src.glass.evaluate import desc_matrix, matching_weights  # noqa: E402

SAMPLES = ("huang", "slacs_a", "castles", "bells")


def ensemble(arm):
    out = None
    for s in SEEDS:
        ep = epoch_for(arm, s, "LAST")
        L = dict(np.load(os.path.join(CACHE, f"ctl_{arm}_s{s}_epochs__ep{ep:03d}.npz")))
        out = L if out is None else {k: out[k] + L[k] for k in out}
    return {k: v / len(SEEDS) for k, v in out.items()}


def main():
    X, te, sets = stamp_sets()
    _, meta = load_bank()
    plain_mask = (te["kind"].astype(str) == "plain").to_numpy()
    Dn = desc_matrix(load_chunk(X, "bank", te["row"].to_numpy()[plain_mask]))
    base = deflector_only(meta)
    bn = base(Dn)
    D = {k: desc_matrix(load_chunk(X, *sets[k])) for k in SAMPLES}
    W = {k: matching_weights(D[k], Dn)[0] for k in SAMPLES}
    B = {k: base(D[k]) for k in SAMPLES}
    rep = {"rule": "LAST", "negatives": "998 plain test galaxies, matched per sample", "post_hoc": True}
    for k in SAMPLES:
        rep.setdefault("deflector_only_matched", {})[k] = wauc(B[k], bn, W[k])
    for arm in ARMS:
        L = ensemble(arm)
        neg = L["test"][plain_mask]
        rep[arm] = {}
        for k in SAMPLES:
            pos, w = L[k], W[k]
            rng = np.random.default_rng(7)
            diffs = []
            for _ in range(2000):
                i = rng.integers(0, len(pos), len(pos))
                j = rng.integers(0, len(neg), len(neg))
                diffs.append(wauc(pos[i], neg[j], w[j]) - wauc(B[k][i], bn[j], w[j]))
            a = wauc(pos, neg, w)
            rep[arm][k] = {"arm_auc_matched": a, "deflector_auc_matched": rep["deflector_only_matched"][k],
                           "diff": a - rep["deflector_only_matched"][k],
                           "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        print(arm, " | ".join(f"{k} {rep[arm][k]['arm_auc_matched']:.3f}-{rep[arm][k]['deflector_auc_matched']:.3f}="
                              f"{rep[arm][k]['diff']:+.3f} [{rep[arm][k]['diff_ci95'][0]:+.3f}, {rep[arm][k]['diff_ci95'][1]:+.3f}]"
                              for k in SAMPLES))
    with open(os.path.join("reports", "glass", "exp_controlled", "controlled_vs_deflector.json"), "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
