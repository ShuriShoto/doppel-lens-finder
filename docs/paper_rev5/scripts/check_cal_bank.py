"""
Checks on the recalibrated bank data/glass/bank_cal_train (arm A_cal; PROTOCOL_controlled.md
amendment; review round 2 §B.1).

1. It must differ from the frozen bank only through the shared source colour prior: the same
   rows, parents, splits, kinds and labels; the same lens geometry; plain galaxies
   pixel-identical; only colour columns and the pixels of colour-bearing stamps changed.
2. Its simulated lenses, measured with the same excess-light statistic as the calibration
   (src/glass/calibrate_sims.py), against the training-lens target (g-r 0.82) and the Huang
   evaluation lenses (1.11).

    python docs/paper_rev5/scripts/check_cal_bank.py -> reports/paper_rev5/cal_bank_check.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src.glass.calibrate_sims import measure, summary
from src.glass.data import load_bank


def main():
    Xa, ma = load_bank("data/glass/bank")
    Xb, mb = load_bank("data/glass/bank_cal_train")
    rep = {"rows": [int(len(ma)), int(len(mb))]}
    # The builder writes rows in worker-completion order (Pool.imap_unordered), so the two
    # banks are aligned by (parent, kind, order within that parent and kind), not by row.
    for m in (ma, mb):
        m["_k"] = m.groupby(["parent", "kind"]).cumcount()
    key = ["parent", "kind", "_k"]
    ma = ma.sort_values(key).reset_index(drop=True)
    mb = mb.sort_values(key).reset_index(drop=True)
    rep["aligned_keys_identical"] = bool((ma[key].astype(str).values == mb[key].astype(str).values).all())
    same = ["parent", "split", "kind", "label", "theta_e", "lens_q", "src_offset_frac", "src_re",
            "arc_contrast", "shear_g1", "shear_g2", "config"]
    rep["identical_columns"] = {c: bool(ma[c].astype(str).equals(mb[c].astype(str))) for c in same if c in ma}
    diff_cols = [c for c in ma.columns if c in mb.columns and not ma[c].astype(str).equals(mb[c].astype(str))]
    rep["differing_columns"] = diff_cols
    rng = np.random.default_rng(0)
    pix = {}
    for kind in ["plain", "sim_galaxy", "sim_quasar", "companion", "spiral", "tidal", "ring", "edgeon",
                 "merger", "artefact", "pointsource", "lenses_train"]:
        rows = ma.index[ma["kind"].astype(str) == kind].to_numpy()
        if len(rows) == 0:
            continue
        pick = rng.choice(rows, min(200, len(rows)), replace=False)
        d = [float(np.abs(np.asarray(Xa[ma.loc[i, "row"]], np.float32) - np.asarray(Xb[mb.loc[i, "row"]], np.float32)).max())
             for i in pick]
        pix[kind] = {"n_checked": int(len(pick)), "fraction_pixel_identical": float(np.mean(np.array(d) == 0)),
                     "max_abs_diff": float(max(d))}
    rep["pixels_by_kind"] = pix

    t = ma.index[(ma["split"] == "test") & (ma["kind"].astype(str) == "sim_galaxy")].to_numpy()
    pick = rng.choice(t, 400, replace=False)
    res = {}
    for lab, X, m in (("frozen_bank_v2", Xa, ma), ("cal_bank_A_cal", Xb, mb)):
        df, n = measure([np.asarray(X[m.loc[i, "row"]], np.float32) for i in pick])
        res[lab] = summary(df, n)
    rep["excess_light_test_sims"] = res
    cp = json.load(open("reports/paper_rev5/calibration_population.json"))
    rep["targets"] = {"training_lenses_g_r": cp["train_all"]["g_r"]["median"],
                      "huang_evaluation_g_r": cp["huang2021_test_407"]["g_r"]["median"]}
    with open("reports/paper_rev5/cal_bank_check.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "excess_light_test_sims"}, indent=1))
    for lab, s in res.items():
        print(lab, "g-r", round(s["g_r"]["median"], 3), "r-z", round(s["r_z"]["median"], 3),
              "S/N", round(s["excess_snr"]["median"], 1))
    print("targets:", rep["targets"])


if __name__ == "__main__":
    main()
