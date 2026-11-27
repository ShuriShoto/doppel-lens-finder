"""
Was the v2 simulation calibration specific to the evaluation lenses?

The v2 source colours and contrasts were tuned until simulated lenses matched the excess
light of the 407 Huang et al. (2021) grade >= 3 lenses (src/glass/calibrate_sims.py), which
are also the main evaluation sample. This repeats the identical measurement on the real
*training* lenses, which are disjoint from every evaluation set (Huang et al. 2020, the
grade < 3 part of Huang et al. 2021 and Jacobs et al. 2019), and on plain galaxies and v2
simulations, with bootstrap intervals on each median. If the training lenses give the same
distribution, a calibration against them would have produced the same simulator, and the
indirect exposure of the simulation-only model to its evaluation lenses is immaterial in
effect (though it remains a fact to disclose).

    python docs/paper_rev5/scripts/calibration_population.py
      -> reports/paper_rev5/calibration_population.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src.glass.calibrate_sims import excess_light

OUT = os.path.join("reports", "paper_rev5")
STATS = ("g_r", "r_z", "excess_snr")


def measure(paths):
    rows = []
    for p in paths:
        r = excess_light(np.load(p).astype(np.float32))
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows)


def summarise(df, n_total, rng):
    out = {"n_total": int(n_total), "n_measured": int(len(df))}
    for k in STATS:
        v = df[k].to_numpy()
        boots = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
        out[k] = {"median": float(np.median(v)), "median_lo95": float(np.percentile(boots, 2.5)),
                  "median_hi95": float(np.percentile(boots, 97.5)),
                  "p16": float(np.percentile(v, 16)), "p84": float(np.percentile(v, 84))}
    return out


def ks(a, b):
    from scipy.stats import ks_2samp
    return {k: {"D": float(ks_2samp(a[k], b[k]).statistic), "p": float(ks_2samp(a[k], b[k]).pvalue)}
            for k in STATS}


def main():
    rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_csv("data/glass/cutouts/lenses_train/index.csv")
    sets = {"huang2021_test_407": sorted(glob.glob("data/cutouts/huang/*.npy"))}
    for cat in ("huang2020", "huang2021", "jacobs2019"):
        sets[f"train_{cat}"] = [p.replace("\\", "/") for p in tr.loc[tr["catalog"] == cat, "path"]]
    sets["train_all"] = [p.replace("\\", "/") for p in tr["path"]]
    measured = {k: measure(v) for k, v in sets.items()}
    rep = {k: summarise(measured[k], len(sets[k]), rng) for k in sets}
    ref = measured["huang2021_test_407"]
    rep["ks_vs_test"] = {k: ks(measured[k], ref) for k in sets if k != "huang2021_test_407"}
    prev = json.load(open(os.path.join("reports", "glass", "sim_realism.json")))
    rep["v2_simulations_as_recorded"] = prev.get("v2_simulations")
    rep["plain_galaxies_as_recorded"] = prev.get("plain_galaxies")
    with open(os.path.join(OUT, "calibration_population.json"), "w") as f:
        json.dump(rep, f, indent=1)
    for k in sets:
        r = rep[k]
        print(f"{k:22s} n={r['n_measured']:4d}/{r['n_total']:4d}  " + "  ".join(
            f"{s} {r[s]['median']:.2f} [{r[s]['median_lo95']:.2f},{r[s]['median_hi95']:.2f}]" for s in STATS))
    v2 = rep["v2_simulations_as_recorded"]
    print("v2 sims (recorded)      " + "  ".join(f"{s} {v2[s]['median']:.2f}" for s in STATS))


if __name__ == "__main__":
    main()
