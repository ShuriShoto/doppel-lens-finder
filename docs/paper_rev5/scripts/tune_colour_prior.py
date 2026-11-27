"""
Find the source colour prior that a calibration on the real *training* lenses would have
produced, by the same procedure as the v2 calibration (src/glass/calibrate_sims.py):
simulate galaxy-source lenses on the same 400 plain galaxies with the same seed, measure
their excess light exactly as for real lenses, and compare the median g-r with the target.

Target (reports/paper_rev5/calibration_population.json): the 1,645 measurable training
lenses, median excess g-r 0.82 and r-z 0.78. The v2 prior (0.75, 0.75) reproduces the
recorded v2 simulations (g-r 1.10, r-z 0.78) at the first grid point, as a check.

    python docs/paper_rev5/scripts/tune_colour_prior.py
      -> reports/paper_rev5/colour_prior_tuning.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src import config
from src.glass.calibrate_sims import measure, summary
from src.glass.simulate import simulate_lens

OUT = os.path.join("reports", "paper_rev5", "colour_prior_tuning.json")


def run(gr_mean, parents, metas, seed=11):
    os.environ["GLASS_SOURCE_GR_MEAN"] = str(gr_mean)
    rng = np.random.default_rng(seed)
    sims = []
    for st, meta in zip(parents, metas):
        out, _, _ = simulate_lens(st, rng, parent_meta=meta, quasar_fraction=0.0)
        if out is not None:
            sims.append(out)
    df, n = measure(sims)
    return summary(df, n)


def main():
    target = json.load(open("reports/paper_rev5/calibration_population.json"))["train_all"]
    gidx = pd.read_csv(os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv")).sample(n=400, random_state=11)
    parents = [np.load(os.path.join(config.GALAXY_CUTOUT_DIR, f"{n}.npy")) for n in gidx["name"]]
    metas = gidx.to_dict("records")
    res = {}
    for m in (0.75, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05, -0.05):
        s = run(m, parents, metas)
        res[str(m)] = s
        print(f"prior g-r mean {m:.2f}: measured g-r {s['g_r']['median']:.3f}  r-z "
              f"{s['r_z']['median']:.3f}  snr {s['excess_snr']['median']:.1f}", flush=True)
    xs = np.array([float(k) for k in res])
    ys = np.array([res[k]["g_r"]["median"] for k in res])
    o = np.argsort(ys)
    chosen = float(np.interp(target["g_r"]["median"], ys[o], xs[o]))
    out = {"target_population": "real training lenses (Huang+20, Huang+21 grade<3, Jacobs+19)",
           "target_g_r": target["g_r"]["median"], "target_r_z": target["r_z"]["median"],
           "grid": res, "chosen_gr_mean": round(chosen, 3)}
    s = run(round(chosen, 3), parents, metas)
    out["check_at_chosen"] = s
    print(f"chosen prior g-r mean {chosen:.3f}: measured g-r {s['g_r']['median']:.3f} "
          f"(target {target['g_r']['median']:.3f})")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
