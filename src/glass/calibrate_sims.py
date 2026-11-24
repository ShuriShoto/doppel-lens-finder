"""
Do simulated lenses look like real ones? Measure both the same way.

    python -m src.glass.calibrate_sims [--n 400]

For every stamp the smooth, axisymmetric part of the light (the deflector) is
removed band by band with an azimuthal median, and what is left within
1-4" of the centre above 3 sigma -- arcs, counter-images, companions -- is
measured: its colours (g-r, r-z, AB) and its total significance and extent.

The comparison set is the 407 Huang et al. (2021) grade >= 3 lenses: real
systems in the same survey. Plain galaxies give the baseline (excess light
around a galaxy with no lens). The measurement includes some deflector
leakage, so absolute colours are redder than the pure arc light; that is why
sims are compared to real lenses with the *same* measurement rather than to
literature arc colours.

Writes reports/glass/sim_realism.json and a figure.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from src import config
from src.glass.quality import robust_sky
from src.glass.simulate import simulate_lens

REPORT = os.path.join(config.REPORT_DIR, "glass")


def excess_light(stamp, pixel_scale=0.262, rmin=1.0, rmax=4.0, nsig=3.0):
    h = stamp.shape[0]
    yy, xx = np.indices(stamp.shape[:2])
    r_pix = np.hypot(xx - (h - 1) / 2, yy - (h - 1) / 2)
    rbin = np.floor(r_pix).astype(int)
    res = np.empty(stamp.shape, dtype=np.float64)
    for b in range(stamp.shape[-1]):
        band = stamp[..., b].astype(np.float64)
        med = np.array([np.median(band[rbin == k]) if (rbin == k).any() else 0.0
                        for k in range(rbin.max() + 1)])
        res[..., b] = band - med[rbin]
    _, sig = robust_sky(stamp)
    snr = (res / sig).sum(-1) / np.sqrt(stamp.shape[-1])
    ring = (r_pix * pixel_scale >= rmin) & (r_pix * pixel_scale <= rmax)
    sel = ring & (snr > nsig)
    if sel.sum() < 4:
        return None
    flux = res[sel].sum(0)
    if np.any(flux <= 0):
        return None
    z, r, g = flux[:3]
    return {"g_r": -2.5 * np.log10(g / r), "r_z": -2.5 * np.log10(r / z),
            "excess_snr": float(snr[sel].sum() / np.sqrt(sel.sum())),
            "excess_px": int(sel.sum())}


def measure(stamps):
    rows = [excess_light(s) for s in stamps]
    return pd.DataFrame([r for r in rows if r is not None]), len(rows)


def summary(df, n_total):
    out = {"n_measured": int(len(df)), "n_total": int(n_total),
           "detected_fraction": round(len(df) / max(n_total, 1), 3)}
    for c in ("g_r", "r_z", "excess_snr", "excess_px"):
        v = df[c].to_numpy()
        out[c] = {"median": round(float(np.median(v)), 3),
                  "p16": round(float(np.percentile(v, 16)), 3),
                  "p84": round(float(np.percentile(v, 84)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(REPORT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    huang = [np.load(p) for p in sorted(glob.glob(os.path.join(config.PROJECT_ROOT,
                                                               "data/cutouts/huang/*.npy")))]
    gidx = pd.read_csv(os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv"))
    gidx = gidx.sample(n=min(args.n, len(gidx)), random_state=args.seed)
    parents = [np.load(os.path.join(config.GALAXY_CUTOUT_DIR, f"{n}.npy")) for n in gidx["name"]]
    metas = gidx.to_dict("records")

    man = pd.read_csv(config.MANIFEST_PATH)
    v1 = [np.load(os.path.join(config.PROJECT_ROOT, p))
          for p in man[man.source == "sim"].sample(n=args.n, random_state=args.seed).path]

    v2 = []
    for st, meta in zip(parents, metas):
        out, _, _ = simulate_lens(st, rng, parent_meta=meta, quasar_fraction=0.0)
        if out is not None:
            v2.append(out)

    sets = {"huang2021_real": huang, "plain_galaxies": parents,
            "v1_simulations": v1, "v2_simulations": v2}
    res = {}
    for name, stamps in sets.items():
        df, n = measure(stamps)
        res[name] = summary(df, n)
        s = res[name]
        print(f"{name:16s} n={s['n_measured']:4d}/{s['n_total']:<4d} "
              f"g-r {s['g_r']['median']:+.2f} [{s['g_r']['p16']:+.2f},{s['g_r']['p84']:+.2f}]  "
              f"r-z {s['r_z']['median']:+.2f} [{s['r_z']['p16']:+.2f},{s['r_z']['p84']:+.2f}]  "
              f"S/N {s['excess_snr']['median']:6.1f}  px {s['excess_px']['median']:5.0f}")
        res[name]["_df"] = df

    _figure({k: v.pop("_df") for k, v in res.items()})
    with open(os.path.join(REPORT, "sim_realism.json"), "w") as f:
        json.dump(res, f, indent=2)


def _figure(dfs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    style = {"huang2021_real": ("black", "Huang+21 real lenses", 2.2),
             "plain_galaxies": ("0.6", "plain galaxies", 1.2),
             "v1_simulations": ("crimson", "v1 simulations", 1.5),
             "v2_simulations": ("royalblue", "v2 simulations", 1.8)}
    for k, df in dfs.items():
        c, lab, lw = style[k]
        ax[0].hist(df["g_r"], bins=np.linspace(-1, 3, 41), histtype="step", color=c, lw=lw,
                   density=True, label=lab)
        ax[1].hist(df["r_z"], bins=np.linspace(-1, 2.5, 36), histtype="step", color=c, lw=lw,
                   density=True)
        ax[2].hist(np.log10(df["excess_snr"]), bins=np.linspace(0, 3, 31), histtype="step",
                   color=c, lw=lw, density=True)
    ax[0].set_xlabel("g - r of excess light (AB)")
    ax[1].set_xlabel("r - z of excess light (AB)")
    ax[2].set_xlabel("log10 significance of excess light")
    ax[0].legend(fontsize=8)
    for a in ax:
        a.set_yticks([])
    fig.suptitle("Excess (non-axisymmetric) light within 1-4\": simulations vs real lenses")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "sim_realism.png"), dpi=140)


if __name__ == "__main__":
    main()
