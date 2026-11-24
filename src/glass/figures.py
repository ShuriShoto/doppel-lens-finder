"""
Figures for the GLASS v2 evaluation (static PNGs for the paper).

Style: one categorical order everywhere -- v2 in slot 1 (blue), v1 in slot 2
(orange), a third reference series in slot 3 (aqua); the first three slots of
the reference palette validate on all pairs, so v1/v2 stay distinguishable
under colour-vision deficiency. Text is ink-coloured, never series-coloured;
grids recessive; one y-axis per panel; legends always present for >= 2 series.
"""

import os

import numpy as np

from src import config

REPORT = os.path.join(config.REPORT_DIR, "glass")
V2, V1, REF = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "lines.linewidth": 2.0, "legend.frameon": False})
    return plt


def roc(y, s):
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, s)
    return f, t


def fig_real_roc(res, scores, tm, plt):
    plain = tm["group"].to_numpy() == "plain"
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for a, (k, title) in zip(ax, (("huang", "Huang+21 lenses (n=%d)"),
                                  ("castles", "CASTLES lensed quasars (n=%d)"),
                                  ("slacs_a", "SLACS grade A (n=%d)"))):
        for model, col in (("v2", V2), ("v1", V1)):
            ps, ns = scores[model][k], scores[model]["test"][plain]
            y = np.r_[np.ones(len(ps)), np.zeros(len(ns))]
            f, t = roc(y, np.r_[ps, ns])
            auc = res["real_lenses"][k][model]["plain"]["auc"]
            a.plot(f, t, color=col, label=f"{model}  AUC {auc:.3f}")
        a.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
        a.set_xscale("log")
        a.set_xlim(1e-3, 1)
        a.set_ylim(0, 1)
        a.set_title(title % len(scores["v2"][k]))
        a.set_xlabel("false-positive rate on plain galaxies (log)")
        a.legend(loc="upper left")
    ax[0].set_ylabel("completeness")
    fig.suptitle("Real lenses ranked against real massive galaxies (test split)", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_real_roc.png"), dpi=150)
    plt.close(fig)


def fig_auc_table(res, plt):
    """AUC of each model against five negative sets, with the deflector-only reference."""
    sets = ["plain", "matched", "hard", "v1style", "v1paper"]
    labels = ["plain\ngalaxies", "deflector-\nmatched", "all hard\nnegatives",
              "companions\n+ SLACS X", "paper's 226\nnegatives"]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    handles = None
    for a, k in zip(ax, ("huang", "castles", "slacs_a")):
        x = np.arange(len(sets))
        bars = []
        for off, model, col in ((-0.18, "v2", V2), (0.18, "v1", V1)):
            blk = res["real_lenses"][k][model]
            v = np.array([blk[s]["auc"] for s in sets])
            lo = np.array([blk[s].get("auc_lo", np.nan) for s in sets])
            hi = np.array([blk[s].get("auc_hi", np.nan) for s in sets])
            bars.append(a.bar(x + off, v, width=0.34, color=col, label=model,
                              edgecolor=SURF, linewidth=2))
            a.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK2,
                       elinewidth=1, capsize=2)
        handles = bars
        if "deflector_only_baseline" in res:
            b = res["deflector_only_baseline"][k]["auc"]
            a.axhline(b, color=REF, lw=1.5, ls="--")
            a.text(1.0, 1.0, f"deflector-only (dashed): {b:.2f}", transform=a.transAxes,
                   ha="right", va="top", color=INK2, fontsize=8)
        a.axhline(0.5, color=INK2, lw=1, ls=":")
        a.set_axisbelow(True)
        a.set_xticks(x)
        a.set_xticklabels(labels, fontsize=8)
        a.set_ylim(0.0, 1.02)
        a.set_title({"huang": "Huang+21", "castles": "CASTLES", "slacs_a": "SLACS A"}[k])
    ax[0].set_ylabel("ROC AUC (68% bootstrap)")
    fig.legend(handles, ["v2", "v1"], loc="upper right", ncol=2, frameon=False)
    fig.text(0.01, 0.01, "Dotted line: chance. The paper's 226 negatives carry v1's synthetic "
             "companions, which are bluer than any real galaxy: that set favours v1 and "
             "penalises v2 (see docs/GLASS_V2.md).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(REPORT, "fig_auc_by_negative_set.png"), dpi=150)
    plt.close(fig)


def fig_completeness(res, plt):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for a, col, xl in zip(ax, ("theta_e", "arc_snr"),
                          ("simulated Einstein radius (\")", "delivered arc peak S/N")):
        for model, c in (("v2", V2), ("v1", V1)):
            rows = res["simulated"][model]["completeness_at_hard1pct"][col]
            x = np.array([np.sqrt(r["lo"] * r["hi"]) if col == "arc_snr" else 0.5 * (r["lo"] + r["hi"])
                          for r in rows])
            y = np.array([r["completeness"] for r in rows])
            lo = np.array([r["lo68"] for r in rows])
            hi = np.array([r["hi68"] for r in rows])
            a.plot(x, y, "-o", color=c, ms=6, label=model)
            a.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        if col == "arc_snr":
            a.set_xscale("log")
        a.set_xlabel(xl)
        a.set_ylim(0, 1.02)
        a.legend(loc="lower right")
    ax[0].set_ylabel("completeness at 1% FPR (all test negatives)")
    fig.suptitle("Simulated test lenses: what each model can find", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_completeness.png"), dpi=150)
    plt.close(fig)


def fig_false_positives(res, plt):
    fp = res["false_positives_by_class"]
    kinds = [k for k in fp["v2"] if k != "plain"]
    order = sorted(kinds, key=lambda k: -fp["v1"].get(k, {}).get("fp_rate_at_plain1pct", 0))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(order))
    for off, model, col in ((-0.2, "v2", V2), (0.2, "v1", V1)):
        v = [fp[model][k]["fp_rate_at_plain1pct"] for k in order]
        ax.bar(x + off, v, width=0.38, color=col, label=model, edgecolor=SURF, linewidth=2)
    ax.axhline(0.01, color=INK2, lw=1, ls=":")
    ax.text(len(order) - 0.5, 0.012, "plain-galaxy rate (1%)", ha="right", va="bottom",
            color=INK2, fontsize=8)
    def short(k):
        k = k.replace("contaminants:", "GZ ").replace("artifact", "artefact")
        return {"real_artefact": "real artefact", "slacs_grade_x": "SLACS X"}.get(k, k)

    ax.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short(k)}\n(n={fp['v2'][k]['n']})" for k in order], fontsize=8)
    ax.set_ylabel("fraction flagged")
    ax.set_title("Look-alikes flagged as lenses, at each model's 1%-FPR threshold on plain galaxies")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_false_positives.png"), dpi=150)
    plt.close(fig)


def fig_parameters(frames, tm, plt):
    df = frames["test"]
    sim = tm["group"].to_numpy() == "sim"
    tt = tm["theta_e"].astype(float).to_numpy()
    qt = tm["lens_q"].astype(float).to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    a = ax[0]
    a.errorbar(tt[sim], df["theta_e"].to_numpy()[sim], yerr=df["theta_e_sigma"].to_numpy()[sim],
               fmt="o", ms=2.5, color=V2, ecolor="#b7d3f6", elinewidth=0.6, alpha=0.8)
    a.plot([0.5, 3.5], [0.5, 3.5], color=INK2, lw=1, ls="--")
    a.set_xlabel("true theta_E (\", area-equivalent)")
    a.set_ylabel("predicted theta_E (\")")
    a.set_title("Einstein radius")
    a = ax[1]
    a.plot(qt[sim], df["q"].to_numpy()[sim], "o", ms=2.5, color=V2, alpha=0.6)
    a.plot([0.3, 1], [0.3, 1], color=INK2, lw=1, ls="--")
    a.set_xlabel("true axis ratio q")
    a.set_ylabel("predicted q")
    a.set_title("Mass axis ratio")
    a = ax[2]
    e1 = tm["e1"].astype(float).to_numpy()
    e2 = tm["e2"].astype(float).to_numpy()
    et = np.hypot(e1, e2)
    sel = sim & (et > 0.1)
    pat = np.degrees(0.5 * np.arctan2(e2, e1)) % 180
    d = ((df["pa_deg_image"].to_numpy() - pat) + 90) % 180 - 90
    a.hist(d[sel], bins=np.linspace(-90, 90, 37), color=V2, edgecolor=SURF, linewidth=1)
    a.set_xlabel("position-angle error (deg), lenses with |e| > 0.1")
    a.set_ylabel("lenses")
    a.set_title("Mass orientation")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_parameters.png"), dpi=150)
    plt.close(fig)


def fig_calibration(res, plt):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for model, col in (("v2", V2), ("v1", V1)):
        rows = res["calibration"][model]["reliability"]
        x = [r["mean_score"] for r in rows]
        y = [r["fraction_lenses"] for r in rows]
        ax.plot(x, y, "-o", color=col, ms=6,
                label=f"{model}  ECE {res['calibration'][model]['ece_balanced']:.3f}")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_xlabel("score")
    ax.set_ylabel("fraction that are lenses")
    ax.set_title("Reliability, balanced test split")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_calibration.png"), dpi=150)
    plt.close(fig)


def _disp(x, size=64):
    from src.glass.preprocess import crop
    s = crop(np.asarray(x, np.float32), size)
    sky = np.median(s.reshape(-1, s.shape[-1]), 0)
    sig = 1.4826 * np.median(np.abs(s.reshape(-1, s.shape[-1]) - sky), 0)
    z = (s - sky) / np.maximum(sig, 1e-9)
    return np.clip(np.arcsinh(z / 3) / np.arcsinh(28 / 3), 0, 1)


def gallery(stamps, df, path, title, n=12, cols=6):
    """Contact sheet of the top-n rows of a ranked frame (needs a 'stamp_index' column)."""
    plt = _style()
    rows = int(np.ceil(min(n, len(df)) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(2.3 * cols, 3.0 * rows))
    ax = np.atleast_1d(ax).ravel()
    for a in ax:
        a.axis("off")
    for a, (_, r) in zip(ax, df.head(n).iterrows()):
        a.imshow(_disp(stamps[int(r["stamp_index"])]), origin="lower")
        flag = " !" if bool(r.get("artefact", False)) else ""
        a.set_title(f"#{int(r['rank'])} {str(r['name'])[:18]}\n"
                    f"score {r['score']:.3f}  theta {r['theta_e']:.2f}\"{flag}", fontsize=7.5,
                    color=INK)
    fig.suptitle(title, color=INK)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_all(res, frames, scores, tm):
    plt = _style()
    os.makedirs(REPORT, exist_ok=True)
    fig_real_roc(res, scores, tm, plt)
    fig_auc_table(res, plt)
    fig_completeness(res, plt)
    fig_false_positives(res, plt)
    fig_parameters(frames, tm, plt)
    fig_calibration(res, plt)


def rebuild_result_figures():
    """Redraw the figures that need only reports/glass/evaluation.json."""
    import json
    plt = _style()
    with open(os.path.join(REPORT, "evaluation.json"), encoding="utf-8") as f:
        res = json.load(f)
    fig_auc_table(res, plt)
    fig_completeness(res, plt)
    fig_false_positives(res, plt)
    fig_calibration(res, plt)
    print("result figures redrawn")


def rebuild_galleries():
    """Redraw the galleries from reports/glass/scored_*.csv (no re-scoring)."""
    import pandas as pd
    dirs = {"huang": os.path.join(config.PROJECT_ROOT, "data", "cutouts", "huang"),
            "castles": os.path.join(config.PROJECT_ROOT, "data", "cutouts", "castles"),
            "search": config.SEARCH_CUTOUT_DIR}
    titles = {"huang": "Huang+21 lenses ranked by GLASS v2 (top 12)",
              "castles": "CASTLES lensed quasars ranked by GLASS v2",
              "search": "Held-out SDSS galaxies ranked by GLASS v2 (top 12)"}
    for k, d in dirs.items():
        fn = os.path.join(REPORT, f"scored_{k}.csv" if k != "search" else "search_ranked.csv")
        if not os.path.exists(fn):
            continue
        df = pd.read_csv(fn).head(12).copy()
        stamps = [np.load(os.path.join(d, f"{n}.npy")) for n in df["name"]]
        df["stamp_index"] = range(len(df))
        gallery(stamps, df, os.path.join(REPORT, f"gallery_{k}.png"), titles[k])
        print(f"gallery_{k}.png")


if __name__ == "__main__":
    rebuild_result_figures()
    rebuild_galleries()
