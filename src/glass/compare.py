"""
Paired comparison of two evaluated models on the same stamps.

    python -m src.glass.compare reports/glass/member_s1234/eval reports/glass/conv60/eval

Both directories must come from ``src.glass.evaluate`` on the same test split
(the stamps are aligned by bank row and by file name, and the run stops if
they differ). Every bootstrap resample draws the same lenses and the same
negatives for both models, so the interval is on the *difference* B - A. That
is much tighter than setting two separately bootstrapped intervals side by
side, because most of each interval is sample noise the two models share.

For each real-lens sample: matched AUC (the deflector-matching weights of
``evaluate``, recomputed from the stamps), plain AUC and completeness at 1%
plain-galaxy FPR. For the worst look-alike classes: the fraction flagged at
the plain-galaxy 1% threshold. Written to ``<B>/paired_vs_<A's name>.json``.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src import config
from src.glass import metrics as MT

SAMPLES = {"huang": "data/cutouts/huang/*.npy", "castles": "data/cutouts/castles/*.npy",
           "slacs_a": None}
CLASSES = ("companion", "pointsource", "spiral")


def _paths(k):
    if k == "slacs_a":
        return os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy")
    return os.path.join(config.PROJECT_ROOT, SAMPLES[k])


def _aligned(a_dir, b_dir, name, key):
    a = pd.read_csv(os.path.join(a_dir, name))
    b = pd.read_csv(os.path.join(b_dir, name))
    if set(a[key]) != set(b[key]) or len(a) != len(b):
        raise SystemExit(f"{name}: the two evaluations scored different stamps")
    b = b.set_index(key).loc[a[key]].reset_index()
    return a, b


def _summ(d, point):
    d = np.asarray(d)
    return {"diff": float(point), "lo68": float(np.percentile(d, 16)),
            "hi68": float(np.percentile(d, 84)), "lo95": float(np.percentile(d, 2.5)),
            "hi95": float(np.percentile(d, 97.5)), "p_b_better": float((d > 0).mean())}


def compare(a_dir, b_dir, n_boot=2000, seed=0):
    from src.glass.data import load_bank
    from src.glass.evaluate import desc_matrix, load_dir, matching_weights, weighted_auc
    ta, tb = _aligned(a_dir, b_dir, "scored_test.csv", "row")
    plain = (ta["group"] == "plain").to_numpy()
    if not np.array_equal(plain, (tb["group"] == "plain").to_numpy()):
        raise SystemExit("scored_test.csv: groups differ between the two evaluations")
    na_all, nb_all = ta["v2_score"].to_numpy(float), tb["v2_score"].to_numpy(float)
    kind = ta["kind"].astype(str).to_numpy()
    X, _ = load_bank()
    plain_D = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in ta["row"][plain]])
    na, nb = na_all[plain], nb_all[plain]
    rng = np.random.default_rng(seed)
    out = {"a": a_dir, "b": b_dir, "n_boot": n_boot, "samples": {}, "lookalikes": {}}

    for k in SAMPLES:
        sa, sb = _aligned(a_dir, b_dir, f"scored_{k}.csv", "name")
        stamps, names = load_dir(_paths(k))
        idx = {n: i for i, n in enumerate(names)}
        D = desc_matrix([stamps[idx[n]] for n in sa["name"]])
        w, ess = matching_weights(D, plain_D)
        pa, pb = sa["score"].to_numpy(float), sb["score"].to_numpy(float)

        def metrics(p, n, ip, ineg):
            pp, nn, ww = p[ip], n[ineg], w[ineg]
            y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
            s = np.r_[pp, nn]
            return (weighted_auc(y, s, np.r_[np.ones(len(pp)), ww * len(nn) / ww.sum()]),
                    MT.safe_auc(y, s),
                    float((pp > MT.threshold_at_fpr(nn, 0.01)).mean()))

        allp, alln = np.arange(len(pa)), np.arange(len(na))
        point_a, point_b = metrics(pa, na, allp, alln), metrics(pb, nb, allp, alln)
        diffs = []
        for _ in range(n_boot):
            ip = rng.integers(0, len(pa), len(pa))
            ineg = rng.integers(0, len(na), len(na))
            ma, mb = metrics(pa, na, ip, ineg), metrics(pb, nb, ip, ineg)
            diffs.append([mb[i] - ma[i] for i in range(3)])
        diffs = np.array(diffs)
        out["samples"][k] = {"n": int(len(pa)), "matched_effective_n": ess}
        for i, m in enumerate(("auc_matched", "auc_plain", "tpr@0.01_plain")):
            out["samples"][k][m] = {"a": point_a[i], "b": point_b[i],
                                    **_summ(diffs[:, i], point_b[i] - point_a[i])}

    for c in CLASSES:
        sel = kind == c
        if not sel.any():
            continue
        ca, cb = na_all[sel], nb_all[sel]

        def rate(cs, ns, ic, ineg):
            return float((cs[ic] > MT.threshold_at_fpr(ns[ineg], 0.01)).mean())

        allc, alln = np.arange(sel.sum()), np.arange(len(na))
        pa_, pb_ = rate(ca, na, allc, alln), rate(cb, nb, allc, alln)
        d = []
        for _ in range(n_boot):
            ic = rng.integers(0, len(ca), len(ca))
            ineg = rng.integers(0, len(na), len(na))
            d.append(rate(cb, nb, ic, ineg) - rate(ca, na, ic, ineg))
        # For a false-positive rate, "B better" means B flags fewer.
        s = _summ(d, pb_ - pa_)
        s["p_b_better"] = float((np.asarray(d) < 0).mean())
        out["lookalikes"][c] = {"n": int(sel.sum()), "a": pa_, "b": pb_, **s}

    tag = os.path.basename(os.path.abspath(a_dir))
    if tag == "eval":                      # reports/glass/<run>/eval -> <run>
        tag = os.path.basename(os.path.dirname(os.path.abspath(a_dir)))
    path = os.path.join(b_dir, f"paired_vs_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out, path


VAL_METRICS = {
    "auc_matched_real": ("Real lenses, matched AUC", 1.0),
    "tpr_real": ("Real lenses found at 1% FPR (pts)", 100.0),
    "tpr_sim": ("Simulated lenses found at 1% FPR (pts)", 100.0),
    "fp_pointsource": ("Point sources flagged (pts; lower better)", 100.0),
    "fp_companion": ("Companions flagged (pts; lower better)", 100.0),
}


def compare_val(baseline, variants, labels=None, out=None, n_boot=1000, tta="none", batch=256):
    """
    Paired comparison of single checkpoints on the VALIDATION split, for choosing
    between training variants without touching the test set. Every variant is
    scored on the same validation stamps as ``baseline``; each bootstrap draw
    resamples real lenses, simulated lenses and each negative class once and
    applies the draw to every model. The metrics are the ones training selects
    on, plus the two hardest look-alike classes.
    """
    from src.glass.data import BankDataset, load_bank
    from src.glass.evaluate import matching_weights, weighted_auc
    from src.glass.predict import GlassPredictor
    X, meta = load_bank()
    paths = [baseline] + list(variants)
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths[1:]]
    if labels:
        names[:len(labels)] = list(labels)[:len(names)]
    labels = names
    logits = []
    va = None
    for p in paths:
        gp = GlassPredictor([os.path.abspath(p)], tta=tta)
        if va is None:
            va = BankDataset("val", train_mode=False, bank=(X, meta), input_size=gp.profile.input_size)
            stamps = [np.asarray(X[r], dtype=np.float32) for r in va.rows]
        print(f"scoring {len(stamps)} validation stamps with {os.path.basename(p)}", flush=True)
        logits.append(gp.raw(stamps, batch_size=batch)["logit"][0])
    g = va.meta["group"].to_numpy()
    kind = va.meta["kind"].astype(str).to_numpy()
    y = va.labels.astype(int)
    real, sim, plain, neg = g == "real_lens", g == "sim", g == "plain", y == 0
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    D = np.array(va.meta[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    D[:, 3] = np.log10(np.clip(D[:, 3], 1.0, None))
    D = np.nan_to_num(D, nan=0.0)
    w_plain, ess = matching_weights(D[real], D[plain])
    idx = {"real": np.where(real)[0], "sim": np.where(sim)[0], "plain": np.where(plain)[0],
           "neg": np.where(neg)[0], "ps": np.where(kind == "pointsource")[0],
           "comp": np.where(kind == "companion")[0]}
    wp = dict(zip(idx["plain"], w_plain))

    def metrics(s, d):
        r, p = s[d["real"]], s[d["plain"]]
        ww = np.array([wp[i] for i in d["plain"]])
        yy = np.r_[np.ones(len(r)), np.zeros(len(p))]
        auc = weighted_auc(yy, np.r_[r, p], np.r_[np.ones(len(r)), ww * len(p) / ww.sum()])
        t_all = MT.threshold_at_fpr(s[d["neg"]], 0.01)
        t_plain = MT.threshold_at_fpr(p, 0.01)
        return {"auc_matched_real": auc, "tpr_real": float((r > t_all).mean()),
                "tpr_sim": float((s[d["sim"]] > t_all).mean()),
                "fp_pointsource": float((s[d["ps"]] > t_plain).mean()),
                "fp_companion": float((s[d["comp"]] > t_plain).mean())}

    point = [metrics(s, idx) for s in logits]
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(n_boot):
        d = {k: rng.choice(v, len(v), replace=True) for k, v in idx.items()}
        draws.append([metrics(s, d) for s in logits])
    rows = []
    for j, lab in enumerate(labels, start=1):
        row = {"name": lab, "checkpoint": os.path.relpath(paths[j], config.PROJECT_ROOT)}
        for m in VAL_METRICS:
            diff = np.array([dr[j][m] - dr[0][m] for dr in draws])
            row[m] = {"baseline": point[0][m], "variant": point[j][m],
                      "diff": point[j][m] - point[0][m],
                      "lo95": float(np.percentile(diff, 2.5)), "hi95": float(np.percentile(diff, 97.5))}
        rows.append(row)
    res = {"baseline": os.path.splitext(os.path.basename(baseline))[0],
           "baseline_checkpoint": os.path.relpath(baseline, config.PROJECT_ROOT),
           "split": "val", "tta": tta, "n_boot": n_boot, "matched_effective_n": ess,
           "counts": {k: int(len(v)) for k, v in idx.items()},
           "metrics": list(VAL_METRICS), "labels": {k: v[0] for k, v in VAL_METRICS.items()},
           "scale": {k: v[1] for k, v in VAL_METRICS.items()}, "rows": rows}
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+",
                    help="two evaluation directories (A B); with --val: a baseline checkpoint "
                         "followed by variant checkpoints")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--val", action="store_true",
                    help="compare single checkpoints on the validation split instead")
    ap.add_argument("--labels", nargs="*", default=None, help="--val: names for the variants")
    ap.add_argument("--out", default=None, help="--val: where to write the JSON")
    args = ap.parse_args()
    if args.val:
        res = compare_val(args.paths[0], args.paths[1:], args.labels, args.out, args.n_boot or 1000)
        for r in res["rows"]:
            print(f"== {r['name']} minus {res['baseline']} (validation, 95%)")
            for m, (lab, sc) in VAL_METRICS.items():
                v = r[m]
                print(f"   {lab:44s} {sc * v['baseline']:7.3f} -> {sc * v['variant']:7.3f}  "
                      f"diff {sc * v['diff']:+.3f} ({sc * v['lo95']:+.3f} to {sc * v['hi95']:+.3f})")
        if args.out:
            print(f"wrote {args.out}")
        return
    if len(args.paths) != 2:
        ap.error("give two evaluation directories, or --val with checkpoints")
    out, path = compare(args.paths[0], args.paths[1], args.n_boot or 2000)
    for k, v in out["samples"].items():
        for m in ("auc_matched", "auc_plain", "tpr@0.01_plain"):
            r = v[m]
            print(f"{k:8s} {m:15s} A {r['a']:.3f}  B {r['b']:.3f}  B-A {r['diff']:+.3f} "
                  f"(95% {r['lo95']:+.3f} to {r['hi95']:+.3f}; P(B better) {r['p_b_better']:.3f})")
    for c, r in out["lookalikes"].items():
        print(f"{c:12s} flagged @ plain 1%: A {r['a']:.3f}  B {r['b']:.3f}  B-A {r['diff']:+.3f} "
              f"(95% {r['lo95']:+.3f} to {r['hi95']:+.3f}; P(B flags fewer) {r['p_b_better']:.3f})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
