"""
Compare whole ensembles (and test-time options) on the VALIDATION split, paired.

Unlike ``compare --val`` (single checkpoints), each entry here is a set of members whose
TTA-averaged logits are averaged, optionally with five-crop averaging. Every bootstrap draw
resamples real lenses, simulated galaxy lenses, simulated quasars and each negative class once
and applies the draw to every entry, so the intervals are on the differences.

    python -m src.glass.ensemble_val --out reports/glass/exp/ensemble_val.json

The test split is not touched, so the result can be used to choose.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src import config
from src.glass import metrics as MT

M = "models/glass"
ENTRIES = {
    "v2.3 (default)": dict(members=[f"{M}/glass_s{s}_e90ps3.pt" for s in (1234, 7, 42)]),
    "v2.2": dict(members=[f"{M}/v2.2/glass_s{s}_e60.pt" for s in (1234, 7, 42)]),
    "v2.2 + v2.3 (6 members)": dict(members=[f"{M}/glass_s{s}_e90ps3.pt" for s in (1234, 7, 42)]
                                    + [f"{M}/v2.2/glass_s{s}_e60.pt" for s in (1234, 7, 42)]),
    "v2.3 + five crops": dict(members=[f"{M}/glass_s{s}_e90ps3.pt" for s in (1234, 7, 42)], crops=True),
}
METRICS = {
    "auc_matched_real": ("Real lenses, matched AUC", 1.0),
    "tpr_real": ("Real lenses found at 1% FPR (pts)", 100.0),
    "tpr_sim_galaxy": ("Simulated galaxy lenses found (pts)", 100.0),
    "tpr_sim_quasar": ("Simulated quasars found (pts)", 100.0),
    "fp_pointsource": ("Point sources flagged (pts)", 100.0),
    "fp_companion": ("Companions flagged (pts)", 100.0),
    "fp_spiral": ("Spirals flagged (pts)", 100.0),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join("reports", "glass", "exp", "ensemble_val.json"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    from src.glass.data import BankDataset, load_bank
    from src.glass.evaluate import matching_weights, weighted_auc
    from src.glass.predict import GlassPredictor
    X, meta = load_bank()
    va, stamps, logits = None, None, {}
    for name, e in ENTRIES.items():
        gp = GlassPredictor([os.path.abspath(p) for p in e["members"]], tta="d4",
                            crops=e.get("crops", False), device=a.device)
        if va is None:
            va = BankDataset("val", train_mode=False, bank=(X, meta), input_size=gp.profile.input_size)
            stamps = [np.asarray(X[r], dtype=np.float32) for r in va.rows]
            print(va.meta.groupby(["group", "kind"]).size().to_string(), flush=True)
        print(f"scoring {len(stamps)} validation stamps: {name}", flush=True)
        logits[name] = gp.raw(stamps, batch_size=128)["logit"].mean(0)

    g = va.meta["group"].to_numpy()
    kind = va.meta["kind"].astype(str).to_numpy()
    y = va.labels.astype(int)
    real, plain, neg = g == "real_lens", g == "plain", y == 0
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    D = np.array(va.meta[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    D[:, 3] = np.log10(np.clip(D[:, 3], 1.0, None))
    w_plain, ess = matching_weights(np.nan_to_num(D[real]), np.nan_to_num(D[plain]))
    idx = {"real": np.where(real)[0], "plain": np.where(plain)[0], "neg": np.where(neg)[0],
           "simg": np.where((g == "sim") & (kind != "sim_quasar"))[0],
           "simq": np.where(kind == "sim_quasar")[0],
           "ps": np.where(kind == "pointsource")[0], "comp": np.where(kind == "companion")[0],
           "spiral": np.where(kind == "spiral")[0]}
    wp = dict(zip(idx["plain"], w_plain))

    def metrics(s, d):
        r, p = s[d["real"]], s[d["plain"]]
        ww = np.array([wp[i] for i in d["plain"]])
        auc = weighted_auc(np.r_[np.ones(len(r)), np.zeros(len(p))], np.r_[r, p],
                           np.r_[np.ones(len(r)), ww * len(p) / ww.sum()])
        t_all, t_plain = MT.threshold_at_fpr(s[d["neg"]], 0.01), MT.threshold_at_fpr(p, 0.01)
        return {"auc_matched_real": auc, "tpr_real": float((r > t_all).mean()),
                "tpr_sim_galaxy": float((s[d["simg"]] > t_all).mean()),
                "tpr_sim_quasar": float((s[d["simq"]] > t_all).mean()) if len(d["simq"]) else float("nan"),
                "fp_pointsource": float((s[d["ps"]] > t_plain).mean()),
                "fp_companion": float((s[d["comp"]] > t_plain).mean()),
                "fp_spiral": float((s[d["spiral"]] > t_plain).mean())}

    names = list(logits)
    point = {n: metrics(logits[n], idx) for n in names}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(a.n_boot):
        d = {k: rng.choice(v, len(v), replace=True) for k, v in idx.items()}
        draws.append({n: metrics(logits[n], d) for n in names})
    base = names[0]
    rows = []
    for n in names[1:]:
        row = {"name": n}
        for m in METRICS:
            diff = np.array([dr[n][m] - dr[base][m] for dr in draws])
            row[m] = {"baseline": point[base][m], "variant": point[n][m], "diff": point[n][m] - point[base][m],
                      "lo95": float(np.nanpercentile(diff, 2.5)), "hi95": float(np.nanpercentile(diff, 97.5))}
        rows.append(row)
    res = {"baseline": base, "split": "val", "tta": "d4", "n_boot": a.n_boot, "matched_effective_n": ess,
           "counts": {k: int(len(v)) for k, v in idx.items()}, "point": point,
           "metrics": list(METRICS), "labels": {k: v[0] for k, v in METRICS.items()},
           "scale": {k: v[1] for k, v in METRICS.items()}, "rows": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print(f"== {r['name']} minus {base} (validation, paired 95%)")
        for m, (lab, sc) in METRICS.items():
            v = r[m]
            print(f"   {lab:38s} {sc * v['baseline']:7.3f} -> {sc * v['variant']:7.3f}  "
                  f"diff {sc * v['diff']:+.3f} ({sc * v['lo95']:+.3f} to {sc * v['hi95']:+.3f})")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
