"""
Evaluate the controlled arms exactly as pre-registered in docs/paper_rev5/PROTOCOL_controlled.md.

Rules, applied to the saved per-epoch EMA weights (models/glass/exp_controlled/<run>_epochs/):
  LAST     final epoch of the budget (40; 20 for arm A20)
  SIM      argmax of selection_sim in the run's validation history (no real lens used)
  REAL     argmax of selection_real (real-validation-assisted; labelled as such)
  FIXED20  arm A20 under LAST
  (secondary) EP20: the epoch-20 snapshot of a 40-epoch run, never used as a rule

Each arm/rule is evaluated as the 3-seed ensemble (mean logit, D4 averaging) and per seed.
GPU scoring runs with TF32 off (D-18). Each checkpoint's logits are cached once in
reports/glass/exp_controlled/logits/, keyed by run and epoch.

Stamps: the v2 test split of the frozen bank (plain galaxies, look-alikes), the validation
negatives (operational thresholds), Huang 407 (and 406 without the D-07 duplicate), SLACS 68,
CASTLES 12, and the independent BELLS 24 (PROTOCOL_independent.md). A_cal is evaluated on the
same frozen-bank stamps; only real-lens metrics are compared with the other arms.

Primary endpoint: matched AUC on Huang, 3-seed ensemble, LAST. Contrasts use a paired
bootstrap (2,000 resamples of lenses and negatives, the same matching weights for every arm),
with 95% intervals and a +-0.02 equivalence margin.

    python docs/paper_rev5/scripts/eval_controlled.py [--only-cache]
      -> reports/glass/exp_controlled/controlled_results.json, controlled_table.csv
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src import config
from src.glass.data import load_bank
from src.glass.evaluate import desc_matrix, matching_weights
from src.glass.predict import GlassPredictor

MOD = os.path.join("models", "glass", "exp_controlled")
REP = os.path.join("reports", "glass", "exp_controlled")
CACHE = os.path.join(REP, "logits")
ARMS = {"A": 40, "AW": 40, "B": 40, "BnoW": 40, "A20": 20, "A_cal": 40}
SEEDS = (1234, 7, 42)
DUP = "H21_024.5974-28.7358"
MARGIN = 0.02
rng = np.random.default_rng(0)


def history(run):
    p = os.path.join("reports", "glass", f"history_{run}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def epoch_for(arm, seed, rule):
    run = f"ctl_{arm}_s{seed}"
    h = history(run)
    if h is None:
        return None
    if rule == "LAST":
        return ARMS[arm]
    if rule == "EP20":
        return 20 if ARMS[arm] == 40 else None
    key = {"SIM": "selection_sim", "REAL": "selection_real"}[rule]
    vals = [r.get(key, np.nan) for r in h]
    return int(h[int(np.nanargmax(vals))]["epoch"])


def stamp_sets():
    X, meta = load_bank()
    te = meta[meta["split"] == "test"].sort_values("row")
    va = meta[(meta["split"] == "val") & (meta["label"] == 0)].sort_values("row")
    sets = {"test": ("bank", te["row"].to_numpy()), "valneg": ("bank", va["row"].to_numpy())}

    def files(pattern):
        ps = sorted(glob.glob(pattern))
        return ("files", ps)

    sets["huang"] = files("data/cutouts/huang/*.npy")
    sets["slacs_a"] = files(os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy"))
    sets["castles"] = files("data/cutouts/castles/*.npy")
    bx = pd.read_csv("data/glass/cutouts/bells_indep/index_final.csv")
    sets["bells"] = ("files", [p.replace("\\", "/") for p in bx["path"]])
    return X, te, sets


def load_chunk(X, kind, items):
    if kind == "bank":
        return [np.asarray(X[r], dtype=np.float32) for r in items]
    return [np.load(p).astype(np.float32) for p in items]


def logits_for(ckpt, X, sets, device):
    key = os.path.splitext(os.path.relpath(ckpt, MOD).replace(os.sep, "__"))[0]
    path = os.path.join(CACHE, key + ".npz")
    if os.path.exists(path):
        return dict(np.load(path))
    gp = GlassPredictor([ckpt], tta="d4", device=device)
    out = {}
    for name, (kind, items) in sets.items():
        parts = []
        for s in range(0, len(items), 1024):
            st = load_chunk(X, kind, items[s:s + 1024])
            parts.append(gp.raw(st)["logit"][0])
        out[name] = np.concatenate(parts).astype(np.float32)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, **out)
    return out


def wauc(pos, neg, w=None):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    ww = None if w is None else np.r_[np.ones(len(pos)), w * len(neg) / w.sum()]
    return float(roc_auc_score(y, np.r_[pos, neg], sample_weight=ww))


def metrics(L, ctx):
    """All endpoints for one logit set (one model or an ensemble)."""
    t = L["test"]
    plain = t[ctx["plain_mask"]]
    thr_plain = np.quantile(plain, 0.99)          # ROC-read on plain test galaxies
    thr_val = np.quantile(L["valneg"], 0.99)      # operational: all validation negatives
    out = {}
    for s in ("huang", "huang406", "slacs_a", "castles", "bells"):
        pos = L["huang"][ctx["keep406"]] if s == "huang406" else L[s]
        w = ctx["w"][s]
        out[s] = {"auc_plain": wauc(pos, plain), "auc_matched": wauc(pos, plain, w),
                  "tpr_rocread_plain1pct": float((pos > thr_plain).mean()),
                  "recall_valfixed_1pct": float((pos > thr_val).mean())}
    out["fpr_plain_at_valfixed"] = float((plain > thr_val).mean())
    for c in ("pointsource", "companion", "spiral"):
        m = ctx["kind"] == c
        out[f"fp_{c}_at_plain1pct"] = float((t[m] > thr_plain).mean())
    return out


def paired(La, Lb, ctx, sample="huang", n=2000):
    pa, pb = (La["huang"][ctx["keep406"]], Lb["huang"][ctx["keep406"]]) if sample == "huang406" \
        else (La[sample], Lb[sample])
    na, nb = La["test"][ctx["plain_mask"]], Lb["test"][ctx["plain_mask"]]
    w = ctx["w"][sample]
    point = wauc(pb, nb, w) - wauc(pa, na, w)
    d = []
    for _ in range(n):
        ip = rng.integers(0, len(pa), len(pa))
        ineg = rng.integers(0, len(na), len(na))
        d.append(wauc(pb[ip], nb[ineg], w[ineg]) - wauc(pa[ip], na[ineg], w[ineg]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = ("equivalent within +-0.02" if (lo > -MARGIN and hi < MARGIN) else
               "B > A" if lo > 0 else "B < A" if hi < 0 else "not resolved")
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-cache", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, te, sets = stamp_sets()

    plan = {}
    for arm in ARMS:
        for rule in ("LAST", "SIM", "REAL", "EP20"):
            eps = {s: epoch_for(arm, s, rule) for s in SEEDS}
            if any(v is None for v in eps.values()):
                continue
            ck = {s: os.path.join(MOD, f"ctl_{arm}_s{s}_epochs", f"ep{eps[s]:03d}.pt") for s in SEEDS}
            if all(os.path.exists(c) for c in ck.values()):
                plan[(arm, rule)] = (eps, ck)
    print(f"{len(plan)} arm/rule cells ready: {sorted(plan)}", flush=True)
    logits = {}
    for (arm, rule), (eps, ck) in plan.items():
        for s, c in ck.items():
            logits[(arm, rule, s)] = logits_for(c, X, sets, device)
    if a.only_cache:
        return

    plain_mask = (te["kind"].astype(str) == "plain").to_numpy()
    kind = te["kind"].astype(str).to_numpy()
    hnames = [os.path.splitext(os.path.basename(p))[0] for p in sets["huang"][1]]
    keep406 = np.array([n != DUP for n in hnames])
    plainD = desc_matrix([np.asarray(X[r], dtype=np.float32) for r in te["row"].to_numpy()[plain_mask]])
    w = {}
    for s in ("huang", "slacs_a", "castles", "bells"):
        D = desc_matrix(load_chunk(X, "files", sets[s][1]))
        w[s], _ = matching_weights(D, plainD)
        if s == "huang":
            w["huang406"], _ = matching_weights(D[keep406], plainD)
    ctx = {"plain_mask": plain_mask, "kind": kind, "keep406": keep406, "w": w}

    def ens(arm, rule):
        ls = [logits[(arm, rule, s)] for s in SEEDS]
        return {k: np.mean([l[k] for l in ls], axis=0) for k in ls[0]}

    res, rows = {"plan": {f"{k[0]}|{k[1]}": v[0] for k, v in plan.items()}}, []
    for (arm, rule) in plan:
        E = ens(arm, rule)
        m = metrics(E, ctx)
        per = [metrics(logits[(arm, rule, s)], ctx) for s in SEEDS]
        res[f"{arm}|{rule}"] = {"ensemble": m, "per_seed": per}
        rows.append({"arm": arm, "rule": rule, **{f"{s}_{k}": v for s, d in m.items() if isinstance(d, dict)
                                                   for k, v in d.items()}})
    contrasts = [("B", "AW", "LAST"), ("BnoW", "A", "LAST"), ("AW", "A", "LAST"), ("B", "BnoW", "LAST"),
                 ("A_cal", "A", "LAST"), ("B", "AW", "SIM"), ("B", "AW", "REAL"), ("BnoW", "A", "SIM")]
    res["contrasts"] = {}
    for b, a_, rule in contrasts:
        if (a_, rule) in plan and (b, rule) in plan:
            for smp in ("huang", "huang406", "slacs_a", "castles", "bells"):
                res["contrasts"][f"{b}-{a_}|{rule}|{smp}"] = paired(ens(a_, rule), ens(b, rule), ctx, smp)
    for r2 in ("SIM", "REAL", "EP20"):
        if ("A", r2) in plan and ("A", "LAST") in plan:
            res["contrasts"][f"A:{r2}-LAST|huang"] = paired(ens("A", "LAST"), ens("A", r2), ctx, "huang")
    if ("A20", "LAST") in plan and ("A", "LAST") in plan:
        res["contrasts"]["FIXED20-A:LAST|huang"] = paired(ens("A", "LAST"), ens("A20", "LAST"), ctx, "huang")
        res["contrasts"]["FIXED20-A:LAST|bells"] = paired(ens("A", "LAST"), ens("A20", "LAST"), ctx, "bells")
    with open(os.path.join(REP, "controlled_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(REP, "controlled_table.csv"), index=False)
    print(pd.DataFrame(rows)[["arm", "rule", "huang_auc_matched", "slacs_a_auc_matched", "castles_auc_matched",
                              "bells_auc_matched", "huang_recall_valfixed_1pct"]].round(3).to_string(index=False))
    for k, v in res["contrasts"].items():
        print(f"{k:32s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  {v['verdict']}")


if __name__ == "__main__":
    main()
