"""Aggregate the two-seed training runs recorded under reports/runs/ into the
statistics of Table A.2 and Table A.3 (Appendix A.2). Reads only files the pipeline wrote; computes
mean, sample standard deviation (ddof=1) and the t-based 95% interval."""
import json, math, sys, os
import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RUNS = ["baseline", "A_amp_warmup", "B_learned_loss", "C1_blurpool", "C2_stride", "G_stretch_floor"]
SEEDS = [1234, 7]

def get(run, seed):
    base = os.path.join(ROOT, "reports", "runs", f"{run}_seed{seed}")
    m = json.load(open(os.path.join(base, "metrics.json")))
    e = json.load(open(os.path.join(base, "evaluation_best.json")))
    t = e["tta"]["none"]
    real = t.get("real", {})
    row = {
        "val_accuracy": m["best"]["accuracy"], "val_precision": m["best"]["precision"],
        "val_recall": m["best"]["recall"], "val_f1": m["best"]["f1"], "val_auc": m["best"]["auc"],
        "best_epoch": m["best"]["epoch"],
        "test_auc": t["test"]["auc"], "test_auc_lo": t["test"]["auc_lo"], "test_auc_hi": t["test"]["auc_hi"],
        "test_tpr1": t["test"]["tpr_at_fpr1"], "test_tpr10": t["test"]["tpr_at_fpr10"],
        "slacs_auc": real.get("slacs_grade_a", {}).get("auc", float("nan")),
        "slacs_auc_lo": real.get("slacs_grade_a", {}).get("auc_lo", float("nan")),
        "slacs_auc_hi": real.get("slacs_grade_a", {}).get("auc_hi", float("nan")),
        "huang_auc": real.get("huang", {}).get("auc", float("nan")),
        "castles_auc": real.get("castles", {}).get("auc", float("nan")),
        "seconds_per_epoch": m["cost"]["seconds_per_epoch"], "train_seconds": m["cost"]["train_seconds"],
        "latency_none_ms": e["tta"]["none"]["latency_ms_per_stamp"], "latency_d4_ms": e["tta"]["d4"]["latency_ms_per_stamp"], "latency_d4crop_ms": e["tta"]["d4_crop"]["latency_ms_per_stamp"],
        "n_test_pos": t["test"]["n_pos"], "n_test_neg": t["test"]["n_neg"],
        "n_val_pos": t["val"]["n_pos"], "n_val_neg": t["val"]["n_neg"],
        "gpu": m["config"].get("gpu"), "torch": m["config"].get("torch"), "python": m["config"].get("python"),
        "manifest": m["config"].get("manifest_sha256_12"), "n_parameters": m["config"].get("n_parameters"),
    }
    return row

out = {}
for r in RUNS:
    rows = [get(r, s) for s in SEEDS]
    agg = {"per_seed": rows}
    for k, v in rows[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = np.array([row[k] for row in rows], dtype=float)
            if np.all(np.isnan(vals)):
                continue
            mean = float(np.mean(vals)); sd = float(np.std(vals, ddof=1))
            half = float(stats.t.ppf(0.975, len(vals) - 1) * sd / math.sqrt(len(vals)))
            agg[k] = {"mean": mean, "sd": sd, "t95_half": half, "values": vals.tolist()}
    out[r] = agg
def clean(o):
    if isinstance(o, float) and math.isnan(o): return None
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return o
json.dump(clean(out), open(sys.argv[2], "w"), indent=1)
for r in RUNS:
    a = out[r]
    print(r, " ".join(f"{k}={a[k]['mean']:.3f}±{a[k]['sd']:.3f}" for k in
          ["val_accuracy","val_precision","val_recall","val_f1","val_auc","test_auc","test_tpr1","slacs_auc","castles_auc"] if k in a),
          "huang" , a.get("huang_auc",{}).get("values"))
