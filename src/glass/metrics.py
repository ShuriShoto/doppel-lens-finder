"""Ranking metrics with uncertainties, shared by training and evaluation."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(neg_scores, fpr):
    """Score above which a fraction ``fpr`` of negatives lie."""
    neg = np.sort(np.asarray(neg_scores, float))
    if len(neg) == 0:
        return float("nan")
    idx = int(np.ceil((1.0 - fpr) * len(neg))) - 1
    return float(neg[min(max(idx, 0), len(neg) - 1)])


def tpr_at_fpr(y, s, fpr):
    y, s = np.asarray(y), np.asarray(s, float)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan"), float("nan")
    thr = threshold_at_fpr(s[y == 0], fpr)
    return float((s[y == 1] > thr).mean()), thr


def resolvable(n_neg, fpr, min_count=10):
    """Is an FPR of ``fpr`` measurable with ``n_neg`` negatives (>= 10 above)?"""
    return n_neg * fpr >= min_count


def safe_auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def partial_auc(y, s, max_fpr=0.1):
    """Standardised partial AUC (McClish) over FPR in [0, max_fpr]."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def bootstrap(fn, y, s, n_boot=1000, seed=0):
    """68% interval of fn(y, s), resampling positives and negatives separately."""
    y, s = np.asarray(y), np.asarray(s, float)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) < 2 or len(neg) < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        v = fn(y[idx], s[idx])
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 16)), float(np.percentile(vals, 84))


def wilson(k, n, z=1.0):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(c - h, 0.0), min(c + h, 1.0)


def detection_report(y, s, fprs=(0.1, 0.01, 0.001), boot=True, seed=0):
    y, s = np.asarray(y), np.asarray(s, float)
    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    out = {"n_pos": n_pos, "n_neg": n_neg, "auc": safe_auc(y, s),
           "ap": float(average_precision_score(y, s)) if n_pos and n_neg else float("nan"),
           "pauc_0.1": partial_auc(y, s, 0.1)}
    if boot:
        out["auc_lo"], out["auc_hi"] = bootstrap(safe_auc, y, s, seed=seed)
    for f in fprs:
        tpr, thr = tpr_at_fpr(y, s, f)
        k = int(round(tpr * n_pos)) if np.isfinite(tpr) else 0
        _, lo, hi = wilson(k, n_pos)
        key = f"tpr@{f:g}"
        out[key] = tpr
        out[key + "_lo"], out[key + "_hi"] = lo, hi
        out[key + "_threshold"] = thr
        out[key + "_resolvable"] = bool(resolvable(n_neg, f))
    return out


def expected_calibration_error(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        conf, acc = p[sel].mean(), y[sel].mean()
        ece += sel.mean() * abs(conf - acc)
        rows.append({"bin_lo": bins[b], "bin_hi": bins[b + 1], "n": int(sel.sum()),
                     "mean_score": float(conf), "fraction_lenses": float(acc)})
    return float(ece), rows
