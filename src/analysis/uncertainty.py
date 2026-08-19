"""
Uncertainty estimates for the reported metrics.

Every number this project produces is measured on a finite sample, so every
number has an uncertainty, and quoting one without the other is not a
measurement. Two kinds appear here.

Counting (binomial) uncertainty
    Completeness in a bin is "k detections out of n injected lenses". With
    n = 18 that is a genuinely uncertain quantity, and the naive error bar
    sqrt(p(1-p)/n) fails badly near p = 0 or p = 1, where it collapses to zero
    and claims perfect knowledge from a handful of trials. The Wilson score
    interval does not, which is why it is used here.

Resampling (bootstrap) uncertainty
    ROC AUC is not a simple proportion, so there is no closed form. Drawing
    the sample over again with replacement many times and taking the spread of
    the results estimates how much the value would move if a different but
    equally valid set of galaxies had been observed.

Neither captures *systematic* error -- that the simulated arcs might differ
from real ones in some consistent way. That is the dominant uncertainty in
this project and no amount of resampling reveals it; only the real-lens test
sets bound it.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def wilson_interval(k, n, z=1.0):
    """
    Wilson score interval for a proportion k/n.

    ``z=1.0`` gives the ~68% ("one sigma") interval, matching the convention
    for a physics error bar. Use z=1.96 for 95%.

    Returns (point_estimate, lower, upper).
    """
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))

    return p, max(centre - half, 0.0), min(centre + half, 1.0)


def bootstrap_auc(y_true, y_score, n_resamples=2000, seed=0, ci=68):
    """
    Bootstrap confidence interval on ROC AUC.

    Resamples positives and negatives independently, which preserves the class
    balance of the original measurement -- otherwise a resample can end up with
    very few positives and inflate the spread for the wrong reason.

    Returns (auc, lower, upper).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")

    point = roc_auc_score(y_true, y_score)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for i in range(n_resamples):
        p = rng.choice(pos, size=len(pos), replace=True)
        n = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([p, n])
        try:
            draws[i] = roc_auc_score(y_true[idx], y_score[idx])
        except ValueError:                       # degenerate resample
            draws[i] = np.nan

    draws = draws[np.isfinite(draws)]
    lo, hi = np.percentile(draws, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(point), float(lo), float(hi)


def bootstrap_statistic(values, statistic, n_resamples=2000, seed=0, ci=68):
    """
    Bootstrap interval for any statistic of a 1-D sample.

    Used for the RMSE of the Einstein-radius residuals within an ellipticity
    bin. RMSE has no closed-form standard error, and the bins hold only a few
    dozen systems each, so the interval is what tells you whether an apparent
    trend across bins is real or just small-sample scatter.

    Returns (point_estimate, lower, upper).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(statistic(values))

    rng = np.random.default_rng(seed)
    draws = np.array([
        statistic(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_resamples)
    ])

    lo, hi = np.percentile(draws, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return point, float(lo), float(hi)


def rms(values):
    """Root-mean-square, as a statistic callable for ``bootstrap_statistic``."""
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def scatter(values):
    """
    Standard deviation -- the *precision* of a set of residuals.

    Use this, not ``rms``, when the question is precision. They differ by the
    bias term:

        RMSE^2 = bias^2 + scatter^2

    so an RMSE binned against a variable the bias depends on measures mostly
    the bias, and inherits its shape. In this project the Einstein-radius bias
    sweeps from -0.15 to +0.15 arcsec across ellipticity, which put a spurious
    U-shape into the binned RMSE and made a real precision trend look
    unresolved: RMSE gave 1.10x between the extreme bins with overlapping
    intervals, while the scatter gives 1.63x with separated ones.

    Reporting both is the honest thing -- RMSE is what a user of the model
    experiences, scatter is what answers "how precise is it".
    """
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def detrend(values, covariate, degree=2):
    """
    Remove a smooth dependence of ``values`` on ``covariate``.

    Within a bin of finite width the bias is not constant, and that internal
    gradient leaks into the measured scatter. Subtracting a low-order fit
    before measuring scatter removes it. Degree 2 is enough here; going to
    degree 3 changes the fit quality by 0.0005 in R^2.
    """
    values = np.asarray(values, dtype=float)
    covariate = np.asarray(covariate, dtype=float)
    good = np.isfinite(values) & np.isfinite(covariate)
    if good.sum() < degree + 2:
        return values - np.nanmean(values)

    coeffs = np.polyfit(covariate[good], values[good], degree)
    return values - np.polyval(coeffs, covariate)


def format_pm(value, lower, upper, decimals=3):
    """
    Render a value with an asymmetric interval, e.g. '0.947 (+0.012 -0.015)'.

    Kept asymmetric rather than averaged into a single +/- because near the
    ends of the range the interval genuinely is lopsided, and hiding that
    overstates the precision on the side that matters.
    """
    if not np.isfinite(value):
        return "n/a"
    return (f"{value:.{decimals}f} "
            f"(+{upper - value:.{decimals}f} -{value - lower:.{decimals}f})")
