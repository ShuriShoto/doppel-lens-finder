"""
Tests for the precision metrics.

These carry a headline claim -- that the precision trend is resolved once bias
is separated from scatter -- so the decomposition they rely on is checked
against constructed data where the right answer is known in advance.
"""

import numpy as np
import pytest

from src.analysis.uncertainty import detrend, rms, scatter


def test_rmse_decomposes_into_bias_and_scatter():
    """
    RMSE^2 = bias^2 + scatter^2 (population form).

    This identity is the whole argument for reporting scatter separately: if it
    holds, then binning RMSE against a variable the bias depends on measures
    largely the bias.
    """
    rng = np.random.default_rng(0)
    for bias, spread in ((0.0, 0.2), (0.15, 0.2), (-0.3, 0.05)):
        v = rng.normal(bias, spread, 200_000)
        assert rms(v) ** 2 == pytest.approx(v.mean() ** 2 + v.std() ** 2, rel=1e-3)


def test_scatter_ignores_bias_but_rms_does_not():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.2, 20_000)

    assert scatter(base) == pytest.approx(scatter(base + 0.5), rel=1e-6)
    assert rms(base + 0.5) > 2 * rms(base)


def test_constant_bias_offset_inflates_rms_by_the_expected_amount():
    rng = np.random.default_rng(2)
    v = rng.normal(0.0, 0.20, 100_000)
    shifted = v + 0.15
    assert rms(shifted) == pytest.approx(np.sqrt(0.15 ** 2 + 0.20 ** 2), rel=0.01)


def test_detrend_removes_a_known_dependence():
    """A residual built as bias(e) + noise must come back as noise alone."""
    rng = np.random.default_rng(3)
    e = rng.uniform(0.05, 0.60, 5000)
    truth_bias = -0.25 + 0.7 * e                      # sweeps -0.21 to +0.17
    noise = rng.normal(0, 0.12, 5000)

    out = detrend(truth_bias + noise, e, degree=2)

    assert abs(out.mean()) < 0.01
    assert scatter(out) == pytest.approx(0.12, rel=0.05)
    assert abs(np.corrcoef(e, out)[0, 1]) < 0.05


def test_detrend_leaves_a_flat_signal_alone():
    rng = np.random.default_rng(4)
    e = rng.uniform(0.05, 0.60, 5000)
    v = rng.normal(0.0, 0.15, 5000)

    out = detrend(v, e, degree=2)
    assert scatter(out) == pytest.approx(scatter(v), rel=0.02)


def test_detrend_recovers_a_real_scatter_trend_hidden_by_bias():
    """
    The situation this project is actually in: scatter genuinely varies with
    ellipticity, and a sweeping bias hides it in the RMSE.

    Constructed so the true scatter doubles across the range while the bias
    crosses zero in the middle. RMSE should look U-shaped and understate the
    trend; detrended scatter should recover the factor of two.
    """
    rng = np.random.default_rng(5)
    n = 40_000
    e = rng.uniform(0.05, 0.60, n)
    bias = -0.20 + 0.65 * e
    true_scatter = 0.10 + 0.10 * (e - 0.05) / 0.55     # 0.10 -> 0.20
    v = bias + rng.normal(0, 1, n) * true_scatter

    det = detrend(v, e, degree=2)
    bins = np.linspace(0.05, 0.60, 7)
    idx = np.digitize(e, bins) - 1

    rmse_by_bin, scat_by_bin = [], []
    for b in range(6):
        sel = idx == b
        rmse_by_bin.append(rms(v[sel]))
        scat_by_bin.append(scatter(det[sel]))

    # Detrended scatter recovers the true doubling.
    assert scat_by_bin[-1] / scat_by_bin[0] == pytest.approx(2.0, rel=0.15)

    # RMSE does not: it is non-monotonic, with an interior minimum.
    assert np.argmin(rmse_by_bin) not in (0, 5)
    assert rmse_by_bin[-1] / rmse_by_bin[0] < scat_by_bin[-1] / scat_by_bin[0]


def test_detrend_handles_too_few_points():
    out = detrend(np.array([1.0, 2.0]), np.array([0.1, 0.2]), degree=2)
    assert np.isfinite(out).all()
    assert out.mean() == pytest.approx(0.0)
