"""
Tests for the network heads, test-time augmentation and uncertainty calibration.

The uncertainty machinery is the part most able to look right while being
wrong: a sigma is just a number until something checks it against the errors it
claims to describe.
"""

import numpy as np
import pytest
import torch

from src.config import IMAGE_SIZE, THETA_E_MIN, THETA_E_MAX
from src.analysis.evaluate_regression import calibration_report
from src.model.lens_cnn import (
    LensCNN, d4_transforms, denormalise_scale, denormalise_theta,
    normalise_theta, predict_tta,
)


def _model():
    torch.manual_seed(0)
    return LensCNN().eval()


# --------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------

def test_forward_all_returns_mean_and_log_variance():
    model = _model()
    logits, mu, logvar = model.forward_all(torch.randn(5, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert logits.shape == (5, 1)
    assert mu.shape == (5, 1)
    assert logvar.shape == (5, 1)


def test_predicted_sigma_is_positive_and_finite():
    model = _model()
    _, sigma = model.predict_theta_e(torch.randn(16, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert torch.isfinite(sigma).all()
    assert (sigma > 0).all()


def test_log_variance_is_clamped():
    """
    An unclamped log-variance lets a confident prediction drive the NLL to
    minus infinity, which destabilises training. The clamp is load-bearing.
    """
    model = _model()
    with torch.no_grad():
        model.theta_head.bias.fill_(-500.0)      # try to force sigma to zero
        _, _, logvar = model.forward_all(torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert torch.isfinite(logvar).all()
    assert (logvar >= -9.0).all()


def test_normalisation_roundtrip():
    for theta in (THETA_E_MIN, 1.35, THETA_E_MAX):
        t = torch.tensor(theta)
        assert float(denormalise_theta(normalise_theta(t))) == pytest.approx(theta, abs=1e-5)


def test_scale_denormalisation_has_no_offset():
    """A width scales with the range; unlike a position it carries no offset."""
    span = THETA_E_MAX - THETA_E_MIN
    assert float(denormalise_scale(torch.tensor(0.0))) == pytest.approx(0.0)
    assert float(denormalise_scale(torch.tensor(1.0))) == pytest.approx(span)


# --------------------------------------------------------------------------
# Test-time augmentation
# --------------------------------------------------------------------------

def test_d4_produces_eight_distinct_views():
    x = torch.arange(64 * 64, dtype=torch.float32).reshape(1, 1, 64, 64)
    views = d4_transforms(x)
    assert len(views) == 8

    flat = [v.flatten() for v in views]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(flat[i], flat[j]), f"views {i} and {j} identical"


def test_d4_preserves_pixel_content():
    x = torch.randn(2, 3, 32, 32)
    for view in d4_transforms(x):
        assert view.shape == x.shape
        assert torch.allclose(torch.sort(view.flatten())[0],
                              torch.sort(x.flatten())[0])


def test_tta_is_invariant_under_input_rotation():
    """
    Averaging over the whole group makes the answer independent of how the
    stamp happened to be oriented. That is the point of doing it: lensing has
    no preferred orientation, so a prediction that changes when the image is
    rotated is inconsistent with the physics.
    """
    model = _model()
    x = torch.randn(3, 3, IMAGE_SIZE, IMAGE_SIZE)

    p0, t0, s0 = predict_tta(model, x)
    p1, t1, s1 = predict_tta(model, torch.rot90(x, 1, dims=[-2, -1]))

    assert torch.allclose(p0, p1, atol=1e-5)
    assert torch.allclose(t0, t1, atol=1e-4)
    assert torch.allclose(s0, s1, atol=1e-4)


def test_tta_uncertainty_is_at_least_the_mean_aleatoric():
    """
    Total variance is aleatoric plus the spread across views, and a variance
    cannot be negative, so TTA can only widen the error bar relative to the
    average per-view sigma. A narrower one would mean the combination is wrong.
    """
    model = _model()
    x = torch.randn(8, 3, IMAGE_SIZE, IMAGE_SIZE)

    _, _, sigma_tta = predict_tta(model, x)

    per_view = []
    for view in d4_transforms(x):
        _, s = model.predict_theta_e(view)
        per_view.append(s)
    mean_variance = torch.stack(per_view).pow(2).mean(0)

    assert (sigma_tta.pow(2) >= mean_variance - 1e-6).all()


def test_tta_single_view_matches_plain_prediction():
    model = _model()
    x = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE)

    _, theta_tta, _ = predict_tta(model, x, n_views=1)
    theta_plain, _ = model.predict_theta_e(x)

    assert torch.allclose(theta_tta, theta_plain, atol=1e-5)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def test_calibration_recognises_honest_error_bars():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.1, 0.4, 5000)
    residual = rng.normal(0, 1, 5000) * sigma       # errors exactly as claimed

    report = calibration_report(residual, sigma)
    assert report["z_std"] == pytest.approx(1.0, abs=0.05)
    assert report["coverage"][1] == pytest.approx(0.683, abs=0.02)
    assert report["coverage"][2] == pytest.approx(0.954, abs=0.02)
    assert report["verdict"] == "well calibrated"


def test_calibration_catches_overconfidence():
    """Errors three times larger than claimed must be flagged, not averaged away."""
    rng = np.random.default_rng(1)
    sigma = rng.uniform(0.1, 0.4, 3000)
    residual = rng.normal(0, 3, 3000) * sigma

    report = calibration_report(residual, sigma)
    assert report["z_std"] > 2.5
    assert "OVERCONFIDENT" in report["verdict"]
    assert report["coverage"][1] < 0.4


def test_calibration_catches_hedging():
    rng = np.random.default_rng(2)
    sigma = rng.uniform(0.1, 0.4, 3000)
    residual = rng.normal(0, 0.25, 3000) * sigma

    report = calibration_report(residual, sigma)
    assert report["z_std"] < 0.5
    assert "conservative" in report["verdict"]
    assert report["coverage"][1] > 0.95
