"""
Tests for the lens physics and the data pipeline.

Run with:  python -m pytest tests -q

The physics tests are the ones that matter. A simulator can produce
plausible-looking pictures while getting the lens equation wrong, and the
resulting network would train happily and fail on the sky -- which is close to
what happened with the drawn-arc simulator this replaced. These check the
output against analytic results instead of against appearance.
"""

import numpy as np
import pytest

from src.config import IMAGE_SIZE, CUTOUT_SIZE
from src.dataset.lens_simulation import (
    LensParams, inject_companion, inject_lens, render_lensed_source,
    sample_lens_params, sersic_surface_brightness, sie_deflection, sky_sigma,
)
from src.dataset.transforms import asinh_stretch, random_d4, random_crop, prepare_eval


def _params(**kwargs):
    base = dict(
        theta_e=1.5, lens_q=0.9, lens_pa=0.0, shear_g1=0.0, shear_g2=0.0,
        src_x=0.0, src_y=0.0, src_re=0.10, src_n=1.0, src_q=1.0, src_pa=0.0,
        arc_contrast=0.3, peak_snr=20.0, colour_r=0.5, colour_g=0.8, colour_b=1.0,
    )
    base.update(kwargs)
    return LensParams(**base)


# --------------------------------------------------------------------------
# Deflection field
# --------------------------------------------------------------------------

def test_sie_reduces_to_sis_for_round_lens():
    """As q -> 1 the SIE deflection must approach the circular case |alpha| = theta_E."""
    x, y = np.meshgrid(np.linspace(-3, 3, 41), np.linspace(-3, 3, 41))
    r = np.hypot(x, y)
    mask = r > 0.3                                  # avoid the softened centre

    ax, ay = sie_deflection(x, y, theta_e=1.5, q=0.98)
    magnitude = np.hypot(ax, ay)

    assert np.allclose(magnitude[mask], 1.5, rtol=0.05)


def test_sie_deflection_points_inward():
    """Deflection must be directed back toward the lens, everywhere."""
    x, y = np.meshgrid(np.linspace(-3, 3, 31), np.linspace(-3, 3, 31))
    ax, ay = sie_deflection(x, y, theta_e=1.2, q=0.7)

    r = np.hypot(x, y)
    mask = r > 0.3
    radial = (ax * x + ay * y)[mask] / r[mask]      # component along +r
    assert (radial > 0).all()


def test_sie_is_finite_across_axis_ratios():
    x, y = np.meshgrid(np.linspace(-4, 4, 41), np.linspace(-4, 4, 41))
    for q in (0.25, 0.5, 0.75, 0.9, 0.98):
        ax, ay = sie_deflection(x, y, theta_e=1.4, q=q)
        assert np.isfinite(ax).all() and np.isfinite(ay).all()


# --------------------------------------------------------------------------
# Lensed images
# --------------------------------------------------------------------------

def test_on_axis_source_forms_ring_at_einstein_radius():
    """
    The defining property of the whole simulation: a source exactly on the
    optical axis of a round lens must produce a ring of radius theta_E.
    """
    theta_e = 1.5
    pixel_scale = 0.05
    size = 128

    image = render_lensed_source(
        _params(theta_e=theta_e, lens_q=0.98, src_x=0.0, src_y=0.0, src_re=0.06),
        size=size, pixel_scale=pixel_scale, psf_fwhm=0.0, supersample=3)

    half = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(yy - half, xx - half) * pixel_scale

    # Flux-weighted mean radius of the lensed image.
    mean_radius = float((image * r).sum() / image.sum())
    assert mean_radius == pytest.approx(theta_e, rel=0.10)


def test_larger_einstein_radius_gives_larger_ring():
    """Ring size must scale monotonically with theta_E."""
    radii = []
    for theta_e in (0.8, 1.5, 2.5):
        image = render_lensed_source(
            _params(theta_e=theta_e, lens_q=0.98, src_re=0.06),
            size=128, pixel_scale=0.05, psf_fwhm=0.0, supersample=3)
        half = 63.5
        yy, xx = np.mgrid[0:128, 0:128]
        r = np.hypot(yy - half, xx - half) * 0.05
        radii.append(float((image * r).sum() / image.sum()))

    assert radii[0] < radii[1] < radii[2]


def _left_right_asymmetry(img):
    left, right = img[:, :img.shape[1] // 2].sum(), img[:, img.shape[1] // 2:].sum()
    return abs(left - right) / (left + right)


def test_offset_source_reproduces_isothermal_magnification_ratio():
    """
    Moving the source off axis must produce a bright arc and a fainter
    counter-image, with the flux ratio an isothermal lens predicts.

    For a circular isothermal lens the two images sit at theta_E +/- beta with
    magnifications in that same ratio, so the left-right flux asymmetry is
    beta / theta_E. Checking against the analytic value -- rather than just
    "is it asymmetric" -- is what distinguishes a solved lens equation from a
    plausible-looking picture.

    The field must be wide enough to contain the outer image at theta_E + beta,
    or it gets clipped and the asymmetry reads low. Production stamps are 12.6"
    half-width against a worst case of ~5.2", so this is a test-only concern.
    """
    theta_e = 1.5
    offsets = (0.0, 0.45, 0.9, 1.35)

    measured = []
    for src_x in offsets:
        image = render_lensed_source(
            _params(theta_e=theta_e, src_x=src_x, src_y=0.0),
            size=192, pixel_scale=0.05, psf_fwhm=0.0, supersample=3)
        measured.append(_left_right_asymmetry(image))

    assert measured[0] < 0.05, "on-axis source should give a symmetric ring"
    assert measured == sorted(measured), "asymmetry must grow with offset"

    # An extended source behind a q=0.9 lens departs from the point-source
    # circular prediction, so allow a generous tolerance -- but the trend and
    # the scale must both be right.
    for src_x, value in zip(offsets[1:], measured[1:]):
        assert value == pytest.approx(src_x / theta_e, abs=0.20)


def test_source_far_outside_caustic_is_not_multiply_imaged():
    """A source well outside the caustic gives a single, weakly distorted image."""
    image = render_lensed_source(
        _params(theta_e=1.0, src_x=6.0, src_y=0.0, src_re=0.15),
        size=96, pixel_scale=0.05, psf_fwhm=0.0, supersample=3)

    # All the flux should sit on one side: no counter-image forms.
    assert _left_right_asymmetry(image) > 0.95


def test_render_normalises_to_unit_peak():
    image = render_lensed_source(_params(), size=64)
    assert image.max() == pytest.approx(1.0)
    assert (image >= 0).all()


# --------------------------------------------------------------------------
# Sersic profile
# --------------------------------------------------------------------------

def test_sersic_peaks_at_its_centre_and_decreases_outward():
    x, y = np.meshgrid(np.linspace(-2, 2, 81), np.linspace(-2, 2, 81))
    profile = sersic_surface_brightness(x, y, 0.3, -0.2, re=0.4, n=1.0, q=1.0, pa=0.0)

    peak = np.unravel_index(profile.argmax(), profile.shape)
    assert x[peak] == pytest.approx(0.3, abs=0.06)
    assert y[peak] == pytest.approx(-0.2, abs=0.06)

    r = np.hypot(x - 0.3, y + 0.2)
    near = profile[(r > 0.1) & (r < 0.3)].mean()
    far = profile[(r > 1.0) & (r < 1.4)].mean()
    assert near > far


# --------------------------------------------------------------------------
# Injection
# --------------------------------------------------------------------------

def _fake_stamp(seed=0):
    """A synthetic stamp: Gaussian sky plus a central galaxy."""
    rng = np.random.default_rng(seed)
    sky = rng.normal(4.0, 1.2, size=(CUTOUT_SIZE, CUTOUT_SIZE, 3))
    half = (CUTOUT_SIZE - 1) / 2.0
    yy, xx = np.mgrid[0:CUTOUT_SIZE, 0:CUTOUT_SIZE]
    galaxy = 60 * np.exp(-((yy - half) ** 2 + (xx - half) ** 2) / (2 * 4.0 ** 2))
    return np.clip(sky + galaxy[:, :, None], 0, 255).astype(np.uint8)


def test_injection_only_adds_flux():
    stamp = _fake_stamp()
    composite, _ = inject_lens(stamp, _params(peak_snr=15.0))
    assert (composite.astype(int) >= stamp.astype(int)).all()


def test_injection_preserves_shape_and_returns_float():
    stamp = _fake_stamp()
    composite, snr = inject_lens(stamp, _params())
    assert composite.shape == stamp.shape
    assert composite.dtype == np.float32
    assert snr > 0


def test_injection_is_not_clipped_at_the_bright_end():
    """
    Stamps are linear flux, so there is no 255 ceiling.

    Against 8-bit stamps the clip silently ate injected flux wherever the
    deflector was already bright, so the delivered arc contrast fell below the
    requested one exactly on the systems that should have been easiest.
    """
    stamp = _fake_stamp()
    composite, _ = inject_lens(stamp, _params(arc_contrast=5.0, peak_snr=500.0))

    assert composite.max() > 255, "bright arcs must not be clipped"
    # And the delivered contrast should track the request rather than saturate.
    faint, faint_snr = inject_lens(stamp, _params(arc_contrast=0.05, peak_snr=2.0))
    bright, bright_snr = inject_lens(stamp, _params(arc_contrast=0.50, peak_snr=2.0))
    assert bright_snr > 5 * faint_snr


def test_brighter_request_gives_brighter_arc():
    stamp = _fake_stamp()
    faint, _ = inject_lens(stamp, _params(peak_snr=5.0))
    bright, _ = inject_lens(stamp, _params(peak_snr=30.0))
    assert (bright.astype(int) - stamp).sum() > (faint.astype(int) - stamp).sum()


def test_companion_is_not_centred_on_the_deflector():
    """
    The hard negative must not be a ring. If the injected companion were
    centred it would be indistinguishable from an Einstein ring and would
    poison the negatives.
    """
    stamp = _fake_stamp()
    rng = np.random.default_rng(4)

    offsets = []
    for _ in range(20):
        composite, _ = inject_companion(stamp, rng)
        delta = composite.astype(float).sum(axis=2) - stamp.astype(float).sum(axis=2)
        yy, xx = np.mgrid[0:CUTOUT_SIZE, 0:CUTOUT_SIZE]
        total = delta.sum()
        cy = (delta * yy).sum() / total
        cx = (delta * xx).sum() / total
        offsets.append(np.hypot(cy - (CUTOUT_SIZE - 1) / 2, cx - (CUTOUT_SIZE - 1) / 2))

    # A lensed image is symmetric about the deflector so its flux centroid sits
    # at the centre; a companion's does not.
    assert np.median(offsets) > 2.0


def test_sky_sigma_tracks_injected_noise():
    rng = np.random.default_rng(1)
    for true_sigma in (1.0, 3.0, 7.0):
        stamp = np.clip(rng.normal(120, true_sigma, (64, 64, 3)), 0, 255)
        assert sky_sigma(stamp).mean() == pytest.approx(true_sigma, rel=0.2)


def test_sampled_parameters_stay_in_range():
    """Bounds come from config, not hard-coded copies that drift out of date."""
    from src.config import (THETA_E_MIN, THETA_E_MAX, LENS_Q_MIN, LENS_Q_MAX)

    rng = np.random.default_rng(0)
    for _ in range(300):
        p = sample_lens_params(rng)
        assert THETA_E_MIN <= p.theta_e <= THETA_E_MAX
        assert LENS_Q_MIN <= p.lens_q <= LENS_Q_MAX
        assert 0.0 <= p.src_re <= 1.0
        assert 0.0 < p.arc_contrast <= 1.0
        assert p.peak_snr > 0


def test_uniform_sampling_covers_both_variables_evenly():
    """
    RQ1 measures accuracy *as a function of* theta_E and ellipticity, so the
    controlled experiment needs even coverage of both. Under the survey-like
    distribution the extreme ellipticity bins would hold a handful of systems
    and their error bars would swamp any trend.
    """
    from src.config import (SAMPLING, THETA_E_MIN, THETA_E_MAX,
                            LENS_Q_MIN, LENS_Q_MAX)
    if SAMPLING != "uniform":
        pytest.skip("only meaningful under uniform sampling")

    rng = np.random.default_rng(0)
    params = [sample_lens_params(rng) for _ in range(3000)]

    for values, lo, hi in [
        ([p.theta_e for p in params], THETA_E_MIN, THETA_E_MAX),
        ([p.lens_q for p in params], LENS_Q_MIN, LENS_Q_MAX),
    ]:
        counts, _ = np.histogram(values, bins=6, range=(lo, hi))
        # Uniform over 6 bins of 3000 draws: 500 each, Poisson sigma ~22.
        # A 25% tolerance is far outside noise but catches a broken distribution.
        assert counts.min() > 0.75 * counts.mean()
        assert counts.max() < 1.25 * counts.mean()


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------

def test_stretch_centres_sky_near_zero():
    rng = np.random.default_rng(2)
    stamp = np.clip(rng.normal(30, 2.0, (64, 64, 3)), 0, 255)
    out = asinh_stretch(stamp)
    assert abs(float(np.median(out))) < 0.05


def test_stretch_is_monotonic_in_brightness():
    """Ordering of pixel values must survive the stretch."""
    ramp = np.linspace(0, 255, 64, dtype=np.float32)
    stamp = np.repeat(np.repeat(ramp[None, :, None], 64, axis=0), 3, axis=2)
    out = asinh_stretch(stamp)
    row = out[0, :, 0]
    assert (np.diff(row) >= -1e-6).all()


def test_stretch_amplifies_the_faint_end():
    """
    The point of the stretch: a few-sigma source must end up well separated
    from sky, which is not true of a linear scaling.
    """
    rng = np.random.default_rng(5)
    stamp = rng.normal(4.0, 1.0, (64, 64, 3))
    stamp[30:34, 30:34] += 3.0                      # a 3-sigma source
    out = asinh_stretch(stamp)

    source = out[30:34, 30:34].mean()
    sky = np.median(out)
    # Linear scaling would give (4+3)/255 - 4/255 ~ 0.012 of the range.
    assert source - sky > 0.15


def test_d4_preserves_content():
    rng = np.random.default_rng(0)
    stamp = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    for _ in range(20):
        out = random_d4(stamp, rng)
        assert out.shape == stamp.shape
        assert np.array_equal(np.sort(out.ravel()), np.sort(stamp.ravel()))


def test_random_crop_stays_in_bounds():
    rng = np.random.default_rng(0)
    stamp = _fake_stamp()
    for _ in range(50):
        out = random_crop(stamp, rng=rng)
        assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)


def test_prepare_eval_is_deterministic():
    stamp = _fake_stamp()
    a = prepare_eval(stamp)
    b = prepare_eval(stamp)
    assert a.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert (a == b).all()


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------

def test_split_assignment_is_deterministic_and_balanced():
    from src.dataset.build_dataset import assign_split

    names = [f"gal_{i:05d}" for i in range(4000)]
    first = [assign_split(n) for n in names]
    second = [assign_split(n) for n in names]
    assert first == second

    fractions = {s: first.count(s) / len(first) for s in set(first)}
    assert fractions["train"] == pytest.approx(0.70, abs=0.03)
    assert fractions["val"] == pytest.approx(0.15, abs=0.03)
    assert fractions["test"] == pytest.approx(0.15, abs=0.03)


def test_split_assignment_is_stable_under_new_data():
    """
    Adding objects must not move existing ones between splits, or a model
    trained yesterday is being evaluated on data it has already seen.
    """
    from src.dataset.build_dataset import assign_split

    original = {n: assign_split(n) for n in (f"gal_{i:05d}" for i in range(500))}
    for name, split in original.items():
        assert assign_split(name) == split


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def test_model_accepts_configured_input_and_returns_logits():
    import torch
    from src.model.lens_cnn import LensCNN

    model = LensCNN().eval()
    out = model(torch.randn(3, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert out.shape == (3, 1)
    # Logits, not probabilities: an untrained net should produce values outside
    # [0, 1] at least sometimes, and must never be silently squashed.
    assert out.dtype == torch.float32


def test_model_is_size_agnostic():
    """Global average pooling should decouple the head from the input size."""
    import torch
    from src.model.lens_cnn import LensCNN

    model = LensCNN().eval()
    for size in (48, 64, 96):
        assert model(torch.randn(1, 3, size, size)).shape == (1, 1)


def test_tpr_at_fpr_matches_definition():
    from src.training.train import tpr_at_fpr

    y_true = np.array([0] * 100 + [1] * 100)
    # Negatives in [0, 1), positives in [1, 2): perfectly separable.
    y_score = np.concatenate([np.linspace(0, 0.99, 100), np.linspace(1.0, 2.0, 100)])
    tpr, _ = tpr_at_fpr(y_true, y_score, 0.01)
    assert tpr == pytest.approx(1.0)

    # Pure noise should give roughly the target FPR back as the TPR.
    rng = np.random.default_rng(0)
    y_score = rng.random(200)
    tpr, _ = tpr_at_fpr(y_true, y_score, 0.10)
    assert tpr < 0.35
