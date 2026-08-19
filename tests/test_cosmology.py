"""
Tests for the Einstein radius to mass conversion.

The formula is short enough to look obviously right and still be wrong by a
factor of two or by an angular-unit slip, so these check it against a published
system and against its own scaling laws.
"""

import numpy as np
import pytest

from src.analysis.cosmology import (
    assign_redshifts, einstein_mass, verify_error_amplification,
    Z_LENS_MIN, Z_LENS_MAX, Z_SOURCE_MAX,
)


def test_matches_published_slacs_mass():
    """
    SLACS J0037-0942: theta_E = 1.53", z_lens = 0.1955, z_source = 0.6322.

    Bolton et al. (2008) report a lensing mass of order 3 x 10^11 Msun. Getting
    within a factor of ~1.3 confirms the constants, the arcsec-to-radian
    conversion and the distance combination are all right; a factor-of-two
    slip or a degrees/radians error would miss by orders of magnitude.
    """
    m = einstein_mass(1.53, 0.1955, 0.6322)
    assert 2.0e11 < m < 4.5e11


def test_mass_scales_as_theta_squared():
    m1 = einstein_mass(1.0, 0.2, 0.6)
    m2 = einstein_mass(2.0, 0.2, 0.6)
    assert m2 / m1 == pytest.approx(4.0, rel=1e-6)

    m3 = einstein_mass(3.0, 0.2, 0.6)
    assert m3 / m1 == pytest.approx(9.0, rel=1e-6)


def test_mass_is_positive_and_finite_across_the_grid():
    thetas = np.linspace(0.7, 2.8, 8)
    for zl in (0.10, 0.25, 0.45):
        for zs in (zl + 0.2, zl + 0.6, 1.3):
            m = einstein_mass(thetas, zl, zs)
            assert np.isfinite(m).all()
            assert (m > 0).all()


def test_more_distant_source_needs_less_mass():
    """
    At fixed theta_E, pushing the source further back *decreases* D_s / D_ls,
    so the same angle implies a smaller mass: a more distant source is lensed
    more efficiently.

    Checked over a range because the effect is monotonic but flattens out --
    from z_s = 0.3 to 4.0 at z_lens = 0.2 the implied mass falls from about
    6.2 to 2.2 x 10^11 Msun, most of it before z_s ~ 1. This catches an
    inverted distance ratio, which would otherwise still produce plausible
    masses.
    """
    z_sources = [0.3, 0.4, 0.6, 0.9, 1.2, 2.0]
    masses = [einstein_mass(1.5, 0.2, zs) for zs in z_sources]

    assert masses == sorted(masses, reverse=True)
    assert masses[0] > 2 * masses[-1]


def test_redshift_assignment_is_deterministic_and_ordered():
    names = [f"sim_{i}" for i in range(200)]
    zl1, zs1 = assign_redshifts(names)
    zl2, zs2 = assign_redshifts(names)

    assert np.array_equal(zl1, zl2)
    assert np.array_equal(zs1, zs2)

    # Source must always be behind the lens, or the lensing geometry is invalid.
    assert (zs1 > zl1).all()
    assert (zl1 >= Z_LENS_MIN).all() and (zl1 <= Z_LENS_MAX).all()
    assert (zs1 <= Z_SOURCE_MAX).all()


def test_redshift_assignment_is_order_independent():
    """A subset must get the same redshifts it had in the full list."""
    names = [f"sim_{i}" for i in range(50)]
    zl_full, zs_full = assign_redshifts(names)

    subset = names[10:20][::-1]
    zl_sub, zs_sub = assign_redshifts(subset)

    for i, name in enumerate(subset):
        j = names.index(name)
        assert zl_sub[i] == pytest.approx(zl_full[j])
        assert zs_sub[i] == pytest.approx(zs_full[j])


def test_error_amplification_is_two_for_small_errors():
    """
    M ~ theta^2 implies dM/M = 2 dtheta/theta to first order. Verifying this
    numerically guards against the mass analysis silently disagreeing with the
    algebra quoted in the write-up.
    """
    rng = np.random.default_rng(0)
    theta_true = rng.uniform(0.7, 2.8, 500)
    theta_pred = theta_true * (1.0 + rng.normal(0, 0.01, 500))  # 1% errors
    zl, zs = assign_redshifts([f"s{i}" for i in range(500)])

    slope, expected = verify_error_amplification(theta_true, theta_pred, zl, zs)
    assert expected == 2.0
    assert slope == pytest.approx(2.0, abs=0.05)


def test_large_errors_inflate_rms_ratio_but_not_the_slope():
    """
    With large errors the quadratic term matters, but it shows up in the RMS
    ratio rather than in the fitted slope.

    Writing the fractional mass error exactly: (1+e)^2 - 1 = 2e + e^2. A
    least-squares slope through the origin picks up 2 + E[e^3]/E[e^2], and for
    a symmetric error distribution E[e^3] = 0, so the slope stays at 2 no
    matter how large the errors get. The RMS ratio does grow, since
    E[(2e+e^2)^2] = 4s^2 + 3s^4.

    This distinction matters for the write-up: quoting the slope as evidence
    of "more than 2x amplification" would be wrong, while the RMS ratio is the
    honest statement.
    """
    rng = np.random.default_rng(1)
    n = 20000
    theta_true = rng.uniform(0.7, 2.8, n)
    frac = rng.normal(0, 0.30, n)
    theta_pred = theta_true * (1.0 + frac)
    zl, zs = assign_redshifts([f"s{i}" for i in range(n)])

    slope, _ = verify_error_amplification(theta_true, theta_pred, zl, zs)
    assert slope == pytest.approx(2.0, abs=0.05)

    m_true = einstein_mass(theta_true, zl, zs)
    m_pred = einstein_mass(theta_pred, zl, zs)
    frac_mass = (m_pred - m_true) / m_true

    ratio = np.sqrt(np.mean(frac_mass ** 2)) / np.sqrt(np.mean(frac ** 2))
    assert ratio > 2.0
    assert ratio == pytest.approx(np.sqrt(4 + 3 * 0.30 ** 2), rel=0.02)


# --------------------------------------------------------------------------
# Isothermal sphere relation (used for literature verification)
# --------------------------------------------------------------------------

def test_sis_relation_reproduces_a_published_einstein_radius():
    """
    SLACS J0037-0942: sigma_v = 279 km/s, z_l = 0.1955, z_s = 0.6322, and a
    published Einstein radius of 1.53 arcsec from independent lens modelling.

    The dispersion comes from SDSS spectroscopy and the Einstein radius from
    HST imaging, so agreement between them tests the distance calculation
    against two unrelated real measurements.
    """
    from src.analysis.verify_literature import theta_e_from_dispersion

    theta = theta_e_from_dispersion(279.0, 0.1955, 0.6322)
    assert theta == pytest.approx(1.53, rel=0.20)


def test_sis_theta_scales_as_dispersion_squared():
    from src.analysis.verify_literature import theta_e_from_dispersion

    t1 = theta_e_from_dispersion(200.0, 0.2, 0.6)
    t2 = theta_e_from_dispersion(400.0, 0.2, 0.6)
    assert t2 / t1 == pytest.approx(4.0, rel=1e-6)


def test_sis_theta_vanishes_as_source_approaches_lens():
    """D_ls -> 0 as the source falls back onto the lens, so no lensing."""
    from src.analysis.verify_literature import theta_e_from_dispersion

    far = theta_e_from_dispersion(250.0, 0.2, 1.0)
    near = theta_e_from_dispersion(250.0, 0.2, 0.21)
    assert near < far
    assert near > 0


def test_catalog_redshift_pairs_are_real_and_deterministic():
    """
    Pairs must be taken whole from observed systems, not recombined.

    Drawing z_lens and z_source independently can produce geometries no real
    lens has, which distorts the absolute mass scale even when each redshift is
    individually plausible.
    """
    import pandas as pd
    from src.analysis.cosmology import assign_redshifts_from_catalog

    catalog = pd.DataFrame({
        "grade": ["A", "A", "A", "X"],
        "z_lens": [0.10, 0.30, 0.20, 0.99],
        "z_src": [0.50, 0.90, 0.60, 1.50],
    })
    names = [f"sim_{i}" for i in range(200)]
    zl, zs = assign_redshifts_from_catalog(names, catalog=catalog)

    valid = {(0.10, 0.50), (0.30, 0.90), (0.20, 0.60)}
    assert set(zip(zl, zs)) <= valid, "pairs were recombined, not taken whole"
    assert (zs > zl).all()

    zl2, zs2 = assign_redshifts_from_catalog(names, catalog=catalog)
    assert np.array_equal(zl, zl2) and np.array_equal(zs, zs2)


def test_fractional_mass_error_is_independent_of_redshift():
    """
    dM/M depends only on the fractional theta_E error, so changing the redshift
    assignment must not move it. This is what lets the headline result be
    quoted without a redshift caveat.
    """
    from src.analysis.cosmology import assign_redshifts_from_catalog
    import pandas as pd

    rng = np.random.default_rng(0)
    theta_true = rng.uniform(0.7, 2.8, 400)
    theta_pred = theta_true * (1.0 + rng.normal(0, 0.15, 400))
    names = [f"s{i}" for i in range(400)]

    def frac_error(zl, zs):
        mt = einstein_mass(theta_true, zl, zs)
        mp = einstein_mass(theta_pred, zl, zs)
        return (mp - mt) / mt

    a = frac_error(*assign_redshifts(names))
    catalog = pd.DataFrame({"grade": ["A"] * 3,
                            "z_lens": [0.12, 0.28, 0.40],
                            "z_src": [0.55, 0.80, 1.10]})
    b = frac_error(*assign_redshifts_from_catalog(names, catalog=catalog))

    assert np.allclose(a, b, rtol=1e-9)
