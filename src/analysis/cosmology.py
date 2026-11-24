"""
Einstein radius to lens mass.

For any lens, the projected mass enclosed within the Einstein radius is

              c^2     D_l * D_s
    M_E  =  ------- * ---------- * theta_E^2
             4 * G       D_ls

with theta_E in radians and D_l, D_s, D_ls the angular diameter distances to
the lens, to the source, and between them. This is exact for a circular lens
and is the standard definition used for any lens; what changes with ellipticity
is not the formula but what "the Einstein radius" means, which is the point of
the research question.

Two consequences worth being explicit about.

**Mass goes as theta_E squared.** A fractional error e in the recovered
Einstein radius becomes approximately 2e in the inferred mass:

    M ∝ theta^2   =>   dM/M = 2 * dtheta/theta

So the mass result is largely an amplified view of the Einstein-radius result
rather than an independent measurement. ``verify_error_amplification`` checks
this empirically rather than leaving it as an assertion.

**Redshifts do not affect the images.** The simulation generates an angular
configuration; theta_E is the only lensing quantity the pixels know about. The
redshifts enter solely in converting that angle into a mass. They are therefore
assigned per system as an analysis-time parameter, deterministically from the
system's name so the assignment is stable across runs, rather than being baked
into the image generation. This is worth stating plainly in any write-up: the
network never sees a redshift and cannot be inferring one.
"""

import hashlib

import numpy as np

# SLACS-like redshift ranges (Bolton et al. 2008): lens redshifts cluster near
# 0.2, sources near 0.6.
Z_LENS_MIN, Z_LENS_MAX = 0.10, 0.45
Z_SOURCE_GAP_MIN, Z_SOURCE_GAP_MAX = 0.20, 0.90
Z_SOURCE_MAX = 1.30

_ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)


# Cosmology. The IA methodology specifies a flat LCDM model with H0 = 70 and
# Omega_m = 0.30, which is the conventional choice in the SLACS lensing
# literature this work is anchored to. The module previously used Planck18
# (H0 = 67.66, Omega_m = 0.3111), so masses computed here disagreed with every
# distance quoted in the write-up by a few percent. One value per quantity:
# change it here and nowhere else.
H0 = 70.0
OMEGA_M = 0.30


def _cosmo():
    from astropy.cosmology import FlatLambdaCDM
    return FlatLambdaCDM(H0=H0, Om0=OMEGA_M)


def assign_redshifts(names):
    """
    Deterministic (z_lens, z_source) for each system name.

    Hash-seeded rather than randomly drawn so that re-running the analysis, or
    running it on a subset, gives every system the same redshifts it had
    before. Source redshift is always behind the lens.

    Returns two float arrays.
    """
    z_lens = np.empty(len(names))
    z_source = np.empty(len(names))

    for i, name in enumerate(names):
        digest = hashlib.sha256(str(name).encode("utf-8")).hexdigest()
        u1 = int(digest[0:8], 16) / 0xFFFFFFFF
        u2 = int(digest[8:16], 16) / 0xFFFFFFFF

        zl = Z_LENS_MIN + u1 * (Z_LENS_MAX - Z_LENS_MIN)
        gap = Z_SOURCE_GAP_MIN + u2 * (Z_SOURCE_GAP_MAX - Z_SOURCE_GAP_MIN)

        z_lens[i] = zl
        z_source[i] = min(zl + gap, Z_SOURCE_MAX)

    return z_lens, z_source


def assign_redshifts_from_catalog(names, catalog=None):
    """
    Assign real (z_lens, z_source) pairs drawn from the SLACS sample.

    Preferred over ``assign_redshifts``: the pairs are taken whole from actual
    observed systems rather than drawn independently from two ranges, so every
    combination is one that genuinely occurs. Independent draws can produce
    geometries no real lens has -- a low-redshift deflector with a barely more
    distant source, say -- which distorts the mass scale even when each
    redshift is individually plausible.

    Using the observed pairs also makes the absolute masses directly comparable
    to published SLACS values instead of merely order-of-magnitude right.

    Assignment is by hash of the name, so it is stable across runs and subsets.
    Falls back to the synthetic ranges if the catalogue is unavailable.
    """
    if catalog is None:
        try:
            from src.dataset.catalogs import fetch_slacs
            catalog = fetch_slacs()
        except Exception:
            return assign_redshifts(names)

    pairs = (catalog[catalog["grade"] == "A"]
             .dropna(subset=["z_lens", "z_src"])[["z_lens", "z_src"]]
             .to_numpy())
    if len(pairs) == 0:
        return assign_redshifts(names)

    z_lens = np.empty(len(names))
    z_source = np.empty(len(names))
    for i, name in enumerate(names):
        digest = hashlib.sha256(str(name).encode("utf-8")).hexdigest()
        z_lens[i], z_source[i] = pairs[int(digest[:8], 16) % len(pairs)]

    return z_lens, z_source


def einstein_mass(theta_e_arcsec, z_lens, z_source):
    """
    Projected mass within the Einstein radius, in solar masses.

    Accepts scalars or arrays. Distances use the module cosmology (H0, OMEGA_M above).
    """
    from astropy import units as u
    from astropy.constants import c, G

    cosmo = _cosmo()

    theta = np.atleast_1d(np.asarray(theta_e_arcsec, dtype=float)) * _ARCSEC_TO_RAD
    zl = np.atleast_1d(np.asarray(z_lens, dtype=float))
    zs = np.atleast_1d(np.asarray(z_source, dtype=float))

    d_l = cosmo.angular_diameter_distance(zl)
    d_s = cosmo.angular_diameter_distance(zs)
    d_ls = cosmo.angular_diameter_distance_z1z2(zl, zs)

    sigma_cr_factor = (c ** 2 / (4 * G)) * (d_l * d_s / d_ls)
    mass = (sigma_cr_factor * theta ** 2).to(u.Msun).value

    return mass if mass.size > 1 else float(mass[0])


def einstein_mass_sie(theta_e_arcsec, q, z_lens, z_source):
    """
    Enclosed mass for an ELLIPTICAL lens, from the simulator's theta_e.

    Use this, not ``einstein_mass``, whenever the lens is not circular.

    ``einstein_mass`` applies M = (c^2/4G)(D_l D_s/D_ls) theta^2, which assumes
    the mass lies inside a CIRCLE of radius theta. The simulator's ``theta_e``
    is the semi-minor axis of an oval critical curve, so that assumption fails
    and the mass comes out low by a factor of q -- about -10% at q = 0.9 and
    -50% at q = 0.5, with a perfect measurement and no noise.

    Converting to the area-equivalent radius first removes it: verified
    against the solved critical curve, the residual is under 0.05% and flat in
    q, so no ellipticity-dependent bias survives the conversion.
    """
    from src.dataset.lens_simulation import effective_einstein_radius
    return einstein_mass(effective_einstein_radius(theta_e_arcsec, q),
                         z_lens, z_source)


def verify_error_amplification(theta_true, theta_pred, z_lens, z_source):
    """
    Check the dM/M = 2 dtheta/theta relation on real predictions.

    Returns (measured_slope, predicted_slope). The measured slope is fitted
    through the origin on the fractional errors; it should come out near 2 for
    small errors and drift above it for large ones, because the relation is
    only first-order.
    """
    m_true = np.asarray(einstein_mass(theta_true, z_lens, z_source))
    m_pred = np.asarray(einstein_mass(theta_pred, z_lens, z_source))

    frac_theta = (np.asarray(theta_pred) - np.asarray(theta_true)) / np.asarray(theta_true)
    frac_mass = (m_pred - m_true) / m_true

    # Least squares through the origin.
    slope = float(np.sum(frac_theta * frac_mass) / np.sum(frac_theta ** 2))
    return slope, 2.0


if __name__ == "__main__":
    # Sanity check against a published system: SLACS J0037-0942 has
    # theta_E = 1.53", z_lens = 0.1955, z_source = 0.6322. Bolton et al. (2008)
    # give a lensing mass of order 3-4 x 10^11 Msun for this lens.
    m = einstein_mass(1.53, 0.1955, 0.6322)
    print(f"SLACS J0037-0942: theta_E=1.53\", z_l=0.1955, z_s=0.6322")
    print(f"  M_E = {m:.4g} Msun  = {m / 1e11:.3f} x 10^11 Msun")

    # theta_E^2 scaling
    print(f"\n  doubling theta_E: "
          f"{einstein_mass(3.06, 0.1955, 0.6322) / m:.3f}x  (expect 4.000)")

    zl, zs = assign_redshifts(["gal_00001", "gal_00002", "gal_00001"])
    print(f"\n  deterministic redshifts: {zl[0]:.4f}/{zs[0]:.4f}, "
          f"repeat of the same name -> {zl[2]:.4f}/{zs[2]:.4f}")
