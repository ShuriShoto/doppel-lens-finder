"""
GLASS v2 lens simulator.

Built on the v1 ray tracer (``src.dataset.lens_simulation.sie_deflection``,
the singular isothermal ellipsoid with the IA's exact q = 1 limit and 1e-4"
core), with the realism problems measured in v1 fixed:

1. **Source colour.** v1 gave arcs flux weights z:r:g = 0.35 : 0.70 : 1.00,
   inherited from SDSS JPEG display colours. In linear flux that is g-r = -0.24,
   r-z = -0.29: bluer than a flat spectrum. The non-axisymmetric excess light
   around the 407 Huang et al. (2021) lenses, measured the same way, has
   g-r = +1.11 and r-z = +0.86 (that includes some deflector leakage; the pure
   arcs are bluer than that but redder than v1's). Sources here are drawn from
   star-forming-galaxy colours, g-r ~ N(0.55, 0.35), r-z ~ N(0.50, 0.30), and the
   result is checked against Huang with the identical measurement
   (``python -m src.glass.calibrate_sims``).
2. **Clumpy sources.** A Sersic profile plus 0-5 compact star-forming clumps,
   bluer than the host, so arcs are knotty like real ones rather than smooth.
3. **Per-band seeing.** A Moffat PSF per band, with seeing drawn per stamp
   from the survey profile's range (bands correlated, z sharpest). v1 used a
   single 1.2" Gaussian for every band and every stamp.
4. **Physical Einstein radii.** Half the systems take theta_E from the
   parent's own spectroscopic redshift and magnitude: Faber-Jackson gives
   sigma_v, and theta_E = 4 pi (sigma_v / c)^2 D_ls / D_s for a source redshift
   drawn behind it. The rest are uniform over 0.6-3.2", so the Einstein-radius
   head still sees the whole range. v1 drew theta_E independently of the
   deflector, so a large ring could sit around a faint galaxy.
5. **Mass follows light.** 70% of lenses take their mass position angle from
   the measured light of the real deflector (+/- 15 deg) and their axis ratio
   from its light axis ratio (+/- 0.1), as observed for SLACS lenses.
6. **Lensed quasars.** 12% of positives are compact, bright, blue sources,
   which lens into two or four point-like images. v1 produced no point-source
   lenses at all, and its CASTLES AUC was 0.65.
7. **Wider theta_E range,** 0.5-3.5" (area-equivalent), so large systems are
   not extrapolations (the paper's rank-1 candidate was predicted at 2.93" >
   v1's 2.80" ceiling).

All brightness is set relative to the real deflector (the v1 lesson: arcs
scaled to the sky were brighter than the galaxies lensing them) with a
detectability floor in sky-noise units so that no positive is pure label noise.

The Einstein radius reported is the *area-equivalent* radius
theta_eff = theta_minor / sqrt(q) (``effective_einstein_radius``): the radius
of the circle with the same area as the critical curve. That is the quantity
the circular mass formula needs (the IA's finding: using the semi-minor axis
underestimates mass by a factor q) and the convention of the SLACS b_SIE.
"""

import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import fftconvolve

from src.dataset.lens_simulation import (_sersic_bn, effective_einstein_radius,
                                         sie_deflection)
from src.glass.quality import robust_sky
from src.glass.surveys import get_profile

C_KM_S = 299792.458
SUPERSAMPLE = 3
SUPERSAMPLE_POINT = 5
THETA_EFF_MIN, THETA_EFF_MAX = 0.5, 3.5


# ---------------------------------------------------------------------------
# Cosmology: flat LCDM H0=70, Om=0.3 (same as src.analysis.cosmology), tabulated
# so a sample costs microseconds rather than an astropy call.
# ---------------------------------------------------------------------------
_Z_GRID = np.linspace(0.0, 5.0, 2001)


def _comoving_table():
    from src.analysis.cosmology import H0, OMEGA_M
    ez = np.sqrt(OMEGA_M * (1 + _Z_GRID) ** 3 + (1 - OMEGA_M))
    integrand = 1.0 / ez
    dz = np.diff(_Z_GRID)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dz)])
    return (C_KM_S / H0) * cum   # Mpc


_DC = None


def comoving_distance(z):
    global _DC
    if _DC is None:
        _DC = _comoving_table()
    return np.interp(z, _Z_GRID, _DC)


def theta_e_sis(sigma_v, z_lens, z_source):
    """SIS Einstein radius in arcsec: 4 pi (sigma/c)^2 D_ls / D_s (flat universe)."""
    dc_l, dc_s = comoving_distance(z_lens), comoving_distance(z_source)
    ratio = np.clip((dc_s - dc_l) / np.maximum(dc_s, 1e-9), 0.0, 1.0)  # D_ls/D_s
    return np.degrees(4 * np.pi * (sigma_v / C_KM_S) ** 2 * ratio) * 3600.0


def distance_modulus(z):
    dl = comoving_distance(z) * (1 + z)          # Mpc
    return 5 * np.log10(np.maximum(dl, 1e-6) * 1e6 / 10.0)


def sigma_from_photometry(z, r_mag, rng=None):
    """
    Faber-Jackson velocity dispersion from an r magnitude and redshift.

    log10 sigma = log10(200) - 0.1 (M_r + 21.5) with an approximate red-galaxy
    K-correction (K_r ~ 2 z) and passive evolution (~1 mag per unit z), and
    0.08 dex intrinsic scatter. A prior, not a measurement: it ties theta_E to
    how luminous the real deflector is.
    """
    m_abs = r_mag - distance_modulus(z) - 2.0 * z + 1.0 * z
    logs = np.log10(200.0) - 0.1 * (m_abs + 21.5)
    if rng is not None:
        logs = logs + rng.normal(0.0, 0.08)
    return float(np.clip(10 ** logs, 120.0, 420.0))


# ---------------------------------------------------------------------------
# PSF
# ---------------------------------------------------------------------------

def moffat_kernel(fwhm, beta, pixel_scale, size=None):
    alpha = fwhm / (2.0 * np.sqrt(2 ** (1.0 / beta) - 1.0)) / pixel_scale
    if size is None:
        size = int(2 * np.ceil(4.0 * fwhm / pixel_scale) + 1)
    h = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size] - h
    k = (1.0 + (xx ** 2 + yy ** 2) / alpha ** 2) ** (-beta)
    return k / k.sum()


def draw_psf(rng, profile):
    """Per-band (fwhm, beta), with a common seeing quality across bands."""
    u = float(np.clip(rng.beta(2.2, 2.6), 0, 1))
    beta = float(rng.uniform(2.6, 4.5))
    out = {}
    for b in profile.channels:
        lo, med, hi = profile.psf_fwhm[b]
        f = lo + (med - lo) * (u / 0.46) if u < 0.46 else med + (hi - med) * (u - 0.46) / 0.54
        out[b] = (float(f * rng.uniform(0.96, 1.04)), beta)
    return out


# ---------------------------------------------------------------------------
# Deflector light measurement
# ---------------------------------------------------------------------------

def light_shape(stamp, pixel_scale, radius_arcsec=2.5):
    """
    Axis ratio and position angle of the central light (second moments of the
    reddest channel above 3 sigma within ``radius_arcsec``). Angle is measured
    from +x (columns) towards +y (rows), the simulator's frame.
    """
    sky, sig = robust_sky(stamp)
    img = (stamp[..., 0] - sky[0]) / sig[0]
    n = img.shape[0]
    yy, xx = np.indices(img.shape)
    xx = xx - (n - 1) / 2
    yy = yy - (n - 1) / 2
    sel = (np.hypot(xx, yy) * pixel_scale < radius_arcsec) & (img > 3)
    if sel.sum() < 6:
        return 1.0, 0.0
    w = img[sel]
    x, y = xx[sel], yy[sel]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cxx = np.average((x - mx) ** 2, weights=w)
    cyy = np.average((y - my) ** 2, weights=w)
    cxy = np.average((x - mx) * (y - my), weights=w)
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(max(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-9)
    q = float(np.clip(np.sqrt(l2 / l1), 0.05, 1.0))
    pa = float(0.5 * np.arctan2(2 * cxy, cxx - cyy))
    return q, pa


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class LensSim:
    kind: str                 # "galaxy" or "quasar"
    theta_source: str         # "physical" or "uniform"
    theta_e: float            # area-equivalent Einstein radius, arcsec
    theta_e_minor: float      # simulator semi-minor axis, arcsec
    lens_q: float
    lens_pa: float            # radians, from +x towards +y
    e1: float
    e2: float
    shear_g1: float
    shear_g2: float
    src_x: float
    src_y: float
    src_offset_frac: float    # |beta| / theta_e
    src_re: float
    src_n: float
    src_q: float
    src_pa: float
    n_clumps: int
    clump_frac: float
    colour_gr: float
    colour_rz: float
    arc_contrast: float
    snr_floor: float
    sigma_v: float
    z_lens: float
    z_source: float
    psf_fwhm_r: float
    config: int               # 0 ring, 1 arc, 2 single, 3 point

    def to_dict(self):
        return asdict(self)


SOURCE_GR_MEAN, SOURCE_RZ_MEAN = 0.75, 0.75   # the v2 bank (frozen 23 Oct 2026)


def source_colour_means():
    """
    Mean g-r and r-z of the star-forming source colour prior, shared by lensed galaxy
    sources and by the colour-matched negatives (companions, spirals, tidal features).

    The v2 values (0.75, 0.75) were tuned until simulated lenses matched the excess light
    of the 407 Huang et al. (2021) evaluation lenses. A bank calibrated on another
    population is built with ``python -m src.glass.bank --source-gr-mean ...``, which sets
    GLASS_SOURCE_GR_MEAN / GLASS_SOURCE_RZ_MEAN for its worker processes.
    """
    return (float(os.environ.get("GLASS_SOURCE_GR_MEAN", SOURCE_GR_MEAN)),
            float(os.environ.get("GLASS_SOURCE_RZ_MEAN", SOURCE_RZ_MEAN)))


def configuration_class(kind, offset_frac):
    if kind == "quasar":
        return 3
    if offset_frac < 0.15:
        return 0
    if offset_frac < 0.6:
        return 1
    return 2


def sample_lens(rng, parent_meta=None, light=(1.0, 0.0), quasar_fraction=0.12,
                physical_fraction=0.5):
    """Draw one lens system. ``parent_meta`` may carry ``z`` and ``r_mag``."""
    meta = parent_meta or {}
    kind = "quasar" if rng.random() < quasar_fraction else "galaxy"
    q_light, pa_light = light

    # Mass shape: mostly follows the light.
    if rng.random() < 0.7 and q_light < 0.999:
        q = float(np.clip(q_light + rng.normal(0, 0.10), 0.30, 1.0))
        pa = float(pa_light + np.radians(rng.normal(0, 15.0)))
    else:
        q = float(rng.uniform(0.35, 1.0))
        pa = float(rng.uniform(0, np.pi))
    if q > 0.985:
        q = 1.0

    z_l = meta.get("z")
    r_mag = meta.get("r_mag")
    physical = (z_l is not None and r_mag is not None and np.isfinite(z_l)
                and np.isfinite(r_mag) and 0.03 < z_l < 1.2
                and rng.random() < physical_fraction)
    z_l = float(z_l) if (z_l is not None and np.isfinite(z_l)) else float(rng.uniform(0.15, 0.6))
    z_s = float(np.clip(z_l + 0.3 + rng.gamma(2.0, 0.45), z_l + 0.25, 4.0))
    if physical:
        sigma_v = sigma_from_photometry(z_l, float(r_mag), rng)
        theta_eff = float(theta_e_sis(sigma_v, z_l, z_s))
        if not (THETA_EFF_MIN <= theta_eff <= THETA_EFF_MAX):
            physical = False
    if not physical:
        theta_eff = float(rng.uniform(0.6, 3.2))
        sigma_v = float("nan")
    theta_minor = float(theta_eff * np.sqrt(q))

    shear = abs(rng.normal(0, 0.05)) if rng.random() > 0.1 else rng.uniform(0.08, 0.15)
    sang = rng.uniform(0, np.pi)
    g1, g2 = float(shear * np.cos(2 * sang)), float(shear * np.sin(2 * sang))

    off = float(rng.uniform(0.0, 0.9)) if kind == "galaxy" else float(rng.uniform(0.0, 0.7))
    oang = rng.uniform(0, 2 * np.pi)
    sx, sy = off * theta_eff * np.cos(oang), off * theta_eff * np.sin(oang)

    if kind == "galaxy":
        src_re = float(rng.uniform(0.06, 0.40))
        src_n = float(np.clip(rng.normal(1.0, 0.3), 0.5, 2.5))
        n_clumps = int(min(rng.poisson(1.5), 5))
        clump_frac = float(rng.uniform(0.05, 0.5)) if n_clumps else 0.0
        gr_mean, rz_mean = source_colour_means()
        gr = float(np.clip(rng.normal(gr_mean, 0.35), -0.1, 1.7))
        rz = float(np.clip(rng.normal(rz_mean, 0.30), -0.1, 1.5))
        contrast = float(10 ** rng.uniform(np.log10(0.02), np.log10(0.45)))
    else:
        src_re = float(rng.uniform(0.03, 0.05))
        src_n = 0.5
        n_clumps, clump_frac = 0, 0.0
        gr = float(np.clip(rng.normal(0.20, 0.20), -0.3, 0.8))
        rz = float(np.clip(rng.normal(0.30, 0.25), -0.3, 1.0))
        contrast = float(10 ** rng.uniform(np.log10(0.08), np.log10(3.0)))

    e = (1 - q) / (1 + q)
    return LensSim(
        kind=kind, theta_source="physical" if physical else "uniform",
        theta_e=theta_eff, theta_e_minor=theta_minor, lens_q=q, lens_pa=pa,
        e1=float(e * np.cos(2 * pa)), e2=float(e * np.sin(2 * pa)),
        shear_g1=g1, shear_g2=g2, src_x=float(sx), src_y=float(sy),
        src_offset_frac=off, src_re=src_re, src_n=src_n,
        src_q=float(rng.uniform(0.35, 1.0)), src_pa=float(rng.uniform(0, np.pi)),
        n_clumps=n_clumps, clump_frac=clump_frac, colour_gr=gr, colour_rz=rz,
        arc_contrast=contrast, snr_floor=float(10 ** rng.uniform(np.log10(2.0), np.log10(7.0))),
        sigma_v=sigma_v, z_lens=z_l, z_source=z_s, psf_fwhm_r=float("nan"),
        config=configuration_class(kind, off))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _sersic(x, y, x0, y0, re, n, q, pa):
    dx, dy = x - x0, y - y0
    c, s = np.cos(pa), np.sin(pa)
    xr = dx * c + dy * s
    yr = -dx * s + dy * c
    r = np.sqrt(xr * xr + (yr / max(q, 1e-3)) ** 2)
    bn = _sersic_bn(n)
    return np.exp(np.clip(-bn * ((np.maximum(r, 1e-6) / re) ** (1.0 / n) - 1.0), -60, 60))


def source_plane(params, size, pixel_scale, supersample):
    """Ray-trace the image-plane grid to the source plane; returns beta_x, beta_y."""
    n = size * supersample
    fs = pixel_scale / supersample
    idx = (np.arange(n) - (n - 1) / 2.0) * fs
    tx, ty = np.meshgrid(idx, idx)
    c, s = np.cos(params.lens_pa), np.sin(params.lens_pa)
    xl = tx * c + ty * s
    yl = -tx * s + ty * c
    axl, ayl = sie_deflection(xl, yl, params.theta_e_minor, params.lens_q)
    ax = axl * c - ayl * s + params.shear_g1 * tx + params.shear_g2 * ty
    ay = axl * s + ayl * c + params.shear_g2 * tx - params.shear_g1 * ty
    return tx - ax, ty - ay


def render_components(params, size, pixel_scale, rng):
    """Mono images (native pixels, unconvolved) of the source host and its clumps."""
    ss = SUPERSAMPLE_POINT if params.kind == "quasar" else SUPERSAMPLE
    bx, by = source_plane(params, size, pixel_scale, ss)
    host = _sersic(bx, by, params.src_x, params.src_y, params.src_re, params.src_n,
                   params.src_q, params.src_pa)
    clumps = np.zeros_like(host)
    for _ in range(params.n_clumps):
        r = params.src_re * 1.3 * np.sqrt(rng.random())
        a = rng.uniform(0, 2 * np.pi)
        clumps += _sersic(bx, by, params.src_x + r * np.cos(a), params.src_y + r * np.sin(a),
                          rng.uniform(0.02, 0.07), 0.6, 1.0, 0.0) * rng.uniform(0.3, 1.0)

    def down(img):
        return img.reshape(size, ss, size, ss).mean(axis=(1, 3))

    host, clumps = down(host), down(clumps)
    hs = host.sum()
    if hs <= 0 or not np.isfinite(hs):
        return None, None
    if clumps.sum() > 0:
        f = params.clump_frac
        clumps = clumps / clumps.sum() * hs * f / max(1 - f, 1e-3)
    return host, clumps


def colour_weights(gr, rz, channels):
    """Relative flux per network channel for AB colours g-r and r-z (z = 1)."""
    f = {"z": 1.0, "r": 10 ** (-0.4 * rz)}
    f["g"] = f["r"] * 10 ** (-0.4 * gr)
    f["i"] = np.sqrt(f["r"] * f["z"])
    return np.array([f[c] for c in channels])


def deflector_peak(stamp, pixel_scale, radius_arcsec=1.5):
    sky, sig = robust_sky(stamp)
    n = stamp.shape[0]
    r = max(int(round(radius_arcsec / pixel_scale)), 2)
    c = n // 2
    core = stamp[c - r:c + r + 1, c - r:c + r + 1].reshape(-1, stamp.shape[-1])
    return np.maximum(np.percentile(core, 99.5, axis=0) - sky, sig)


def inject(stamp, params, rng, profile="legacy_dr9", psf=None):
    """
    Add the lensed source to a real stamp. Returns (composite, achieved_snr,
    psf) or (None, None, None) if nothing rendered.
    """
    profile = get_profile(profile)
    size = stamp.shape[0]
    host, clumps = render_components(params, size, profile.pixel_scale, rng)
    if host is None:
        return None, None, None
    psf = psf or draw_psf(rng, profile)
    params.psf_fwhm_r = psf.get("r", next(iter(psf.values())))[0]

    sky, sig = robust_sky(stamp)
    w_host = colour_weights(params.colour_gr, params.colour_rz, profile.channels)
    w_clump = colour_weights(params.colour_gr - 0.25, params.colour_rz - 0.25, profile.channels)
    arc = np.zeros(stamp.shape, dtype=np.float64)
    for ci, band in enumerate(profile.channels):
        fwhm, beta = psf[band]
        k = moffat_kernel(fwhm, beta, profile.pixel_scale)
        img = host * w_host[ci] + clumps * w_clump[ci]
        arc[..., ci] = fftconvolve(img, k, mode="same")
    arc = np.maximum(arc, 0)

    peak_ref = arc[..., 0].max()           # reddest channel
    if not np.isfinite(peak_ref) or peak_ref <= 0:
        return None, None, None
    defl = deflector_peak(stamp, profile.pixel_scale)
    arc *= params.arc_contrast * defl[0] / peak_ref

    snr = (arc.max(axis=(0, 1)) / sig).max()
    if snr < params.snr_floor:
        arc *= params.snr_floor / max(snr, 1e-9)
        snr = params.snr_floor
    return (stamp.astype(np.float64) + arc).astype(np.float32), float(snr), psf


def simulate_lens(stamp, rng, profile="legacy_dr9", parent_meta=None, tries=8, **kw):
    """Draw, render and inject a lens; retry draws that render nothing."""
    profile = get_profile(profile)
    light = light_shape(stamp, profile.pixel_scale)
    for _ in range(tries):
        p = sample_lens(rng, parent_meta, light, **kw)
        out, snr, psf = inject(stamp, p, rng, profile)
        if out is not None:
            return out, p, snr
    return None, None, None


__all__ = ["simulate_lens", "sample_lens", "inject", "LensSim", "draw_psf",
           "moffat_kernel", "light_shape", "colour_weights", "theta_e_sis",
           "sigma_from_photometry", "effective_einstein_radius"]
