"""
Physically-motivated strong-lens simulation.

This replaces ``simulate_lenses.py``, which drew a white PIL arc of radius
18-45 px on a 256 px stamp. At the SDSS pixel scale that is an Einstein radius
of 7-18 arcsec -- a factor 6-15 larger than any galaxy-scale lens, and larger
than most galaxy *clusters*. A network trained on those learns "find the big
white circle", which is not the detection problem.

Here we instead ray-trace a Sersic source through a Singular Isothermal
Ellipsoid (SIE) plus external shear, at the Einstein radii actually measured
for the SLACS lenses, convolve with the SDSS PSF, and add the result to a real
SDSS cutout of a real galaxy. The arc morphology, size, thickness, parity and
orientation therefore all come out of the lens equation rather than out of
``ImageDraw.arc``.

Flux is added in linear surface brightness (nanomaggies), which is the space in
which addition is physically meaningful and which has no upper ceiling to clip
injected arcs against. An earlier version worked on 8-bit JPEG stamps, where
the service's own asinh stretch had already compressed the faint end to the
point that a realistic arc was a sub-sigma feature -- see ``src/dataset/stamps``
and ``docs/REVIEW`` finding F2.

References
----------
Kormann, Schneider & Bartelmann (1994), A&A 284, 285 -- SIE deflection.
Keeton (2001), astro-ph/0102341 -- softened isothermal ellipsoid conventions.
Bolton et al. (2008), ApJ 682, 964 -- SLACS lens parameters.
Ciotti & Bertin (1999), A&A 352, 447 -- Sersic b_n approximation.
"""

from dataclasses import dataclass, asdict

import numpy as np
from scipy.ndimage import gaussian_filter

from src.config import (
    PIXEL_SCALE,
    PSF_FWHM_ARCSEC,
    CUTOUT_SIZE,
    THETA_E_MEDIAN,
    THETA_E_LOGSIGMA,
    THETA_E_MIN,
    THETA_E_MAX,
    LENS_Q_MEAN,
    LENS_Q_STD,
    LENS_Q_MIN,
    LENS_Q_MAX,
    SAMPLING,
)

# Ray-tracing is done on a grid this many times finer than the output pixels,
# then block-averaged. Without it the thin arcs alias badly: a 1 px-wide arc
# sampled at 1 px lands on or between pixel centres almost at random.
SUPERSAMPLE = 3

# Core radius used to regularise the deflection at the exact lens centre.
#
# Was 0.01", chosen as ~1/40 of a pixel on the grounds that it changes nothing
# observable. That is true of the IMAGE but not of the MASS: softening shrinks
# the tangential critical curve by a factor (1 - core*q), which biases the
# enclosed-mass label by about +2% at q=1 falling to +1% at q=0.5. A residual
# that varies with q is exactly the signal this investigation measures, so it
# cannot be left in. At 1e-4" (1/2600 of a pixel) the bias is under 0.03% and
# the profile is still regular at the centre.
CORE_RADIUS = 1e-4


@dataclass
class LensParams:
    """Everything needed to reproduce one simulated system."""

    theta_e: float        # Einstein radius, arcsec
    lens_q: float         # lens axis ratio
    lens_pa: float        # lens major-axis position angle, radians
    shear_g1: float       # external shear, Cartesian components
    shear_g2: float
    src_x: float          # source position in the source plane, arcsec
    src_y: float
    src_re: float         # source effective radius, arcsec
    src_n: float          # source Sersic index
    src_q: float          # source axis ratio
    src_pa: float         # source position angle, radians
    arc_contrast: float   # arc peak / deflector peak surface brightness
    peak_snr: float       # detectability floor, in units of the stamp sky sigma
    colour_r: float       # RGB weights applied to the mono arc image
    colour_g: float
    colour_b: float

    def to_dict(self):
        return asdict(self)


def _sersic_bn(n):
    """Ciotti & Bertin (1999) asymptotic expansion, accurate to <0.1% for n>0.36."""
    return 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n * n)


def sie_deflection(x, y, theta_e, q, core=CORE_RADIUS):
    """
    Deflection angle of a softened isothermal ellipsoid, in the lens frame.

    The major axis is along +x and ``q`` is the minor/major axis ratio. Inputs
    and outputs are in arcsec.

    ``theta_e`` is the SEMI-MINOR axis of the tangential critical curve. This
    was measured, not assumed: solving det A = 0 for this deflection gives a
    critical curve whose semi-minor axis equals ``theta_e`` at every q, while
    its semi-major axis grows as theta_e/q. See ``effective_einstein_radius``
    for why that matters when converting to a mass.

    q = 1 is handled by an explicit limit rather than by clamping. The previous
    version clipped q to <= 0.98, which silently turned a requested circular
    lens into a slightly elliptical one and made a true zero-ellipticity
    control condition impossible.
    """
    q = float(np.clip(q, 0.2, 1.0))
    psi = np.sqrt(q * q * (core * core + x * x) + y * y)

    if q > 1.0 - 1e-9:
        # Circular limit: (theta_e/qp)*arctan(qp*u) -> theta_e*u as qp -> 0,
        # and likewise for arctanh. This is the softened SIS.
        return theta_e * x / (psi + core), theta_e * y / (psi + core)

    qp = np.sqrt(1.0 - q * q)

    # Both arguments are bounded: |qp*x/(psi+core)| is finite everywhere, and
    # |qp*y/(psi+q^2*core)| < qp < 1 because psi >= |y|, so arctanh is safe.
    ax = (theta_e / qp) * np.arctan(qp * x / (psi + core))
    ay = (theta_e / qp) * np.arctanh(np.clip(qp * y / (psi + q * q * core), -0.999999, 0.999999))

    return ax, ay


def effective_einstein_radius(theta_e, q):
    """
    Area-equivalent Einstein radius: the radius of the circle enclosing the
    same area as the tangential critical curve.

    For this profile that is exactly

        theta_eff = theta_e / sqrt(q)

    verified numerically against the solved critical curve to better than
    1e-6 for q in [0.3, 0.95].

    WHY THIS EXISTS. The enclosed-mass formula M = (c^2/4G)(D_l D_s/D_ls)
    theta^2 assumes the mass sits inside a circle of radius theta. For an
    elliptical lens the critical curve is an oval, so the formula is only
    correct for the radius of the equal-area circle. Feeding ``theta_e`` --
    the semi-minor axis -- into it instead underestimates the enclosed mass by
    a factor of q: about -8% at q = 0.9 and -49% at q = 0.5.

    That error grows monotonically with ellipticity and is present with a
    perfect measurement and no noise, so it would otherwise masquerade as the
    physical result this investigation is trying to measure. Always convert
    before computing a mass.
    """
    return np.asarray(theta_e, dtype=float) / np.sqrt(np.clip(q, 1e-6, None))


def sersic_surface_brightness(x, y, x0, y0, re, n, q, pa):
    """Elliptical Sersic profile evaluated at source-plane coordinates (x, y)."""
    dx = x - x0
    dy = y - y0

    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    xr = dx * cos_pa + dy * sin_pa
    yr = -dx * sin_pa + dy * cos_pa

    r = np.sqrt(xr * xr + (yr / q) ** 2)
    bn = _sersic_bn(n)

    # Clip the exponent rather than the radius: for n<1 the profile falls off
    # fast enough that exp() underflows to 0 anyway, and this avoids warnings.
    expo = -bn * ((np.maximum(r, 1e-6) / re) ** (1.0 / n) - 1.0)
    return np.exp(np.clip(expo, -60.0, 60.0))


def render_lensed_source(params, size=CUTOUT_SIZE, pixel_scale=PIXEL_SCALE,
                         psf_fwhm=PSF_FWHM_ARCSEC, supersample=SUPERSAMPLE):
    """
    Ray-trace ``params``' source through its lens and return a PSF-convolved
    mono image normalised to a peak of 1.0.

    Returns None if the configuration produced no visible flux (e.g. the source
    fell far outside the caustic and off the stamp).
    """
    n_fine = size * supersample
    fine_scale = pixel_scale / supersample

    # Image-plane coordinate grid, arcsec, centred on the lens.
    half = (n_fine - 1) / 2.0
    idx = (np.arange(n_fine) - half) * fine_scale
    theta_x, theta_y = np.meshgrid(idx, idx)

    # Rotate into the lens frame, deflect, rotate back.
    cos_pa, sin_pa = np.cos(params.lens_pa), np.sin(params.lens_pa)
    xl = theta_x * cos_pa + theta_y * sin_pa
    yl = -theta_x * sin_pa + theta_y * cos_pa

    axl, ayl = sie_deflection(xl, yl, params.theta_e, params.lens_q)

    alpha_x = axl * cos_pa - ayl * sin_pa
    alpha_y = axl * sin_pa + ayl * cos_pa

    # External shear from the wider environment (groups, line-of-sight
    # structure). Real lenses essentially always need it; it is what turns
    # symmetric rings into the asymmetric arcs that dominate real samples.
    alpha_x = alpha_x + params.shear_g1 * theta_x + params.shear_g2 * theta_y
    alpha_y = alpha_y + params.shear_g2 * theta_x - params.shear_g1 * theta_y

    # Lens equation: beta = theta - alpha(theta).
    beta_x = theta_x - alpha_x
    beta_y = theta_y - alpha_y

    fine = sersic_surface_brightness(
        beta_x, beta_y,
        params.src_x, params.src_y,
        params.src_re, params.src_n, params.src_q, params.src_pa,
    )

    # Block-average back to native pixels (surface brightness is conserved by
    # lensing, so averaging is the correct downsampling operation here).
    image = fine.reshape(size, supersample, size, supersample).mean(axis=(1, 3))

    # PSF: SDSS seeing turns the sharp caustic structure into the fuzzy blobs
    # that a real search actually has to work with.
    sigma_px = psf_fwhm / 2.3548 / pixel_scale
    image = gaussian_filter(image, sigma_px, mode="constant")

    peak = image.max()
    if not np.isfinite(peak) or peak <= 0:
        return None

    return image / peak


def sample_lens_params(rng, theta_e=None, lens_q=None, shear=None,
                       src_offset_frac=None, src_offset_angle=None, lens_pa=None):
    """
    Draw one system from the SLACS-calibrated parameter distributions.

    Any of ``theta_e``, ``lens_q``, ``shear``, ``src_offset_frac``,
    ``src_offset_angle`` and ``lens_pa`` may be forced. Passing None leaves
    that quantity randomised, which is what training wants.

    A CONTROLLED experiment must force everything except the one independent
    variable. Randomising external shear in particular is not harmless: it
    moves the enclosed mass by -1.8% to +2.8% at a typical draw and by up to
    +/-7% at 2 sigma, and the size of that shift grows as q falls, so left
    free it adds a q-dependent perturbation to the very quantity being
    measured. Pass shear=0.0 for the controlled run.
    """
    # See config.SAMPLING for why there are two modes. "uniform" gives even
    # coverage of theta_E and q so that performance can be measured *as a
    # function of* them; "survey" reproduces the observed SLACS population.
    if theta_e is None:
        if SAMPLING == "uniform":
            theta_e = float(rng.uniform(THETA_E_MIN, THETA_E_MAX))
        else:
            theta_e = float(np.clip(
                np.exp(rng.normal(np.log(THETA_E_MEDIAN), THETA_E_LOGSIGMA)),
                THETA_E_MIN, THETA_E_MAX))

    if lens_q is None:
        if SAMPLING == "uniform":
            lens_q = float(rng.uniform(LENS_Q_MIN, LENS_Q_MAX))
        else:
            lens_q = float(np.clip(
                rng.normal(LENS_Q_MEAN, LENS_Q_STD), LENS_Q_MIN, LENS_Q_MAX))

    # External shear: |gamma| ~ 0.05 is typical for SLACS-like fields.
    shear_mag = float(abs(rng.normal(0.0, 0.045))) if shear is None else float(shear)
    shear_ang = float(rng.uniform(0, np.pi))

    # Source offset relative to the Einstein radius sets the configuration:
    #   ~0      -> complete Einstein ring
    #   0.2-0.6 -> arc plus counter-image (the commonest real morphology)
    #   >0.8    -> single weakly distorted image, often undetectable
    offset_frac = (float(rng.uniform(0.0, 0.85)) if src_offset_frac is None
                   else float(src_offset_frac))
    offset_ang = (float(rng.uniform(0, 2 * np.pi)) if src_offset_angle is None
                  else float(src_offset_angle))
    offset = offset_frac * theta_e

    # Background sources are small, star-forming, disc-like: n near 1.
    src_re = float(rng.uniform(0.10, 0.45))
    src_n = float(np.clip(rng.normal(1.0, 0.25), 0.5, 2.0))

    # Arc peak surface brightness as a fraction of the deflector's peak.
    # Real lensed arcs are a small fraction of their deflector -- a few percent
    # to a few tens of percent. Log-uniform so obvious and marginal systems
    # appear in roughly equal numbers per decade; the faint tail is what stops
    # the network from only ever learning high-contrast examples.
    arc_contrast = float(10 ** rng.uniform(np.log10(0.05), np.log10(0.60)))

    # Floor in units of sky noise, applied when the deflector is so faint that
    # a physically-scaled arc would sit entirely under the noise. Without it
    # those examples are labelled positive while carrying no signal at all,
    # which is just label noise.
    peak_snr = float(10 ** rng.uniform(np.log10(1.5), np.log10(6.0)))

    # SDSS JPEGs map (i, r, g) to (R, G, B). A z~0.6 star-forming source is
    # blue, so the g channel dominates -- one of the few colour cues that
    # genuinely separates lensed arcs from red tidal features.
    blueness = float(rng.uniform(0.0, 1.0))
    colour_r = 0.35 + 0.5 * (1.0 - blueness)
    colour_g = 0.70 + 0.2 * (1.0 - blueness)
    colour_b = 1.0

    return LensParams(
        theta_e=theta_e,
        lens_q=lens_q,
        lens_pa=(float(rng.uniform(0, np.pi)) if lens_pa is None else float(lens_pa)),
        shear_g1=shear_mag * np.cos(2 * shear_ang),
        shear_g2=shear_mag * np.sin(2 * shear_ang),
        src_x=offset * np.cos(offset_ang),
        src_y=offset * np.sin(offset_ang),
        src_re=src_re,
        src_n=src_n,
        src_q=float(rng.uniform(0.4, 1.0)),
        src_pa=float(rng.uniform(0, np.pi)),
        arc_contrast=arc_contrast,
        peak_snr=peak_snr,
        colour_r=colour_r,
        colour_g=colour_g,
        colour_b=colour_b,
    )


def sky_sigma(stamp):
    """
    Robust per-channel sky noise of an HxWx3 uint8/float stamp.

    Uses the MAD rather than the standard deviation so that the galaxy itself
    and any neighbours do not inflate the estimate.
    """
    flat = stamp.reshape(-1, stamp.shape[-1]).astype(np.float64)
    med = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - med), axis=0)
    sigma = 1.4826 * mad
    # Guard against a degenerate all-constant channel without imposing an
    # absolute floor: stamps are in nanomaggies now, where real sky noise is
    # ~0.003, so a fixed floor tuned for 8-bit DN would swamp the signal.
    fallback = np.maximum(np.max(sigma), 1e-6)
    return np.where(sigma > 0, sigma, fallback)


def deflector_peak(stamp, radius_arcsec=1.5):
    """
    Peak brightness of the central galaxy above sky, per channel.

    The arc has to be scaled against *this*, not against the sky noise. In a
    real lens the arc is a small fraction of the deflector's surface
    brightness; scaling to the sky instead produced arcs several times brighter
    than the galaxy they were supposedly lensed by, which is not a lens, and a
    network trained on them learns a feature that does not exist on the sky.
    """
    n = stamp.shape[0]
    r = max(int(round(radius_arcsec / PIXEL_SCALE)), 2)
    c = n // 2
    core = stamp[max(c - r, 0):c + r + 1, max(c - r, 0):c + r + 1]

    sky = np.median(stamp.reshape(-1, stamp.shape[-1]).astype(np.float64), axis=0)

    # 99.5th percentile rather than the maximum: a single hot pixel or cosmic
    # ray otherwise sets the scale for the whole injected arc. One stamp in an
    # earlier build had a saturated star at centre and produced a simulated
    # "arc" at 10^5 times the sky noise.
    flat = core.reshape(-1, stamp.shape[-1]).astype(np.float64)
    peak = np.percentile(flat, 99.5, axis=0) - sky
    return np.maximum(peak, sky_sigma(stamp))


def inject_lens(stamp, params, rng=None):
    """
    Add a simulated lensed source to a real sky stamp.

    ``stamp`` is HxWx3 uint8. Returns (composite_uint8, achieved_peak_snr) or
    (None, None) if the configuration rendered to nothing.

    Brightness is set by ``params.arc_contrast`` -- the arc's peak surface
    brightness as a fraction of the deflector's -- and then floored at a
    minimum significance above the sky so that the faintest examples are still
    nominally detectable rather than pure label noise.
    """
    size = stamp.shape[0]
    mono = render_lensed_source(params, size=size)
    if mono is None:
        return None, None

    sigma = sky_sigma(stamp)
    galaxy_peak = deflector_peak(stamp)
    colour = np.array([params.colour_r, params.colour_g, params.colour_b])

    # Physical scaling: a fraction of the deflector's peak surface brightness.
    from_galaxy = params.arc_contrast * galaxy_peak.max() * colour
    # Detectability floor, so a faint deflector does not produce an arc buried
    # entirely under the noise.
    from_sky = params.peak_snr * sigma * colour

    amplitude = np.maximum(from_galaxy, from_sky)

    arc = mono[:, :, None] * amplitude[None, None, :]

    base = stamp.astype(np.float64)
    composite = base + arc

    # In linear flux there is no upper ceiling to clip against, so the arc is
    # delivered at the contrast that was asked for. (Against 8-bit stamps the
    # 255 ceiling ate into injected flux wherever the deflector was already
    # bright, so the delivered contrast fell well below the requested one.)
    delivered = (composite - base).max(axis=(0, 1)) / sigma
    achieved = float(delivered.max())

    return composite.astype(np.float32), achieved


def simulate(stamp, rng, theta_e=None, lens_q=None, **overrides):
    """
    Convenience wrapper: draw parameters, inject, retry a few times if the
    draw produced nothing renderable.

    Returns (composite_uint8, LensParams, achieved_snr) or (None, None, None).
    """
    for _ in range(8):
        params = sample_lens_params(rng, theta_e=theta_e, lens_q=lens_q, **overrides)
        composite, achieved = inject_lens(stamp, params, rng=rng)
        if composite is not None:
            return composite, params, achieved
    return None, None, None


# ----------------------------------------------------------------------------
# Hard negatives
# ----------------------------------------------------------------------------

def inject_companion(stamp, rng):
    """
    Add an *unlensed* blue companion: same colour, same brightness, same PSF,
    same position offsets as a simulated arc -- but no lensing.

    This is the negative class the project never had. At Legacy resolution a
    1" Einstein ring is comparable in size to the seeing disc, so a real lens
    often presents as "blue flux beside a red galaxy". So does a projected
    blue companion, a star-forming knot, or a minor merger, and those outnumber
    lenses by orders of magnitude.

    Without these in the training set, the lowest-loss solution available to
    the network is "detect blue flux near an early-type galaxy", which scores
    beautifully against blank-sky negatives and then produces a false-positive
    list thousands of entries long on real survey data. Forcing the negatives
    to match the positives on colour and brightness leaves lensing *morphology*
    -- tangential elongation, curvature centred on the deflector, a counter-
    image on the far side -- as the only usable signal.

    Returns (composite_uint8, achieved_peak_snr) or (None, None).
    """
    size = stamp.shape[0]
    n_blobs = int(rng.integers(1, 3))

    half = (size - 1) / 2.0
    idx = (np.arange(size) - half) * PIXEL_SCALE
    gx, gy = np.meshgrid(idx, idx)

    mono = np.zeros((size, size), dtype=np.float64)
    for _ in range(n_blobs):
        # Same radial range a lensed image would occupy, so distance from the
        # deflector carries no information either.
        radius = float(rng.uniform(0.5, 3.0))
        angle = float(rng.uniform(0, 2 * np.pi))
        mono += sersic_surface_brightness(
            gx, gy,
            radius * np.cos(angle), radius * np.sin(angle),
            re=float(rng.uniform(0.15, 0.8)),
            n=float(np.clip(rng.normal(1.0, 0.3), 0.5, 2.5)),
            q=float(rng.uniform(0.35, 1.0)),
            pa=float(rng.uniform(0, np.pi)),
        ) * float(rng.uniform(0.4, 1.0))

    sigma_px = PSF_FWHM_ARCSEC / 2.3548 / PIXEL_SCALE
    mono = gaussian_filter(mono, sigma_px, mode="constant")

    peak = mono.max()
    if not np.isfinite(peak) or peak <= 0:
        return None, None
    mono = mono / peak

    blueness = float(rng.uniform(0.0, 1.0))
    colour = np.array([0.35 + 0.5 * (1.0 - blueness),
                       0.70 + 0.2 * (1.0 - blueness),
                       1.0])

    # Identical brightness scaling to inject_lens, so the two classes are
    # matched on contrast and only differ in morphology.
    contrast = float(10 ** rng.uniform(np.log10(0.05), np.log10(0.60)))
    floor_snr = float(10 ** rng.uniform(np.log10(1.5), np.log10(6.0)))

    sigma = sky_sigma(stamp)
    amplitude = np.maximum(contrast * deflector_peak(stamp).max() * colour,
                           floor_snr * sigma * colour)
    blob = mono[:, :, None] * amplitude[None, None, :]

    base = stamp.astype(np.float64)
    composite = base + blob
    achieved = float(((composite - base).max(axis=(0, 1)) / sigma).max())

    return composite.astype(np.float32), achieved
