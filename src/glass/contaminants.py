"""
Procedural negatives: things that look like lenses but are not.

Real searches are dominated by these (draft paper section 2.5.3): spiral arms,
ring galaxies, mergers and tidal features, blue companions, and image
artefacts. v1's only negative was a parent with one or two unlensed Sersic
blobs. Every generator here adds flux to a *real* stamp, with the same
brightness scaling and per-band PSF as the lens simulator, so that the only
difference left between the classes is whether the light is lensed.

Each generator returns (composite, record) or (None, None).

* companion  -- 1-3 unlensed blobs at lens-like radii (v1's hard negative,
                with realistic colours and seeing)
* spiral     -- two logarithmic spiral arms with knots: curved, blue, but not
                tangential to the centre and with no counter-image
* ring       -- a knotty star-forming ring that is NOT an Einstein ring: off
                centre, or much larger than any galaxy-scale Einstein radius
* tidal      -- shells and a stream in the deflector's own colour: curved,
                concentric, but red and broad -- old stars, not a background
                source
* edgeon     -- a thin edge-on disc beside the deflector
* merger     -- a second *real* galaxy (from another stamp) overlapping the
                first, plus a faint tidal bridge
* artefact   -- a saturated star: flat-topped core, diffraction spikes and a
                bleed trail (the J0808+4706 failure mode)
* pointsource -- an unresolved star or unlensed quasar beside the galaxy, or a
                projected pair of point sources with *different* colours
                (added in v2.1: v2.0 read very blue compact sources as lensed
                quasars; one point source, or two of different colour, cannot
                be a lens because lensing is achromatic)

Companions draw each blob's colour independently half of the time (v2.1). In
a real lens every image of the source has the same colour; unrelated blobs
usually do not, and v2.0 had never been shown the difference.
"""

import numpy as np
from scipy.signal import fftconvolve

from src.glass.quality import robust_sky
from src.glass.simulate import (_sersic, colour_weights, deflector_peak, draw_psf,
                                moffat_kernel)
from src.glass.surveys import get_profile

KINDS = ("companion", "spiral", "ring", "tidal", "edgeon", "merger", "artefact",
         "pointsource")


def _grid(size, pixel_scale):
    idx = (np.arange(size) - (size - 1) / 2.0) * pixel_scale
    return np.meshgrid(idx, idx)


def _convolve_bands(mono, weights, psf, profile):
    out = np.zeros(mono.shape + (len(profile.channels),))
    for ci, band in enumerate(profile.channels):
        fwhm, beta = psf[band]
        out[..., ci] = fftconvolve(mono * weights[ci], moffat_kernel(fwhm, beta, profile.pixel_scale),
                                   mode="same")
    return np.maximum(out, 0)


def _scale_and_add(stamp, light, rng, profile, contrast=None, floor=None):
    """Brightness relative to the deflector, floored in sky-noise units."""
    _, sig = robust_sky(stamp)
    peak = light[..., 0].max()
    if not np.isfinite(peak) or peak <= 0:
        return None, None
    contrast = contrast if contrast is not None else 10 ** rng.uniform(np.log10(0.02),
                                                                      np.log10(0.45))
    floor = floor if floor is not None else 10 ** rng.uniform(np.log10(2.0), np.log10(7.0))
    light = light * contrast * deflector_peak(stamp, profile.pixel_scale)[0] / peak
    snr = (light.max(axis=(0, 1)) / sig).max()
    if snr < floor:
        light *= floor / max(snr, 1e-9)
        snr = floor
    return (stamp.astype(np.float64) + light).astype(np.float32), float(snr)


def _blue_colours(rng):
    # Same prior as the lensed galaxy sources (simulate.source_colour_means), so that a
    # companion cannot be told from an arc by colour.
    from src.glass.simulate import source_colour_means
    gr_mean, rz_mean = source_colour_means()
    return (float(np.clip(rng.normal(gr_mean, 0.35), -0.1, 1.7)),
            float(np.clip(rng.normal(rz_mean, 0.30), -0.1, 1.5)))


def _deflector_colours(stamp, pixel_scale):
    sky, _ = robust_sky(stamp)
    c = stamp.shape[0] // 2
    core = (stamp[c - 3:c + 4, c - 3:c + 4] - sky).reshape(-1, stamp.shape[-1]).sum(0)
    core = np.maximum(core, 1e-9)
    z, r, g = core[0], core[1], core[-1]
    # Clipped to the range real galaxies occupy: a core that is near zero in
    # one band would otherwise give an absurd colour and overflow the flux
    # weights (10^(0.4 * 50)), which corrupted 38 stamps in the first build.
    return (float(np.clip(-2.5 * np.log10(g / r), -0.5, 3.0)),
            float(np.clip(-2.5 * np.log10(r / z), -0.5, 3.0)))


def companion(stamp, rng, profile, psf, **_):
    gx, gy = _grid(stamp.shape[0], profile.pixel_scale)
    n_blobs = int(rng.integers(1, 4))
    own_colours = n_blobs > 1 and rng.random() < 0.5
    gr, rz = _blue_colours(rng)
    light = np.zeros(gx.shape + (len(profile.channels),))
    for _ in range(n_blobs):
        rad, ang = rng.uniform(0.5, 3.2), rng.uniform(0, 2 * np.pi)
        mono = _sersic(gx, gy, rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.12, 0.7),
                       np.clip(rng.normal(1.0, 0.3), 0.5, 2.5), rng.uniform(0.3, 1.0),
                       rng.uniform(0, np.pi)) * rng.uniform(0.3, 1.0)
        if own_colours:
            gr, rz = _blue_colours(rng)
        light += _convolve_bands(mono, colour_weights(gr, rz, profile.channels), psf, profile)
    return _scale_and_add(stamp, light, rng, profile)


def _point(shape, x_arcsec, y_arcsec, pixel_scale):
    """Unit flux at a sub-pixel position, bilinearly shared over 4 pixels."""
    n = shape[0]
    px = x_arcsec / pixel_scale + (n - 1) / 2.0
    py = y_arcsec / pixel_scale + (n - 1) / 2.0
    out = np.zeros(shape)
    i0, j0 = int(np.floor(py)), int(np.floor(px))
    fy, fx = py - i0, px - j0
    for di, wy in ((0, 1 - fy), (1, fy)):
        for dj, wx in ((0, 1 - fx), (1, fx)):
            i, j = i0 + di, j0 + dj
            if 0 <= i < n and 0 <= j < n:
                out[i, j] += wy * wx
    return out


def _star_colours(rng):
    gr = float(rng.uniform(0.3, 1.5))
    return gr, float(np.clip(0.45 * gr + rng.normal(0.0, 0.08), -0.1, 1.0))


def _quasar_colours(rng):
    return (float(np.clip(rng.normal(0.20, 0.20), -0.3, 0.8)),
            float(np.clip(rng.normal(0.30, 0.25), -0.3, 1.0)))


def pointsource(stamp, rng, profile, psf, **_):
    shape = stamp.shape[:2]
    u = rng.random()
    if u < 0.8:
        # One star or one unlensed quasar (same colours as the lensed-quasar sims,
        # so colour alone cannot separate the classes - multiplicity must).
        cols = [_star_colours(rng) if u < 0.4 else _quasar_colours(rng)]
        rad = [rng.uniform(0.6, 4.0)]
    else:
        # A projected pair whose colours differ: lensed images would match.
        c1 = _quasar_colours(rng)
        c2 = _star_colours(rng)
        while abs(c2[0] - c1[0]) < 0.4:
            c2 = _star_colours(rng)
        cols = [c1, c2]
        rad = [rng.uniform(0.6, 3.0), rng.uniform(0.6, 3.0)]
    light = np.zeros(shape + (len(profile.channels),))
    base_ang = rng.uniform(0, 2 * np.pi)
    for k, ((gr, rz), r) in enumerate(zip(cols, rad)):
        ang = base_ang + (np.pi + rng.normal(0, 0.6)) * k
        mono = _point(shape, r * np.cos(ang), r * np.sin(ang), profile.pixel_scale)
        light += _convolve_bands(mono, colour_weights(gr, rz, profile.channels), psf, profile) \
            * (1.0 if k == 0 else rng.uniform(0.3, 1.0))
    return _scale_and_add(stamp, light, rng, profile,
                          contrast=10 ** rng.uniform(np.log10(0.08), np.log10(3.0)))


def spiral(stamp, rng, profile, psf, **_):
    gx, gy = _grid(stamp.shape[0], profile.pixel_scale)
    r = np.hypot(gx, gy)
    phi = np.arctan2(gy, gx)
    pitch = np.radians(rng.uniform(12, 30))
    b = np.tan(pitch)
    r0 = rng.uniform(0.6, 1.5)
    rot = rng.uniform(0, 2 * np.pi)
    width = rng.uniform(0.18, 0.4)
    mono = np.zeros_like(gx)
    for arm in range(2):
        # Distance to the arm r = r0 exp(b (phi - phase)), over a few windings.
        best = np.full(gx.shape, np.inf)
        for wind in range(-1, 3):
            ang = (phi - rot - arm * np.pi) + 2 * np.pi * wind
            ra = r0 * np.exp(b * ang)
            valid = (ang > 0) & (ang < rng.uniform(2.5, 4.5))
            best = np.where(valid, np.minimum(best, np.abs(r - ra)), best)
        mono += np.exp(-0.5 * (best / width) ** 2) * np.exp(-r / rng.uniform(2.0, 4.0))
    for _ in range(int(rng.integers(3, 9))):
        rr, aa = rng.uniform(1.0, 4.0), rng.uniform(0, 2 * np.pi)
        mono += 0.6 * np.exp(-0.5 * ((gx - rr * np.cos(aa)) ** 2 + (gy - rr * np.sin(aa)) ** 2) / 0.06 ** 2)
    if rng.random() < 0.5:   # tilt the disc
        q, pa = rng.uniform(0.45, 1.0), rng.uniform(0, np.pi)
        c, s = np.cos(pa), np.sin(pa)
        xr, yr = gx * c + gy * s, (-gx * s + gy * c) / q
        from scipy.ndimage import map_coordinates
        n = gx.shape[0]
        coords = np.array([(yr * c + xr * s) / profile.pixel_scale + (n - 1) / 2,
                           (xr * c - yr * s) / profile.pixel_scale + (n - 1) / 2])
        mono = map_coordinates(mono, coords, order=1, mode="constant")
    gr, rz = _blue_colours(rng)
    return _scale_and_add(stamp, _convolve_bands(mono, colour_weights(gr, rz, profile.channels),
                                                 psf, profile), rng, profile)


def ring(stamp, rng, profile, psf, **_):
    gx, gy = _grid(stamp.shape[0], profile.pixel_scale)
    if rng.random() < 0.5:
        # Centred rings only well beyond the largest simulated Einstein radius
        # (3.5"): a centred ring at 3-3.5" could be a real group-scale lens, and
        # labelling it negative would teach the network to reject real systems.
        rad = rng.uniform(4.5, 6.5)
        cx, cy = rng.normal(0, 0.3, 2)
    else:
        rad = rng.uniform(1.2, 3.0)
        off = rng.uniform(0.9, 2.2)                    # centred away from the deflector
        a = rng.uniform(0, 2 * np.pi)
        cx, cy = off * np.cos(a), off * np.sin(a)
    q, pa = rng.uniform(0.5, 1.0), rng.uniform(0, np.pi)
    c, s = np.cos(pa), np.sin(pa)
    dx, dy = gx - cx, gy - cy
    rr = np.hypot(dx * c + dy * s, (-dx * s + dy * c) / q)
    mono = np.exp(-0.5 * ((rr - rad) / rng.uniform(0.15, 0.35)) ** 2)
    ang = np.arctan2(dy, dx)
    knots = 1 + 0.8 * np.cos(int(rng.integers(3, 9)) * ang + rng.uniform(0, 6.3)) ** 4
    mono *= knots
    gr, rz = _blue_colours(rng)
    return _scale_and_add(stamp, _convolve_bands(mono, colour_weights(gr, rz, profile.channels),
                                                 psf, profile), rng, profile)


def tidal(stamp, rng, profile, psf, **_):
    gx, gy = _grid(stamp.shape[0], profile.pixel_scale)
    r = np.hypot(gx, gy)
    phi = np.arctan2(gy, gx)
    mono = np.zeros_like(gx)
    for _ in range(int(rng.integers(1, 4))):            # shells: broad concentric arcs
        rad = rng.uniform(1.5, 5.0)
        centre = rng.uniform(-np.pi, np.pi)
        span = rng.uniform(0.6, 2.0)
        dphi = np.angle(np.exp(1j * (phi - centre)))
        mono += (np.exp(-0.5 * ((r - rad) / rng.uniform(0.35, 0.8)) ** 2)
                 * np.exp(-0.5 * (dphi / span) ** 2) * (r < rad + 0.5))
    if rng.random() < 0.5:                               # a stream
        a = rng.uniform(0, np.pi)
        d = np.abs(gx * np.sin(a) - gy * np.cos(a) - rng.uniform(-1, 1) - 0.08 * (gx ** 2))
        mono += 0.6 * np.exp(-0.5 * (d / 0.4) ** 2) * np.exp(-r / 4.0)
    gr, rz = _deflector_colours(stamp, profile.pixel_scale)
    w = colour_weights(gr + rng.normal(0, 0.1), rz + rng.normal(0, 0.1), profile.channels)
    return _scale_and_add(stamp, _convolve_bands(mono, w, psf, profile), rng, profile,
                          contrast=10 ** rng.uniform(np.log10(0.01), np.log10(0.15)))


def edgeon(stamp, rng, profile, psf, **_):
    gx, gy = _grid(stamp.shape[0], profile.pixel_scale)
    rad, ang = rng.uniform(1.0, 4.0), rng.uniform(0, 2 * np.pi)
    mono = _sersic(gx, gy, rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.6, 1.8), 1.0,
                   rng.uniform(0.08, 0.25), rng.uniform(0, np.pi))
    gr, rz = (float(np.clip(rng.normal(0.9, 0.3), 0.2, 1.8)),
              float(np.clip(rng.normal(0.7, 0.25), 0.1, 1.4)))
    return _scale_and_add(stamp, _convolve_bands(mono, colour_weights(gr, rz, profile.channels),
                                                 psf, profile), rng, profile,
                          contrast=10 ** rng.uniform(np.log10(0.05), np.log10(0.8)))


def merger(stamp, rng, profile, psf, other=None, **_):
    """Overlay a second real galaxy (``other``: another sky-subtracted stamp)."""
    if other is None:
        return None, None
    sky_o, _ = robust_sky(other)
    o = other.astype(np.float64) - sky_o
    n = stamp.shape[0]
    k = int(rng.integers(0, 4))
    o = np.rot90(o, k, axes=(0, 1))
    if rng.random() < 0.5:
        o = o[:, ::-1]
    shift = (rng.uniform(1.0, 3.5) / profile.pixel_scale) * np.array([np.cos(a := rng.uniform(0, 6.3)),
                                                                      np.sin(a)])
    dy, dx = int(round(shift[1])), int(round(shift[0]))
    o = np.roll(np.roll(o, dy, axis=0), dx, axis=1)
    # Taper the shifted copy so its wrapped-around edge does not create a seam.
    yy, xx = np.indices((n, n))
    taper = np.exp(-0.5 * (np.hypot(xx - (n - 1) / 2 - dx, yy - (n - 1) / 2 - dy) / (n / 4)) ** 2)
    o = np.maximum(o, 0) * taper[..., None]
    scale = rng.uniform(0.15, 0.9)
    defl = deflector_peak(stamp, profile.pixel_scale)[0]
    peak_o = max(o[..., 0].max(), 1e-9)
    light = o * (scale * defl / peak_o)
    gx, gy = _grid(n, profile.pixel_scale)
    ux, uy = shift * profile.pixel_scale / max(np.hypot(*shift) * profile.pixel_scale, 1e-6)
    t = gx * ux + gy * uy
    d = np.abs(-gx * uy + gy * ux)
    bridge = np.exp(-0.5 * (d / 0.4) ** 2) * (t > 0) * (t < np.hypot(*shift) * profile.pixel_scale)
    gr, rz = _deflector_colours(stamp, profile.pixel_scale)
    light += _convolve_bands(bridge, colour_weights(gr, rz, profile.channels), psf, profile) \
        * (0.03 * defl / max(bridge.max(), 1e-9))
    _, sig = robust_sky(stamp)
    snr = float((light.max(axis=(0, 1)) / sig).max())
    return (stamp.astype(np.float64) + light).astype(np.float32), snr


def artefact(stamp, rng, profile, psf, **_):
    n = stamp.shape[0]
    _, sig = robust_sky(stamp)
    rad, ang = rng.uniform(2.5, 7.0), rng.uniform(0, 2 * np.pi)
    cx = (n - 1) / 2 + rad / profile.pixel_scale * np.cos(ang)
    cy = (n - 1) / 2 + rad / profile.pixel_scale * np.sin(ang)
    yy, xx = np.indices((n, n))
    r = np.hypot(xx - cx, yy - cy) * profile.pixel_scale
    star = np.zeros(stamp.shape)
    level = rng.uniform(800, 3000)                       # saturation, in sky sigma
    sat_r = rng.uniform(0.6, 1.6)
    for ci, band in enumerate(profile.channels):
        fwhm, beta = psf[band]
        alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
        prof = (1 + (r / alpha) ** 2) ** (-beta)
        amp = level * rng.uniform(0.3, 1.0) * sig[ci] / max(prof[r > sat_r].max(), 1e-9)
        img = np.minimum(prof * amp, level * sig[ci] * (0.6 + 0.4 * (ci != 0)))
        # Diffraction spikes and a bleed column through the core.
        spikes = (np.exp(-0.5 * ((xx - cx) / 0.6) ** 2) + np.exp(-0.5 * ((yy - cy) / 0.6) ** 2)) \
            * np.exp(-r / rng.uniform(1.5, 4.0)) * level * 0.08 * sig[ci]
        bleed = (np.abs(xx - cx) < rng.integers(1, 3)) * (np.abs(yy - cy) < rng.uniform(4, 20)) \
            * level * 0.9 * sig[ci]
        star[..., ci] = img + spikes + bleed * (rng.random() < 0.7)
    out = stamp.astype(np.float64) + star
    return out.astype(np.float32), float((star.max(axis=(0, 1)) / sig).max())


GENERATORS = {"companion": companion, "spiral": spiral, "ring": ring, "tidal": tidal,
              "edgeon": edgeon, "merger": merger, "artefact": artefact,
              "pointsource": pointsource}


def make_negative(stamp, rng, kind, profile="legacy_dr9", other=None):
    profile = get_profile(profile)
    psf = draw_psf(rng, profile)
    out, snr = GENERATORS[kind](stamp, rng, profile, psf, other=other)
    if out is None:
        return None, None
    return out, {"neg_kind": kind, "neg_snr": snr, "psf_fwhm_r": psf.get("r", (np.nan,))[0]}
