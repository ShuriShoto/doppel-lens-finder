"""
How identifiable is a simulated lens? Image multiplicity and magnification.

Strong lensing is defined by multiple imaging (or, near a caustic, by large
magnification into an arc). Checked on 23 Oct 2026 as a possible cause of
v2.0's companion false positives, and ruled out: even the largest-offset sims
keep a counter-image with ~9% of the flux and ~2.4x magnification, and score
only slightly lower (0.60 vs 0.70). Kept as an analysis tool.

The concern was that the simulator's source offsets, which reach 0.9 theta_E,
would leave only one mildly distorted blob -- at 1.2" seeing the same thing
as an unlensed companion -- so that labelling it "lens" would teach the
network that any blob beside a galaxy is a lens. The measurement above shows
that this does not happen often enough to matter.

``image_stats`` ray-traces the source host (no PSF, no clumps, fine grid) and
returns:

  n_images            separate images above 5% of the brightest image's peak
  second_image_frac   flux of the second-brightest image / total lensed flux
  magnification       total lensed flux / unlensed source flux
  arc_lw              length/width of the brightest image (tangential stretch)

``identifiability`` turns these into a 0-1 weight: 1 for systems with a visible
counter-image or a strongly magnified arc/ring, falling towards a floor for
single, barely magnified images.
"""

import numpy as np
from scipy import ndimage

from src.glass.simulate import _sersic, source_plane

FINE = 4


def image_stats(params, size=48, pixel_scale=0.262):
    """Image multiplicity, flux ratio, magnification and stretch for one LensSim."""
    bx, by = source_plane(params, size, pixel_scale, FINE)
    lensed = _sersic(bx, by, params.src_x, params.src_y, params.src_re, params.src_n,
                     params.src_q, params.src_pa)
    n = size * FINE
    fs = pixel_scale / FINE
    idx = (np.arange(n) - (n - 1) / 2.0) * fs
    tx, ty = np.meshgrid(idx, idx)
    unlensed = _sersic(tx, ty, params.src_x, params.src_y, params.src_re, params.src_n,
                       params.src_q, params.src_pa)
    mu = float(lensed.sum() / max(unlensed.sum(), 1e-12))

    peak = lensed.max()
    if not np.isfinite(peak) or peak <= 0:
        return {"n_images": 0, "second_image_frac": 0.0, "magnification": mu, "arc_lw": 1.0}
    lab, nlab = ndimage.label(lensed > 0.05 * peak)
    if nlab == 0:
        return {"n_images": 0, "second_image_frac": 0.0, "magnification": mu, "arc_lw": 1.0}
    flux = ndimage.sum(lensed, lab, index=np.arange(1, nlab + 1))
    order = np.argsort(flux)[::-1]
    total = float(flux.sum())
    second = float(flux[order[1]] / total) if nlab > 1 else 0.0
    # Count images carrying at least 2% of the lensed flux (ignore specks).
    n_img = int((flux / total >= 0.02).sum())

    # Length/width of the brightest image from its second moments.
    sel = lab == (order[0] + 1)
    w = lensed[sel]
    x, y = tx[sel], ty[sel]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cxx = np.average((x - mx) ** 2, weights=w)
    cyy = np.average((y - my) ** 2, weights=w)
    cxy = np.average((x - mx) * (y - my), weights=w)
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(max(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-12)
    return {"n_images": n_img, "second_image_frac": second, "magnification": mu,
            "arc_lw": float(np.sqrt(l1 / l2))}


def identifiability(stats, floor=0.2):
    """
    0-1 weight for a simulated positive.

    Full weight if a counter-image carries >= 10% of the flux, or the source is
    magnified >= 4x (rings, arcs near the caustic), or the main image is
    stretched >= 3:1. Otherwise it ramps down to ``floor``.
    """
    s2 = stats["second_image_frac"] / 0.10
    m = (stats["magnification"] - 1.5) / (4.0 - 1.5)
    a = (stats["arc_lw"] - 1.5) / (3.0 - 1.5)
    score = float(np.clip(max(s2, m, a), 0.0, 1.0))
    return floor + (1.0 - floor) * score
