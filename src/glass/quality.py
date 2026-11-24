"""
Stamp quality control, including image-artefact detection.

v1 had three gates (a central source at >= 8 sigma, <= 20% dead pixels, finite
values) and an upper significance cut applied to the galaxy sample only. The
draft paper found the consequence (section 7.5.2): SLACS J0808+4706 ranked 8th
in a catalogue run, and its stamp contains a saturated bleed region beside the
deflector -- bright, elongated, blue-ish flux next to a galaxy, which is what
the network is trained to look for.

The signature of that artefact is unambiguous once measured. Hundreds of
pixels sit at almost exactly the same extreme value (~2066 sigma in g, a
saturation plateau with staircase edges) and the feature is bright in g and r
but weak in z. No astrophysical source does that, so it can be detected
without any learning:

* ``plateau_px``   pixels above 200 sigma whose value falls in the single most
                   populated 0.5% wide bin of their band -- saturated cores and
                   bleed trails are flat-topped, real light is not;
* ``hot_area_px``  pixels above 500 sigma further than 2" from centre -- a
                   bright star or its halo inside the field;
* ``colour_anomaly_px`` pixels > 30 sigma in exactly one band and < 3 sigma in
                   all others -- single-band artefacts, satellite trails;
* ``dead_fraction`` exactly-zero pixels (uncovered sky in Legacy coadds).

Stamps are flagged, not discarded: the predictor reports the flags beside the
score and the ranked catalogue can demote or exclude flagged rows. Discarding
silently would make a real lens beside a bright star disappear without trace.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

# Thresholds were set by measuring every stamp on disk (galaxies, Huang,
# SLACS, CASTLES) so that ordinary deflectors are not flagged; see
# docs/GLASS_V2.md section "Artefact flags" for the measured distributions.
PLATEAU_SIGMA = 200.0
PLATEAU_MIN_PX = 12
HOT_SIGMA = 500.0
HOT_MIN_PX = 40
HOT_EXCLUDE_ARCSEC = 2.0
ANOMALY_MIN_PX = 25


def robust_sky(stamp):
    """Per-channel sky level and MAD noise, with no absolute floor."""
    flat = np.asarray(stamp, dtype=np.float64).reshape(-1, stamp.shape[-1])
    sky = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - sky), axis=0)
    sigma = 1.4826 * mad
    fallback = max(float(np.max(sigma)), 1e-9)
    return sky, np.where(sigma > 0, sigma, fallback)


def significance_map(stamp):
    sky, sigma = robust_sky(stamp)
    return (np.asarray(stamp, dtype=np.float64) - sky) / sigma


def central_significance(stamp, pixel_scale, radius_arcsec=2.0):
    """Peak smoothed significance of the central source (band-averaged)."""
    z = significance_map(stamp).mean(axis=-1)
    sm = gaussian_filter(z, 1.0)
    n = z.shape[0]
    r = max(int(round(radius_arcsec / pixel_scale)), 1)
    c = n // 2
    return float(sm[max(c - r, 0):c + r + 1, max(c - r, 0):c + r + 1].max())


def dead_fraction(stamp):
    return float(np.mean(np.all(np.asarray(stamp) == 0.0, axis=-1)))


def _plateau_px(stamp, z):
    worst = 0
    for b in range(stamp.shape[-1]):
        vals = stamp[..., b][z[..., b] > PLATEAU_SIGMA]
        if vals.size < PLATEAU_MIN_PX:
            continue
        top = np.log(np.maximum(vals, 1e-12))
        # 0.5% wide bins in value.
        counts, _ = np.histogram(top, bins=np.arange(top.min(), top.max() + 0.01, 0.005))
        worst = max(worst, int(counts.max()) if counts.size else 0)
    return worst


def artefact_flags(stamp, pixel_scale):
    """
    Measure artefact indicators. Returns a dict of numbers plus ``artefact``
    (bool) and ``artefact_reason`` (short text, empty if clean).
    """
    stamp = np.asarray(stamp, dtype=np.float64)
    z = significance_map(stamp)
    n = stamp.shape[0]
    yy, xx = np.indices(stamp.shape[:2])
    r = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * pixel_scale

    plateau = _plateau_px(stamp, z)
    hot = int(((z.max(-1) > HOT_SIGMA) & (r > HOT_EXCLUDE_ARCSEC)).sum())
    anomaly = int((((z > 30).sum(-1) == 1) & ((z < 3).sum(-1) == stamp.shape[-1] - 1)).sum())
    dead = dead_fraction(stamp)

    reasons = []
    if plateau >= PLATEAU_MIN_PX:
        reasons.append("saturation")
    if hot >= HOT_MIN_PX:
        reasons.append("bright_star")
    if anomaly >= ANOMALY_MIN_PX:
        reasons.append("single_band_artefact")
    if dead > 0.02:
        reasons.append("missing_data")
    return {
        "plateau_px": plateau,
        "hot_area_px": hot,
        "colour_anomaly_px": anomaly,
        "dead_fraction": round(dead, 4),
        "artefact": bool(reasons),
        "artefact_reason": "+".join(reasons),
    }


def assess(stamp, pixel_scale, min_significance=5.0, max_dead_fraction=0.2):
    """
    Full QC record for one stamp: usable or not, why, and artefact flags.

    ``usable`` is the hard gate (finite, covered, something detected at the
    centre). Artefacts never make a stamp unusable -- they are reported.
    """
    stamp = np.asarray(stamp)
    rec = {"finite": bool(np.isfinite(stamp).all())}
    if not rec["finite"]:
        return {**rec, "usable": False, "reject_reason": "non_finite",
                "central_sigma": float("nan"), "artefact": True,
                "artefact_reason": "non_finite"}
    rec["central_sigma"] = round(central_significance(stamp, pixel_scale), 2)
    rec.update(artefact_flags(stamp, pixel_scale))
    reason = ""
    if rec["dead_fraction"] > max_dead_fraction:
        reason = "not_covered"
    elif rec["central_sigma"] < min_significance:
        reason = "no_central_source"
    rec["usable"] = reason == ""
    rec["reject_reason"] = reason
    return rec


def deflector_descriptors(stamp, pixel_scale, zeropoint=22.5, half=3):
    """
    What the central galaxy looks like, independent of any arc: core
    magnitude in the reddest channel, core colours (first-last and
    first-middle channels, AB) and central significance.

    Used to (a) reweight training negatives so their deflectors match the
    real-lens deflectors -- otherwise "a Huang-like galaxy is here" becomes a
    shortcut -- and (b) build a deflector-only baseline in evaluation that
    measures how much of any real-lens AUC is population, not lensing.
    """
    stamp = np.asarray(stamp, dtype=np.float64)
    sky, _ = robust_sky(stamp)
    c = stamp.shape[0] // 2
    core = (stamp[c - half:c + half + 1, c - half:c + half + 1] - sky).reshape(
        -1, stamp.shape[-1]).sum(0)
    core = np.maximum(core, 1e-6)
    red, mid, blue = core[0], core[len(core) // 2], core[-1]
    return {"core_mag": float(zeropoint - 2.5 * np.log10(red)),
            "core_col_rb": float(-2.5 * np.log10(blue / red)),
            "core_col_rm": float(-2.5 * np.log10(mid / red)),
            "central_sigma": float(central_significance(stamp, pixel_scale))}
