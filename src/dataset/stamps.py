"""
Stamp I/O.

Everything downstream of the downloader works on float32 arrays of shape
(H, W, 3) in linear surface-brightness units (nanomaggies for Legacy FITS),
not 8-bit RGB.

Why this matters enough to justify a format change: in the JPEG cutouts the
service has already applied its own asinh stretch and quantised to 8 bits. Sky
lands around 55 DN with a ~20 DN MAD, so a deflector's peak is only ~7.5 sigma
above sky and a realistically faint arc -- say 10% of the deflector's peak
surface brightness -- works out to 0.75 sigma. It is below the noise before the
network ever sees it, and no architecture recovers that.

The same cutout in FITS gives peak/noise of 50-100. The identical arc is then a
5-10 sigma feature. Measured on SLACS J0946+1006:

    band   sky        noise      peak     peak/noise
    g      +0.00163   0.00349    0.175      50
    r      +0.00416   0.00794    0.801     100
    z      +0.00882   0.01712    1.766     103

Linear units also make the simulation honest: flux is added in the space where
addition is physically meaningful, rather than in a non-invertible stretched
one, and there is no 255 ceiling clipping the bright end of injected arcs.
"""

import os

import numpy as np
from PIL import Image


def save_stamp(path, array):
    """Write an (H, W, 3) float32 stamp."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.save(path, np.asarray(array, dtype=np.float32))


def load_stamp(path):
    """
    Read a stamp as (H, W, 3) float32.

    Accepts .npy (the current format) and image files, so old PNG/JPEG stamps
    can still be scored without being re-downloaded.
    """
    if str(path).endswith(".npy"):
        return np.load(path).astype(np.float32)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def fits_to_stamp(cube):
    """
    Convert a Legacy FITS cube, shape (bands, H, W) in g/r/z order, to an
    (H, W, 3) stamp ordered so that channel 2 is the bluest band.

    Legacy serves grz. Mapping z->R, r->G, g->B keeps the same visual
    convention as the JPEG cutouts (red channel = reddest band), which is also
    the convention the simulator's colour weights assume: a star-forming
    background source is brightest in the last channel.
    """
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3 or cube.shape[0] != 3:
        raise ValueError(f"expected (3, H, W) grz cube, got {cube.shape}")
    g, r, z = cube
    return np.stack([z, r, g], axis=-1)


def is_usable(stamp, max_dead_fraction=0.2):
    """
    Reject stamps that are mostly uncovered sky.

    Legacy returns exact zeros outside its footprint. In FITS that is
    unambiguous -- real sky always carries noise, so an exactly-zero pixel is
    missing data, not a faint one. The JPEG version of this test had to guess.
    """
    if not np.isfinite(stamp).all():
        return False
    dead = float(np.mean(np.all(stamp == 0.0, axis=-1)))
    return dead <= max_dead_fraction
