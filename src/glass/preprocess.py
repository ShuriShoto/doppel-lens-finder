"""
Stretch, crops and augmentation for GLASS v2.

The stretch is v1's idea -- per stamp, per band, in units of that band's own
sky noise, then asinh-compressed -- with the defect the draft paper found
removed. v1 divided by max(1.4826 MAD, 0.5). The 0.5 dates from 8-bit JPEG
stamps; in nanomaggies the real sky noise is 0.003-0.03, so the floor won in
every stamp and the divisor was a constant. Absolute flux and raw colour then
reached the network (the paper's brightness and colour probes, section 8.5),
and a realistic arc was squeezed into the bottom 2% of the input range.
Ablation G (floor 1e-6) raised Huang AUC from 0.68 to 0.84. Here there is no
absolute floor at all, only a relative guard for a degenerate constant band.

With the noise measured correctly a bright deflector reaches ~1000 sigma, far
past v1's 60 sigma ceiling, so the ceiling is raised to 300 sigma and the
softening lowered to 2 sigma:

    1 sigma -> 0.08    3 sigma -> 0.21    10 sigma -> 0.41
    100 sigma -> 0.81  1000 sigma -> 1.21 (clipped at 1.6)

The faint range where arcs live keeps most of the dynamic range, and the
deflector core is no longer flattened.

Spin-2 targets (ellipticity, shear) are transformed together with the image
under D4 -- see ``src.glass.model.spin2_to_view``.
"""

import numpy as np
import torch

from src.glass.model import spin2_to_view

SOFTENING = 2.0
MAX_SIGMA = 300.0
CLIP = (-0.3, 1.6)


def stretch(stamp, softening=SOFTENING, max_sigma=MAX_SIGMA, clip=CLIP):
    """(H, W, C) linear flux -> (C, H, W) float32 stretched array."""
    x = np.asarray(stamp, dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])
    sky = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - sky), axis=0)
    sigma = 1.4826 * mad
    # Relative guard only: a band that is exactly constant (missing data)
    # borrows the largest noise among the other bands instead of dividing by 0.
    guard = max(float(sigma.max()), 1e-12)
    sigma = np.where(sigma > 0, sigma, guard).astype(np.float32)
    z = (x - sky) / sigma
    out = np.arcsinh(z / softening) / np.arcsinh(max_sigma / softening)
    out = np.clip(out, clip[0], clip[1])
    return np.ascontiguousarray(out.transpose(2, 0, 1), dtype=np.float32)


def crop(stamp, size, dy=0, dx=0):
    h, w = stamp.shape[:2]
    top = (h - size) // 2 + dy
    left = (w - size) // 2 + dx
    return stamp[top:top + size, left:left + size]


def d4(arr_hwc, flip, k):
    """Same convention as ``model.apply_view``: flip x first, then rot90."""
    out = arr_hwc[:, ::-1] if flip else arr_hwc
    return np.rot90(out, k, axes=(0, 1)) if k else out


def augment(stamp, rng, size, max_shift=4, max_noise=0.04, blur_prob=0.25):
    """
    Training view of a stamp. Returns (tensor, flip, k) so spin-2 targets can
    be transformed to match.

    * crop jitter up to +/-4 px (catalogue positions are not perfectly centred)
    * a random D4 element (lensing has no preferred orientation)
    * occasionally a slight extra blur of the whole stamp (deflector and arc
      together, so the relation between them is kept): robustness to worse
      seeing than the stamp happened to have
    * additive noise after the stretch, below the sky noise, so the network
      cannot memorise one noise realisation (each sim shares its parent's)
    No brightness or colour jitter: those change the significance of the arc,
    which is the quantity the label depends on.
    """
    h = stamp.shape[0]
    m = min(max_shift, (h - size) // 2)
    dy, dx = (int(rng.integers(-m, m + 1)), int(rng.integers(-m, m + 1))) if m > 0 else (0, 0)
    flip, k = bool(rng.random() < 0.5), int(rng.integers(0, 4))
    s = np.asarray(stamp, dtype=np.float32)
    if blur_prob and rng.random() < blur_prob:
        from scipy.ndimage import gaussian_filter
        sig = float(rng.uniform(0.3, 0.9))
        s = np.stack([gaussian_filter(s[..., c], sig) for c in range(s.shape[-1])], -1)
    s = d4(crop(s, size, dy, dx), flip, k)
    x = stretch(s)
    if max_noise > 0:
        x = x + rng.normal(0, rng.uniform(0, max_noise), x.shape).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(x)), flip, k


def transform_targets(targets, flip, k, spin2_pairs=((2, 3), (4, 5))):
    """Apply the D4 element to the spin-2 components of a target vector."""
    t = np.array(targets, dtype=np.float32, copy=True)
    for a, b in spin2_pairs:
        t[a], t[b] = spin2_to_view(t[a], t[b], flip, k)
    return t


def eval_tensor(stamp, size, dy=0, dx=0):
    return torch.from_numpy(stretch(crop(np.asarray(stamp, dtype=np.float32), size, dy, dx)))
