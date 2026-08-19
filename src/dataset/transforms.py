"""
Image stretch and augmentation.

The old ``preprocess.py`` was three lines: resize to 100x100 and ToTensor().
Two problems with that.

Stretch. Survey JPEG cutouts are already asinh-compressed at the faint end.
Typical sky is a few DN with a ~1 DN MAD, and a lensed arc sits a handful of DN
above it. Handing raw [0,1] pixels to a network puts the entire signal of
interest inside the bottom few percent of the input range, where it is also
competing with 8-bit quantisation. Re-stretching per stamp in units of the
local sky noise spreads 0-60 sigma across [0,1] instead.

Augmentation. Gravitational lensing has no preferred orientation or handedness,
so the label is exactly invariant under the dihedral group D4 (four rotations
times a reflection). That is a free 8x multiplier on an otherwise small
training set, and it is *correct* rather than merely plausible -- unlike, say,
brightness jitter, which changes the arc-to-noise ratio that the task depends
on. The old pipeline used no augmentation at all.
"""

import numpy as np
import torch

from src.config import IMAGE_SIZE, STRETCH_SOFTENING, STRETCH_MAX_SIGMA


def asinh_stretch(stamp, softening=STRETCH_SOFTENING, max_sigma=STRETCH_MAX_SIGMA):
    """
    Per-channel, per-stamp asinh stretch in units of the local sky noise.

    ``stamp`` is HxWx3 uint8 or float. Returns float32 in roughly [0, 1], with
    a small negative tail where the sky fluctuates below its median.

    Estimating the sky from the stamp itself makes the network insensitive to
    the absolute zero point, which varies between fields, while preserving the
    contrast between the arc and its own local background -- the only quantity
    that actually carries the signal.
    """
    x = np.asarray(stamp, dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])

    sky = np.median(flat, axis=0)
    mad = np.median(np.abs(flat - sky), axis=0)
    sigma = np.maximum(1.4826 * mad, 0.5).astype(np.float32)

    z = (x - sky) / sigma
    out = np.arcsinh(z / softening) / np.arcsinh(max_sigma / softening)

    return np.clip(out, -0.25, 1.25).astype(np.float32)


def to_tensor(stamp):
    """HxWx3 uint8/float -> stretched CxHxW float32 tensor."""
    arr = asinh_stretch(stamp)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def center_crop(stamp, size=IMAGE_SIZE):
    h, w = stamp.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    return stamp[top:top + size, left:left + size]


def random_crop(stamp, size=IMAGE_SIZE, max_shift=4, rng=None):
    """
    Crop with a small random offset.

    Real detections are never perfectly centred -- the astrometry of the
    candidate is only as good as the catalogue position -- so a few pixels of
    jitter is a realistic nuisance the network should be robust to. Bounded at
    a few pixels because a large shift would push the arc out of frame and
    turn a positive into a mislabelled negative.
    """
    rng = np.random.default_rng() if rng is None else rng
    h, w = stamp.shape[:2]

    max_dy = min(max_shift, (h - size) // 2)
    max_dx = min(max_shift, (w - size) // 2)

    top = (h - size) // 2 + int(rng.integers(-max_dy, max_dy + 1)) if max_dy > 0 else (h - size) // 2
    left = (w - size) // 2 + int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else (w - size) // 2

    return stamp[top:top + size, left:left + size]


def random_d4(stamp, rng=None):
    """Apply a uniformly random element of the dihedral group D4."""
    rng = np.random.default_rng() if rng is None else rng
    k = int(rng.integers(0, 4))
    out = np.rot90(stamp, k, axes=(0, 1))
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def augment(stamp, rng=None, max_noise=0.05):
    """
    Training-time augmentation: D4 element, small translation, and a touch of
    extra noise.

    The noise is added *after* the stretch, in stretched units. For scale, the
    stretch maps 1 sigma of sky to ~0.09 and 10 sigma to ~0.52, so the default
    ceiling of 0.05 is at most a fraction of the sky noise -- enough to stop
    the network keying on the exact pixel-level noise realisation of a
    particular stamp, not enough to erase a marginal arc.

    This matters more here than in a typical vision task: each simulated
    positive shares its noise field with the real galaxy it was painted onto,
    and that same galaxy may appear as a negative.
    """
    rng = np.random.default_rng() if rng is None else rng

    out = random_crop(stamp, rng=rng)
    out = random_d4(out, rng=rng)

    tensor = to_tensor(out)
    if max_noise > 0:
        tensor = tensor + torch.randn_like(tensor) * float(rng.uniform(0.0, max_noise))
    return tensor


def prepare_eval(stamp):
    """Deterministic path used for validation, test and inference."""
    return to_tensor(center_crop(stamp))
