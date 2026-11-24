"""
GLASSNet: one network that scores a stamp and measures the lens in it.

Heads (all read the same pooled feature vector):

  detect   1 logit                      lens vs not-lens
  theta    mu, log var                  area-equivalent Einstein radius
  q        mu, log var                  mass axis ratio (minor / major)
  ell      e1, e2, log var              mass ellipticity vector  (spin 2)
  shear    g1, g2, log var              external shear vector    (spin 2)
  snr      mu, log var                  log10 peak S/N of the lensed light
  config   4 logits                     ring / arc+counter-image / single
                                        image / lensed point source

Why so many outputs when the task is ranking: (1) they make a candidate
usable -- a reviewer wants to know *what* the network thinks it sees, and the
Einstein radius, ellipticity and configuration are what follow-up planning
needs; (2) auxiliary physical targets are a strong regulariser for the shared
trunk, which has to represent where the lensed light is to predict them;
(3) a predicted arc S/N says how much to trust a low score -- "no lens" and
"too faint to tell" are different answers.

Spin-2 outputs. The ellipticity and shear vectors rotate with the image, so
they cannot simply be averaged over the eight D4 views like a scalar. Under a
90 deg rotation (torch.rot90 / np.rot90 over the image axes) a spin-2 vector
picks up a factor -1; under a horizontal flip (x -> -x) its second component
changes sign. ``predict_tta`` undoes both before averaging; the same rule is
applied to the training targets in ``data.py``. Tests check it numerically.

Architecture: residual stages with anti-aliased downsampling (max-then-blur,
Zhang 2019; ablation C1 in the draft paper gave the only architectural gain)
and squeeze-excitation channel attention (Hu et al. 2018), which lets the
network weight bands -- colour contrast between arc and deflector is
physical information. Global average pooling, no dense hidden layer.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Normalisation ranges for regression targets (network works in [0, 1]-ish).
THETA_RANGE = (0.5, 3.5)       # arcsec, area-equivalent Einstein radius
Q_RANGE = (0.3, 1.0)
SNR_RANGE = (0.5, 3.0)         # log10 peak S/N
ELL_SCALE = 0.5                # |e| = (1-q)/(1+q) <= 0.54 for q >= 0.3
SHEAR_SCALE = 0.2
CONFIG_NAMES = ("ring", "arc", "single", "point")

HEAD_SLICES = {
    "detect": slice(0, 1),
    "theta": slice(1, 3),
    "q": slice(3, 5),
    "ell": slice(5, 8),
    "shear": slice(8, 11),
    "snr": slice(11, 13),
    "config": slice(13, 17),
}
N_OUT = 17


def norm(x, lo_hi):
    lo, hi = lo_hi
    return (x - lo) / (hi - lo)


def denorm(x, lo_hi):
    lo, hi = lo_hi
    return x * (hi - lo) + lo


class BlurPool(nn.Module):
    """Fixed binomial low-pass then stride-2 subsample, per channel."""

    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        k = (k[:, None] * k[None, :])
        k = k / k.sum()
        self.register_buffer("kernel", k[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.kernel, stride=2, groups=self.channels)


class MaxBlurPool(nn.Module):
    """Max-pool with stride 1, then anti-aliased stride-2 subsampling."""

    def __init__(self, channels):
        super().__init__()
        self.blur = BlurPool(channels)

    def forward(self, x):
        # Pad one pixel so the stride-1 max keeps the size, then blur-subsample.
        x = F.max_pool2d(F.pad(x, (0, 1, 0, 1), mode="replicate"), 2, stride=1)
        return self.blur(x)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class ResBlock(nn.Module):
    def __init__(self, cin, cout, se=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout) if se else nn.Identity()
        self.short = (nn.Identity() if cin == cout else
                      nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.se(self.b2(self.c2(y)))
        return F.relu(y + self.short(x), inplace=True)


class GLASSNet(nn.Module):
    def __init__(self, in_channels=3, widths=(32, 64, 128, 192), blocks=(1, 1, 2, 1),
                 dropout=0.25, se=True):
        super().__init__()
        self.config = {"in_channels": in_channels, "widths": list(widths),
                       "blocks": list(blocks), "dropout": dropout, "se": se}
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers = []
        cin = widths[0]
        for w, n in zip(widths, blocks):
            for i in range(n):
                layers.append(ResBlock(cin if i == 0 else w, w, se=se))
            layers.append(MaxBlurPool(w))
            cin = w
        self.trunk = nn.Sequential(*layers)
        self.drop = nn.Dropout2d(dropout)
        self.feature_dim = cin
        self.head = nn.Linear(cin, N_OUT)
        with torch.no_grad():
            self.head.bias.zero_()
            # Start log-variances near a modest uncertainty, not exp(0) = 1 in
            # normalised units, so the NLL does not spend early epochs shrinking them.
            for name in ("theta", "q", "snr"):
                self.head.bias[HEAD_SLICES[name].stop - 1] = -3.0
            for name in ("ell", "shear"):
                self.head.bias[HEAD_SLICES[name].stop - 1] = -3.0

    def features(self, x):
        x = self.trunk(self.stem(x))
        x = self.drop(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        """Raw output tensor (N, 17); see ``split_outputs``."""
        return self.head(self.features(x))

    def forward_with_features(self, x):
        f = self.features(x)
        return self.head(f), f


def split_outputs(out):
    """Raw (N, 17) -> dict of named tensors, log-variances clamped."""
    d = {k: out[:, s] for k, s in HEAD_SLICES.items()}
    for k in ("theta", "q", "snr"):
        d[k] = torch.cat([d[k][:, :1], d[k][:, 1:].clamp(-10.0, 3.0)], 1)
    for k in ("ell", "shear"):
        d[k] = torch.cat([d[k][:, :2], d[k][:, 2:].clamp(-12.0, 3.0)], 1)
    return d


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# D4 test-time augmentation with spin-2 handling
# ---------------------------------------------------------------------------

D4_VIEWS = [(f, k) for f in (False, True) for k in range(4)]


def apply_view(x, flip, k):
    """Same convention as training: horizontal flip of the last axis, then rot90."""
    y = torch.flip(x, dims=[-1]) if flip else x
    return torch.rot90(y, k, dims=[-2, -1]) if k else y


def spin2_to_view(e1, e2, flip, k):
    """Transform a spin-2 vector from the original frame into a view's frame."""
    s = -1.0 if (k % 2) else 1.0
    return e1 * s, e2 * s * (-1.0 if flip else 1.0)


def spin2_from_view(e1, e2, flip, k):
    """Inverse of ``spin2_to_view`` (the operations are self-inverse sign flips)."""
    return spin2_to_view(e1, e2, flip, k)


@torch.no_grad()
def predict_tta(model, x, views=D4_VIEWS, return_features=False):
    """
    Averaged predictions over D4 views, in the original image frame.

    Scalars: mean over views; uncertainty = mean predicted variance
    (aleatoric) + variance of the means across views (epistemic).
    Detection: mean of the logits (not of probabilities), which keeps the
    averaging consistent with temperature calibration applied afterwards.
    Spin-2 vectors: each view's prediction is rotated back first.
    """
    model.eval()
    acc = {k: [] for k in ("logit", "theta", "q", "snr", "e1", "e2", "g1", "g2",
                           "v_theta", "v_q", "v_snr", "v_ell", "v_shear", "config")}
    feats = []
    for flip, k in views:
        out, f = model.forward_with_features(apply_view(x, flip, k))
        d = split_outputs(out)
        acc["logit"].append(d["detect"][:, 0])
        for name in ("theta", "q", "snr"):
            acc[name].append(d[name][:, 0])
            acc["v_" + name].append(torch.exp(d[name][:, 1]))
        e1, e2 = spin2_from_view(d["ell"][:, 0], d["ell"][:, 1], flip, k)
        g1, g2 = spin2_from_view(d["shear"][:, 0], d["shear"][:, 1], flip, k)
        acc["e1"].append(e1)
        acc["e2"].append(e2)
        acc["g1"].append(g1)
        acc["g2"].append(g2)
        acc["v_ell"].append(torch.exp(d["ell"][:, 2]))
        acc["v_shear"].append(torch.exp(d["shear"][:, 2]))
        acc["config"].append(torch.softmax(d["config"], dim=1))
        if return_features:
            feats.append(f)

    st = {k: torch.stack(v) for k, v in acc.items()}
    res = {"logit": st["logit"].mean(0), "logit_view_std": st["logit"].std(0, unbiased=False)}
    for name, rng in (("theta", THETA_RANGE), ("q", Q_RANGE), ("snr", SNR_RANGE)):
        mu = st[name].mean(0)
        var = st["v_" + name].mean(0) + st[name].var(0, unbiased=False)
        res[name] = denorm(mu, rng)
        res[name + "_sigma"] = torch.sqrt(var) * (rng[1] - rng[0])
    for a, b, v, scale in (("e1", "e2", "v_ell", ELL_SCALE), ("g1", "g2", "v_shear", SHEAR_SCALE)):
        m1, m2 = st[a].mean(0), st[b].mean(0)
        var = st[v].mean(0) + 0.5 * (st[a].var(0, unbiased=False) + st[b].var(0, unbiased=False))
        res[a], res[b] = m1 * scale, m2 * scale
        res[a[0] + "_sigma"] = torch.sqrt(var) * scale
    res["config_prob"] = st["config"].mean(0)
    if return_features:
        res["features"] = torch.stack(feats).mean(0)
    return res


def build_model(cfg=None):
    cfg = dict(cfg or {})
    return GLASSNet(**cfg)


if __name__ == "__main__":
    m = GLASSNet()
    print(f"GLASSNet parameters: {count_parameters(m):,}")
    x = torch.randn(4, 3, 64, 64)
    print({k: tuple(v.shape) for k, v in split_outputs(m(x)).items()})
