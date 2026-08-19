"""
Lens classifier.

What changed from the original three-block network and why:

1. Global average pooling instead of ``Linear(64*12*12, 128)``.
   That one layer held 1.18M of the model's 1.22M parameters -- 97% of the
   capacity sat in a fully connected map from a fixed spatial grid, on a
   training set of a few thousand images. It memorised position, and it made
   the architecture silently dependent on the input size (change 100 px to
   anything else and the layer shape is wrong). GAP removes the parameters,
   removes the size coupling, and makes the classifier translation-tolerant,
   which is what we want for an object that is only approximately centred.

2. Raw logits, not a sigmoid, paired with BCEWithLogitsLoss.
   ``sigmoid`` followed by ``BCELoss`` computes log(sigmoid(x)) in two steps
   and loses precision at the tails, exactly where a rare-object search lives.
   The fused version is the numerically stable form.

3. Two convolutions per resolution with a residual connection.
   Arcs are defined by curvature over ~8-10 px, which needs a larger receptive
   field than one 3x3 per scale provides before the first downsample.

4. Dropout2d on feature maps rather than Dropout on a flattened vector.
   Dropping whole channels regularises a convolutional stack; dropping
   individual activations after GAP mostly just adds gradient noise.

Parameter count is ~0.55M, of which almost all is convolutional.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import IMAGE_SIZE, THETA_E_MIN, THETA_E_MAX


def normalise_theta(theta_arcsec):
    """Einstein radius in arcsec -> [0, 1] over the simulated range."""
    return (theta_arcsec - THETA_E_MIN) / (THETA_E_MAX - THETA_E_MIN)


def denormalise_theta(theta_norm):
    """Inverse of ``normalise_theta``; returns arcsec."""
    return theta_norm * (THETA_E_MAX - THETA_E_MIN) + THETA_E_MIN


def denormalise_scale(sigma_norm):
    """
    Convert an uncertainty from normalised units to arcsec.

    A width, not a position, so only the range factor applies -- no offset.
    """
    return sigma_norm * (THETA_E_MAX - THETA_E_MIN)


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a projection shortcut."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = (nn.Identity() if in_ch == out_ch else
                         nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                       nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class LensCNN(nn.Module):
    """
    Binary lens classifier over CxHxW stretched stamps.

    ``forward`` returns raw logits of shape (N, 1). Use ``predict_proba`` when
    a probability is wanted.
    """

    def __init__(self, in_channels=3, widths=(32, 64, 96, 128), dropout=0.3,
                 predict_theta_e=True):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )

        blocks = []
        in_ch = widths[0]
        for width in widths:
            blocks.append(ResidualBlock(in_ch, width))
            blocks.append(nn.MaxPool2d(2))
            in_ch = width
        self.blocks = nn.Sequential(*blocks)

        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Linear(in_ch, 1)

        # Second head regressing the Einstein radius, sharing the convolutional
        # trunk with the classifier. The two tasks want the same features --
        # both depend on where the arc sits relative to the deflector -- so the
        # shared trunk gets more gradient signal per image than either task
        # would supply alone.
        #
        # Two outputs, not one: a mean and a log-variance. The network predicts
        # its own error bar per object (heteroscedastic regression), trained by
        # Gaussian negative log-likelihood. This matters here because the error
        # is genuinely not constant -- a near-circular bright ring is far more
        # constrained than a highly elliptical faint one -- so a single global
        # RMSE both overstates the uncertainty on the good cases and understates
        # it on the bad. A per-object sigma is also what makes the output
        # usable: a measurement without an error bar is not a measurement.
        self.theta_head = nn.Linear(in_ch, 2) if predict_theta_e else None

    def features(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.drop(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        """Classification logits, shape (N, 1)."""
        return self.head(self.features(x))

    def forward_all(self, x):
        """
        All heads: (logits, theta_mu, theta_logvar), each shape (N, 1).

        ``theta_mu`` is the Einstein radius mapped to [0, 1] over
        [THETA_E_MIN, THETA_E_MAX] -- see ``denormalise_theta``. Regressing a
        normalised target keeps the loss terms on comparable scales so neither
        silently dominates the shared trunk.

        ``theta_logvar`` is log of the predicted variance, in the same
        normalised units. Predicting the log rather than the variance keeps it
        positive without a clamp and keeps gradients well behaved when the
        model is confident.
        """
        feats = self.features(x)
        logits = self.head(feats)
        if self.theta_head is None:
            return logits, None, None

        theta = self.theta_head(feats)
        mu = theta[:, :1]
        # Clamped so a confident prediction cannot drive the variance to zero
        # and blow up the NLL. exp(-9) ~ 1e-4 in normalised units, i.e. about
        # 0.0002 arcsec -- far below anything meaningful here.
        logvar = theta[:, 1:].clamp(-9.0, 4.0)
        return logits, mu, logvar

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self(x)).squeeze(-1)

    @torch.no_grad()
    def predict_theta_e(self, x):
        """
        Predicted Einstein radius and its uncertainty, both in arcsec.

        Returns (theta, sigma), each shape (N,).
        """
        _, mu, logvar = self.forward_all(x)
        if mu is None:
            raise RuntimeError("this model was built without a theta_E head")
        theta = denormalise_theta(mu.squeeze(-1))
        sigma = denormalise_scale(torch.exp(0.5 * logvar.squeeze(-1)))
        return theta, sigma


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def d4_transforms(x):
    """The eight dihedral views of a batch: 4 rotations x optional flip."""
    views = []
    for flip in (False, True):
        y = torch.flip(x, dims=[-1]) if flip else x
        for k in range(4):
            views.append(torch.rot90(y, k, dims=[-2, -1]))
    return views


@torch.no_grad()
def predict_tta(model, x, n_views=8):
    """
    Predict with test-time augmentation over the dihedral group.

    Lensing has no preferred orientation, so all eight views of a stamp carry
    identical information and the network *should* give identical answers. It
    does not, quite -- so averaging over them removes that inconsistency. This
    is a free accuracy gain requiring no retraining, and it is principled here
    rather than a trick: the invariance is exact, not assumed.

    The spread across views is also informative. It measures how much the
    answer depends on an orientation that carries no physical information,
    which is a form of model uncertainty distinct from the per-object sigma the
    network predicts. Both are returned and combined:

        total variance = mean(predicted variance) + variance(across views)
                         \\_______ aleatoric ______/  \\____ epistemic ____/

    Returns (probability, theta_arcsec, sigma_arcsec), each shape (N,).
    """
    views = d4_transforms(x)[:n_views]

    probs, mus, variances = [], [], []
    for view in views:
        logits, mu, logvar = model.forward_all(view)
        probs.append(torch.sigmoid(logits.squeeze(-1)))
        if mu is not None:
            mus.append(mu.squeeze(-1))
            variances.append(torch.exp(logvar.squeeze(-1)))

    prob = torch.stack(probs).mean(0)

    if not mus:
        return prob, None, None

    mu_stack = torch.stack(mus)
    theta_norm = mu_stack.mean(0)

    aleatoric = torch.stack(variances).mean(0)
    epistemic = mu_stack.var(0, unbiased=False)
    sigma_norm = torch.sqrt(aleatoric + epistemic)

    return prob, denormalise_theta(theta_norm), denormalise_scale(sigma_norm)


if __name__ == "__main__":
    model = LensCNN()
    dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    print(f"input  {tuple(dummy.shape)}")
    print(f"logits {tuple(model(dummy).shape)}")
    print(f"params {count_parameters(model):,}")
