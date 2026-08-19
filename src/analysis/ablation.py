"""
Ablation: how much did each change actually buy?

"The new model is better" is not a measurement unless the old one is run on the
same data. The original architecture was never evaluated fairly -- its training
set had wrong coordinates, blank-sky negatives and drawn arcs, so its published
numbers measured broken ground truth rather than the network. Porting the
architecture forward and training it on the *current* data isolates the
contribution of the architecture alone.

``LegacyTrunk`` reproduces the original: three plain convolution blocks then a
flatten into a large dense layer. The heads and the training protocol are
identical to the current model, so the only variable is the trunk.

    python -m src.analysis.ablation --arch legacy --epochs 70

Other ablations are cheaper and need no retraining -- test-time augmentation can
simply be switched off at evaluation.
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.model.lens_cnn import count_parameters


class LegacyTrunk(nn.Module):
    """
    The original three-block trunk with a flatten-and-dense head.

    The dense layer is the point of the comparison: at the original 100 px
    input it held 1.18M of the model's 1.22M parameters -- 97% of capacity in
    one layer that maps a fixed spatial grid, trained on a few thousand images.
    At the current 64 px input it is 4096 -> 128, still by far the largest
    single component.
    """

    def __init__(self, in_channels=3, dropout=0.5, predict_theta_e=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)

        side = config.IMAGE_SIZE // 8
        self.fc1 = nn.Linear(64 * side * side, 128)
        self.dropout = nn.Dropout(dropout)

        self.head = nn.Linear(128, 1)
        self.theta_head = nn.Linear(128, 2) if predict_theta_e else None

    def features(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        return self.dropout(F.relu(self.fc1(x)))

    def forward(self, x):
        return self.head(self.features(x))

    def forward_all(self, x):
        feats = self.features(x)
        logits = self.head(feats)
        if self.theta_head is None:
            return logits, None, None
        theta = self.theta_head(feats)
        return logits, theta[:, :1], theta[:, 1:].clamp(-9.0, 4.0)


ARCHITECTURES = {"legacy": LegacyTrunk}


def main():
    from src.training.train import train

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="legacy", choices=sorted(ARCHITECTURES))
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--patience", type=int, default=18)
    ap.add_argument("--theta-weight", type=float, default=10.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    factory = ARCHITECTURES[args.arch]
    print(f"ablation: {args.arch} trunk, {count_parameters(factory()):,} parameters "
          f"(current model: 493,667)")

    out = os.path.join(config.MODEL_DIR, f"lens_cnn_{args.arch}.pt")
    train(epochs=args.epochs, patience=args.patience,
          theta_weight=args.theta_weight, select_on="theta_rmse",
          device=args.device, checkpoint_path=out, model_factory=factory)


if __name__ == "__main__":
    main()
