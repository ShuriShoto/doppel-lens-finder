"""
Manifest-driven dataset.

The old version inferred labels from directory names via a hard-coded map, so
adding a folder silently changed the label semantics, and the one folder that
appeared under two different roots (``lens_real_sdss``) leaked the test set
into training without anything noticing. Labels now come from an explicit
manifest column, and every row records where it came from.

Stamps are loaded once into RAM. A few thousand 96x96x3 float32 stamps is
about 300 MB, worth spending to keep per-epoch decoding out of the CPU
training loop and to avoid DataLoader worker processes entirely (they are
slow to spawn on Windows).
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import MANIFEST_PATH, RANDOM_SEED
from src.dataset.stamps import load_stamp
from src.model.lens_cnn import normalise_theta
from src.dataset.transforms import augment, prepare_eval


class LensDataset(Dataset):
    """
    One split of the manifest.

    Parameters
    ----------
    split : "train" | "val" | "test" | "real_holdout"
    train_mode : apply stochastic augmentation. Defaults to (split == "train").
    manifest : optional pre-loaded DataFrame, to avoid re-reading the CSV.
    """

    def __init__(self, split, train_mode=None, manifest=None, seed=RANDOM_SEED):
        self.split = split
        self.train_mode = (split == "train") if train_mode is None else train_mode

        df = pd.read_csv(MANIFEST_PATH) if manifest is None else manifest
        self.rows = df[df["split"] == split].reset_index(drop=True)
        if len(self.rows) == 0:
            raise ValueError(f"no rows for split={split!r} in {MANIFEST_PATH}")

        self.stamps = [load_stamp(p) for p in self.rows["path"]]
        self.labels = self.rows["label"].to_numpy(dtype=np.float32)

        # Einstein radius target, normalised to [0, 1]. Negatives have no
        # Einstein radius, so they carry a mask of 0 and contribute nothing to
        # the regression loss -- as opposed to being trained toward some
        # arbitrary filler value, which would corrupt the head.
        theta = self.rows.get("theta_e")
        if theta is None:
            theta = pd.Series(np.nan, index=self.rows.index)
        self.theta_mask = theta.notna().to_numpy(dtype=np.float32)
        self.theta_norm = normalise_theta(
            theta.fillna(0.0).to_numpy(dtype=np.float32)) * self.theta_mask

        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        stamp = self.stamps[idx]
        x = augment(stamp, rng=self._rng) if self.train_mode else prepare_eval(stamp)
        return (x,
                torch.tensor(self.labels[idx]),
                torch.tensor(self.theta_norm[idx]),
                torch.tensor(self.theta_mask[idx]))

    @property
    def pos_weight(self):
        """Ratio of negatives to positives, for BCEWithLogitsLoss."""
        n_pos = float((self.labels == 1).sum())
        n_neg = float((self.labels == 0).sum())
        return torch.tensor(n_neg / max(n_pos, 1.0))

    def describe(self):
        n_pos = int((self.labels == 1).sum())
        return (f"{self.split}: {len(self)} stamps "
                f"({n_pos} positive, {len(self) - n_pos} negative)")
