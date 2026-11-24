"""
Training data for GLASS v2: a view over the memory-mapped bank.

Each item is (x, label, weight, targets, masks):

  targets[0]  theta_E, normalised over model.THETA_RANGE
  targets[1]  q, normalised over model.Q_RANGE
  targets[2:4] e1, e2 / ELL_SCALE              (spin 2)
  targets[4:6] g1, g2 / SHEAR_SCALE            (spin 2)
  targets[6]  log10 arc S/N, normalised over model.SNR_RANGE
  targets[7]  configuration class (0-3), -1 if unknown

  masks: theta, q, ell, shear, snr, config -- 1 where the target is known.
  Only simulated lenses have physical targets; real lenses carry a label and
  a confidence weight but no parameters, and negatives have neither.

Sampling. The bank's natural mix is set by how many stamps each generator
produced, which is not a decision anyone made. ``group_sampler`` fixes the
share of each group per epoch instead, so e.g. the 1,000 real Galaxy Zoo
contaminants are seen as often as intended rather than being swamped by
tens of thousands of simulations.
"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.glass import model as M
from src.glass.preprocess import augment, eval_tensor, transform_targets

BANK_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "glass", "bank")

# v2.1: companions 0.09 -> 0.12 and procedural 0.13 -> 0.16 (now including
# point sources), because unlensed companions were v2.0's weakest negative
# class (10% flagged at the plain-galaxy 1% threshold).
GROUP_SHARES = {
    "sim": 0.36,            # simulated lenses (galaxy + quasar sources)
    "real_lens": 0.12,      # training-catalogue lenses
    "plain": 0.14,          # unmodified parents
    "companion": 0.12,
    "procedural": 0.16,     # spiral / ring / tidal / edge-on / merger / star / point source
    "real_contaminant": 0.06,
    "real_artefact": 0.04,
}


def group_of(kind):
    if kind.startswith("sim_"):
        return "sim"
    if kind.startswith("lenses_train"):
        return "real_lens"
    if kind.startswith("contaminants"):
        return "real_contaminant"
    if kind in ("plain", "companion", "real_artefact"):
        return kind
    return "procedural"


def load_bank(bank_dir=BANK_DIR):
    X = np.load(os.path.join(bank_dir, "X.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(bank_dir, "meta.csv"), low_memory=False)
    meta["group"] = meta["kind"].astype(str).map(group_of)
    return X, meta


def build_targets(meta):
    n = len(meta)
    t = np.zeros((n, 8), np.float32)
    m = np.zeros((n, 6), np.float32)
    sim = meta["kind"].astype(str).str.startswith("sim_").to_numpy()

    def col(name):
        return pd.to_numeric(meta.get(name, pd.Series(np.nan, index=meta.index)),
                             errors="coerce").to_numpy(float)

    theta, q = col("theta_e"), col("lens_q")
    e1, e2, g1, g2 = col("e1"), col("e2"), col("shear_g1"), col("shear_g2")
    snr, cfg = col("arc_snr"), col("config")
    ok = sim & np.isfinite(theta)
    t[ok, 0] = M.norm(theta[ok], M.THETA_RANGE)
    t[ok, 1] = M.norm(q[ok], M.Q_RANGE)
    t[ok, 2], t[ok, 3] = e1[ok] / M.ELL_SCALE, e2[ok] / M.ELL_SCALE
    t[ok, 4], t[ok, 5] = g1[ok] / M.SHEAR_SCALE, g2[ok] / M.SHEAR_SCALE
    t[ok, 6] = M.norm(np.log10(np.maximum(snr[ok], 1e-3)), M.SNR_RANGE)
    t[:, 7] = -1
    t[ok, 7] = cfg[ok]
    m[ok, :] = 1.0
    return t, m


class BankDataset(Dataset):
    def __init__(self, split, train_mode=None, bank=None, input_size=64, seed=0,
                 groups=None):
        X, meta = bank if bank is not None else load_bank()
        sel = meta["split"] == split
        if groups is not None:
            sel &= meta["group"].isin(groups)
        self.meta = meta[sel].reset_index(drop=True)
        self.rows = self.meta["row"].to_numpy()
        self.X = X
        self.train_mode = (split == "train") if train_mode is None else train_mode
        self.size = input_size
        self.labels = self.meta["label"].to_numpy(np.float32)
        self.weights = self.meta["weight"].fillna(1.0).to_numpy(np.float32)
        self.targets, self.masks = build_targets(self.meta)
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        stamp = np.asarray(self.X[self.rows[i]], dtype=np.float32)
        t = self.targets[i]
        if self.train_mode:
            x, flip, k = augment(stamp, self._rng, self.size)
            t = transform_targets(t, flip, k)
        else:
            x = eval_tensor(stamp, self.size)
        return (x, torch.tensor(self.labels[i]), torch.tensor(self.weights[i]),
                torch.from_numpy(np.asarray(t, np.float32)), torch.from_numpy(self.masks[i]))

    def deflector_matching_weights(self, temper=0.7, clip=(0.15, 6.0)):
        """
        Covariate-shift weights that make parent-derived stamps (simulated
        lenses, plain galaxies, companions, procedural negatives) match the
        deflectors of the real training lenses in core brightness, colours and
        central significance.

        Without this, real lenses enter on a different galaxy population from
        everything else (fainter, redder, higher z), and "a Huang-like galaxy
        is here" separates the classes with no arc involved. A logistic model
        estimates p(real-lens deflector | descriptors); each parent-derived
        stamp is weighted by the odds, tempered and clipped so the effective
        sample size stays healthy, then normalised to mean 1. Every stamp from
        one parent gets the same weight, so sims and negatives stay matched to
        each other as well.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
        if not all(c in self.meta for c in cols):
            return np.ones(len(self.meta)), {"applied": False}
        D = np.array(self.meta[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
        D[:, 3] = np.log10(np.clip(D[:, 3], 1.0, None))
        g = self.meta["group"].to_numpy()
        parent_like = np.isin(g, ["sim", "plain", "companion", "procedural"])
        real = g == "real_lens"
        ref = (g == "plain") & np.isfinite(D).all(1)
        rl = real & np.isfinite(D).all(1)
        w = np.ones(len(g))
        if rl.sum() < 50 or ref.sum() < 50:
            return w, {"applied": False}
        sc = StandardScaler().fit(D[ref | rl])
        poly = PolynomialFeatures(2, include_bias=False)
        Z = poly.fit_transform(sc.transform(np.nan_to_num(D)))
        clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        clf.fit(Z[ref | rl], rl[ref | rl].astype(int))
        p = clf.predict_proba(Z)[:, 1]
        odds = np.clip(p / np.clip(1 - p, 1e-6, None), 1e-6, None) ** temper
        sel = parent_like & np.isfinite(D).all(1)
        odds = np.clip(odds / odds[sel].mean(), *clip)
        w[sel] = odds[sel] / odds[sel].mean()
        ess = w[sel].sum() ** 2 / (w[sel] ** 2).sum() / sel.sum()
        from sklearn.metrics import roc_auc_score
        info = {"applied": True, "separability_auc": float(roc_auc_score(
            rl[ref | rl], p[ref | rl])), "effective_sample_fraction": float(ess)}
        return w, info

    def group_sampler(self, num_samples, shares=GROUP_SHARES, seed=0, match=True,
                      kind_weights=None):
        """
        ``kind_weights``: optional {kind: multiplier} applied *within* a group,
        e.g. {"pointsource": 3} draws point sources three times as often as the
        other procedural look-alikes while the procedural share stays fixed.
        """
        g = self.meta["group"].to_numpy()
        counts = pd.Series(g).value_counts().to_dict()
        present = {k: v for k, v in shares.items() if counts.get(k, 0) > 0}
        total = sum(present.values())
        if match and not hasattr(self, "_match_w"):
            self._match_w, self.match_info = self.deflector_matching_weights()
        mw = self._match_w if match else np.ones(len(g))
        if kind_weights:
            kinds = self.meta["kind"].astype(str).to_numpy()
            mw = mw * np.array([float(kind_weights.get(k, 1.0)) for k in kinds])
        w = np.zeros(len(g))
        for grp in present:
            sel = g == grp
            ww = mw[sel]
            w[sel] = present[grp] / total * ww / ww.sum()
        gen = torch.Generator().manual_seed(seed)
        return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples,
                                     replacement=True, generator=gen)

    def describe(self):
        return self.meta.groupby(["group", "label"]).size().to_dict()
