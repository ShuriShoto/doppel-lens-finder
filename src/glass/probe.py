"""
Quick check of one checkpoint on the question that matters: does it rank real
lenses above real galaxies *with matched deflectors*?

    python -m src.glass.probe models/glass/glass_s7.pt [--v1]

No test-time augmentation, so it is fast (~30 s on CPU). Reports Huang+21
against the test split's plain galaxies, as-is and reweighted to Huang's
deflector distribution, and the deflector-only reference.
"""

import argparse
import glob
import os

import numpy as np
import torch

from src import config
from src.glass import model as M
from src.glass.data import load_bank
from src.glass.evaluate import (V1Scorer, desc_matrix, detection_block, matching_weights)
from src.glass.predict import load_member
from src.glass.preprocess import eval_tensor


@torch.no_grad()
def logits(model, stamps, size=64, batch=256):
    out = []
    for i in range(0, len(stamps), batch):
        x = torch.stack([eval_tensor(s, size) for s in stamps[i:i + batch]])
        out.append(M.split_outputs(model(x))["detect"][:, 0].numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--v1", action="store_true", help="also probe the v1 detection model")
    a = ap.parse_args()
    X, meta = load_bank()
    plain = meta[(meta["split"] == "test") & (meta["kind"] == "plain")]
    neg = [np.asarray(X[r], dtype=np.float32) for r in plain["row"]]
    pos = [np.load(p).astype(np.float32) for p in
           sorted(glob.glob(os.path.join(config.PROJECT_ROOT, "data/cutouts/huang/*.npy")))]
    w, ess = matching_weights(desc_matrix(pos), desc_matrix(neg))
    print(f"Huang {len(pos)} vs plain test galaxies {len(neg)} (matched effective n {ess:.0f})")
    rows = []
    for ck in a.checkpoints:
        m, c = load_member(ck)
        sp, sn = logits(m, pos), logits(m, neg)
        rows.append((f"{os.path.basename(ck)}@e{c.get('epoch')}", sp, sn))
    if a.v1:
        v1 = V1Scorer(reg_ckpt=None)
        rows.append(("v1 lens_cnn_detect.pt", v1.score(pos, tta=False)[0], v1.score(neg, tta=False)[0]))
    for name, sp, sn in rows:
        b0 = detection_block(sp, sn, boot=False)
        b1 = detection_block(sp, sn, w, boot=False)
        print(f"  {name:28s} AUC plain {b0['auc']:.3f}  matched {b1['auc']:.3f}  "
              f"TPR@1% plain {b0['tpr@0.01']:.3f}  matched {b1['tpr@0.01']:.3f}")


if __name__ == "__main__":
    main()
