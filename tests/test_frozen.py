"""
Guards for the paper's frozen artefacts (paper rev 5, review round 2, section A.3).

1. Every file listed in docs/paper_rev5/FROZEN_MANIFEST.csv still has its recorded SHA-256.
2. GLASS v2.3 still produces the stored test-split scores (reports/glass/scored_test.csv)
   through the default inference path, so no change to shared code has moved the paper's
   model.

    python -m pytest tests/test_frozen.py -q
        manifest + 400 test stamps on the CPU (about 1 minute; tolerance 1e-5)
    GLASS_REGRESSION_FULL=1 python -m pytest tests/test_frozen.py -q
        the whole test split (8,379 stamps; GPU if available, tolerance 1e-4)

Run after every change to a shared module and at the end of each working day.
"""
import csv
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "docs", "paper_rev5", "FROZEN_MANIFEST.csv")
V23_MEMBERS = {"glass_s1234_e90ps3.pt", "glass_s7_e90ps3.pt", "glass_s42_e90ps3.pt"}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_manifest_unchanged():
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 164
    bad = []
    for r in rows:
        p = os.path.join(ROOT, r["path"])
        if not os.path.exists(p):
            bad.append((r["path"], "missing"))
        elif _sha256(p) != r["sha256"]:
            bad.append((r["path"], "changed"))
    assert not bad, f"frozen files changed: {bad}"


def test_inference_default_is_v23():
    from src.glass.predict import ENSEMBLE_PATH
    ens = json.load(open(ENSEMBLE_PATH))
    members = {os.path.basename(m["path"] if isinstance(m, dict) else m) for m in ens["members"]}
    assert members == V23_MEMBERS, members


def test_v23_scores_reproduce():
    torch = pytest.importorskip("torch")
    from src.glass.data import load_bank
    from src.glass.predict import ENSEMBLE_PATH, GlassPredictor

    ref = pd.read_csv(os.path.join(ROOT, "reports", "glass", "scored_test.csv"))
    full = os.environ.get("GLASS_REGRESSION_FULL") == "1"
    sel = ref if full else ref.sample(n=400, random_state=0)
    device = "cuda" if (full and torch.cuda.is_available()) else "cpu"
    if device == "cuda":
        # PyTorch's default TF32 convolutions move scores by up to 6e-4 on this GPU
        # (measured 25 Nov 2026); with TF32 off the GPU matches the CPU to 3e-7.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    tol = 1e-5
    X, _ = load_bank()
    gp = GlassPredictor.load(ENSEMBLE_PATH, device=device, tta="d4")
    stamps = [np.asarray(X[r], dtype=np.float32) for r in sel["row"]]
    got = gp.score_stamps(stamps, qc=False)["score"].to_numpy()
    diff = np.abs(got - sel["v2_score"].to_numpy())
    assert diff.max() < tol, (f"v2.3 scores moved on {device}: max |diff| {diff.max():.2e} "
                              f"over {len(sel)} stamps (tolerance {tol:g})")
