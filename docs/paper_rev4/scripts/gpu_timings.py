"""
Processing rates for the paper's throughput table (Table "tab:thru"), measured on this machine's GPU.

Model S (shipped detection checkpoint) on the 877 test stamps: no TTA, D4 averaging, and D4 with
five crops (centre and +-3 px in x and y, as GLASS v2's --crops). Each per-stamp time includes the
stretch preprocessing of in-memory stamps; the model-only time (tensors already on the GPU) is
recorded beside it. "End to end" scores the 232 stamps of the catalogue run from disk with both
model-S checkpoints and D4 (LensPredictor.from_files). GLASS v2.3 is timed the same way.
Medians of five repeats after a warm-up.

Needs a CUDA build of PyTorch; run from the repository root, e.g.
    "C:/Users/<you>/glass-gpu-venv/Scripts/python.exe" docs/paper_rev4/scripts/gpu_timings.py

Writes reports/reproduction/gpu_timings.json.
"""

import glob
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch

from src import config
from src.dataset.stamps import load_stamp
from src.dataset.transforms import prepare_eval, to_tensor
from src.model.lens_cnn import LensCNN, predict_tta

assert torch.cuda.is_available(), "needs a CUDA build of PyTorch"
DEV = torch.device("cuda")
REPEATS = 5


def sync():
    torch.cuda.synchronize()


def timed(fn):
    fn(); sync()                                     # warm-up
    t = []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); fn(); sync(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


def crop_tensor(stamp, dy, dx, size=config.IMAGE_SIZE):
    h, w = stamp.shape[:2]
    t, l = (h - size) // 2 + dy, (w - size) // 2 + dx
    return to_tensor(stamp[t:t + size, l:l + size])


def main():
    torch.backends.cudnn.benchmark = True
    man = pd.read_csv(config.MANIFEST_PATH)
    test = [np.asarray(load_stamp(p), dtype=np.float32) for p in man.loc[man["split"] == "test", "path"]]
    n = len(test)
    det = LensCNN().to(DEV).eval()
    det.load_state_dict(torch.load(config.DETECTION_CHECKPOINT_PATH, map_location=DEV, weights_only=False)["state_dict"])
    B = 256
    offsets = [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]

    @torch.no_grad()
    def run(mode, preprocess=True, cached=None):
        for i in range(0, n, B):
            chunk = test[i:i + B]
            if mode == "crops":
                for dy, dx in offsets:
                    x = torch.stack([crop_tensor(s, dy, dx) for s in chunk]).to(DEV)
                    predict_tta(det, x)
                continue
            x = cached[i // B] if not preprocess else torch.stack([prepare_eval(s) for s in chunk]).to(DEV)
            if mode == "none":
                torch.sigmoid(det(x))
            else:
                predict_tta(det, x)

    cached = [torch.stack([prepare_eval(s) for s in test[i:i + B]]).to(DEV) for i in range(0, n, B)]
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cpu": platform.processor(),
           "n_test": n, "repeats": REPEATS}
    with torch.no_grad():
        for mode in ("none", "d4", "crops"):
            ms = 1e3 * timed(lambda: run(mode)) / n
            res[f"S_{mode}_ms_per_stamp"] = ms
            if mode != "crops":
                res[f"S_{mode}_model_only_ms_per_stamp"] = 1e3 * timed(lambda: run(mode, False, cached)) / n
            print(mode, round(ms, 3), "ms/stamp", flush=True)

    # End to end: the catalogue run's 232 stamps from disk, both checkpoints, D4.
    from src.predict import LensPredictor
    cat = (pd.read_csv("data/cutouts/huang/index.csv")["path"].tolist()[:120]
           + sorted(glob.glob("data/cutouts/slacs/A_*.npy")) + sorted(glob.glob("data/cutouts/slacs/X_*.npy")))
    lp = LensPredictor(config.CHECKPOINT_PATH, device="cuda", tta=True)
    sec = timed(lambda: lp.from_files(cat))
    res["S_end_to_end_objects_per_s"] = len(cat) / sec
    res["S_end_to_end_n"] = len(cat)
    print("end to end", round(len(cat) / sec, 1), "objects/s on", len(cat), flush=True)

    # GLASS v2.3 (the default ensemble), same stamps.
    from src.glass.predict import GlassPredictor
    for tta in ("none", "d4"):
        gp = GlassPredictor.load(os.path.join("models", "glass", "ensemble.json"), tta=tta, device="cuda")
        res[f"v2_{tta}_ms_per_stamp"] = 1e3 * timed(lambda: gp.raw(test)) / n
        print("v2", tta, round(res[f"v2_{tta}_ms_per_stamp"], 3), "ms/stamp", flush=True)

    os.makedirs(os.path.join("reports", "reproduction"), exist_ok=True)
    with open(os.path.join("reports", "reproduction", "gpu_timings.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
