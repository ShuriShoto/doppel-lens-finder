"""
Grad-CAM for model S (paper Fig. "fig:cam"), from the shipped detection checkpoint.

The draft's Grad-CAM script is not in the repository. This re-implements the method the paper
describes: maps on the 8 x 8 grid of 2.1" cells (the output of the last residual block, before
the final pooling: blocks[6]; matching the published maps identified this layer), the gradient
of the lens logit for stamps scored >= 0.5 and of its negation otherwise, positive part only,
bilinear upsampling, a cyan half-maximum contour, display stretch saturating at 28 sigma.

With --match it also identifies, by image correlation, the stamp behind every panel of the
published figure and compares the published map with the recomputed one.

    python docs/paper_rev4/scripts/gradcam_model_s.py --match     (from the repository root)

Writes docs/paper_rev4/source/figs/fig13.png and reports/reproduction/gradcam.json.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src import config
from src.analysis.make_figures import display_stretch
from src.dataset.stamps import load_stamp
from src.dataset.transforms import center_crop, prepare_eval
from src.model.lens_cnn import LensCNN, denormalise_theta

FIG = os.path.join("docs", "paper_rev4", "source", "figs", "fig13.png")
OUT_JSON = os.path.join("reports", "reproduction", "gradcam.json")
# Panel boxes of the published 1434 x 1575 figure: columns (image, map, image, map), four rows.
COLS = [(55, 378), (400, 722), (745, 1067), (1089, 1411)]
ROWS = [(78, 400), (463, 785), (848, 1170), (1233, 1555)]
ROW_NAMES = ["Correct lens", "Correct non-lens", "False positive", "False negative"]


def load_model():
    m = LensCNN()
    m.load_state_dict(torch.load(config.DETECTION_CHECKPOINT_PATH, map_location="cpu",
                                 weights_only=False)["state_dict"])
    return m.eval()


def gradcam(model, stamp):
    """Score, and the Grad-CAM map (64 x 64, max 1) for the evidence that decides it."""
    x = prepare_eval(stamp).unsqueeze(0)
    feats = {}
    stage3 = model.blocks[6]          # last residual block, 8 x 8 cells of 2.1" (before the final pool)
    h = stage3.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    logit = model(x)[0, 0]
    h.remove()
    a = feats["a"]
    score = float(torch.sigmoid(logit))
    target = logit if score >= 0.5 else -logit
    g, = torch.autograd.grad(target, a)
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    return score, cam / cam.max() if cam.max() > 0 else cam


def candidates():
    """Every stamp the published figure could have used, with model S's no-TTA score."""
    man = pd.read_csv(config.MANIFEST_PATH)
    te = man[man["split"] == "test"]
    out = [(f"simulated lens", p, t) for p, t in te.loc[te["source"] == "sim", ["path", "theta_e"]].values]
    out += [("companion negative", p, None) for p in te.loc[te["source"] == "companion", "path"]]
    out += [(f"Huang+21 DESI-{os.path.basename(p)[4:-4]}", p, None) for p in sorted(glob.glob("data/cutouts/huang/*.npy"))]
    for g in ("A", "X"):
        out += [(f"SLACS grade {g} {os.path.basename(p)[2:-4]}", p, None)
                for p in sorted(glob.glob(f"data/cutouts/slacs/{g}_*.npy"))]
    return out


def panel(img, r, c, size=64):
    (x0, x1), (y0, y1) = COLS[c], ROWS[r]
    p = img[y0 + 4:y1 - 4, x0 + 4:x1 - 4].astype(np.float32) / 255
    t = torch.from_numpy(p).permute(2, 0, 1)[None]
    return F.interpolate(t, size=(size, size), mode="area")[0].permute(1, 2, 0).numpy()


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12))


def invert_cmap(rgb, name):
    lut = plt.get_cmap(name)(np.linspace(0, 1, 256))[:, :3]
    d = ((rgb.reshape(-1, 1, 3) - lut[None]) ** 2).sum(-1)
    return d.argmin(1).reshape(rgb.shape[:2]) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", action="store_true", help="identify the published panels' stamps")
    a = ap.parse_args()
    torch.set_num_threads(4)
    model = load_model()
    report = {}

    if a.match:
        img = np.asarray(plt.imread(FIG)[..., :3] * 255, dtype=np.uint8)
        pool = candidates()
        disp = []
        for name, p, t in pool:
            s = load_stamp(p)
            d = display_stretch(center_crop(s))
            disp.append(d)
        disp = np.stack(disp)
        picks = []
        for r in range(4):
            for c in (0, 2):
                target = panel(img, r, c)
                best = max(((corr(target, np.flipud(d)), i, True) for i, d in enumerate(disp)) ,
                           key=lambda z: z[0])
                best2 = max(((corr(target, d), i, False) for i, d in enumerate(disp)), key=lambda z: z[0])
                cc, i, flip = max(best, best2)
                name, p, t = pool[i]
                score, cam = gradcam(model, load_stamp(p))
                shown = panel(img, r, c + 1)
                cmap = "magma" if score >= 0.5 else "viridis"
                pub = invert_cmap(shown, cmap)
                mine = np.flipud(cam) if flip else cam
                rec = dict(row=ROW_NAMES[r], col=c // 2, stamp=p.replace("\\", "/"), label=name,
                           image_corr=round(cc, 3), score_no_tta=round(score, 3),
                           theta_e=None if t is None or pd.isna(t) else float(t),
                           map_corr=round(corr(pub, mine), 3), origin_lower=flip)
                picks.append(rec)
                print(rec, flush=True)
        report["published_panels"] = picks
        sel = [(p["row"], p["stamp"], p["label"], p["theta_e"]) for p in picks]
        flip = picks[0]["origin_lower"]
    else:
        with open(OUT_JSON, encoding="utf-8") as f:
            sel = [(p["row"], p["stamp"], p["label"], p["theta_e"]) for p in json.load(f)["published_panels"]]
        flip = True

    # Redraw the figure from the identified stamps.
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.9))
    for k, (row, path, label, theta) in enumerate(sel):
        r, c = divmod(k, 2)
        stamp = load_stamp(path)
        score, cam = gradcam(model, stamp)
        d = display_stretch(center_crop(stamp))
        ax_i, ax_m = axes[r, 2 * c], axes[r, 2 * c + 1]
        org = "lower" if flip else "upper"
        ax_i.imshow(d, origin=org)
        ax_m.imshow(cam, origin=org, cmap="magma" if score >= 0.5 else "viridis", vmin=0, vmax=1)
        for ax in (ax_i, ax_m):
            ax.contour(cam, levels=[0.5], colors="cyan", linewidths=0.8, origin=org)
            ax.set_xticks([]); ax.set_yticks([])
        extra = f", θE={theta:.2f}″" if theta is not None else ""
        ax_i.set_title(f"{label}\nscore {score:.2f}{extra}", fontsize=6.5, loc="left")
        ax_m.set_title("Grad-CAM: " + ("lens evidence" if score >= 0.5 else "non-lens evidence"), fontsize=6.5)
        if c == 0:
            ax_i.set_ylabel(row, fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG, dpi=200)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    if a.match:
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
