"""
Blinded visual-grading set for paper item P14.

20 highest-ranked held-out SDSS galaxies under GLASS v2.3 (the "real search"), mixed with hidden
controls: 10 known Huang+21 lenses spread across v2.3's score range, and 10 plain test galaxies.
Shuffled with a fixed seed and renamed G01..G40. Writes two PNGs per object (standard stretch
saturating at 28 sigma as in the paper, and a faint-feature stretch saturating at 8 sigma) and the
answer key, which must not be shown to the graders.

    python make_grading_set.py <repo> <out_dir> <key_csv>
"""
import os
import sys

repo, out, key_csv = sys.argv[1:4]
os.chdir(repo)
sys.path.insert(0, repo)

import numpy as np
import pandas as pd
from PIL import Image

from src.analysis.make_figures import display_stretch
from src.glass.data import load_bank

rng = np.random.default_rng(20261124)
items = []
s = pd.read_csv("reports/glass/search_ranked.csv").head(20)
for _, r in s.iterrows():
    items.append(dict(kind="search", source=r["name"], v23_score=float(r["score"]), rank=int(r["rank"]),
                      path=f"data/cutouts/search/{r['name']}.npy"))
h = pd.read_csv("reports/glass/scored_huang.csv").sort_values("score").reset_index(drop=True)
for i in np.linspace(0, len(h) - 1, 10).round().astype(int):
    r = h.iloc[i]
    items.append(dict(kind="control_lens", source=r["name"], v23_score=float(r["score"]), rank=None,
                      path=f"data/cutouts/huang/{r['name']}.npy"))
X, meta = load_bank()
t = pd.read_csv("reports/glass/scored_test.csv")
plain = t[t["group"] == "plain"].sample(n=10, random_state=20261124)
for _, r in plain.iterrows():
    items.append(dict(kind="control_plain", source=f"bank_row_{int(r['row'])}", v23_score=float(r["v2_score"]),
                      rank=None, path=None, row=int(r["row"])))

order = rng.permutation(len(items))
os.makedirs(out, exist_ok=True)
rows = []
for k, i in enumerate(order, 1):
    it = items[i]
    gid = f"G{k:02d}"
    stamp = (np.load(it["path"]) if it["path"] else np.asarray(X[it["row"]])).astype(np.float32)
    for tag, sig in (("std", None), ("faint", 8.0)):
        img = (display_stretch(stamp, max_sigma=sig) * 255).round().astype(np.uint8)
        Image.fromarray(np.flipud(img)).save(os.path.join(out, f"{gid}_{tag}.png"), optimize=True)
    rows.append(dict(id=gid, **{k2: v for k2, v in it.items() if k2 != "row"}))
os.makedirs(os.path.dirname(key_csv), exist_ok=True)
pd.DataFrame(rows).to_csv(key_csv, index=False)
print(pd.DataFrame(rows)["kind"].value_counts().to_dict(), "->", out, "| key:", key_csv)
