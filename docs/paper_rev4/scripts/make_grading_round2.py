"""
Blinded grading set, round 2: the top of the search of unused SDSS galaxies.

The 40 highest-ranked galaxies of reports/search/ranked.csv that are neither in a published
lens catalogue nor flagged as artefacts, mixed with hidden checks drawn as in round 1 but
never shown in round 1: 10 Huang et al. (2021) test lenses spread across v2.3's score range
and 10 plain test galaxies. Shuffled with a fixed seed and renamed R01..R60.

Writes the stamps (standard 28-sigma and faint-feature 8-sigma stretches, as in round 1),
the answer key (not for the graders), a page for the stamps and one offline HTML file
that the graders open in any browser.

    python docs/paper_rev4/scripts/make_grading_round2.py
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from PIL import Image

from src.analysis.make_figures import display_stretch
from src.glass.data import load_bank

N_SEARCH, N_LENS, N_PLAIN = 40, 10, 10
PREFIX, ROUND = "R", "2"
OUT = os.path.join("outputs", "grading_round2")
KEY = os.path.join("reports", "grading", "key_round2.csv")
OFFLINE = os.path.join("outputs", "GLASS_lens_grading_round2.html")
SEED = 20261125


def main():
    rng = np.random.default_rng(SEED)
    r1 = pd.read_csv(os.path.join("reports", "grading", "key.csv"))
    items = []

    ranked = pd.read_csv(os.path.join("reports", "search", "ranked.csv"))
    art = ranked["artefact"].astype(str).str.lower().eq("true") if "artefact" in ranked else False
    pick = ranked[~ranked["known_lens"].astype(bool) & ~art].head(N_SEARCH)
    for _, r in pick.iterrows():
        items.append(dict(kind="search", source=r["name"], v23_score=float(r["score"]),
                          rank=int(r["rank"]), path=r["path"]))

    h = pd.read_csv(os.path.join("reports", "glass", "scored_huang.csv"))
    h = h[~h["name"].isin(r1["source"])].sort_values("score").reset_index(drop=True)
    for i in np.linspace(0, len(h) - 1, N_LENS).round().astype(int):
        r = h.iloc[i]
        items.append(dict(kind="control_lens", source=r["name"], v23_score=float(r["score"]),
                          rank=None, path=f"data/cutouts/huang/{r['name']}.npy"))

    X, _ = load_bank()
    t = pd.read_csv(os.path.join("reports", "glass", "scored_test.csv"))
    used_rows = {int(s.split("_")[-1]) for s in r1["source"] if str(s).startswith("bank_row_")}
    plain = t[(t["group"] == "plain") & ~t["row"].isin(used_rows)].sample(n=N_PLAIN, random_state=SEED)
    for _, r in plain.iterrows():
        items.append(dict(kind="control_plain", source=f"bank_row_{int(r['row'])}",
                          v23_score=float(r["v2_score"]), rank=None, path=None, row=int(r["row"])))

    n = len(items)
    order = rng.permutation(n)
    stamps_dir = os.path.join(OUT, "stamps")
    shutil.rmtree(stamps_dir, ignore_errors=True)
    os.makedirs(stamps_dir)
    rows = []
    for k, i in enumerate(order, 1):
        it = items[i]
        gid = f"{PREFIX}{k:02d}"
        stamp = (np.load(it["path"]) if it["path"] else np.asarray(X[it["row"]])).astype(np.float32)
        for tag, sig in (("std", None), ("faint", 8.0)):
            img = (display_stretch(stamp, max_sigma=sig) * 255).round().astype(np.uint8)
            Image.fromarray(np.flipud(img)).save(os.path.join(stamps_dir, f"{gid}_{tag}.png"), optimize=True)
        rows.append(dict(id=gid, **{k2: v for k2, v in it.items() if k2 != "row"}))
    os.makedirs(os.path.dirname(KEY), exist_ok=True)
    pd.DataFrame(rows).to_csv(KEY, index=False)

    # Page: round 1's, relabelled for this round's size and ids.
    with open(os.path.join("outputs", "grading_page", "index.html"), encoding="utf-8") as f:
        page = f.read()
    for old, new in [
        ("Lens grading, round 1", f"Lens grading, round {ROUND}"),
        ("40 Legacy Surveys stamps", f"{n} Legacy Surveys stamps"),
        ("0 / 40 graded", f"0 / {n} graded"),
        ('Array.from({ length: 40 }, (_, i) => "G" + String', f'Array.from({{ length: {n} }}, (_, i) => "{PREFIX}" + String'),
        ('const LS = "glass-grading-round1";', f'const LS = "glass-grading-round{ROUND}";'),
        ('" / 40 graded"', f'" / {n} graded"'),
        ('n === 40 ? "All 40 graded.', f'n === {n} ? "All {n} graded.'),
        ('(40 - n) + " left."', f'({n} - n) + " left."'),
        ('id="oid">G01<', f'id="oid">{PREFIX}01<'),
    ]:
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    page = page.replace("glass-grades-round1.csv", f"glass-grades-round{ROUND}.csv")
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    subprocess.run([sys.executable, os.path.join("docs", "paper_rev4", "scripts", "make_offline_grading.py"),
                    OUT, OFFLINE, str(n), ROUND, PREFIX], check=True)
    print(pd.DataFrame(rows)["kind"].value_counts().to_dict(), "| key:", KEY, "| send:", OFFLINE)


if __name__ == "__main__":
    main()
