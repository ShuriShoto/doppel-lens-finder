"""
Why does v2 rank the draft paper's negatives above real lenses?

    python -m src.glass.diagnose        -> reports/glass/v1_negatives_diagnostic.json

The paper's 226 test negatives are v1 parents carrying v1's synthetic
companions. Those companions inherited v1's arc colours, which are bluer than
any real galaxy. This scores them with v2, records which configuration v2
assigns, how far out of distribution they are, their measured colour, and the
score of the *same* parent galaxies without the companion.
"""

import json
import os

import numpy as np
import pandas as pd

from src import config
from src.glass.calibrate_sims import excess_light
from src.glass.data import load_bank
from src.glass.predict import GlassPredictor

OUT = os.path.join(config.REPORT_DIR, "glass", "v1_negatives_diagnostic.json")


def main():
    gp = GlassPredictor.load()
    man = pd.read_csv(config.MANIFEST_PATH)
    neg = man[(man["split"] == "test") & (man["label"] == 0)].reset_index(drop=True)
    stamps = [np.load(os.path.join(config.PROJECT_ROOT, p)).astype(np.float32) for p in neg["path"]]
    df = gp.score_stamps(stamps, neg["source"].tolist(), qc=False)
    df["source"] = neg["source"].to_numpy()
    comp = df[df["source"] == "companion"]
    colours = [excess_light(s) for s, src in zip(stamps, neg["source"]) if src == "companion"]
    colours = [c for c in colours if c]
    X, meta = load_bank()
    same = meta[(meta["kind"] == "plain") & meta["parent"].isin(neg["parent"])]
    plain = gp.score_stamps([np.asarray(X[r], dtype=np.float32) for r in same["row"]], qc=False)
    out = {
        "n_companion": int(len(comp)),
        "companion_median_score": float(comp["score"].median()),
        "companion_configuration": comp["configuration"].value_counts().to_dict(),
        "companion_median_ood_percentile": float(comp["ood_percentile"].median()),
        "companion_ood_flagged": int(comp["ood_flag"].sum()),
        "companion_excess_g_r": float(np.median([c["g_r"] for c in colours])),
        "companion_excess_r_z": float(np.median([c["r_z"] for c in colours])),
        "same_parents_without_companion_median_score": float(plain["score"].median()),
        "n_same_parents": int(len(plain)),
        "slacs_x_median_score": float(df[df["source"] == "slacs_rejected"]["score"].median()),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
