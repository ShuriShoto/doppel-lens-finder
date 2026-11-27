"""
Archival SDSS/BOSS spectrum check (src/glass/spectro.py) for the 40 graded search objects:
supporting evidence only, never confirmation (PROTOCOL_search.md; review notes round 1, §5).

Thresholds are the validated ones (multi >= 6 or [O II] alone >= 7; spectro_validate.py). The
false-alarm rate depends on the spectrograph and is reported with each result: BOSS 9/243 =
3.7%, SDSS 2/257 = 0.8%. Recovery is validated on SDSS spectra only (SLACS).

    python -I docs/paper_rev5/scripts/spectra_graded.py -> reports/grading/round2_spectra.csv
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import pandas as pd

from src.glass import spectro as sp


def main():
    g = pd.read_csv("reports/grading/round2_search_graded.csv")
    t = pd.read_csv("reports/search/targets.csv")[["name", "objID", "z"]]
    g = g.merge(t, left_on="source", right_on="name", how="left", suffixes=("", "_t"))
    loc = sp.locate_by_objid(g["objID"])
    g = g.merge(loc, left_on="objID", right_on="bestobjid", how="left", suffixes=("", "_spec"))
    have = g.dropna(subset=["plate"]).copy()
    paths = sp.fetch(have)
    rows = []
    for rec, path in zip(have.to_dict("records"), paths):
        if path is None:
            rows.append({**rec, "status": "fetch_failed"})
            continue
        res = sp.search(sp.load(path), z_lens=rec["z"])
        flag, rule, zf = sp.detect(res)
        rows.append({"id": rec["id"], "source": rec["source"], "rank": rec["rank"],
                     "manan": rec["manan"], "vihaan": rec["vihaan"],
                     "candidate_rule": rec["candidate_rule"], "instrument": rec["instrument"],
                     "z_lens": rec["z"], "multi": res["multi"], "multi_z": res["multi_z"],
                     "oii": res["oii"], "oii_z": res["oii_z"], "detected": flag, "rule": rule,
                     "z_background": zf, "status": "ok"})
    out = pd.DataFrame(rows)
    missing = sorted(set(g["id"]) - set(out["id"]))
    out.to_csv("reports/grading/round2_spectra.csv", index=False)
    print(out[["id", "rank", "manan", "vihaan", "candidate_rule", "instrument", "detected", "rule",
               "z_lens", "z_background", "multi", "oii"]].round(3).to_string(index=False))
    print(f"{len(out)} spectra checked; no spectrum found for: {missing}")
    print("detections:", int(out["detected"].sum()), "of", len(out),
          "| among the three candidates:", out.loc[out["candidate_rule"], ["id", "detected", "z_background"]].to_dict("records"))


if __name__ == "__main__":
    main()
