"""
Validate the residual emission-line search (src/glass/spectro.py) before using it on
candidates.

Positives: all 131 SLACS systems of Bolton et al. (2008). Every one was selected because
these same SDSS spectra show emission lines at a second, higher redshift z_BG, and HST
imaging then graded them A (definite lens, 70), B (probable, 19) or X (not a lens, 42).
A recovery counts only if the search finds a background galaxy within 0.01 in redshift of
the published z_BG. The search should recover all three grades: grade X shows directly
that a background galaxy in the fibre is a candidate, not a confirmation.

Controls: 500 parent galaxies drawn at random (seed 1234) from GLASS v2's training parents,
the same population as the search. Known lenses were removed from them, but a few real
lenses may remain, so their detection rate is an upper limit on the false-alarm rate.

The thresholds (combined S/N >= 6 with two lines at >= 3, or the [O II] doublet alone at
>= 7) were fixed before either sample was searched.

    python -I docs/paper_rev4/scripts/spectro_validate.py

Outputs: reports/spectro/{slacs,controls}.csv, validation.json. Spectra are cached in
data/spectra/sdss/ (~0.2 MB each).
"""

import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd

from src.dataset.catalogs import fetch_slacs
from src.glass import spectro as sp

OUT = os.path.join("reports", "spectro")
N_CONTROLS = 500
T_MULTI, T_OII = 6.0, 7.0
DZ_MATCH = 0.01


def located(name, make):
    path = os.path.join(OUT, f"located_{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    df = make()
    df.to_csv(path, index=False)
    return df


def run(spectra, z_lens_col=None):
    paths = sp.fetch(spectra)
    rows = []
    for rec, path in zip(spectra.to_dict("records"), paths):
        if path is None:
            rows.append({**rec, "status": "fetch_failed"})
            continue
        try:
            s = sp.load(path)
            zl = rec[z_lens_col] if z_lens_col and pd.notna(rec.get(z_lens_col)) else None
            res = sp.search(s, z_lens=zl)
            flag, rule, zf = sp.detect(res, T_MULTI, T_OII)
            rows.append({**rec, **res, "status": "ok", "detected": flag, "rule": rule,
                         "z_found": zf, "path": path})
        except Exception as e:   # a malformed file must not stop the run
            rows.append({**rec, "status": f"error: {e}"})
    return pd.DataFrame(rows)


def rates(df, col_true=None):
    ok = df[df["status"] == "ok"]
    out = {"n": int(len(df)), "n_ok": int(len(ok)),
           "detected": int(ok["detected"].sum()),
           "rate": float(ok["detected"].mean()) if len(ok) else float("nan"),
           "by_rule": ok.loc[ok["detected"], "rule"].value_counts().to_dict()}
    if col_true:
        good = ok["detected"] & (np.abs(ok["z_found"] - ok[col_true]) <= DZ_MATCH)
        out["recovered_correct_z"] = int(good.sum())
        out["recovery"] = float(good.mean()) if len(ok) else float("nan")
        out["detected_wrong_z"] = int((ok["detected"] & ~good).sum())
        k, n = int(good.sum()), len(ok)
        out["recovery_95ci"] = wilson(k, n)
    else:
        out["rate_95ci"] = wilson(int(ok["detected"].sum()), len(ok))
    return out


def wilson(k, n, zc=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + zc ** 2 / n
    c = (p + zc ** 2 / (2 * n)) / d
    h = zc * np.sqrt(p * (1 - p) / n + zc ** 2 / (4 * n ** 2)) / d
    return [float(c - h), float(c + h)]


def curves(slacs, ctrl):
    """Recovery and false-alarm rate as each threshold is varied, the other fixed."""
    out = {}
    s_ok, c_ok = slacs[slacs["status"] == "ok"], ctrl[ctrl["status"] == "ok"]
    zgood = lambda d, col: np.abs(d[col] - d["z_src"]) <= DZ_MATCH
    for t in np.arange(4.0, 10.01, 0.5):
        s_hit = ((s_ok["multi"] >= t) & zgood(s_ok, "multi_z")) | \
                ((s_ok["multi"] < t) & (s_ok["oii"] >= T_OII) & zgood(s_ok, "oii_z"))
        c_hit = (c_ok["multi"] >= t) | (c_ok["oii"] >= T_OII)
        out.setdefault("multi", []).append([float(t), float(s_hit.mean()), float(c_hit.mean())])
        s_hit = ((s_ok["multi"] >= T_MULTI) & zgood(s_ok, "multi_z")) | \
                ((s_ok["multi"] < T_MULTI) & (s_ok["oii"] >= t) & zgood(s_ok, "oii_z"))
        c_hit = (c_ok["multi"] >= T_MULTI) | (c_ok["oii"] >= t)
        out.setdefault("oii", []).append([float(t), float(s_hit.mean()), float(c_hit.mean())])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    slacs = fetch_slacs()
    print(f"SLACS systems: {len(slacs)} {slacs['grade'].value_counts().to_dict()}", flush=True)
    sl = located("slacs", lambda: sp.locate_by_position(slacs[["name", "ra", "dec"]]))
    sl = sl.merge(slacs[["name", "z_lens", "z_src", "grade"]], on="name", how="left")
    print(f"  with an SDSS spectrum within 2 arcsec: {len(sl)}", flush=True)

    parents = pd.read_csv(os.path.join("data", "catalogs", "glass", "parents.csv"))
    used = pd.read_csv(os.path.join("data", "glass", "cutouts", "parents", "index.csv"))
    pool = parents[parents["name"].isin(used["name"])]
    pick = pool.sample(n=min(N_CONTROLS, len(pool)), random_state=1234)
    ct = located("controls", lambda: sp.locate_by_objid(pick["objID"]))
    ct = ct.merge(pick[["objID", "name", "regime"]], left_on="bestobjid", right_on="objID", how="left")
    print(f"controls: {len(pick)} drawn, {len(ct)} with a spectrum", flush=True)

    s_res = run(sl, z_lens_col="z_lens")
    s_res.to_csv(os.path.join(OUT, "slacs.csv"), index=False)
    c_res = run(ct)
    c_res.to_csv(os.path.join(OUT, "controls.csv"), index=False)

    rep = {"thresholds": {"multi": T_MULTI, "oii": T_OII, "dz_match": DZ_MATCH},
           "slacs": rates(s_res, "z_src"), "controls": rates(c_res),
           "slacs_by_grade": {k: rates(g, "z_src") for k, g in s_res.groupby("grade")},
           "slacs_by_instrument": {k: rates(g, "z_src") for k, g in s_res.groupby("instrument")},
           "controls_by_instrument": {k: rates(g) for k, g in c_res.groupby("instrument")},
           "curves": curves(s_res, c_res)}
    with open(os.path.join(OUT, "validation.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != "curves"}, indent=1, default=float))


if __name__ == "__main__":
    main()
