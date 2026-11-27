"""
Round-2 blind grading analysis (PROTOCOL_search.md), run only after both graders' files were in.

Inputs (docs/paper_rev5/):
* `grades_round2_manan.csv`: Manan's file as placed in the folder. Its R40 grade is blank.
* `grades_round2_manan_downloads.csv`: the same export as attached on 25 Nov, identical except
  that R40 = C. This complete version is primary. R40 is a search object; the sensitivity to
  it is reported.
* `grades_round2_vihaan_complete.csv` (primary since 26 Nov, D-23 amendment): Vihaan's complete
  file. It differs from `grades_round2_vihaan.csv` only in R33 (X) and R34 (A), the two grades
  that file left blank; that file is kept unchanged for the record. With `--vihaan
  grades_round2_vihaan.csv --tag vihaan_incomplete` the original analysis is reproduced, with
  the blanks treated as missing, never imputed.
* `reports/grading/key_round2.csv`: the answer key, opened only here.

Grades are ordinal: A=3, B=2, C=1, X=0. Outputs:
* each grader's AUC on the hidden checks (10 Huang test lenses against 10 plain test galaxies),
  with A/B rates and a bootstrap interval;
* quadratic-weighted Cohen's kappa;
* the candidate rule (A or B from both graders);
* how many graded objects come from the RA 50-64 deg hotspot;
* the cross-match status of every graded object.

    python docs/paper_rev5/scripts/grading_round2.py [--vihaan FILE] [--tag TAG]
      -> reports/grading/round2_results[_TAG].json, round2_search_graded[_TAG].csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

D = os.path.join("docs", "paper_rev5")
ORD = {"A": 3, "B": 2, "C": 1, "X": 0}
rng = np.random.default_rng(0)


def load(f):
    g = pd.read_csv(os.path.join(D, f))
    g["grade"] = g["grade"].astype(str).str.strip().str.upper().replace({"NAN": np.nan, "": np.nan})
    g["v"] = g["grade"].map(ORD)
    return g.set_index("id")


def auc_checks(key, g):
    c = key[key["kind"].isin(["control_lens", "control_plain"])].join(g["v"], on="id").dropna(subset=["v"])
    y = (c["kind"] == "control_lens").astype(int).to_numpy()
    s = c["v"].to_numpy(float)
    boots = []
    for _ in range(4000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], s[i]))
    lens, plain = c[c["kind"] == "control_lens"], c[c["kind"] == "control_plain"]
    return {"n_lens": int(len(lens)), "n_plain": int(len(plain)), "auc": float(roc_auc_score(y, s)),
            "auc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "lenses_AB": int((lens["v"] >= 2).sum()), "plain_AB": int((plain["v"] >= 2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vihaan", default="grades_round2_vihaan_complete.csv")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    key = pd.read_csv(os.path.join("reports", "grading", "key_round2.csv"))
    m = load("grades_round2_manan_downloads.csv")
    m_folder = load("grades_round2_manan.csv")
    v = load(a.vihaan)
    rep = {"inputs": {"manan_primary": "grades_round2_manan_downloads.csv",
                      "manan_folder_copy_blank": m_folder[m_folder["v"].isna()].index.tolist(),
                      "vihaan": a.vihaan,
                      "vihaan_blank": v[v["v"].isna()].index.tolist()}}
    rep["checks"] = {"manan": auc_checks(key, m), "vihaan": auc_checks(key, v)}
    mean = pd.concat([m["v"], v["v"]], axis=1).mean(axis=1, skipna=False).rename("v").to_frame()
    rep["checks"]["mean_grade"] = auc_checks(key, mean)

    both = pd.concat([m["v"].rename("m"), v["v"].rename("vi")], axis=1).dropna()
    rep["kappa_quadratic_all"] = float(cohen_kappa_score(both["m"], both["vi"], weights="quadratic"))
    srch_ids = key.loc[key["kind"] == "search", "id"]
    bs = both.loc[both.index.isin(srch_ids)]
    rep["kappa_quadratic_search"] = float(cohen_kappa_score(bs["m"], bs["vi"], weights="quadratic"))
    rep["kappa_unweighted_all"] = float(cohen_kappa_score(both["m"], both["vi"]))
    rep["kappa_unweighted_search"] = float(cohen_kappa_score(bs["m"], bs["vi"]))
    kb = {"all": [], "search": []}
    for _ in range(4000):
        for lab, d in (("all", both), ("search", bs)):
            i = rng.integers(0, len(d), len(d))
            kb[lab].append(cohen_kappa_score(d["m"].to_numpy()[i], d["vi"].to_numpy()[i], weights="quadratic"))
    rep["kappa_quadratic_all_ci95"] = [float(np.nanpercentile(kb["all"], 2.5)), float(np.nanpercentile(kb["all"], 97.5))]
    rep["kappa_quadratic_search_ci95"] = [float(np.nanpercentile(kb["search"], 2.5)), float(np.nanpercentile(kb["search"], 97.5))]
    rep["n_pairs_all"], rep["n_pairs_search"] = int(len(both)), int(len(bs))

    rk = pd.read_csv(os.path.join("reports", "search", "ranked.csv"))[["name", "ra", "dec", "score", "rank", "band"]]
    xm = pd.read_csv(os.path.join("reports", "search", "crossmatch_extra.csv"))[["name", "published_match", "extra_match_20"]]
    s = key[key["kind"] == "search"].merge(rk.drop(columns="rank"), left_on="source", right_on="name", how="left") \
        .merge(xm, on="name", how="left")
    s["hotspot"] = s["ra"].between(50, 64) & s["dec"].between(-7.5, 1.5)
    s["manan"] = s["id"].map(m["grade"])
    s["vihaan"] = s["id"].map(v["grade"])
    s["AB_manan"] = s["manan"].isin(["A", "B"])
    s["AB_vihaan"] = s["vihaan"].isin(["A", "B"])
    s["candidate_rule"] = s["AB_manan"] & s["AB_vihaan"]
    s["one_grader_AB"] = s["AB_manan"] ^ s["AB_vihaan"]
    s["known"] = s["published_match"].fillna("").astype(str).ne("") | s["extra_match_20"].fillna("").astype(str).ne("")
    rep["search"] = {
        "n": int(len(s)), "n_hotspot": int(s["hotspot"].sum()),
        "candidates_AB_both": s.loc[s["candidate_rule"], ["id", "source", "rank", "score", "manan", "vihaan", "hotspot", "known"]].to_dict("records"),
        "possible_one_grader_AB": s.loc[s["one_grader_AB"], ["id", "source", "rank", "manan", "vihaan", "hotspot"]].to_dict("records"),
        "AB_rate_manan": float(s["AB_manan"].mean()), "AB_rate_vihaan": float(s["AB_vihaan"].mean()),
        "AB_rate_manan_hotspot": float(s.loc[s["hotspot"], "AB_manan"].mean()),
        "AB_rate_manan_elsewhere": float(s.loc[~s["hotspot"], "AB_manan"].mean()),
        "AB_rate_vihaan_hotspot": float(s.loc[s["hotspot"], "AB_vihaan"].mean()),
        "AB_rate_vihaan_elsewhere": float(s.loc[~s["hotspot"], "AB_vihaan"].mean()),
        "missing_grade": s.loc[s["vihaan"].isna() | s["manan"].isna(), ["id", "source", "rank", "manan", "vihaan"]].to_dict("records"),
        "any_graded_known": int(s["known"].sum())}
    r40 = key[key["id"] == "R40"].iloc[0].to_dict()
    rep["r40_sensitivity"] = {"kind": r40["kind"], "note": "C in the attached export, blank in the folder copy; "
                              "a search object graded C cannot change the candidate rule"}
    s.to_csv(os.path.join("reports", "grading", f"round2_search_graded{suffix}.csv"), index=False)
    with open(os.path.join("reports", "grading", f"round2_results{suffix}.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
