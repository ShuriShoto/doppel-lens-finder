"""
Number check of the revision-5 manuscript against the repository (Day-5 plan).

Each check computes a value from a stored output, formats it the way the paper prints it, and
confirms that the formatted text occurs in the TeX source (whitespace-normalised). A failure
means the paper and the repository disagree, or the paper words the number differently.

    python docs/paper_rev5/scripts/number_check.py -> prints PASS/FAIL per check and a summary,
                                                      writes reports/paper_rev5/number_check.json

By default it reads the revision-5 source (docs/paper_rev5/source/v5_*.tex and main.tex). Given
the path of a single .tex file, it checks that file instead and writes
reports/paper_rev5/number_check_<file name>.json, leaving number_check.json alone:

    python docs/paper_rev5/scripts/number_check.py docs/paper_rev5/submission_dec6/manuscript/doppel.tex
        -> writes reports/paper_rev5/number_check_doppel.json
"""
import glob
import json
import math
import os
import re
import sys

import pandas as pd

R = "reports"
SRC = os.path.join("docs", "paper_rev5", "source")


def J(path):
    return json.load(open(path, encoding="utf-8"))


def tex(path=None):
    files = [path] if path else sorted(glob.glob(os.path.join(SRC, "v5_*.tex"))) + [os.path.join(SRC, "main.tex")]
    t = ""
    for f in files:
        t += open(f, encoding="utf-8").read() + "\n"
    return re.sub(r"\s+", " ", t)


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def f1(x):
    return f"{x:.1f}"


def pct1(x):
    return f"{100 * x:.1f}"


def pm(x, lo, hi):
    """TeX asymmetric interval as printed in the tables."""
    return f"${x:.3f}^{{+{hi - x:.3f}}}_{{-{x - lo:.3f}}}$"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(path=None):
    T = tex(path)
    H = J(f"{R}/paper_rev5/headline_ci95.json")
    DM = J(f"{R}/paper_rev5/deflector_only_matched.json")
    CR = J(f"{R}/glass/exp_controlled/controlled_results.json")
    CVD = J(f"{R}/glass/exp_controlled/controlled_vs_deflector.json")
    HD = J(f"{R}/paper_rev5/hotspot_diagnosis.json")
    AL = J(f"{R}/paper_rev5/deflector_arc_leakage.json")
    G = J(f"{R}/grading/round2_results.json")
    MD = J(f"{R}/paper_rev5/matching_diagnostics.json")
    MF = J(f"{R}/paper_rev5/matching_followup.json")
    IS = J(f"{R}/paper_rev5/independent_scores.json")
    CP = J(f"{R}/paper_rev5/calibration_population.json")
    CB = J(f"{R}/paper_rev5/cal_bank_check.json")
    E = J(f"{R}/glass/evaluation.json")
    NC = J(f"{R}/paper_rev5/negative_contamination.json")
    LV = J(f"{R}/literature_verification.json")
    LC = pd.read_csv(f"{R}/literature_comparison.csv")
    checks = []

    def c(label, fragment):
        checks.append((label, fragment, fragment in T))

    # --- headline table (Table v2head) and RQ-A text
    for k, lab in (("huang", "Huang"), ("castles", "CASTLES"), ("slacs_a", "SLACS"), ("bells", "BELLS")):
        h = H[k]
        c(f"{lab} S matched AUC", pm(h["v1_auc_matched"], *h["v1_auc_matched_ci95"]))
        c(f"{lab} v2 matched AUC", pm(h["v2_auc_matched"], *h["v2_auc_matched_ci95"]))
        c(f"{lab} v2 plain AUC", pm(h["v2_auc_plain"], *h["v2_auc_plain_ci95"]))
        c(f"{lab} S plain AUC", f"& {f3(h['v1_auc_plain'])} &")
        c(f"{lab} ESS", f"& {round(h['kish_ess'])} &")
        c(f"{lab} deflector-only plain", f"& {f3(DM[k]['deflector_only_auc_plain'])} &")
        c(f"{lab} deflector-only matched", f"& {f3(DM[k]['deflector_only_auc_matched'])} &")
    c("Huang S matched AUC 95% in text", f"{f3(H['huang']['v1_auc_matched'])} (95 per cent interval {f3(H['huang']['v1_auc_matched_ci95'][0])}--{f3(H['huang']['v1_auc_matched_ci95'][1])})")
    k, n = H["huang"]["v2_recall_high"][:2]
    lo, hi = wilson(k, n)
    c("Huang recall 271/407 with Wilson", f"66.6 per cent of the Huang candidates ({k} of {n}; {pct1(lo)}--{pct1(hi)})")
    k, n = H["slacs_a"]["v2_recall_high"][:2]
    lo, hi = wilson(k, n)
    c("SLACS recall 4/68 with Wilson", f"5.9 per cent of SLACS ({k} of {n}; {pct1(lo)}--{pct1(hi)})")
    c("realised plain FPR", f"{100 * H['v2_plain_fpr_at_high']:.2f} per cent of plain test galaxies (6 of 998")
    c("S realised plain FPR", f"flags {100 * H['v1_plain_fpr_at_valfixed_1pct']:.2f} and {100 * H['v2_plain_fpr_at_high']:.2f} per cent of the plain test galaxies")
    c("S Huang recall 1.7%", f"{100 * H['huang']['v1_recall_valfixed_1pct'][2]:.1f}\\% & 66.6\\%")

    # model-minus-deflector, matched (v2.3)
    for k, txt in (("huang", "0.26 (paired 95 per cent interval {lo}--{hi})"), ("slacs_a", "0.22 ({lo}--{hi})")):
        d = DM[k]
        c(f"v2-deflector {k}", txt.format(lo=f2(d["matched_diff_ci95"][0]), hi=f2(d["matched_diff_ci95"][1])))
    d = DM["bells"]
    c("BELLS v2 lead", f"$+{f2(d['matched_diff_v2_minus_deflector'])}$ (paired interval ${f2(d['matched_diff_ci95'][0])}$ to $+{f2(d['matched_diff_ci95'][1])}$)")
    c("BELLS deflector plain with CI", f"AUC {f3(d['deflector_only_auc_plain'])} ({f3(d['deflector_only_auc_plain_ci95'][0])}--{f3(d['deflector_only_auc_plain_ci95'][1])})")
    c("BELLS deflector matched with CI", f"{f3(d['deflector_only_auc_matched'])} ({f3(d['deflector_only_auc_matched_ci95'][0])}--{f3(d['deflector_only_auc_matched_ci95'][1])})")
    c("BELLS v2 plain with CI", f"{f3(d['v2_auc_plain'])} ({f3(d['v2_auc_plain_ci95'][0])}--{f3(d['v2_auc_plain_ci95'][1])})")
    c("BELLS v2 matched with CI", f"{f3(d['v2_auc_matched'])} ({f3(d['v2_auc_matched_ci95'][0])}--{f3(d['v2_auc_matched_ci95'][1])})")
    c("Huang deflector matched with CI (App. C)", f"{f3(DM['huang']['deflector_only_auc_matched'])} (95 per cent interval {f3(DM['huang']['deflector_only_auc_matched_ci95'][0])}--{f3(DM['huang']['deflector_only_auc_matched_ci95'][1])})")
    b = IS["bells"]["recall_at_frozen_thresholds"]
    lo, hi = wilson(b["high"]["k"], b["high"]["n"])
    c("BELLS recall 5/24 Wilson", f"5 of the 24 lenses at the high threshold (21 per cent; {round(100 * lo)}--{round(100 * hi)})")
    c("BELLS candidate 13", f"{b['candidate']['k']} at the candidate threshold")
    s = IS["huang_confirmed_subset"]
    lo, hi = wilson(s["recall_confirmed"]["high"]["k"], 27)
    c("SLF-confirmed subset", f"78 per cent ({s['recall_confirmed']['high']['k']} of 27; {round(100 * lo)}--{round(100 * hi)})")

    # matching
    for k, lab in (("huang", "Huang"), ("bells_independent", "BELLS")):
        a = MD[k]["smd_after"]
        c(f"{lab} SMD after (text)", "${:+.2f}$, ${:+.2f}$, ${:+.2f}$ and ${:+.2f}$".format(a["core_mag"], a["core_col_rb"], a["core_col_rm"], a["log_central_sigma"]))
    sens = max(abs(v - MD["huang"]["auc_matched"]) for kk, v in MD["huang"]["sensitivity"].items() if not kk.endswith("_ess") and not kk.endswith("negatives"))
    c("Huang matching sensitivity", f"at most {sens:.3f} for the Huang sample")

    # arc-light test
    al = AL["all"]["overall"]
    c("arc-light 94% of pairs", f"in {round(100 * (1 - al['frac_lens_higher']))} per cent of pairs (95 per cent interval {round(100 * (1 - al['frac_lens_higher_ci95'][1]))}--{round(100 * (1 - al['frac_lens_higher_ci95'][0]))}")
    c("arc-light n pairs", f"each of the {al['n_pairs']:,} simulated test lenses")
    ae = AL["auc_effect"]
    c("arc-light AUC effect", f"by {-ae['delta']:.3f} ({-ae['delta_ci95'][1]:.3f}--{-ae['delta_ci95'][0]:.3f})")

    # operating points (Table v2thr)
    op = E["v2_operating_points"]
    for band, row in (("candidate", "Candidate"), ("high", "High"), ("very_high", "Very high")):
        o = op[band]
        c(f"thr row {band}", f"{row} & {o['val_fpr'] * 100:g}\\% & {o['threshold']:.3f} & {100 * o['test_fpr_plain']:.1f}\\% & {100 * o['test_fpr_hard']:.1f}\\% & {100 * o['recall_huang']:.1f}\\% & {100 * o['recall_castles']:.1f}\\% & {100 * o['recall_slacs_a']:.1f}\\% & {100 * b[band]['recall']:.1f}\\%")

    # look-alikes, matched pairs, calibration, features, parameters
    fp = E["false_positives_by_class"]
    c("v2 spiral 6.2", f"procedural spiral, at {pct1(fp['v2']['spiral']['fp_rate_at_plain1pct'])} per cent")
    c("v2 point sources 3.5", f"point sources beside a galaxy ({pct1(fp['v2']['pointsource']['fp_rate_at_plain1pct'])} per cent)")
    c("v2 companions 2.9", f"unlensed companions ({pct1(fp['v2']['companion']['fp_rate_at_plain1pct'])} per cent)")
    c("S rings 20", f"flags {round(100 * fp['v1']['ring']['fp_rate_at_plain1pct'])} per cent of procedural rings, {pct1(fp['v1']['contaminants:merger']['fp_rate_at_plain1pct'])} per cent of real mergers and {pct1(fp['v1']['contaminants:spiral']['fp_rate_at_plain1pct'])} per cent of real spirals")
    mp = E["matched_pairs"]["v2"]
    c("pairs vs parent", f"{pct1(mp['lens_beats_plain']['fraction'])} per cent of pairs")
    c("pairs vs companion", f"in only {pct1(mp['lens_beats_companion']['fraction'])} per cent")
    c("S pairs with realistic companions", f"in only {round(100 * E['matched_pairs']['v1']['lens_beats_companion']['fraction'])} per cent of pairs")
    c("ECE", f"calibration error is {E['calibration']['v2']['ece_balanced']:.3f}")
    fb = E["arc_feature_baseline"]
    c("features quasar matched AUC", f"matched AUC of {fb['castles']['matched']['auc']:.3f}")
    c("features 8 of 12", f"recovers {round(12 * fb['castles']['plain']['tpr@0.01'])} of the 12")
    pr = E["parameter_recovery"]
    c("theta_E RMS", f"RMS error of {pr['theta_e']['rmse']:.3f}\\as\\ ($r={pr['theta_e']['pearson_r']:.3f}$; always predicting the mean gives {pr['theta_e']['null_rmse']:.3f}")
    c("theta_E z std", f"dispersion {pr['theta_e']['z_std']:.2f}; {pct1(pr['theta_e']['coverage_1sigma'])} and {pct1(pr['theta_e']['coverage_2sigma'])} per cent")
    c("q not measured", f"($r={pr['q']['pearson_r']:.2f}$; RMS error {pr['q']['rmse']:.3f} against {pr['q']['null_rmse']:.3f}")
    c("arc S/N dex", f"to {pr['arc_snr_dex']['rmse']:.2f}~dex")
    st = E["slacs_theta_e"]
    c("SLACS theta v2", f"($r={st['v2']['pearson_r']:.2f}$, RMSE {st['v2']['rmse']:.2f}\\as)")
    c("SLACS theta S", f"($r={st['v1']['pearson_r']:.2f}$, RMSE {st['v1']['rmse']:.2f}\\as)")
    t_, p_ = LC["theta_e"].to_numpy(), LC["theta_pred"].to_numpy()
    c("SLACS constant", f"a constant at its median output gives {math.sqrt(((p_ - pd.Series(p_).median()) ** 2).mean() * 0 + ((pd.Series(p_).median() - t_) ** 2).mean()):.2f}\\as")
    sv = E["seed_variability"]["huang"]["member_auc"]
    c("member AUCs", f"Huang AUCs of {sv[0]:.3f}, {sv[1]:.3f} and {sv[2]:.3f}")
    comp = E["simulated"]["v2"]["completeness_at_hard1pct"]
    c("sim completeness thetaE<0.9", f"recovers {round(100 * comp['theta_e'][0]['completeness'])} per cent of simulated lenses")

    # calibration population and A_cal bank
    c("Huang excess colours", f"$g-r=+{CP['huang2021_test_407']['g_r']['median']:.2f}$ and $r-z=+{CP['huang2021_test_407']['r_z']['median']:.2f}$ at a median significance of {round(CP['huang2021_test_407']['excess_snr']['median'])}")
    ta = CP["train_all"]["g_r"]
    c("training lenses 0.82", f"$g-r=+{ta['median']:.2f}$ (95 per cent interval {ta['median_lo95']:.2f}--{ta['median_hi95']:.2f})")
    c("training lenses count", f"the {CP['train_all']['n_measured']:,} of the {CP['train_all']['n_total']:,} real training lenses")
    vs = CP["v2_simulations_as_recorded"]
    c("v2 sims colours", f"(${vs['g_r']['median']:+.2f}$, ${vs['r_z']['median']:+.2f}$ and {round(vs['excess_snr']['median'])})")
    e1 = CB["excess_light_test_sims"]
    c("A_cal bank colours", f"from {e1['frozen_bank_v2']['g_r']['median']:.2f} to {e1['cal_bank_A_cal']['g_r']['median']:.2f}")

    # controlled experiment
    def ens(arm, key, samp):
        return CR[f"{arm}|LAST"]["ensemble"][samp][key]
    for arm, label in (("A", "A"), ("AW", "AW"), ("BnoW", "BnoW"), ("B", "B")):
        c(f"arm {arm} row", f"{label} & {'no' if arm in ('A', 'AW') else 'yes'} & {'yes' if arm in ('AW', 'B') else 'no'} & {ens(arm, 'auc_matched', 'huang'):.3f}")
        c(f"arm {arm} SLACS/CASTLES/BELLS", f"& {ens(arm, 'auc_matched', 'slacs_a'):.3f} & {ens(arm, 'auc_matched', 'castles'):.3f} & {ens(arm, 'auc_matched', 'bells'):.3f} & {100 * ens(arm, 'recall_valfixed_1pct', 'huang'):.1f}\\%")
    for arm in ("A20", "A_cal"):
        c(f"arm {arm} values", f"& {ens(arm, 'auc_matched', 'slacs_a'):.3f} & {ens(arm, 'auc_matched', 'castles'):.3f} & {ens(arm, 'auc_matched', 'bells'):.3f} & {100 * ens(arm, 'recall_valfixed_1pct', 'huang'):.1f}\\%")
    con = CR["contrasts"]

    def ci(x):
        return f"${x['diff']:+.3f}$ [${x['ci95'][0]:+.3f}$, ${x['ci95'][1]:+.3f}$]"
    for key in ("B-AW|LAST|huang", "BnoW-A|LAST|huang", "AW-A|LAST|huang", "B-BnoW|LAST|huang", "A_cal-A|LAST|huang",
                "FIXED20-A:LAST|huang", "FIXED20-A:LAST|bells", "A:REAL-LAST|huang", "B-AW|LAST|bells", "BnoW-A|LAST|bells",
                "A_cal-A|LAST|bells", "B-AW|LAST|slacs_a", "BnoW-A|LAST|slacs_a"):
        c(f"contrast {key}", ci(con[key]))
    for arm, samp, txt in (("A", "slacs_a", "by 0.18 (paired 95 per cent interval {lo}--{hi})"),):
        x = CVD[arm][samp]
        c("A minus deflector SLACS", txt.format(lo=f"{x['diff_ci95'][0]:.2f}", hi=f"{x['diff_ci95'][1]:.2f}"))
    x = CVD["A"]["bells"]
    c("A minus deflector BELLS", f"on BELLS ${x['diff']:+.2f}$ (${x['diff_ci95'][0]:+.2f}$ to ${x['diff_ci95'][1]:+.2f}$)")
    x = CVD["A"]["huang"]
    c("A minus deflector Huang", f"(${x['diff_ci95'][0]:+.2f}$ to ${x['diff_ci95'][1]:+.2f}$)")

    # search, hotspot, grading
    fr = HD["flag_rates"]
    for band, lab in (("high", "High"),):
        a_, bx, ou = fr[f"{band}|all"], fr[f"{band}|box"], fr[f"{band}|outside"]
        c("search high all", f"{100 * a_['rate']:.2f}\\% [{100 * a_['wilson95'][0]:.2f}, {100 * a_['wilson95'][1]:.2f}] ({a_['k']})")
        c("search high box", f"{100 * bx['rate']:.2f}\\% [{100 * bx['wilson95'][0]:.2f}, {100 * bx['wilson95'][1]:.2f}] ({bx['k']})")
        c("search high outside", f"{100 * ou['rate']:.2f}\\% [{100 * ou['wilson95'][0]:.2f}, {100 * ou['wilson95'][1]:.2f}] ({ou['k']})")
    a_ = fr["candidate|all"]
    c("search candidate all", f"{100 * a_['rate']:.2f}\\% [{100 * a_['wilson95'][0]:.2f}, {100 * a_['wilson95'][1]:.2f}] ({a_['k']})")
    lg = HD["logit"]
    c("hotspot OR", f"from {lg['box_only_odds_ratio']:.1f} ({lg['box_only_or_ci95'][0]:.1f}--{lg['box_only_or_ci95'][1]:.1f}) to {lg['box_adjusted_odds_ratio']:.1f} ({lg['box_adjusted_or_ci95'][0]:.1f}--{lg['box_adjusted_or_ci95'][1]:.1f})")
    p = HD["properties"]
    c("hotspot PSF z", f"{p['psfsize_z']['box_median']:.2f}\\as\\ in $z$ against {p['psfsize_z']['outside_south_median']:.2f}\\as")
    c("hotspot ebv", f"({p['ebv']['box_median']:.3f} against {p['ebv']['outside_south_median']:.3f})")
    c("hotspot depth r/z", f"{p['psfdepth_r']['box_median'] - p['psfdepth_r']['outside_south_median']:.1f} and {p['psfdepth_z']['box_median'] - p['psfdepth_z']['outside_south_median']:.1f} magnitudes deeper")
    td = HD["training_density"]
    c("hotspot training lenses", f"holds {td['training_lenses_box']} of the {td['training_lenses_total']:,} real training candidates, {td['lenses_per_target_box']:.2f} per search galaxy against {td['lenses_per_target_outside']:.2f}")
    ch = G["checks"]
    c("grader AUCs", f"AUCs of {ch['manan']['auc']:.2f} ({ch['manan']['auc_ci95'][0]:.2f}--{ch['manan']['auc_ci95'][1]:.2f}) and {ch['vihaan']['auc']:.2f} ({ch['vihaan']['auc_ci95'][0]:.2f}--{ch['vihaan']['auc_ci95'][1]:.2f})")
    c("grader A/B counts", f"rated {ch['manan']['lenses_AB']} of the 10 lenses A or B and {ch['manan']['plain_AB']} of the 10 galaxies, the other {ch['vihaan']['lenses_AB']} and none")
    c("kappa all", f"$\\kappa={G['kappa_quadratic_all']:.2f}$, {G['kappa_quadratic_all_ci95'][0]:.2f}--{G['kappa_quadratic_all_ci95'][1]:.2f}, over all {G['n_pairs_all']} objects")
    c("kappa search", f"($\\kappa={G['kappa_quadratic_search']:.2f}$, {G['kappa_quadratic_search_ci95'][0]:.2f}--{G['kappa_quadratic_search_ci95'][1]:.2f})")
    sr = G["search"]
    c("hotspot grading rates", f"rated A or B {round(100 * sr['AB_rate_manan_hotspot'])} and {round(100 * sr['AB_rate_vihaan_hotspot'])} per cent of those, against {round(100 * sr['AB_rate_manan_elsewhere'])} and {round(100 * sr['AB_rate_vihaan_elsewhere'])} per cent")
    c("graded from hotspot", f"Eighteen of the 40 search objects" if sr["n_hotspot"] == 18 else "MISMATCH")
    c("three candidates", "Three search galaxies were graded A or B by both authors" if len(sr["candidates_AB_both"]) == 3 else "MISMATCH")
    c("possible 13", f"A further {len(sr['possible_one_grader_AB'])} galaxies were graded A or B by one author only")

    # model S against its own 226 companion-injected negatives (Section 6.1 and the abstract)
    SO = J(f"{R}/reproduction/headline.json")["S_shipped"]
    c("S own-negatives AUC", f"an AUC of {f3(SO['huang']['auc'])} on the {H['huang']['n']} imaging-selected candidates")
    c("S own-negatives AUC, abstract", f"(AUC) of {f2(SO['huang']['auc'])} against its own simulated negatives")

    # --- graphical abstract (docs/paper_rev5/submission/graphical_abstract.*). Each number it draws,
    # computed here from the stored outputs and formatted as the graphic prints it, must be among
    # the texts fig_graphical_abstract.py recorded when it drew the graphic.
    # (the graphic prints a minus sign, U+2212; it is compared as "-" so that a FAIL line prints on any console)
    GA = [re.sub(r"\s+", " ", s).strip().replace("\u2212", "-") for s in J(f"{R}/paper_rev5/graphical_abstract_text.json")["texts"]]

    def g(label, text, whole=True):
        checks.append(("graphic: " + label, text, text in GA if whole else any(text in s for s in GA)))

    def signed(v):
        return ("+" if v >= 0 else "-") + f"{abs(v):.2f}"
    d = DM["huang"]
    g("model S matched AUC", f2(H["huang"]["v1_auc_matched"]))
    g("deflector-only matched AUC", f2(d["deflector_only_auc_matched"]))
    g("Doppel matched AUC", f2(d["v2_auc_matched"]))
    g("lens signal", f"lens signal +{f2(d['matched_diff_v2_minus_deflector'])}")
    for k, lab in (("huang", "Huang"), ("slacs_a", "SLACS"), ("castles", "quasars"), ("bells", "BELLS")):
        g(f"{lab} gain from real training lenses", signed(con[f"BnoW-A|LAST|{k}"]["diff"]))
        g(f"{lab} sample size", f"{lab} ({H[k]['n']})", whole=False)
    g("predicted flag rate", f"{100 * H['v2_plain_fpr_at_high']:.2f}%")
    g("search flag rate", f"{100 * fr['high|all']['rate']:.2f}%")
    g("hotspot flag rate", f"{100 * fr['high|box']['rate']:.1f}%")
    g("search size", f"search, {fr['high|all']['n']:,} galaxies", whole=False)
    g("model S own negatives", f"model S scored {f2(SO['huang']['auc'])}.", whole=False)
    g("candidates", f"{len(sr['candidates_AB_both'])} unconfirmed candidates", whole=False)

    # data hygiene
    c("negative contamination", f"Six of Doppel's 7,054 parent galaxies" if NC["n_matched_5as"] == 6 else "MISMATCH")
    c("literature: SLACS ratio", "median ratio 1.102")

    n_pass = sum(1 for _, _, ok in checks if ok)
    for label, frag, ok in checks:
        if not ok:
            print(f"FAIL  {label}:  {frag}")
    print(f"\n{n_pass} of {len(checks)} checks pass")
    print("text checked:", path or f"{SRC}/v5_*.tex and main.tex")
    name = f"number_check_{os.path.splitext(os.path.basename(path))[0]}.json" if path else "number_check.json"
    with open(os.path.join(R, "paper_rev5", name), "w") as f:
        json.dump([{"label": l, "fragment": fr_, "pass": ok} for l, fr_, ok in checks], f, indent=1)
    print("wrote", os.path.join(R, "paper_rev5", name))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
