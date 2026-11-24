"""
Evaluate GLASS v2 against v1 on identical stamps.

    python -m src.glass.evaluate                    # writes reports/glass/

Real-lens sets (never trained on by either model):
  huang     Huang et al. (2021) grade >= 3, the draft paper's main real set
  slacs_a   SLACS grade A (spectroscopically selected; mostly unresolved
            from the ground -- a resolution test, not a detection target)
  castles   CASTLES lensed quasars

Negative sets, all from the v2 test split (parents never seen by v1 either:
v1 parents keep their v1 split):
  plain     real massive galaxies exactly as observed: the sky's commonest case
  matched   the same galaxies reweighted so their deflectors match each lens
            sample's (core brightness, colours, significance) -- removes the
            "this galaxy looks like a known lens host" effect from the AUC
  hard      every test negative: plain, companions, procedural look-alikes,
            Galaxy Zoo contaminants, artefacts
  v1style   companions + SLACS grade X: the negatives the draft paper used,
            for comparability with its numbers

Completeness at a fixed false-positive rate uses the threshold that gives that
rate on the negative set in question, for each model separately, so the two
models are compared at the same contamination level.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src import config
from src.glass import metrics as MT
from src.glass.data import BankDataset, load_bank
from src.glass.predict import ENSEMBLE_PATH, GlassPredictor
from src.glass.quality import deflector_descriptors

REPORT = os.path.join(config.REPORT_DIR, "glass")
FPRS = (0.1, 0.01, 0.001)


# --------------------------------------------------------------------- v1
class V1Scorer:
    """The shipped v1 detection model, with v1's own preprocessing."""

    def __init__(self, ckpt=config.DETECTION_CHECKPOINT_PATH, reg_ckpt=config.CHECKPOINT_PATH):
        from src.model.lens_cnn import LensCNN
        self.det = LensCNN()
        self.det.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
        self.det.eval()
        self.reg = None
        if reg_ckpt and os.path.exists(reg_ckpt):
            self.reg = LensCNN()
            self.reg.load_state_dict(torch.load(reg_ckpt, map_location="cpu",
                                                weights_only=False)["state_dict"])
            self.reg.eval()

    @torch.no_grad()
    def score(self, stamps, batch=256, tta=True):
        from src.dataset.transforms import prepare_eval
        from src.model.lens_cnn import predict_tta
        out_p, out_t = [], []
        for i in range(0, len(stamps), batch):
            x = torch.stack([prepare_eval(s) for s in stamps[i:i + batch]])
            if tta:
                p, _, _ = predict_tta(self.det, x)
            else:
                p = torch.sigmoid(self.det.forward_all(x)[0].squeeze(-1))
            out_p.append(p.numpy())
            if self.reg is not None:
                _, th, _ = predict_tta(self.reg, x)
                out_t.append(th.numpy())
        return np.concatenate(out_p), (np.concatenate(out_t) if out_t else None)


# --------------------------------------------------------------- helpers
def weighted_auc(y, s, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


def weighted_threshold(neg_s, neg_w, fpr):
    o = np.argsort(neg_s)[::-1]
    cw = np.cumsum(neg_w[o]) / neg_w.sum()
    i = int(np.searchsorted(cw, fpr, side="right"))
    return float(neg_s[o][min(i, len(o) - 1)])


def matching_weights(desc_pos, desc_neg):
    """Importance weights on negatives so their deflector descriptors match the positives'."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    D = np.vstack([desc_pos, desc_neg])
    lab = np.r_[np.ones(len(desc_pos)), np.zeros(len(desc_neg))]
    sc = StandardScaler().fit(D)
    Z = PolynomialFeatures(2, include_bias=False).fit_transform(sc.transform(D))
    clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(Z, lab)
    p = clf.predict_proba(Z[len(desc_pos):])[:, 1]
    w = np.clip(p / np.clip(1 - p, 1e-6, None), 0, None)
    w = np.clip(w / w.mean(), 0, 20)
    ess = w.sum() ** 2 / (w ** 2).sum()
    return w / w.mean(), float(ess)


def desc_matrix(stamps):
    rows = [deflector_descriptors(s, 0.262) for s in stamps]
    D = np.array([[r["core_mag"], r["core_col_rb"], r["core_col_rm"],
                   np.log10(max(r["central_sigma"], 1.0))] for r in rows])
    return np.nan_to_num(D, nan=0.0, posinf=30, neginf=0)


def depth_matrix(stamps):
    """log10 sky noise per band: a proxy for imaging depth and survey region."""
    from src.glass.quality import robust_sky
    return np.log10(np.array([robust_sky(s)[1] for s in stamps]))


def detection_block(pos_s, neg_s, neg_w=None, boot=True):
    y = np.r_[np.ones(len(pos_s)), np.zeros(len(neg_s))]
    s = np.r_[pos_s, neg_s]
    if neg_w is None:
        return MT.detection_report(y, s, FPRS, boot=boot)
    w = np.r_[np.ones(len(pos_s)), neg_w * len(neg_s) / neg_w.sum()]
    out = {"n_pos": int(len(pos_s)), "n_neg": int(len(neg_s)), "auc": weighted_auc(y, s, w)}
    for f in FPRS:
        thr = weighted_threshold(neg_s, neg_w, f)
        out[f"tpr@{f:g}"] = float((pos_s > thr).mean())
        out[f"tpr@{f:g}_threshold"] = thr
    if boot:
        rng = np.random.default_rng(0)
        vals = []
        for _ in range(500):
            ip = rng.integers(0, len(pos_s), len(pos_s))
            ineg = rng.integers(0, len(neg_s), len(neg_s))
            yy = np.r_[np.ones(len(ip)), np.zeros(len(ineg))]
            ss = np.r_[pos_s[ip], neg_s[ineg]]
            ww = np.r_[np.ones(len(ip)), neg_w[ineg]]
            vals.append(weighted_auc(yy, ss, ww))
        out["auc_lo"], out["auc_hi"] = float(np.percentile(vals, 16)), float(np.percentile(vals, 84))
    return out



def arc_features(stamps):
    """
    Hand-crafted lens features, RingFinder in spirit: colour, significance and
    extent of the non-axisymmetric excess light at 1-4" (the deflector removed
    by an azimuthal median), plus the deflector's own descriptors.
    """
    from src.glass.calibrate_sims import excess_light
    rows = []
    for st in stamps:
        e = excess_light(st)
        d = deflector_descriptors(st, 0.262)
        if e is None:
            e = {"g_r": 1.3, "r_z": 0.8, "excess_snr": 1.0, "excess_px": 1}
            found = 0.0
        else:
            found = 1.0
        rows.append([np.clip(e["g_r"], -2, 4), np.clip(e["r_z"], -2, 4),
                     np.log10(max(e["excess_snr"], 1.0)), np.log10(max(e["excess_px"], 1)),
                     found, d["core_mag"], d["core_col_rb"], d["core_col_rm"],
                     np.log10(max(d["central_sigma"], 1.0))])
    return np.nan_to_num(np.array(rows, float), nan=0.0, posinf=30.0, neginf=-5.0)


def feature_baseline(X, meta, sets, test_feats, plain_mask, n_train=6000, seed=0,
                     D_sets=None, plain_D=None):
    """Logistic regression on ``arc_features``, trained on the training split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    tr = meta[meta["split"] == "train"]
    tr = tr.sample(n=min(n_train, len(tr)), random_state=seed)
    F = arc_features([np.asarray(X[r], dtype=np.float32) for r in tr["row"]])
    y = tr["label"].to_numpy().astype(int)
    sc = StandardScaler().fit(F)
    pf = PolynomialFeatures(2, include_bias=False)
    clf = LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced").fit(
        pf.fit_transform(sc.transform(F)), y)

    def score(Fm):
        return clf.predict_proba(pf.transform(sc.transform(Fm)))[:, 1]

    st = score(test_feats)
    out = {"n_train": int(len(tr))}
    for k in ("huang", "slacs_a", "castles"):
        sp = score(arc_features(sets[k]))
        out[k] = {"plain": detection_block(sp, st[plain_mask])}
        if D_sets is not None:
            wm, _ = matching_weights(D_sets[k], plain_D)
            out[k]["matched"] = detection_block(sp, st[plain_mask], wm)
    return out, st

def load_dir(pattern):
    paths = sorted(glob.glob(pattern))
    return [np.load(p).astype(np.float32) for p in paths], \
        [os.path.splitext(os.path.basename(p))[0] for p in paths]


# ------------------------------------------------------------------ main
def evaluate(ensemble=ENSEMBLE_PATH, max_test=None, tta="d4"):
    os.makedirs(REPORT, exist_ok=True)
    t_start = time.time()
    gp = GlassPredictor.load(ensemble, tta=tta)
    v1 = V1Scorer()
    X, meta = load_bank()
    te = BankDataset("test", train_mode=False, bank=(X, meta))
    tm = te.meta.copy()
    if max_test and len(tm) > max_test:
        # Explicit per-group sampling: pandas 3's groupby.apply drops the
        # grouping column, which every downstream mask relies on.
        keep = []
        for _, d in tm.groupby("group"):
            keep.append(d.sample(n=min(len(d), max(150, int(max_test * len(d) / len(tm)))),
                                 random_state=0).index)
        tm = tm.loc[sorted(np.concatenate(keep))].reset_index(drop=True)
    test_stamps = [np.asarray(X[r], dtype=np.float32) for r in tm["row"]]
    print(f"test split: {len(test_stamps)} stamps; {tm.groupby('group').size().to_dict()}",
          flush=True)

    huang, huang_names = load_dir(os.path.join(config.PROJECT_ROOT, "data/cutouts/huang/*.npy"))
    slacs_a, sa_names = load_dir(os.path.join(config.LENS_CUTOUT_DIR, "A_*.npy"))
    slacs_x, _ = load_dir(os.path.join(config.LENS_CUTOUT_DIR, "X_*.npy"))
    castles, c_names = load_dir(os.path.join(config.PROJECT_ROOT, "data/cutouts/castles/*.npy"))
    search, s_names = load_dir(os.path.join(config.SEARCH_CUTOUT_DIR, "*.npy"))

    # The draft paper's exact negative set: v1's test split negatives (217
    # companion-injected galaxies + 9 SLACS grade X), for a like-for-like check
    # of its published real-lens AUCs (v1 Huang 0.740 is reproduced exactly).
    v1man = pd.read_csv(config.MANIFEST_PATH)
    v1neg = v1man[(v1man["split"] == "test") & (v1man["label"] == 0)]
    v1paper = [np.load(os.path.join(config.PROJECT_ROOT, pth)).astype(np.float32)
               for pth in v1neg["path"]]

    sets = {"test": test_stamps, "huang": huang, "slacs_a": slacs_a, "slacs_x": slacs_x,
            "castles": castles, "search": search, "v1paper_neg": v1paper}
    names = {"huang": huang_names, "slacs_a": sa_names, "castles": c_names, "search": s_names}

    scores = {"v2": {}, "v1": {}}
    frames = {}
    for k, st in sets.items():
        t0 = time.time()
        df = gp.score_stamps(st, names.get(k), qc=(k != "test"))
        frames[k] = df
        scores["v2"][k] = df["score"].to_numpy()
        p1, th1 = v1.score(st)
        scores["v1"][k] = p1
        frames[k]["v1_score"] = p1
        if th1 is not None:
            frames[k]["v1_theta_e"] = th1
        print(f"  scored {k:8s} n={len(st):5d} in {time.time() - t0:5.1f}s", flush=True)

    g = tm["group"].to_numpy()
    kind = tm["kind"].astype(str).to_numpy()
    neg_masks = {"plain": g == "plain",
                 "hard": tm["label"].to_numpy() == 0,
                 "companion": kind == "companion"}
    res = {"model_v2": gp.model_id, "model_v1": "lens_cnn_detect.pt",
           "tta": tta, "n_test": int(len(tm)), "counts": {}}

    # Deflector descriptors for population matching and the baseline.
    D_test = desc_matrix(test_stamps)
    D_sets = {k: desc_matrix(sets[k]) for k in ("huang", "slacs_a", "castles", "v1paper_neg")}
    plain_D = D_test[neg_masks["plain"]]
    # Deflector descriptors + imaging depth, for the stricter matched set.
    N_test = depth_matrix([test_stamps[i] for i in np.where(neg_masks["plain"])[0]])
    DN_sets = {k: np.hstack([D_sets[k], depth_matrix(sets[k])])
               for k in ("huang", "slacs_a", "castles")}
    plain_DN = np.hstack([plain_D, N_test])

    # ---------------- real-lens detection
    real = {}
    for pos_name in ("huang", "slacs_a", "castles"):
        w_match, ess = matching_weights(D_sets[pos_name], plain_D)
        w_match_v1, ess_v1 = matching_weights(D_sets[pos_name], D_sets["v1paper_neg"])
        w_match_dn, ess_dn = matching_weights(DN_sets[pos_name], plain_DN)
        real[pos_name] = {"n": len(sets[pos_name]), "matched_effective_n": ess,
                          "v1paper_matched_effective_n": ess_v1,
                          "matched_depth_effective_n": ess_dn}
        for model in ("v2", "v1"):
            ps = scores[model][pos_name]
            ts = scores[model]["test"]
            blk = {"plain": detection_block(ps, ts[neg_masks["plain"]]),
                   "matched": detection_block(ps, ts[neg_masks["plain"]], w_match),
                   "matched_depth": detection_block(ps, ts[neg_masks["plain"]], w_match_dn),
                   "hard": detection_block(ps, ts[neg_masks["hard"]])}
            v1neg = np.r_[ts[neg_masks["companion"]], scores[model]["slacs_x"]]
            blk["v1style"] = detection_block(ps, v1neg)
            blk["v1paper"] = detection_block(ps, scores[model]["v1paper_neg"])
            blk["v1paper_matched"] = detection_block(ps, scores[model]["v1paper_neg"],
                                                     w_match_v1)
            real[pos_name][model] = blk
    res["real_lenses"] = real

    # Seed variability: each ensemble member alone, against plain galaxies.
    ml_test = frames["test"].attrs.get("member_logits")
    if ml_test is not None and len(ml_test) > 1:
        per = {}
        for pos_name in ("huang", "slacs_a", "castles"):
            ml = frames[pos_name].attrs["member_logits"]
            aucs, tprs = [], []
            for i in range(len(ml)):
                b = detection_block(ml[i], ml_test[i][neg_masks["plain"]], boot=False)
                aucs.append(b["auc"])
                tprs.append(b["tpr@0.01"])
            per[pos_name] = {"member_auc": aucs, "member_tpr@0.01": tprs,
                             "auc_mean": float(np.mean(aucs)),
                             "auc_seed_sd": float(np.std(aucs, ddof=1)),
                             "tpr@0.01_seed_sd": float(np.std(tprs, ddof=1))}
        sim_m = g == "sim"
        per["simulated_vs_hard"] = {"member_auc": [
            MT.safe_auc(np.r_[np.ones(sim_m.sum()), np.zeros(neg_masks["hard"].sum())],
                        np.r_[ml_test[i][sim_m], ml_test[i][neg_masks["hard"]]])
            for i in range(len(ml_test))]}
        res["seed_variability"] = per

    # Recall at the v2 deployed thresholds (fixed on validation, not on test).
    thr = gp.cal.get("thresholds", {})
    res["v2_operating_points"] = {}
    for band in ("candidate", "high", "very_high"):
        if band not in thr:
            continue
        t_ = thr[band]["score"]
        row = {"threshold": t_, "val_fpr": thr[band]["fpr"],
               "test_fpr_plain": float((scores["v2"]["test"][neg_masks["plain"]] > t_).mean()),
               "test_fpr_hard": float((scores["v2"]["test"][neg_masks["hard"]] > t_).mean())}
        for k in ("huang", "slacs_a", "castles"):
            n_ = len(scores["v2"][k])
            kk = int((scores["v2"][k] > t_).sum())
            p_, lo, hi = MT.wilson(kk, n_)
            row[f"recall_{k}"] = p_
            row[f"recall_{k}_lo"], row[f"recall_{k}_hi"] = lo, hi
        res["v2_operating_points"][band] = row

    # ---------------- non-deep baseline (how much does the CNN add?)
    t0 = time.time()
    test_feats = arc_features(test_stamps)
    res["arc_feature_baseline"], fb_test = feature_baseline(X, meta, sets, test_feats,
                                                            neg_masks["plain"],
                                                            D_sets=D_sets, plain_D=plain_D)
    sim_ = g == "sim"
    res["arc_feature_baseline"]["simulated_vs_hard"] = detection_block(
        fb_test[sim_], fb_test[neg_masks["hard"]], boot=False)
    print(f"  feature baseline in {time.time() - t0:.0f}s", flush=True)

    # ---------------- false positives by contaminant class, matched operating point
    fp = {}
    for model in ("v2", "v1"):
        ts = scores[model]["test"]
        t1 = MT.threshold_at_fpr(ts[neg_masks["plain"]], 0.01)
        t10 = MT.threshold_at_fpr(ts[neg_masks["plain"]], 0.10)
        rows = {}
        for kname in sorted(set(kind[tm["label"].to_numpy() == 0])):
            sel = kind == kname
            rows[kname] = {"n": int(sel.sum()), "fp_rate_at_plain1pct": float((ts[sel] > t1).mean()),
                           "fp_rate_at_plain10pct": float((ts[sel] > t10).mean())}
        rows["slacs_grade_x"] = {"n": len(scores[model]["slacs_x"]),
                                 "fp_rate_at_plain1pct": float((scores[model]["slacs_x"] > t1).mean()),
                                 "fp_rate_at_plain10pct": float((scores[model]["slacs_x"] > t10).mean())}
        fp[model] = rows
    res["false_positives_by_class"] = fp

    # ---------------- simulated test
    sim = g == "sim"
    simres = {}
    for model in ("v2", "v1"):
        ts = scores[model]["test"]
        simres[model] = {"vs_hard": detection_block(ts[sim], ts[neg_masks["hard"]]),
                         "vs_plain": detection_block(ts[sim], ts[neg_masks["plain"]])}
        t1 = MT.threshold_at_fpr(ts[neg_masks["hard"]], 0.01)
        comp = {}
        for col, bins in (("theta_e", [0.5, 0.9, 1.2, 1.5, 2.0, 2.5, 3.5]),
                          ("arc_snr", [1, 5, 10, 20, 40, 80, 1e4])):
            v = pd.to_numeric(tm.loc[sim, col], errors="coerce").to_numpy()
            hit = ts[sim] > t1
            rows = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                s_ = (v >= lo) & (v < hi)
                k_, n_ = int(hit[s_].sum()), int(s_.sum())
                p_, l_, h_ = MT.wilson(k_, n_)
                rows.append({"lo": lo, "hi": hi, "n": n_, "completeness": p_, "lo68": l_, "hi68": h_})
            comp[col] = rows
        kinds = tm.loc[sim, "kind"].astype(str).to_numpy()
        comp["by_source"] = {kk: float((ts[sim][kinds == kk] > t1).mean())
                             for kk in np.unique(kinds)}
        simres[model]["completeness_at_hard1pct"] = comp
    res["simulated"] = simres

    # ---------------- deflector-only baseline (how much is population?)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    trm = meta[(meta["split"] == "train") & meta["kind"].isin(["plain", "lenses_train"])]
    cols = ["core_mag", "core_col_rb", "core_col_rm", "central_sigma"]
    if all(c in trm for c in cols):
        Dtr = np.array(trm[cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
        Dtr[:, 3] = np.log10(np.clip(Dtr[:, 3], 1, None))
        ok = np.isfinite(Dtr).all(1)
        ytr = (trm["kind"] == "lenses_train").to_numpy().astype(int)
        sc = StandardScaler().fit(Dtr[ok])
        pf = PolynomialFeatures(2, include_bias=False)
        clf = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(
            pf.fit_transform(sc.transform(Dtr[ok])), ytr[ok])
        base = {}
        for k in ("huang", "slacs_a", "castles"):
            sp = clf.predict_proba(pf.transform(sc.transform(D_sets[k])))[:, 1]
            sn = clf.predict_proba(pf.transform(sc.transform(plain_D)))[:, 1]
            base[k] = detection_block(sp, sn)
            sv = clf.predict_proba(pf.transform(sc.transform(D_sets["v1paper_neg"])))[:, 1]
            base[k + "_vs_v1paper"] = detection_block(sp, sv)
        res["deflector_only_baseline"] = base

    # ---------------- parameter recovery (simulated test lenses)
    df = frames["test"]
    pr = {}
    tt = pd.to_numeric(tm["theta_e"], errors="coerce").to_numpy()
    tmin = pd.to_numeric(tm.get("theta_e_minor"), errors="coerce").to_numpy()
    ok = sim & np.isfinite(tt)
    pred, sig = df["theta_e"].to_numpy(), df["theta_e_sigma"].to_numpy()
    r = pred[ok] - tt[ok]
    z = r / np.maximum(sig[ok], 1e-6)
    pr["theta_e"] = {"n": int(ok.sum()), "rmse": float(np.sqrt(np.mean(r ** 2))),
                     "bias": float(np.mean(r)), "scatter": float(np.std(r, ddof=1)),
                     "frac_rmse": float(np.sqrt(np.mean((r / tt[ok]) ** 2))),
                     "pearson_r": float(np.corrcoef(pred[ok], tt[ok])[0, 1]),
                     "null_rmse": float(np.std(tt[ok])),
                     "z_std": float(np.std(z)), "coverage_1sigma": float((np.abs(z) < 1).mean()),
                     "coverage_2sigma": float((np.abs(z) < 2).mean())}
    if "v1_theta_e" in df:
        r1 = df["v1_theta_e"].to_numpy()[ok] - tmin[ok]
        pr["theta_e_v1_semi_minor_convention"] = {
            "rmse": float(np.sqrt(np.mean(r1 ** 2))), "bias": float(np.mean(r1)),
            "pearson_r": float(np.corrcoef(df["v1_theta_e"].to_numpy()[ok], tmin[ok])[0, 1])}
    qt = pd.to_numeric(tm["lens_q"], errors="coerce").to_numpy()
    rq = df["q"].to_numpy()[ok] - qt[ok]
    pr["q"] = {"rmse": float(np.sqrt(np.mean(rq ** 2))), "bias": float(np.mean(rq)),
               "pearson_r": float(np.corrcoef(df["q"].to_numpy()[ok], qt[ok])[0, 1]),
               "null_rmse": float(np.std(qt[ok]))}
    e1t = pd.to_numeric(tm["e1"], errors="coerce").to_numpy()
    e2t = pd.to_numeric(tm["e2"], errors="coerce").to_numpy()
    et = np.hypot(e1t, e2t)
    sel = ok & (et > 0.1)
    pat = np.degrees(0.5 * np.arctan2(e2t, e1t)) % 180
    dpa = np.abs(((df["pa_deg_image"].to_numpy() - pat) + 90) % 180 - 90)
    pr["position_angle"] = {"n_with_e_gt_0.1": int(sel.sum()),
                            "median_abs_error_deg": float(np.median(dpa[sel])),
                            "frac_within_20deg": float((dpa[sel] < 20).mean())}
    ep = df["ellipticity"].to_numpy()
    pr["ellipticity"] = {"rmse": float(np.sqrt(np.mean((ep[ok] - et[ok]) ** 2))),
                         "null_rmse": float(np.std(et[ok])),
                         "pearson_r": float(np.corrcoef(ep[ok], et[ok])[0, 1])}

    # Is the position angle measured from the lensing, or read off the light?
    # The simulator aligns mass with light (+/-15 deg) in 70% of lenses, so a
    # network that only measured the galaxy's light would still score well.
    # Score it on the lenses whose mass orientation differs from the light's.
    from src.glass.simulate import light_shape
    plain_rows = tm[tm["kind"] == "plain"].set_index("parent")["row"].to_dict()
    pa_light = np.full(len(tm), np.nan)
    q_light = np.full(len(tm), np.nan)
    for i in np.where(sel)[0]:
        r_ = plain_rows.get(tm["parent"].iloc[i])
        if r_ is None:
            continue
        ql, pl = light_shape(np.asarray(X[r_], dtype=np.float32), 0.262)
        pa_light[i] = np.degrees(pl) % 180
        q_light[i] = ql
    d_ml = np.abs(((pat - pa_light) + 90) % 180 - 90)
    d_pl = np.abs(((df["pa_deg_image"].to_numpy() - pa_light) + 90) % 180 - 90)
    indep = sel & np.isfinite(d_ml) & (d_ml > 30) & (q_light < 0.93)
    aligned = sel & np.isfinite(d_ml) & (d_ml < 15) & (q_light < 0.93)
    pr["position_angle_vs_light"] = {
        "n_mass_misaligned_gt30": int(indep.sum()),
        "median_error_vs_mass_misaligned": float(np.median(dpa[indep])) if indep.any() else None,
        "median_offset_from_light_misaligned": float(np.median(d_pl[indep])) if indep.any() else None,
        "n_mass_aligned_lt15": int(aligned.sum()),
        "median_error_vs_mass_aligned": float(np.median(dpa[aligned])) if aligned.any() else None,
        "note": "random guessing gives a median error of 45 deg"}
    gt = np.hypot(pd.to_numeric(tm["shear_g1"], errors="coerce"),
                  pd.to_numeric(tm["shear_g2"], errors="coerce")).to_numpy()
    pr["shear"] = {"rmse": float(np.sqrt(np.mean((df["shear"].to_numpy()[ok] - gt[ok]) ** 2))),
                   "null_rmse": float(np.std(gt[ok])),
                   "pearson_r": float(np.corrcoef(df["shear"].to_numpy()[ok], gt[ok])[0, 1])}
    snt = np.log10(pd.to_numeric(tm["arc_snr"], errors="coerce").to_numpy())
    rs = np.log10(df["arc_snr"].to_numpy())[ok] - snt[ok]
    pr["arc_snr_dex"] = {"rmse": float(np.sqrt(np.mean(rs ** 2))), "bias": float(np.mean(rs)),
                         "pearson_r": float(np.corrcoef(np.log10(df["arc_snr"].to_numpy())[ok],
                                                        snt[ok])[0, 1])}
    cfg_t = pd.to_numeric(tm["config"], errors="coerce").to_numpy()
    names_ = ["ring", "arc", "single", "point"]
    cfg_p = df["configuration"].map({n: i for i, n in enumerate(names_)}).to_numpy()
    cm = np.zeros((4, 4), int)
    for a, b in zip(cfg_t[ok].astype(int), cfg_p[ok].astype(int)):
        cm[a, b] += 1
    pr["configuration"] = {"accuracy": float(np.trace(cm) / cm.sum()), "confusion": cm.tolist(),
                           "labels": names_}
    res["parameter_recovery"] = pr

    # SLACS: predicted vs published Einstein radius.
    sl = pd.read_csv(config.SLACS_CATALOG)
    sl["key"] = "A_" + sl["name"].astype(str)
    m = frames["slacs_a"].merge(sl[["key", "theta_e", "q_sie"]].rename(
        columns={"theta_e": "theta_pub"}), left_on="name", right_on="key", how="inner")
    m = m[np.isfinite(m["theta_pub"])]
    if len(m) > 5:
        res["slacs_theta_e"] = {
            "n": int(len(m)),
            "v2": {"pearson_r": float(np.corrcoef(m["theta_e"], m["theta_pub"])[0, 1]),
                   "rmse": float(np.sqrt(np.mean((m["theta_e"] - m["theta_pub"]) ** 2))),
                   "median_pred": float(m["theta_e"].median())},
            "v1": ({"pearson_r": float(np.corrcoef(m["v1_theta_e"], m["theta_pub"])[0, 1]),
                    "rmse": float(np.sqrt(np.mean((m["v1_theta_e"] - m["theta_pub"]) ** 2)))}
                   if "v1_theta_e" in m else None),
            "published_median": float(m["theta_pub"].median())}

    # ---------------- calibration (balanced resample of test)
    y = tm["label"].to_numpy().astype(int)
    rng = np.random.default_rng(0)
    pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
    k = min(len(pos_i), len(neg_i))
    bal = np.concatenate([rng.choice(pos_i, k, False), rng.choice(neg_i, k, False)])
    cal = {}
    for model in ("v2", "v1"):
        e, rows = MT.expected_calibration_error(y[bal], scores[model]["test"][bal])
        cal[model] = {"ece_balanced": e, "reliability": rows}
    res["calibration"] = cal

    # ---------------- invariance probes and matched pairs (v2 and v1)
    res["invariance"] = invariance_probes(gp, v1, tm, test_stamps)
    res["matched_pairs"] = matched_pairs(tm, scores)

    # ---------------- speed
    res["speed_ms_per_stamp"] = speed(gp, v1, test_stamps[:256])

    # ---------------- galleries of the top of each ranking
    from src.glass.figures import gallery
    for k, title in (("huang", "Huang+21 lenses ranked by GLASS v2 (top 12)"),
                     ("search", "Held-out SDSS galaxies ranked by GLASS v2 (top 12)"),
                     ("castles", "CASTLES lensed quasars ranked by GLASS v2")):
        fr = frames[k].copy()
        fr["stamp_index"] = np.arange(len(fr))
        gallery(sets[k], gp.rank(fr), os.path.join(REPORT, f"gallery_{k}.png"), title)

    # ---------------- search demo
    sdf = gp.rank(frames["search"])
    res["search"] = {"n": len(sdf), "n_candidate": int((sdf["band"] != "below").sum()),
                     "n_high": int((sdf["band"] == "high").sum()),
                     "top": sdf.head(10)[["rank", "name", "score", "fpr_plain", "band",
                                          "theta_e", "configuration"]].to_dict("records")}
    sdf.to_csv(os.path.join(REPORT, "search_ranked.csv"), index=False)
    for k in ("huang", "slacs_a", "castles"):
        gp.rank(frames[k]).to_csv(os.path.join(REPORT, f"scored_{k}.csv"), index=False)
    out_test = tm[["row", "kind", "group", "label", "theta_e", "lens_q", "arc_snr"]].copy()
    out_test["v2_score"] = scores["v2"]["test"]
    out_test["v1_score"] = scores["v1"]["test"]
    for c in ("theta_e", "theta_e_sigma", "q", "ellipticity", "configuration"):
        out_test[f"v2_pred_{c}"] = df[c].to_numpy()
    out_test.to_csv(os.path.join(REPORT, "scored_test.csv"), index=False)
    res["seconds"] = round(time.time() - t_start, 1)

    with open(os.path.join(REPORT, "evaluation.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    from src.glass.figures import make_all
    make_all(res, frames, scores, tm)
    return res


def invariance_probes(gp, v1, tm, stamps, n=400):
    """Score changes under perturbations that carry no lensing information."""
    rng = np.random.default_rng(1)
    idx = rng.choice(len(stamps), min(n, len(stamps)), replace=False)
    base = [stamps[i] for i in idx]
    y = tm["label"].to_numpy()[idx]

    def per_band(f):
        return [s * np.array(f, np.float32) for s in base]

    def noisy(k):
        out = []
        for s in base:
            from src.glass.quality import robust_sky
            _, sig = robust_sky(s)
            out.append(s + rng.normal(0, 1, s.shape).astype(np.float32) * sig * k)
        return out

    probes = {"flux_x0.5": per_band([0.5, 0.5, 0.5]), "flux_x2": per_band([2, 2, 2]),
              "redder_(z_x1.5)": per_band([1.5, 1, 1]), "bluer_(g_x1.5)": per_band([1, 1, 1.5]),
              "noise_+0.5sigma": noisy(0.5), "shift_3px": [np.roll(s, 3, axis=1) for s in base]}
    p2 = gp.score_stamps(base, qc=False)["score"].to_numpy()
    p1, _ = v1.score(base)
    out = {}
    for name, st in probes.items():
        q2 = gp.score_stamps(st, qc=False)["score"].to_numpy()
        q1, _ = v1.score(st)
        out[name] = {"v2_mean_abs_change": float(np.mean(np.abs(q2 - p2))),
                     "v1_mean_abs_change": float(np.mean(np.abs(q1 - p1))),
                     "v2_auc_change": MT.safe_auc(y, q2) - MT.safe_auc(y, p2),
                     "v1_auc_change": MT.safe_auc(y, q1) - MT.safe_auc(y, p1)}
    return out


def matched_pairs(tm, scores):
    """Does a lens outrank its own parent's negatives (same galaxy, same noise)?"""
    out = {}
    for model in ("v2", "v1"):
        s = scores[model]["test"]
        df = pd.DataFrame({"parent": tm["parent"].to_numpy(), "kind": tm["kind"].astype(str).to_numpy(),
                           "s": s})
        res = {}
        for neg in ("plain", "companion"):
            wins, total = 0, 0
            for _, grp in df.groupby("parent"):
                lens = grp[grp["kind"].str.startswith("sim_")]["s"].to_numpy()
                ng = grp[grp["kind"] == neg]["s"].to_numpy()
                if len(lens) and len(ng):
                    wins += int((lens[:, None] > ng[None, :]).sum())
                    total += lens.size * ng.size
            p_, lo, hi = MT.wilson(wins, total)
            res[f"lens_beats_{neg}"] = {"fraction": p_, "lo": lo, "hi": hi, "pairs": total}
        out[model] = res
    return out


def speed(gp, v1, stamps):
    out = {}
    for tta in ("none", "d4"):
        gp.tta = tta
        t0 = time.time()
        gp.score_stamps(stamps, qc=False)
        out[f"v2_ensemble_{len(gp.models)}x_{tta}"] = (time.time() - t0) / len(stamps) * 1000
    gp.tta = "d4"
    for tta in (False, True):
        t0 = time.time()
        v1.score(stamps, tta=tta)
        out[f"v1_{'d4' if tta else 'none'}"] = (time.time() - t0) / len(stamps) * 1000
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ensemble", default=ENSEMBLE_PATH)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--tta", default="d4")
    ap.add_argument("--report-dir", default=None,
                    help="write results and figures here instead of reports/glass "
                         "(e.g. to evaluate an archived model on the current test split)")
    args = ap.parse_args()
    if args.report_dir:
        global REPORT
        import src.glass.figures as figs
        REPORT = figs.REPORT = args.report_dir
        os.makedirs(REPORT, exist_ok=True)
    res = evaluate(args.ensemble, args.max_test, args.tta)
    print(json.dumps({k: res[k] for k in ("real_lenses",) if k in res}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
