"""
GlassPredictor: score, measure and rank strong-lens candidates.

    from src.glass.predict import GlassPredictor
    gp = GlassPredictor.load()                 # default ensemble + calibration
    df = gp.score_catalog("targets.csv")       # any CSV/FITS/VOTable with RA/Dec
    df = gp.score_coords(150.1, 2.2)
    df = gp.score_files("some/dir")

Every row of the output carries:

  score              calibrated P(lens) for equal priors (balanced), 0-1
  score_lo/score_hi  68% range from the ensemble's disagreement
  p_lens_sky         the same probability for a stated sky prevalence
                     (default 1 in 1000), which is what "probability" should
                     mean for a survey search
  fpr_plain          fraction of ordinary massive galaxies (validation) that
                     score at least this high; x 10,000 = false candidates
                     expected per 10,000 targets
  band               high (<= 1% FPR) / candidate (<= 10%) / below
  rank               1 = most lens-like
  theta_e (+sigma)   area-equivalent Einstein radius, arcsec
  pa_deg (+sigma)    orientation, degrees east of north. Measured to follow
                     the deflector's LIGHT (median 8 deg from it), not the
                     mass: where the simulated mass is misaligned with the
                     light it is ~50 deg from the mass. Use it as the galaxy's
                     orientation, not as a lens-model measurement.
  q, ellipticity, shear, shear_pa_deg   EXPERIMENTAL. Ground-based imaging does
                     not constrain mass shape or external shear (test-set
                     correlations r <= 0.35, RMSE barely better than guessing
                     the mean); reported for completeness, do not quote them.
  arc_snr (+range)   predicted peak S/N of the lensed light
  p_ring / p_arc / p_single / p_point, configuration
  sigma_v, mass_e (+sigma)   when lens and source redshifts are supplied
  ood_percentile     how unlike the validation data the stamp is (>= 0.995
                     flagged: score not trustworthy)
  artefact, artefact_reason, central_sigma   image QC
  theta_extrapolated  theta_E outside the trained range

Physical outputs are reported for every object but are only meaningful where
the object is a lens; they are what the network would measure *if* it is.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src import config
from src.glass import model as M
from src.glass import preprocess
from src.glass.quality import assess
from src.glass.surveys import SurveyProfile, get_profile

MODEL_DIR = os.path.join(config.MODEL_DIR, "glass")
ENSEMBLE_PATH = os.path.join(MODEL_DIR, "ensemble.json")

C_KM_S = 299792.458


def load_member(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != "glass-v2":
        raise ValueError(f"{path} is not a GLASS v2 checkpoint")
    m = M.build_model(ck["model_config"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class GlassPredictor:
    def __init__(self, members, calibration=None, device="cpu", tta="d4", crops=False):
        self.device = torch.device(device)
        self.models, self.ckpts = [], []
        for path in members:
            m, ck = load_member(path, self.device)
            self.models.append(m)
            self.ckpts.append(ck)
        self.member_paths = list(members)
        prof = [SurveyProfile.from_dict(c["survey"]) for c in self.ckpts]
        pre = [c["preprocess"] for c in self.ckpts]
        if any(not prof[0].compatible_with(p) for p in prof[1:]) or \
                any(json.dumps(p, sort_keys=True) != json.dumps(pre[0], sort_keys=True) for p in pre[1:]):
            raise ValueError("ensemble members disagree on survey or preprocessing")
        self.profile = prof[0]
        self.pre = pre[0]
        if (abs(self.pre["softening"] - preprocess.SOFTENING) > 1e-9 or
                abs(self.pre["max_sigma"] - preprocess.MAX_SIGMA) > 1e-9):
            raise ValueError("checkpoint preprocessing differs from src.glass.preprocess; "
                             "refusing to score with a mismatched stretch")
        self.cal = calibration or {}
        self.tta = tta
        self.crops = crops
        self._ood = None
        ood_path = self.cal.get("ood_path")
        if ood_path and os.path.exists(ood_path):
            z = np.load(ood_path)
            self._ood = {"mean": z["mean"], "prec": z["precision"], "q": z["d2_sorted"]}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, ensemble=ENSEMBLE_PATH, device="cpu", **kw):
        with open(ensemble, encoding="utf-8") as f:
            ens = json.load(f)
        base = os.path.dirname(os.path.abspath(ensemble))
        members = [os.path.join(base, m) if not os.path.isabs(m) else m for m in ens["members"]]
        cal = ens.get("calibration", {})
        if cal.get("ood_path") and not os.path.isabs(cal["ood_path"]):
            cal["ood_path"] = os.path.join(base, cal["ood_path"])
        return cls(members, cal, device=device, **kw)

    @property
    def model_id(self):
        return "+".join(f"{os.path.basename(p)}@e{c.get('epoch')}"
                        for p, c in zip(self.member_paths, self.ckpts))

    # --------------------------------------------------------------- core
    def _views(self):
        return M.D4_VIEWS if self.tta == "d4" else [(False, 0)]

    def _offsets(self, stamp_size):
        size = self.profile.input_size
        if not self.crops or stamp_size - size < 6:
            return [(0, 0)]
        return [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]

    @torch.no_grad()
    def raw(self, stamps, batch_size=128, want_features=False):
        """
        Per-member TTA-averaged outputs for a batch of (H, W, C) stamps.
        Returns dict of arrays with a leading member axis.
        """
        size = self.profile.input_size
        stamps = [np.asarray(s, dtype=np.float32) for s in stamps]
        per_member = []
        for m in self.models:
            chunks = []
            for i in range(0, len(stamps), batch_size):
                block = stamps[i:i + batch_size]
                acc = None
                offs = self._offsets(block[0].shape[0])
                for dy, dx in offs:
                    x = torch.stack([preprocess.eval_tensor(s, size, dy, dx) for s in block]).to(self.device)
                    r = M.predict_tta(m, x, self._views(), return_features=want_features)
                    r = {k: v.cpu().numpy() for k, v in r.items()}
                    acc = r if acc is None else {k: acc[k] + r[k] for k in acc}
                chunks.append({k: v / len(offs) for k, v in acc.items()})
            per_member.append({k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
        return {k: np.stack([pm[k] for pm in per_member]) for k in per_member[0]}

    def calibrated(self, logit):
        a = self.cal.get("platt", {}).get("a", 1.0)
        b = self.cal.get("platt", {}).get("b", 0.0)
        return _sigmoid(a * logit + b)

    def _survival(self, key, scores):
        surv = self.cal.get("survival")
        if not surv or key not in surv:
            return np.full(len(scores), np.nan)
        grid = np.asarray(surv["scores"])
        vals = np.asarray(surv[key])
        return np.interp(scores, grid, vals)

    def ood_percentile(self, feats):
        if self._ood is None:
            return np.full(len(feats), np.nan)
        d = feats - self._ood["mean"]
        d2 = np.einsum("ij,jk,ik->i", d, self._ood["prec"], d)
        q = self._ood["q"]
        return np.searchsorted(q, d2) / len(q)

    def score_stamps(self, stamps, names=None, extra=None, z_lens=None, z_source=None,
                     prior=1e-3, qc=True):
        """Score in-memory stamps; returns a DataFrame (not yet ranked)."""
        t0 = time.time()
        n = len(stamps)
        names = list(names) if names is not None else [f"obj{i}" for i in range(n)]
        r = self.raw(stamps, want_features=self._ood is not None)
        logit_m = r["logit"]                           # (members, n)
        mu = logit_m.mean(0)
        sd = logit_m.std(0) if len(self.models) > 1 else np.zeros(n)
        out = pd.DataFrame({"name": names})
        out["score"] = self.calibrated(mu)
        out["score_lo"] = self.calibrated(mu - sd)
        out["score_hi"] = self.calibrated(mu + sd)
        p = out["score"].to_numpy()
        out["p_lens_sky"] = prior * p / (prior * p + (1 - prior) * (1 - p))
        out["fpr_plain"] = self._survival("fpr_plain", p)
        out["fpr_hard"] = self._survival("fpr_all_neg", p)
        out["completeness_sim"] = self._survival("completeness_sim", p)
        th = self.cal.get("thresholds", {})
        hi = th.get("high", {}).get("score", np.inf)
        cand = th.get("candidate", {}).get("score", np.inf)
        out["band"] = np.where(p >= hi, "high", np.where(p >= cand, "candidate", "below"))
        out["logit"] = mu
        out["logit_member_std"] = sd
        out["logit_view_std"] = r["logit_view_std"].mean(0)

        def comb(key):
            m_ = r[key].mean(0)
            var = (r[key + "_sigma"] ** 2).mean(0) + (r[key].var(0) if len(self.models) > 1 else 0)
            return m_, np.sqrt(var)

        out["theta_e"], out["theta_e_sigma"] = comb("theta")
        out["q"], out["q_sigma"] = comb("q")
        out["q"] = out["q"].clip(M.Q_RANGE[0], 1.0)
        e1, e2 = r["e1"].mean(0), r["e2"].mean(0)
        g1, g2 = r["g1"].mean(0), r["g2"].mean(0)
        out["ellipticity"] = np.hypot(e1, e2)
        out["ellipticity_sigma"] = np.sqrt((r["e_sigma"] ** 2).mean(0) +
                                           0.5 * (r["e1"].var(0) + r["e2"].var(0)))
        phi = 0.5 * np.arctan2(e2, e1)                  # image frame, from +x to +y
        out["pa_deg_image"] = np.degrees(phi) % 180
        # Legacy/DES/SDSS viewer cutouts are north-up, east-left and numpy row 0
        # is the bottom (FITS convention): +x points west, +y north.
        out["pa_deg"] = np.degrees(np.arctan2(-np.cos(phi), np.sin(phi))) % 180
        out["pa_sigma_deg"] = np.degrees(0.5 * out["ellipticity_sigma"] /
                                         np.maximum(out["ellipticity"], 1e-3)).clip(upper=90)
        out["shear"] = np.hypot(g1, g2)
        out["shear_pa_deg"] = np.degrees(np.arctan2(-np.cos(0.5 * np.arctan2(g2, g1)),
                                                    np.sin(0.5 * np.arctan2(g2, g1)))) % 180
        lsnr, lsnr_s = comb("snr")
        out["arc_snr"] = 10 ** lsnr
        out["arc_snr_lo"] = 10 ** (lsnr - lsnr_s)
        out["arc_snr_hi"] = 10 ** (lsnr + lsnr_s)
        cp = r["config_prob"].mean(0)
        for i, nm in enumerate(M.CONFIG_NAMES):
            out[f"p_{nm}"] = cp[:, i]
        out["configuration"] = [M.CONFIG_NAMES[i] for i in cp.argmax(1)]
        out["theta_extrapolated"] = (out["theta_e"] < 0.6) | (out["theta_e"] > 3.3)
        if "features" in r:
            # Member 0's feature space only: different networks' features are
            # not aligned, so averaging them across members would be meaningless.
            out["ood_percentile"] = self.ood_percentile(r["features"][0])
        else:
            out["ood_percentile"] = np.nan
        out["ood_flag"] = out["ood_percentile"] >= 0.995

        if z_lens is not None and z_source is not None:
            zl = np.broadcast_to(np.asarray(z_lens, float), (n,))
            zs = np.broadcast_to(np.asarray(z_source, float), (n,))
            self._add_physics(out, zl, zs)

        if qc:
            q_rows = [assess(s, self.profile.pixel_scale, min_significance=0) for s in stamps]
            out["central_sigma"] = [q["central_sigma"] for q in q_rows]
            out["artefact"] = [q["artefact"] for q in q_rows]
            out["artefact_reason"] = [q["artefact_reason"] for q in q_rows]
        if extra is not None:
            extra = pd.DataFrame(extra).reset_index(drop=True)
            keep = [c for c in extra.columns if c not in out.columns]
            out = pd.concat([out, extra[keep]], axis=1)
        out.attrs["seconds"] = time.time() - t0
        # Per-member logits (members x n), for seed-variability reporting.
        out.attrs["member_logits"] = logit_m
        return out

    @staticmethod
    def _add_physics(out, zl, zs):
        from src.analysis.cosmology import einstein_mass
        from src.glass.simulate import comoving_distance
        ok = np.isfinite(zl) & np.isfinite(zs) & (zs > zl) & (zl > 0)
        th = out["theta_e"].to_numpy()
        ths = out["theta_e_sigma"].to_numpy()
        sig_v = np.full(len(th), np.nan)
        mass = np.full(len(th), np.nan)
        if ok.any():
            dl, ds = comoving_distance(zl[ok]), comoving_distance(zs[ok])
            ratio = (ds - dl) / ds
            rad = np.radians(th[ok] / 3600.0)
            sig_v[ok] = C_KM_S * np.sqrt(rad / (4 * np.pi * ratio))
            mass[ok] = np.asarray(einstein_mass(th[ok], zl[ok], zs[ok]), float)
        out["sigma_v"] = sig_v
        out["sigma_v_err"] = sig_v * 0.5 * ths / np.maximum(th, 1e-6)
        out["mass_e"] = mass
        out["mass_e_err"] = mass * 2 * ths / np.maximum(th, 1e-6)

    # ------------------------------------------------------------- inputs
    @staticmethod
    def rank(df):
        df = df.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df

    def score_files(self, paths, **kw):
        if isinstance(paths, str) and os.path.isdir(paths):
            paths = sorted(os.path.join(paths, f) for f in os.listdir(paths)
                           if f.endswith((".npy", ".fits", ".fits.fz", ".fit")))
        stamps, names = [], []
        for p in paths:
            stamps.append(self._read_file(p))
            names.append(os.path.splitext(os.path.basename(p))[0])
        df = self.score_stamps(stamps, names, extra=pd.DataFrame({"path": list(paths)}), **kw)
        return self.rank(df)

    def _read_file(self, path):
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32)
        from astropy.io import fits
        from src.glass.download import fits_cube_to_stamp
        with fits.open(path) as h:
            return fits_cube_to_stamp(h[0].data, self.profile)

    def score_coords(self, ra, dec, name=None, **kw):
        from src.glass.download import fetch_stamp
        stamp = fetch_stamp(float(ra), float(dec), self.profile)
        if stamp is None:
            raise RuntimeError(f"no {self.profile.name} cutout at ({ra}, {dec})")
        nm = name or f"{ra:.5f}{dec:+.5f}"
        return self.score_stamps([stamp], [nm], extra=pd.DataFrame({"ra": [ra], "dec": [dec]}),
                                 **kw)

    def score_catalog(self, source, cache_dir=None, workers=6, batch=256, z_lens_col=None,
                      z_source_col=None, z_source=None, prior=1e-3, limit=None,
                      ra_col=None, dec_col=None, name_col=None, progress=True):
        """
        Download (or reuse cached) stamps for every target and score them in
        batches. Unusable stamps (no coverage, no central source) are returned
        with ``status`` explaining why rather than silently dropped.
        """
        from concurrent.futures import ThreadPoolExecutor
        from src.glass.download import fetch_stamp
        from src.glass.tables import read_targets, safe_name

        targets = read_targets(source, ra_col, dec_col, name_col, limit)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        def get(rec):
            fn = os.path.join(cache_dir, safe_name(rec["name"]) + ".npy") if cache_dir else None
            if fn and os.path.exists(fn):
                return np.load(fn)
            s = fetch_stamp(rec["ra"], rec["dec"], self.profile)
            if s is not None and fn:
                np.save(fn, s)
            return s

        recs = targets.to_dict("records")
        results, failed = [], []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(recs), batch):
                chunk = recs[start:start + batch]
                stamps = list(pool.map(get, chunk))
                good = []
                for rec, s in zip(chunk, stamps):
                    if s is None:
                        failed.append({**rec, "status": "download_failed"})
                        continue
                    q = assess(s, self.profile.pixel_scale)
                    if not q["usable"]:
                        failed.append({**rec, "status": q["reject_reason"]})
                        continue
                    good.append((rec, s))
                if good:
                    ex = pd.DataFrame([g[0] for g in good])
                    zl = (pd.to_numeric(ex[z_lens_col], errors="coerce").to_numpy()
                          if z_lens_col and z_lens_col in ex else None)
                    zs = (pd.to_numeric(ex[z_source_col], errors="coerce").to_numpy()
                          if z_source_col and z_source_col in ex else
                          (np.full(len(ex), float(z_source)) if z_source else None))
                    df = self.score_stamps([g[1] for g in good], ex["name"],
                                           extra=ex.drop(columns=["name"]), prior=prior,
                                           z_lens=zl, z_source=zs if zl is not None else None)
                    df["status"] = "ok"
                    results.append(df)
                if progress:
                    done = min(start + batch, len(recs))
                    print(f"  scored {done}/{len(recs)} ({done / max(time.time() - t0, 1e-6):.2f}/s)",
                          flush=True)
        df = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
        df = self.rank(df) if len(df) else df
        if failed:
            df = pd.concat([df, pd.DataFrame(failed)], ignore_index=True)
        df.attrs["model_id"] = self.model_id
        df.attrs["columns_used"] = targets.attrs.get("columns_used")
        return df
