"""
Residual emission-line search in archival SDSS/BOSS fibre spectra.

SLACS (Bolton et al. 2006, 2008) and BELLS (Brownstein et al. 2012) found most of their
lenses this way: the SDSS fibre (3 arcsec across; 2 arcsec for BOSS) centred on a massive
galaxy also collects light from anything lensed within about an arcsecond of it, so a
background star-forming galaxy shows up as emission lines at a second, higher redshift.
This is strongest exactly where imaging is weakest: lenses whose arcs lie inside the
seeing disc of the deflector.

Three steps:

  locate  find each target's spectrum (plate, MJD, fibre, run2d) by SDSS photometric objID
          or by position, in the NOIRLab Data Lab copy of the SDSS DR17 SpecObj table
          (SkyServer is often unreachable from here);
  fetch   download the spec-lite file from the SDSS Science Archive Server (~0.2 MB);
  search  subtract SDSS's own best-fit model, remove any remaining smooth mismatch, and run
          a matched filter for [O II] 3726/3729 (as a doublet), H-beta, [O III] 5007 and
          H-alpha at every trial source redshift above the deflector's.

Each line's matched-filter S/N is divided by the robust scatter of that S/N along the same
spectrum, so "5" means five times the scatter this spectrum's residuals actually produce,
whatever the pipeline's noise model says. Pixels with bad-pixel flags, strong sky lines, or
the deflector's own emission lines are excluded.

A detection is a candidate, not a confirmation: it shows a second galaxy behind the
deflector inside the fibre, and only imaging can show that it is lensed.
"""

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

TAP_URL = "https://datalab.noirlab.edu/tap/sync"
SAS = "https://data.sdss.org/sas/dr17"
SPEC_DIR = os.path.join("data", "spectra", "sdss")
COLS = ("specobjid, bestobjid, plate, mjd, fiberid, run2d, z, zerr, zwarning, class, "
        "ra, dec, scienceprimary, instrument")
USER_AGENT = "GLASS lens finder (research; contact via repo)"

C_KMS = 299792.458
PIX_KMS = C_KMS * np.log(10) * 1e-4          # SDSS coadds: 1e-4 dex per pixel = 69.0 km/s

# Vacuum rest wavelengths (Angstrom); SDSS wavelengths are vacuum.
OII = (3727.092, 3729.875)
LINES = {"OII": float(np.mean(OII)), "Hb": 4862.683, "OIII": 5008.240, "Ha": 6564.610}
# Lines the deflector itself may emit; masked at its redshift (+-600 km/s).
FG_LINES = [3727.092, 3729.875, 3869.86, 4102.89, 4341.68, 4862.683, 4960.295, 5008.240,
            6302.05, 6365.54, 6549.86, 6564.61, 6585.27, 6718.29, 6732.67]
# Strong night-sky lines and the NaD sky blend (observed frame, Angstrom: centre, half-width).
SKY_LINES = [(5578.9, 6.0), (5894.6, 8.0), (6301.7, 6.0), (6365.5, 5.0), (7246.0, 5.0)]


# ----------------------------------------------------------------------------- locate

def tap(query, timeout=180, retries=3):
    """Run an ADQL query on the Data Lab TAP service; returns a DataFrame."""
    last = None
    for k in range(retries):
        try:
            # POST: an IN (...) list of a few hundred objIDs is too long for a URL
            r = requests.post(TAP_URL, data={"REQUEST": "doQuery", "LANG": "ADQL",
                                             "FORMAT": "csv", "QUERY": query},
                              headers={"User-Agent": USER_AGENT}, timeout=timeout)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text))
        except Exception as e:      # network hiccups: back off and retry
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"TAP query failed: {last}")


def locate_by_objid(objids, chunk=300):
    """Science-primary spectrum for each SDSS photometric objID (bestobjid)."""
    ids = [int(x) for x in pd.unique(pd.Series(objids).dropna().astype("int64"))]
    out = []
    for s in range(0, len(ids), chunk):
        q = (f"SELECT {COLS} FROM sdss_dr17.specobj WHERE scienceprimary = 1 AND "
             f"bestobjid IN ({','.join(str(i) for i in ids[s:s + chunk])})")
        out.append(tap(q))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def locate_by_position(targets, radius_arcsec=2.0):
    """
    Nearest science-primary spectrum within ``radius_arcsec`` of each row of ``targets``
    (columns name, ra, dec). Rows without one are dropped.
    """
    rows = []
    for rec in targets.to_dict("records"):
        q = (f"SELECT {COLS} FROM sdss_dr17.specobj WHERE scienceprimary = 1 AND "
             f"'t' = q3c_radial_query(ra, dec, {rec['ra']:.7f}, {rec['dec']:.7f}, "
             f"{radius_arcsec / 3600:.7f})")
        t = tap(q)
        if len(t):
            d = np.hypot((t["ra"] - rec["ra"]) * np.cos(np.radians(rec["dec"])),
                         t["dec"] - rec["dec"]) * 3600
            best = t.iloc[int(np.argmin(d))].to_dict()
            best["name"] = rec["name"]
            best["sep_arcsec"] = float(d.min())
            rows.append(best)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- fetch

def spec_filename(plate, mjd, fiber):
    return f"spec-{int(plate):04d}-{int(mjd)}-{int(fiber):04d}.fits"


def spec_url(plate, mjd, fiber, run2d):
    run2d = str(run2d).strip()
    survey = "sdss" if run2d in ("26", "103", "104") else "eboss"
    return (f"{SAS}/{survey}/spectro/redux/{run2d}/spectra/lite/{int(plate):04d}/"
            f"{spec_filename(plate, mjd, fiber)}")


def fetch(spectra, out_dir=SPEC_DIR, workers=4):
    """Download each located spectrum once; returns the paths (None where it failed)."""
    os.makedirs(out_dir, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    def one(rec):
        path = os.path.join(out_dir, spec_filename(rec["plate"], rec["mjd"], rec["fiberid"]))
        if os.path.exists(path) and os.path.getsize(path) > 10_000:
            return path
        url = spec_url(rec["plate"], rec["mjd"], rec["fiberid"], rec["run2d"])
        for k in range(4):
            try:
                r = session.get(url, timeout=120)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, path)
                return path
            except Exception:
                time.sleep(2 * (k + 1))
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, spectra.to_dict("records")))


# ----------------------------------------------------------------------------- search

def load(path):
    """spec-lite file -> dict of arrays (wave in vacuum Angstrom) and the pipeline redshift."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        c = h[1].data
        spall = h[2].data
        out = {k: np.asarray(c[k], dtype=float) for k in
               ("loglam", "flux", "ivar", "model", "sky", "wdisp")}
        out["and_mask"] = np.asarray(c["and_mask"])
        out["z"] = float(spall["Z"][0])
        out["class"] = str(spall["CLASS"][0]).strip()
    out["wave"] = 10 ** out["loglam"]
    return out


def _kernel(sig, sep=0.0):
    half = int(np.ceil(4 * sig + sep / 2)) + 1
    x = np.arange(-half, half + 1, dtype=float)
    if sep:
        return np.exp(-0.5 * ((x + sep / 2) / sig) ** 2) + np.exp(-0.5 * ((x - sep / 2) / sig) ** 2)
    return np.exp(-0.5 * (x / sig) ** 2)


def _robust_sd(x):
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _local_sd(snr, valid, window=401):
    """Robust scatter of ``snr`` in a running window (the red end is noisier than the blue)."""
    s = pd.Series(np.where(valid, snr, np.nan))
    med = s.rolling(window, center=True, min_periods=window // 4).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=window // 4).median()
    sd = 1.4826 * mad.to_numpy()
    glob = _robust_sd(snr[valid])
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, glob)
    # never let a quiet stretch make the statistic more generous than the global scatter
    return np.maximum(sd, glob)


def residual_snr(spec, z_lens, sigma_v=100.0, smooth_px=151):
    """
    Matched-filter S/N of a single line (and of the [O II] doublet) at every pixel of the
    model-subtracted spectrum, normalised by its own robust scatter.
    Returns (snr_single, snr_doublet, coverage_single, coverage_doublet, good).
    """
    wave, flux, ivar, model = spec["wave"], spec["flux"], spec["ivar"], spec["model"]
    good = (ivar > 0) & (spec["and_mask"] == 0) & np.isfinite(flux) & np.isfinite(model)
    for w0, hw in SKY_LINES:
        good &= np.abs(wave - w0) > hw
    sky = spec["sky"]
    if np.any(good):
        good &= sky < 6 * np.median(sky[good])        # strong OH lines
    rest = wave / (1 + z_lens)
    for lam in FG_LINES:
        good &= np.abs(rest - lam) > lam * 600 / C_KMS

    resid = np.where(good, flux - model, np.nan)
    base = pd.Series(resid).rolling(smooth_px, center=True, min_periods=smooth_px // 4).median()
    resid = np.where(good, resid - base.to_numpy(), 0.0)
    resid = np.nan_to_num(resid)
    w = np.where(good, ivar, 0.0)

    wd = spec["wdisp"][good]
    inst = float(np.median(wd)) if len(wd) else 1.2
    sig = np.hypot(inst, sigma_v / PIX_KMS)
    sep = (np.log10(OII[1]) - np.log10(OII[0])) / 1e-4
    out = []
    for g in (_kernel(sig), _kernel(sig, sep)):
        num = np.convolve(resid * w, g[::-1], mode="same")
        den = np.convolve(w, (g ** 2)[::-1], mode="same")
        cov = np.convolve(good.astype(float), (g ** 2)[::-1], mode="same") / np.sum(g ** 2)
        snr = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1)), 0.0)
        valid = cov > 0.9
        if valid.sum() < 50:
            out.append((np.zeros_like(snr), np.zeros_like(cov)))
            continue
        out.append((snr / _local_sd(snr, valid), cov))
    return out[0][0], out[1][0], out[0][1], out[1][1], good


def search(spec, z_lens=None, dz_min=0.05, z_max=1.6, min_cov=0.7, sigma_v=100.0):
    """
    Scan trial source redshifts z_s in (z_lens + dz_min, z_max] for background lines.

    Returns a dict with, for the best trial redshift under each rule:
      multi : two or more lines at >= 3 (normalised S/N), ranked by their quadrature sum
      oii   : the [O II] doublet alone, ranked by its S/N
    plus each line's S/N at those redshifts. Thresholds are applied by the caller.
    """
    z_lens = spec["z"] if z_lens is None else float(z_lens)
    s1, s2, c1, c2, _ = residual_snr(spec, z_lens, sigma_v=sigma_v)
    loglam = spec["loglam"]
    n = len(loglam)
    l0 = loglam[0]
    step = float(np.median(np.diff(loglam)))
    grid = np.arange(np.log10(1 + z_lens + dz_min), np.log10(1 + z_max), step)
    zs = 10 ** grid - 1
    names = list(LINES)
    S = np.full((len(names), len(grid)), np.nan)
    for i, nm in enumerate(names):
        snr, cov = (s2, c2) if nm == "OII" else (s1, c1)
        idx = np.rint((np.log10(LINES[nm]) + grid - l0) / step).astype(int)
        ok = (idx >= 1) & (idx < n - 1)
        vals = np.full(len(grid), np.nan)
        j = idx[ok]
        # allow +-1 pixel (69 km/s) between lines
        trio = np.vstack([snr[j - 1], snr[j], snr[j + 1]])
        cov_ok = cov[j] >= min_cov
        vals[np.where(ok)[0]] = np.where(cov_ok, trio.max(0), np.nan)
        S[i] = vals

    pos = np.where(np.isfinite(S), np.clip(S, 0, None), 0.0)
    quad = np.sqrt((pos ** 2).sum(0))
    n3 = (np.nan_to_num(S, nan=-np.inf) >= 3).sum(0)
    res = {"z_lens": z_lens, "n_trials": int(len(grid))}

    def pack(prefix, k):
        res[f"{prefix}_z"] = float(zs[k])
        for i, nm in enumerate(names):
            v = S[i, k]
            res[f"{prefix}_{nm}"] = float(v) if np.isfinite(v) else np.nan

    m = np.where(n3 >= 2, quad, -np.inf)
    k = int(np.argmax(m))
    res["multi"] = float(m[k]) if np.isfinite(m[k]) else 0.0
    res["multi_nlines"] = int(n3[k]) if np.isfinite(m[k]) else 0
    pack("multi", k)
    o = np.nan_to_num(S[0], nan=-np.inf)
    k = int(np.argmax(o))
    res["oii"] = float(o[k]) if np.isfinite(o[k]) else 0.0
    pack("oii", k)
    return res


def detect(res, t_multi=6.0, t_oii=7.0):
    """Apply the thresholds; returns (flag, rule, z_source)."""
    if res["multi"] >= t_multi:
        return True, "multi", res["multi_z"]
    if res["oii"] >= t_oii:
        return True, "oii", res["oii_z"]
    return False, "", np.nan
