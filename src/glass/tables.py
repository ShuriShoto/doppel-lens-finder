"""
Read a target list from whatever a survey database exports.

Catalogues arrive as CSV, TSV, FITS tables, VOTables or Parquet, with RA/Dec
called ``ra``, ``RA``, ``RAJ2000``, ``_RAJ2000``, ``RA_ICRS``, ``ra_deg``,
``alpha``... and sometimes as sexagesimal strings. Every search with v1
started by hand-editing a CSV into ``name,ra,dec``. ``read_targets`` accepts
any of these and returns the same canonical frame, keeping every other column
so it can be carried through to the ranked output.
"""

import os
import re

import numpy as np
import pandas as pd

RA_NAMES = ["ra", "ra_deg", "radeg", "raj2000", "_raj2000", "ra_icrs", "_ra",
            "ra_j2000", "alpha", "alpha_j2000", "ra_obj", "target_ra", "ra2000"]
DEC_NAMES = ["dec", "dec_deg", "decdeg", "dej2000", "_dej2000", "dec_icrs", "de_icrs",
             "_de", "_dec", "dec_j2000", "delta", "delta_j2000", "dec_obj",
             "target_dec", "decl", "dec2000", "dej2000"]
NAME_NAMES = ["name", "id", "objid", "obj_id", "object", "objname", "designation",
              "iauname", "source_id", "targetid", "target", "cand", "system",
              "sdss_name", "simbadname"]


def _find(columns, wanted):
    lower = {c.lower().strip(): c for c in columns}
    for w in wanted:
        if w in lower:
            return lower[w]
    return None


def _load_any(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt", ".dat"):
        return pd.read_csv(path, sep=None, engine="python", comment="#")
    if ext in (".tsv",):
        return pd.read_csv(path, sep="\t", comment="#")
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext in (".fits", ".fit", ".fz", ".vot", ".xml", ".votable", ".ecsv", ".hdf5"):
        from astropy.table import Table
        t = Table.read(path)
        # Multidimensional columns cannot go into a DataFrame; drop them.
        keep = [c for c in t.colnames if len(t[c].shape) <= 1]
        return t[keep].to_pandas()
    raise ValueError(f"unrecognised catalogue format: {path}")


def _to_degrees(ra, dec):
    """
    Convert columns to float degrees.

    Numeric vs text is decided from the non-blank values only, so one empty
    cell does not send a numeric column down the sexagesimal path. Text is
    parsed row by row; a row that does not parse becomes NaN and is dropped
    (and counted) by the caller rather than failing the whole catalogue.
    """
    ra_num = pd.to_numeric(ra, errors="coerce")
    dec_num = pd.to_numeric(dec, errors="coerce")
    numeric = (ra_num.notna() | ra.isna()).all() and (dec_num.notna() | dec.isna()).all()
    if numeric:
        return ra_num.to_numpy(float), dec_num.to_numpy(float)

    from astropy import units as u
    from astropy.coordinates import SkyCoord
    out_ra = np.full(len(ra), np.nan)
    out_dec = np.full(len(ra), np.nan)
    for i, (a, d) in enumerate(zip(ra.astype(str), dec.astype(str))):
        try:
            unit = (u.deg, u.deg) if (":" not in a and " " not in a.strip()
                                      and "h" not in a) else (u.hourangle, u.deg)
            c = SkyCoord(a, d, unit=unit)
            out_ra[i], out_dec[i] = c.ra.deg, c.dec.deg
        except Exception:
            pass
    return out_ra, out_dec


def coordinate_name(ra, dec, prefix="J"):
    """IAU-style designation, e.g. J012345.67+012345.6 -> J0123+0123 style."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg)
    ras = c.ra.to_string(unit=u.hourangle, sep="", precision=2, pad=True)
    decs = c.dec.to_string(sep="", precision=1, alwayssign=True, pad=True)
    return [f"{prefix}{a}{d}" for a, d in zip(np.atleast_1d(ras), np.atleast_1d(decs))]


def safe_name(name):
    """A filesystem-safe version of an object name."""
    return re.sub(r"[^A-Za-z0-9_.+\-]", "_", str(name).strip())[:80]


def read_targets(source, ra_col=None, dec_col=None, name_col=None, limit=None):
    """
    Canonical target table from a file path or a DataFrame.

    Returns a DataFrame with ``name``, ``ra``, ``dec`` first and every original
    column after them (renamed with an ``in_`` prefix if it would clash).
    Rows with unusable coordinates are dropped and counted, not silently lost.
    """
    df = source.copy() if isinstance(source, pd.DataFrame) else _load_any(source)
    if limit:
        df = df.head(int(limit))

    ra_c = ra_col or _find(df.columns, RA_NAMES)
    dec_c = dec_col or _find(df.columns, DEC_NAMES)
    if ra_c is None or dec_c is None:
        raise ValueError(
            f"could not identify RA/Dec columns among {list(df.columns)[:30]}; "
            f"pass --ra-col and --dec-col")
    ra, dec = _to_degrees(df[ra_c], df[dec_c])

    nm_c = name_col or _find(df.columns, NAME_NAMES)
    names = (df[nm_c].astype(str).to_numpy() if nm_c is not None
             else np.array(coordinate_name(ra, dec)))

    extra = df.drop(columns=[c for c in (ra_c, dec_c, nm_c) if c is not None])
    extra = extra.rename(columns={c: f"in_{c}" for c in extra.columns
                                  if c.lower() in ("name", "ra", "dec")})
    out = pd.concat([pd.DataFrame({"name": names, "ra": ra, "dec": dec}),
                     extra.reset_index(drop=True)], axis=1)

    ok = np.isfinite(out["ra"]) & np.isfinite(out["dec"]) & \
        (out["dec"].abs() <= 90) & (out["ra"] >= -360) & (out["ra"] <= 720)
    out.loc[ok, "ra"] = np.mod(out.loc[ok, "ra"], 360.0)
    dropped = int((~ok).sum())
    out = out[ok].reset_index(drop=True)
    out.attrs["dropped_rows"] = dropped
    out.attrs["columns_used"] = {"ra": ra_c, "dec": dec_c, "name": nm_c}

    # Duplicate names would collide on disk; disambiguate rather than drop.
    dup = out["name"].duplicated(keep=False)
    if dup.any():
        out.loc[dup, "name"] = [f"{n}_{i}" for i, n in zip(out.index[dup], out["name"][dup])]
    return out


def crossmatch(ra1, dec1, ra2, dec2, radius_arcsec=5.0):
    """
    For each (ra1, dec1), the index of the nearest (ra2, dec2) within the
    radius, else -1, and the separation in arcsec.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    if len(ra2) == 0 or len(ra1) == 0:
        return np.full(len(ra1), -1), np.full(len(ra1), np.inf)
    c1 = SkyCoord(np.asarray(ra1) * u.deg, np.asarray(dec1) * u.deg)
    c2 = SkyCoord(np.asarray(ra2) * u.deg, np.asarray(dec2) * u.deg)
    idx, sep, _ = c1.match_to_catalog_sky(c2)
    sep = sep.arcsec
    idx = np.where(sep <= radius_arcsec, idx, -1)
    return idx, sep
