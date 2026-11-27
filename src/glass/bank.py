"""
Build the GLASS v2 training bank.

    python -m src.glass.bank --workers 10

One memory-mapped float16 array (``data/glass/bank/X.npy``, N x 96 x 96 x C)
plus ``meta.csv`` with one row per stamp: label, sample weight, kind, split,
parent and every physical parameter. Memory-mapped because this machine has
little free RAM; float16 because nanomaggie values need ~3 significant digits
and it halves the disk and page-cache footprint.

Composition per parent galaxy (each parent in exactly one split):

  positives  simulated lenses (galaxy sources, ~12% lensed quasars)
  negatives  the parent itself, unmodified          (the sky's commonest case)
             an unlensed companion                  (v1's hard negative)
             procedural look-alikes, cycling through spiral / ring / tidal /
             edge-on / merger (a second real galaxy) / saturated star

Plus real stamps: training-catalogue lenses (label 1, weighted by grade),
Galaxy Zoo DECaLS contaminants, and parents carrying artefact flags (kept
as negatives -- a saturated star beside a galaxy is a real contaminant).
Parents with severe artefacts never host a simulated lens: the arc would be
scaled to a saturated core.

Splits. v1 parents keep their v1 split (so the v1 model is never evaluated
on galaxies it trained on); everything else is assigned by SHA-256 of the
name, which is stable as data are added. Real training lenses split 85/15
train/val, so model selection can watch real-lens performance without
touching any evaluation set.
"""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src import config
from src.glass.contaminants import make_negative
from src.glass.quality import artefact_flags, deflector_descriptors
from src.glass.simulate import simulate_lens
from src.glass.surveys import get_profile

DATA_DIR = os.path.join(config.PROJECT_ROOT, "data", "glass")
BANK_DIR = os.path.join(DATA_DIR, "bank")
CUT = os.path.join(DATA_DIR, "cutouts")
PROCEDURAL = ("spiral", "ring", "tidal", "edgeon", "merger", "artefact", "pointsource")


def hash_unit(name):
    return int(hashlib.sha256(str(name).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def hash_split(name, fractions=(0.70, 0.15, 0.15)):
    u = hash_unit(name)
    if u < fractions[0]:
        return "train"
    return "val" if u < fractions[0] + fractions[1] else "test"


def severe_artefact(flags):
    return flags["plateau_px"] >= 50 or flags["hot_area_px"] >= 150


def collect_parents():
    """All parent galaxies with split, metadata and artefact flags."""
    rows = []
    v1 = pd.read_csv(config.MANIFEST_PATH)
    v1_split = (v1[v1["source"] == "companion"].drop_duplicates("parent")
                .set_index("parent")["split"].to_dict())
    gidx = pd.read_csv(os.path.join(config.GALAXY_CUTOUT_DIR, "index.csv"))
    for r in gidx.to_dict("records"):
        if r["name"] not in v1_split:
            continue
        rows.append({"parent": r["name"], "path": os.path.join(config.GALAXY_CUTOUT_DIR,
                                                              f"{r['name']}.npy"),
                     "split": v1_split[r["name"]], "origin": "v1_galaxies",
                     "z": r.get("z"), "r_mag": r.get("r_mag")})
    pdir = os.path.join(CUT, "parents")
    pcat_path = os.path.join(config.CATALOG_DIR, "glass", "parents.csv")
    if os.path.isdir(pdir) and os.path.exists(pcat_path):
        pcat = pd.read_csv(pcat_path).set_index("name")
        now = time.time()
        for fn in sorted(os.listdir(pdir)):
            if not fn.endswith(".npy"):
                continue
            fp = os.path.join(pdir, fn)
            # The downloader may still be writing into this directory: skip
            # files touched in the last minute and any that do not load.
            if now - os.path.getmtime(fp) < 60:
                continue
            try:
                arr = np.load(fp, mmap_mode="r")
                if arr.shape != (96, 96, 3):
                    continue
            except Exception:
                continue
            name = fn[:-4]
            meta = pcat.loc[name] if name in pcat.index else {}
            rows.append({"parent": name, "path": os.path.join(pdir, fn),
                         "split": hash_split(name), "origin": "glass_parents",
                         "z": meta.get("z") if len(meta) else None,
                         "r_mag": meta.get("r_mag") if len(meta) else None,
                         "regime": meta.get("regime") if len(meta) else None})
    return pd.DataFrame(rows)


def collect_real(kind_dir, label, weight_col=None, kind_col=None, split_fracs=(0.70, 0.15, 0.15)):
    d = os.path.join(CUT, kind_dir)
    idx_path = os.path.join(d, "index.csv")
    if not os.path.exists(idx_path):
        files = [f for f in os.listdir(d) if f.endswith(".npy")] if os.path.isdir(d) else []
        idx = pd.DataFrame({"name": [f[:-4] for f in files]})
    else:
        idx = pd.read_csv(idx_path)
    rows = []
    for r in idx.to_dict("records"):
        path = os.path.join(d, f"{r['name']}.npy")
        if not os.path.exists(path):
            continue
        rows.append({"name": r["name"], "path": path, "label": label,
                     "weight": float(r.get(weight_col, 1.0)) if weight_col else 1.0,
                     "kind": f"{kind_dir}:{r.get(kind_col, '')}" if kind_col else kind_dir,
                     "split": hash_split(r["name"], split_fracs),
                     "catalog": r.get("catalog", "")})
    return pd.DataFrame(rows)


def _work(job):
    """Generate every stamp for one parent. Returns (list of arrays, list of records)."""
    (i, rec, n_pos, n_proc, other_path, seed, survey) = job
    rng = np.random.default_rng(seed)
    profile = get_profile(survey)
    stamp = np.load(rec["path"]).astype(np.float32)
    flags = artefact_flags(stamp, profile.pixel_scale)
    base = {"parent": rec["parent"], "split": rec["split"], "origin": rec["origin"],
            "parent_artefact": flags["artefact_reason"],
            **deflector_descriptors(stamp, profile.pixel_scale, profile.zeropoint)}
    out_x, out_r = [], []

    out_x.append(stamp)
    out_r.append({**base, "label": 0, "weight": 1.0,
                  "kind": "real_artefact" if flags["artefact"] else "plain"})
    if severe_artefact(flags):
        return out_x, out_r

    meta = {"z": rec.get("z"), "r_mag": rec.get("r_mag")}
    meta = {k: (float(v) if v is not None and pd.notna(v) else None) for k, v in meta.items()}
    for _ in range(n_pos):
        img, p, snr = simulate_lens(stamp, rng, survey, parent_meta=meta)
        if img is None:
            continue
        d = p.to_dict()
        out_x.append(img)
        # Parameters first: LensSim has its own ``kind`` field ("galaxy" /
        # "quasar"), which must not overwrite the bank's stamp kind.
        out_r.append({**base, **d, "label": 1, "weight": 1.0,
                      "kind": f"sim_{p.kind}", "source_kind": p.kind, "arc_snr": snr})

    img, info = make_negative(stamp, rng, "companion", survey)
    if img is not None:
        out_x.append(img)
        out_r.append({**base, "label": 0, "weight": 1.0, "kind": "companion", **info})
    other = np.load(other_path).astype(np.float32) if other_path else None
    kinds = rng.choice(PROCEDURAL, size=n_proc, replace=False)
    for kind in kinds:
        img, info = make_negative(stamp, rng, kind, survey, other=other)
        if img is not None:
            out_x.append(img)
            out_r.append({**base, "label": 0, "weight": 1.0, "kind": kind, **info})
    return out_x, out_r


def build(survey="legacy_dr9", workers=10, seed=config.RANDOM_SEED, pos_train=4, pos_eval=3,
          proc_train=3, proc_eval=3, limit=None, out_dir=None, source_gr_mean=None,
          source_rz_mean=None):
    """``out_dir`` (default data/glass/bank) and the source colour prior
    (``simulate.source_colour_means``) can be changed to build a variant bank; with the
    same seed every other draw (parents, splits, geometry, negatives) is identical."""
    global BANK_DIR
    BANK_DIR = out_dir or BANK_DIR
    if source_gr_mean is not None:
        os.environ["GLASS_SOURCE_GR_MEAN"] = str(source_gr_mean)   # inherited by workers
    if source_rz_mean is not None:
        os.environ["GLASS_SOURCE_RZ_MEAN"] = str(source_rz_mean)
    from src.glass.simulate import source_colour_means
    profile = get_profile(survey)
    os.makedirs(BANK_DIR, exist_ok=True)
    parents = collect_parents()
    if limit:
        parents = parents.sample(n=min(limit, len(parents)), random_state=seed)
    parents = parents.reset_index(drop=True)
    print(f"parents: {len(parents)}  {parents.groupby(['origin', 'split']).size().to_dict()}",
          flush=True)

    lenses = collect_real("lenses_train", 1, weight_col="weight", split_fracs=(0.85, 0.15, 0.0))
    conts = collect_real("contaminants", 0, kind_col="contaminant")
    print(f"real training lenses: {len(lenses)}; real contaminants: {len(conts)}", flush=True)

    rng = np.random.default_rng(seed)
    by_split = {s: grp.index.to_numpy() for s, grp in parents.groupby("split")}
    jobs = []
    for i, rec in parents.iterrows():
        pool_idx = by_split[rec["split"]]          # merger partner from the same split
        other = parents.loc[int(rng.choice(pool_idx)), "path"] if len(pool_idx) > 1 else None
        train = rec["split"] == "train"
        jobs.append((i, rec.to_dict(), pos_train if train else pos_eval,
                     proc_train if train else proc_eval, other,
                     int(rng.integers(0, 2 ** 31)), survey))

    n_max = (len(parents) * (1 + pos_train + 1 + proc_train) + len(lenses) + len(conts))
    size, C = profile.stamp_size, profile.n_channels
    X = np.lib.format.open_memmap(os.path.join(BANK_DIR, "X_tmp.npy"), mode="w+",
                                  dtype=np.float16, shape=(n_max, size, size, C))
    records = []
    n = 0
    t0 = time.time()

    skipped = {"non_finite_or_overflow": 0}

    def put(arr, rec):
        nonlocal n
        a = np.asarray(arr, dtype=np.float32)
        # float16 tops out at 65504; refuse anything that would not survive.
        if not np.isfinite(a).all() or np.abs(a).max() > 6.0e4:
            skipped["non_finite_or_overflow"] += 1
            return
        X[n] = a.astype(np.float16)
        rec["row"] = n
        records.append(rec)
        n += 1

    with Pool(workers) as pool:
        for j, (xs, rs) in enumerate(pool.imap_unordered(_work, jobs, chunksize=8), 1):
            for a, r in zip(xs, rs):
                put(a, r)
            if j % 200 == 0 or j == len(jobs):
                print(f"  parents {j}/{len(jobs)}  stamps {n}  "
                      f"{j / (time.time() - t0):.1f} parents/s", flush=True)

    for df in (lenses, conts):
        for r in df.to_dict("records"):
            arr = np.load(r["path"]).astype(np.float32)
            if arr.shape != (size, size, C):
                continue
            put(arr, {"parent": r["name"], "split": r["split"], "origin": "real",
                      "label": r["label"], "weight": r["weight"], "kind": r["kind"],
                      "catalog": r.get("catalog", ""),
                      **deflector_descriptors(arr, profile.pixel_scale, profile.zeropoint)})
    X.flush()
    del X

    # Trim to the rows actually written.
    tmp = np.load(os.path.join(BANK_DIR, "X_tmp.npy"), mmap_mode="r")
    final = np.lib.format.open_memmap(os.path.join(BANK_DIR, "X.npy"), mode="w+",
                                      dtype=np.float16, shape=(n,) + tmp.shape[1:])
    for s in range(0, n, 2048):
        e = min(s + 2048, n)
        final[s:e] = tmp[s:e]
    final.flush()
    del final, tmp
    os.remove(os.path.join(BANK_DIR, "X_tmp.npy"))

    meta = pd.DataFrame(records).sort_values("row").reset_index(drop=True)
    assert meta.groupby("parent")["split"].nunique().max() == 1, "parent in two splits"
    meta.to_csv(os.path.join(BANK_DIR, "meta.csv"), index=False)
    summary = {"survey": survey, "n_stamps": int(n), "seconds": round(time.time() - t0, 1),
               "by_split_label": {f"{k[0]}/{k[1]}": int(v) for k, v in
                                  meta.groupby(["split", "label"]).size().items()},
               "by_kind": meta["kind"].value_counts().to_dict(),
               "n_parents": int(len(parents)), "skipped": skipped,
               "source_colour_means": list(source_colour_means()), "seed": int(seed)}
    with open(os.path.join(BANK_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survey", default="legacy_dr9")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="use at most N parents (testing)")
    ap.add_argument("--pos-train", type=int, default=4)
    ap.add_argument("--pos-eval", type=int, default=3)
    ap.add_argument("--out", default=None, help="bank directory (default data/glass/bank)")
    ap.add_argument("--source-gr-mean", type=float, default=None)
    ap.add_argument("--source-rz-mean", type=float, default=None)
    args = ap.parse_args()
    build(args.survey, args.workers, pos_train=args.pos_train, pos_eval=args.pos_eval,
          limit=args.limit, out_dir=args.out, source_gr_mean=args.source_gr_mean,
          source_rz_mean=args.source_rz_mean)


if __name__ == "__main__":
    main()
