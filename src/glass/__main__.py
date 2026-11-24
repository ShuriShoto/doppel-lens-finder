"""
GLASS v2 command line.

  python -m src.glass surveys
      list survey profiles

  python -m src.glass score --catalog targets.csv --out ranked.csv
      score any table with RA/Dec (CSV, TSV, FITS, VOTable, Parquet; column
      names detected automatically), downloading stamps from the survey
      --top 50 --gallery top.png      contact sheet of the best candidates
      --prior 1e-3                    sky prevalence for p_lens_sky
      --z-lens-col z --z-source 1.5   enables sigma_v and Einstein mass
      --cache data/glass/cache        keep stamps for re-scoring
  python -m src.glass score --coords 150.1 2.2
  python -m src.glass score --files some/dir

  python -m src.glass acquire | bank | train | calibrate | evaluate | realism
      the build pipeline, in order (each has its own --help)

A survey other than the one a model was trained on is refused: train a model
per survey with --survey on acquire/bank/train.
"""

import argparse
import os
import sys


def cmd_surveys(_):
    from src.glass.surveys import describe_profiles
    print(describe_profiles())


def cmd_score(a):
    import numpy as np
    import pandas as pd
    from src.glass.predict import ENSEMBLE_PATH, GlassPredictor
    gp = GlassPredictor.load(a.ensemble or ENSEMBLE_PATH, tta=a.tta, crops=a.crops)
    print(f"model {gp.model_id} | survey {gp.profile.name} | tta {a.tta}", flush=True)
    kw = {"prior": a.prior}
    if a.coords:
        df = gp.score_coords(a.coords[0], a.coords[1], **kw)
    elif a.files:
        df = gp.score_files(a.files, **kw)
    elif a.catalog:
        df = gp.score_catalog(a.catalog, cache_dir=a.cache, workers=a.workers,
                              z_lens_col=a.z_lens_col, z_source_col=a.z_source_col,
                              z_source=a.z_source, prior=a.prior, limit=a.limit,
                              ra_col=a.ra_col, dec_col=a.dec_col, name_col=a.name_col)
    else:
        sys.exit("give one of --catalog, --coords, --files")
    out = a.out or "glass_ranked.csv"
    df.insert(1 if "rank" in df else 0, "model", gp.model_id)
    df.to_csv(out, index=False)
    ok = df[df.get("status", pd.Series("ok", index=df.index)).fillna("ok") == "ok"]
    show = ["rank", "name", "score", "fpr_plain", "band", "theta_e", "theta_e_sigma",
            "configuration", "arc_snr", "artefact_reason"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(ok[[c for c in show if c in ok]].head(a.top).to_string(index=False))
    print(f"\n{len(ok)} scored, {len(df) - len(ok)} not scorable -> {out}")
    if a.gallery and len(ok):
        from src.glass.figures import gallery
        top = ok.head(a.top).copy()
        stamps = []
        for _, r in top.iterrows():
            if a.cache and os.path.exists(os.path.join(a.cache, f"{r['name']}.npy")):
                stamps.append(np.load(os.path.join(a.cache, f"{r['name']}.npy")))
            elif "path" in r and isinstance(r["path"], str) and os.path.exists(r["path"]):
                stamps.append(gp._read_file(r["path"]))
            else:
                from src.glass.download import fetch_stamp
                stamps.append(fetch_stamp(r["ra"], r["dec"], gp.profile))
        top["stamp_index"] = range(len(top))
        gallery(stamps, top, a.gallery, f"GLASS v2 top {len(top)}")
        print(f"gallery -> {a.gallery}")


def passthrough(module):
    def run(a):
        import importlib
        sys.argv = [f"src.glass.{module}"] + a.rest
        importlib.import_module(f"src.glass.{module}").main()
    return run


def main():
    ap = argparse.ArgumentParser(prog="python -m src.glass", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("surveys").set_defaults(fn=cmd_surveys)

    s = sub.add_parser("score", help="score and rank targets")
    s.add_argument("--catalog")
    s.add_argument("--coords", nargs=2, type=float, metavar=("RA", "DEC"))
    s.add_argument("--files")
    s.add_argument("--ensemble")
    s.add_argument("--out")
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--gallery")
    s.add_argument("--prior", type=float, default=1e-3)
    s.add_argument("--tta", default="d4", choices=["d4", "none"])
    s.add_argument("--crops", action="store_true", help="also average 5 crop offsets (slower)")
    s.add_argument("--cache")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--limit", type=int)
    s.add_argument("--z-lens-col")
    s.add_argument("--z-source-col")
    s.add_argument("--z-source", type=float)
    s.add_argument("--ra-col")
    s.add_argument("--dec-col")
    s.add_argument("--name-col")
    s.set_defaults(fn=cmd_score)

    for name, mod in (("acquire", "acquire"), ("bank", "bank"), ("train", "train"),
                      ("calibrate", "calibrate"), ("evaluate", "evaluate"),
                      ("realism", "calibrate_sims")):
        p = sub.add_parser(name, add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER)
        p.set_defaults(fn=passthrough(mod))

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
