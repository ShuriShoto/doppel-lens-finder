"""
Extract lens and candidate positions from the published sources of four catalogues that are
not on VizieR, for the known-lens cross-match (PROTOCOL_search.md, review round 2):

* DESI Strong Lens Foundry I (Huang et al. 2025, arXiv:2502.03455): the HST-observed systems;
* Inchausti et al. (2025, arXiv:2508.20087): DR10 candidates;
* Storfer et al. (2024, arXiv:2206.02764): DR9 candidates (only the PDF is on arXiv);
* Stein et al. (2022, arXiv:2110.00023): self-supervised candidates.

Legacy Surveys candidates are named by position, "DESI-RRR.RRRR+DD.DDDD" (degrees), so names
are matched with a regular expression in the LaTeX sources, or in the PDF text when no source
exists. Explicit RA/Dec columns in sexagesimal form are not parsed; any catalogue that yields
nothing this way is reported as such, never filled in by hand.

The downloads are untrusted data. They are read as text only, from their own folders under
data/raw/arxiv_src/<id>/ (git-ignored).

    python -I docs/paper_rev5/scripts/extract_lens_tables.py
      -> data/catalogs/glass/known_lenses_extra.csv, plus a per-source count report
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.getcwd())

import pandas as pd

SRC = os.path.join("data", "raw", "arxiv_src")
OUT = os.path.join("data", "catalogs", "glass", "known_lenses_extra.csv")
SOURCES = {
    "2502.03455": "DESI SLF I HST-observed (Huang+ 2025)",
    "2508.20087": "Legacy Surveys DR10 (Inchausti+ 2025)",
    "2206.02764": "Legacy Surveys DR9 (Storfer+ 2024)",
    "2110.00023": "Self-supervised DR9 (Stein+ 2022)",
}
# DESI-031.7778-27.4457, DESI J031.7778-27.4457, DESI-031.7778$-$27.4457 (LaTeX minus)
NAME = re.compile(r"DESI[\s\-_J]*(\d{3}\.\d{3,5})\s*(?:\$?([+\-−])\$?|\$-\$|\{-\}|--)\s*(\d{2}\.\d{3,5})")


def texts(arxiv_id):
    d = os.path.join(SRC, arxiv_id)
    files = glob.glob(os.path.join(d, "x", "**", "*"), recursive=True)
    out = []
    for f in files:
        if f.lower().endswith((".tex", ".txt", ".csv", ".dat", ".mrt", ".bbl")) and os.path.isfile(f):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                out.append((os.path.relpath(f, d), fh.read()))
    pdf = os.path.join(d, "payload")
    if not out and os.path.exists(pdf):
        with open(pdf, "rb") as fh:
            head = fh.read(5)
        if head == b"%PDF-":
            import pymupdf
            doc = pymupdf.open(pdf)
            out.append(("payload.pdf", "\n".join(p.get_text() for p in doc)))
    return out


def parse(text):
    rows = []
    for m in NAME.finditer(text.replace("$-$", "-").replace("{-}", "-").replace("−", "-")):
        ra = float(m.group(1))
        sign = -1.0 if (m.group(2) or "-") in "-−" else 1.0
        dec = sign * float(m.group(3))
        if 0 <= ra < 360 and -90 <= dec <= 90:
            rows.append((ra, dec, m.group(0)))
    return rows


NEURALENS = os.path.join("data", "raw", "neuralens")
# Public tables linked from the authors' project site (sites.google.com/usfca.edu/neuralens),
# fetched 25 Nov 2026: the Storfer page's Drive CSV and the CSV exports of the sheets
# embedded on the Inchausti and Hsu pages.
CSV_SOURCES = {
    "storfer_drive_file": "Legacy Surveys DR9 series (Storfer+ 2024, project table)",
    "lens-candidates-inchausti-et-al-2025_csv*.csv": "Legacy Surveys DR10 (Inchausti+ 2025, project table)",
    "lens-candidates-hsu-et-al-2025_csv*.csv": "Legacy Surveys (Hsu+ 2025, project table)",
}


def from_csvs(pattern, label):
    rows = []
    for f in sorted(glob.glob(os.path.join(NEURALENS, pattern))):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            txt = fh.read()
        if txt.lstrip().startswith("<"):
            continue                       # an HTML login page, not a table
        rows += [(ra, dec, nm, os.path.basename(f)) for ra, dec, nm in parse(txt)]
    df = pd.DataFrame(rows, columns=["ra", "dec", "name", "source_file"]).drop_duplicates(["ra", "dec"])
    df.insert(0, "catalog", label)
    df.insert(1, "arxiv", "")
    return df


def main():
    frames, report = [], []
    for pattern, label in CSV_SOURCES.items():
        df = from_csvs(pattern, label)
        frames.append(df)
        report.append((pattern, label, f"{len(df)} positions"))
    for aid, label in SOURCES.items():
        if not os.path.isdir(os.path.join(SRC, aid)):
            report.append((aid, label, "not downloaded"))
            continue
        rows = []
        for fname, txt in texts(aid):
            rows += [(ra, dec, nm, fname) for ra, dec, nm in parse(txt)]
        df = pd.DataFrame(rows, columns=["ra", "dec", "name", "source_file"])
        df = df.drop_duplicates(["ra", "dec"])
        df.insert(0, "catalog", label)
        df.insert(1, "arxiv", aid)
        frames.append(df)
        report.append((aid, label, f"{len(df)} positions from {df['source_file'].nunique()} files"))
    allx = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    allx.to_csv(OUT, index=False)
    for r in report:
        print(" | ".join(r))
    print(f"{len(allx)} positions -> {OUT}")


if __name__ == "__main__":
    main()
