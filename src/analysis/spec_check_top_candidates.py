import os
import requests
import pandas as pd

# Input files
RANKED_FILE = "models/ranked_candidates.csv"
COORDS_FILE = "data/unlabeled/unlabeled_coords.csv"

# Output
OUT_FILE = "models/top_candidates_with_spectra.csv"

# Settings
TOP_N = 200            # check top 200 candidates
MATCH_RADIUS_ARCSEC = 2.0


def spec_search_sdss(ra, dec, radius_arcsec=2.0, timeout=15):
    """
    Query SDSS SkyServer Spectro Search by RA/DEC.
    Returns a list of matching objects with spectra (could be empty).
    """
    url = "https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SpectroSearch"
    params = {
        "ra": ra,
        "dec": dec,
        "radius": radius_arcsec,
        "format": "json"
    }

    r = requests.get(url, params=params, timeout=timeout)
    if r.status_code != 200:
        return []

    data = r.json()

    # SDSS returns results under "Table"
    if isinstance(data, dict) and "Table" in data:
        return data["Table"]

    return []


def main():
    if not os.path.exists(RANKED_FILE):
        print(f"❌ Missing file: {RANKED_FILE}")
        return

    if not os.path.exists(COORDS_FILE):
        print(f"❌ Missing file: {COORDS_FILE}")
        return

    ranked = pd.read_csv(RANKED_FILE)
    coords = pd.read_csv(COORDS_FILE)

    print(f"✅ Loaded ranked candidates: {len(ranked)} rows")
    print(f"✅ Loaded coords: {len(coords)} rows")

    # Merge to attach RA/DEC to top ranked candidates
    merged = ranked.merge(coords, on="filename", how="left")

    top = merged.head(TOP_N).copy()

    out_rows = []

    print(f"\nChecking spectroscopy for top {TOP_N} candidates...")
    print(f"Match radius: {MATCH_RADIUS_ARCSEC} arcsec\n")

    for i, row in top.iterrows():
        fname = row["filename"]
        prob = float(row["probability"])

        ra = row.get("ra", None)
        dec = row.get("dec", None)

        if pd.isna(ra) or pd.isna(dec):
            print(f"[{len(out_rows)+1}/{TOP_N}] {fname} -> ❌ no RA/DEC found")
            out_rows.append({
                "filename": fname,
                "probability": prob,
                "ra": None,
                "dec": None,
                "has_spectra": False,
                "specObjID": None,
                "class": None,
                "subclass": None,
                "z": None,
                "zWarning": None
            })
            continue

        ra = float(ra)
        dec = float(dec)

        try:
            matches = spec_search_sdss(ra, dec, radius_arcsec=MATCH_RADIUS_ARCSEC)
        except Exception as e:
            print(f"[{len(out_rows)+1}/{TOP_N}] {fname} -> ⚠️ error {e}")
            matches = []

        if len(matches) == 0:
            print(f"[{len(out_rows)+1}/{TOP_N}] {fname} -> ❌ no spectra found")
            out_rows.append({
                "filename": fname,
                "probability": prob,
                "ra": ra,
                "dec": dec,
                "has_spectra": False,
                "specObjID": None,
                "class": None,
                "subclass": None,
                "z": None,
                "zWarning": None
            })
        else:
            # Take the closest / first returned spectrum entry
            m = matches[0]
            print(f"[{len(out_rows)+1}/{TOP_N}] {fname} -> ✅ spectra found (z={m.get('z')})")

            out_rows.append({
                "filename": fname,
                "probability": prob,
                "ra": ra,
                "dec": dec,
                "has_spectra": True,
                "specObjID": m.get("specObjID"),
                "class": m.get("class"),
                "subclass": m.get("subclass"),
                "z": m.get("z"),
                "zWarning": m.get("zWarning")
            })

    out_df = pd.DataFrame(out_rows)
    os.makedirs("models", exist_ok=True)
    out_df.to_csv(OUT_FILE, index=False)

    print("\n✅ Done.")
    print(f"✅ Saved spectroscopy results to: {OUT_FILE}")

    # quick summary
    print("\nSummary:")
    print("Total checked:", len(out_df))
    print("Spectra found:", int(out_df["has_spectra"].sum()))
    print("No spectra:", int((~out_df["has_spectra"]).sum()))


if __name__ == "__main__":
    main()
