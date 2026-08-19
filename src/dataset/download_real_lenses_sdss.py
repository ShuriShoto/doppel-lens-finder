import os
import csv
import requests

CSV_PATH = "data/real_lenses_sdss.csv"
OUT_DIR = "data/processed/test_real/lens_real_sdss"

WIDTH = 256
HEIGHT = 256
SCALE = 0.396  # SDSS pixel scale


def sdss_cutout_url(ra, dec, scale=SCALE, width=WIDTH, height=HEIGHT):
    return (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query="
    )


def download_real_lenses():
    os.makedirs(OUT_DIR, exist_ok=True)

    saved = 0
    skipped = 0

    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Targets in CSV: {len(rows)}")
    print(f"Saving to: {OUT_DIR}")

    for i, row in enumerate(rows, start=1):
        name = row["name"].strip()
        ra = float(row["ra"])
        dec = float(row["dec"])

        url = sdss_cutout_url(ra, dec)

        try:
            r = requests.get(url, timeout=15)
            if r.status_code != 200 or len(r.content) < 3000:
                print(f"[SKIP] {name} (no SDSS image) ra={ra} dec={dec}")
                skipped += 1
                continue

            out_path = os.path.join(OUT_DIR, f"{name}.jpg")
            with open(out_path, "wb") as out:
                out.write(r.content)

            saved += 1
            print(f"[{i}/{len(rows)}] Saved {out_path}")

        except Exception as e:
            print(f"[FAIL] {name} ra={ra} dec={dec} err={e}")
            skipped += 1

    print("\nDone.")
    print(f"Saved:   {saved}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    download_real_lenses()
