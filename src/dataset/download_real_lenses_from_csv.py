import os
import csv
import time
import requests

CSV_PATH = "data/real_lenses/real_lenses.csv"
OUT_DIR = "data/processed/test/lens_real"

SCALE = 0.30
WIDTH = 256
HEIGHT = 256

TIMEOUT = 15
SLEEP_BETWEEN = 0.25


def sdss_cutout_url(ra, dec, scale=SCALE, width=WIDTH, height=HEIGHT):
    return (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query="
    )


def download_one(ra, dec, out_path):
    url = sdss_cutout_url(ra, dec)
    r = requests.get(url, timeout=TIMEOUT)

    # SDSS sometimes returns tiny "blank" images even with status 200
    if r.status_code != 200 or len(r.content) < 3000:
        return False

    with open(out_path, "wb") as f:
        f.write(r.content)
    return True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        print(f"❌ CSV not found: {CSV_PATH}")
        return

    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Targets in CSV: {len(rows)}")
    print(f"Saving to: {OUT_DIR}")

    saved = 0
    skipped = 0
    failed = 0

    for i, row in enumerate(rows, start=1):
        name = row["name"].strip()
        ra = float(row["ra"])
        dec = float(row["dec"])

        out_path = os.path.join(OUT_DIR, f"{name}.jpg")

        if os.path.exists(out_path):
            print(f"[SKIP] Already exists: {name}")
            skipped += 1
            continue

        ok = download_one(ra, dec, out_path)

        if ok:
            saved += 1
            print(f"[{i}/{len(rows)}] ✅ Saved {name}.jpg")
        else:
            failed += 1
            print(f"[{i}/{len(rows)}] ❌ Failed {name} (no SDSS image) ra={ra} dec={dec}")

        time.sleep(SLEEP_BETWEEN)

    print("\nDone.")
    print(f"Saved:  {saved}")
    print(f"Skipped:{skipped}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
