import os
import csv
import time
import requests


def build_sdss_url(ra, dec, scale=0.396, width=256, height=256):
    return (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}"
    )


def download_cutout(ra, dec, timeout=10, retries=3):
    url = build_sdss_url(ra, dec)

    for _ in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            ctype = r.headers.get("Content-Type", "")
            if r.status_code == 200 and "image/jpeg" in ctype and len(r.content) >= 1500:
                return r.content
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.5)

    return None


def download_real_lenses(csv_path="data/real_lenses.csv", out_dir="data/processed/lens_real"):
    os.makedirs(out_dir, exist_ok=True)

    saved = 0
    skipped = 0
    failed = 0

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("CSV has no lens rows yet. Add RA/DEC first.")
        return

    for i, row in enumerate(rows):
        name = row["name"].strip()
        ra = float(row["ra"])
        dec = float(row["dec"])

        content = download_cutout(ra, dec)
        if content is None:
            print(f"[FAIL] {name} (RA={ra}, DEC={dec})")
            failed += 1
            continue

        out_path = os.path.join(out_dir, f"{i:05d}_{name.replace(' ', '_')}.jpg")
        with open(out_path, "wb") as imgf:
            imgf.write(content)

        saved += 1
        print(f"[OK] {saved}/{len(rows)} Saved {out_path}")
        time.sleep(0.1)

    print("\nDone.")
    print("Saved:", saved)
    print("Skipped:", skipped)
    print("Failed:", failed)


if __name__ == "__main__":
    download_real_lenses()
