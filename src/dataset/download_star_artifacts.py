import os
import random
import time
import requests


def download_sdss_cutout(ra, dec, scale=0.396, width=256, height=256, timeout=10):
    url = (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}"
    )
    return requests.get(url, timeout=timeout)


def download_star_artifacts(n=300, out_dir="data/processed/star_artifacts"):
    os.makedirs(out_dir, exist_ok=True)

    print(f"Target: {n} star-like cutouts")
    print(f"Saving to: {out_dir}\n")

    saved = 0
    attempts = 0

    while saved < n and attempts < n * 30:
        attempts += 1

        # Random coordinates in SDSS footprint region (rough)
        ra = random.uniform(120, 240)
        dec = random.uniform(-5, 60)

        try:
            r = download_sdss_cutout(ra, dec)
        except Exception:
            continue

        if r.status_code != 200:
            continue

        # Very small JPEGs are often "blank/empty"
        if len(r.content) < 2000:
            continue

        out_path = os.path.join(out_dir, f"star_{saved:05d}.jpg")
        with open(out_path, "wb") as f:
            f.write(r.content)

        saved += 1

        if saved % 25 == 0:
            print(f"[{saved}/{n}] downloaded...")

        time.sleep(0.05)

    print("\nDone.")
    print(f"Downloaded {saved}/{n} star artifacts.")
    print(f"Total attempts: {attempts}")


if __name__ == "__main__":
    download_star_artifacts(n=300)
