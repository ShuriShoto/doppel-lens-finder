import os
import csv
import random
import requests


def download_sdss_cutout(ra, dec, scale=0.396, width=256, height=256, timeout=10):
    url = (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query="
    )
    return requests.get(url, timeout=timeout)


def download_unlabeled(n=1500, out_dir="data/unlabeled"):
    os.makedirs(out_dir, exist_ok=True)

    coords_path = os.path.join(out_dir, "unlabeled_coords.csv")

    print(f"Downloading {n} unlabeled SDSS cutouts...")
    print(f"Saving images to: {out_dir}")
    print(f"Saving coords to:  {coords_path}")

    # open CSV once and write header
    with open(coords_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["filename", "ra", "dec"])

        saved = 0
        attempts = 0

        while saved < n and attempts < n * 20:
            attempts += 1

            # SDSS-ish sky region
            ra = random.uniform(120, 240)
            dec = random.uniform(-1, 60)

            try:
                r = download_sdss_cutout(ra, dec)
            except Exception:
                continue

            if r.status_code != 200:
                continue

            # filter out empty/blank-ish images
            if len(r.content) < 4000:
                continue

            fname = f"unlabeled_{saved:05d}.jpg"
            out_path = os.path.join(out_dir, fname)

            with open(out_path, "wb") as imgf:
                imgf.write(r.content)

            # ✅ write coords for this exact filename
            writer.writerow([fname, ra, dec])

            saved += 1
            if saved % 50 == 0 or saved <= 10:
                print(f"[{saved}/{n}] Saved {fname}")

        print("Done.")
        print(f"Saved: {saved}")
        print(f"Attempts: {attempts}")


if __name__ == "__main__":
    download_unlabeled(n=1500)
