import os
import random
import time
import requests


def build_sdss_url(ra, dec, scale=0.396, width=128, height=128):
    return (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query="
    )


def download_sdss_cutout(ra, dec, timeout=10):
    url = build_sdss_url(ra, dec)
    return requests.get(url, timeout=timeout)


def download_nonlenses(
    n=200,
    out_dir="data/processed/non_lens",
    timeout=10,
    max_attempts_multiplier=20,
    progress_every=10
):
    """
    Download random SDSS image cutouts to create a NON-LENS dataset.
    Adds progress prints so it never looks frozen.
    """
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    attempts = 0
    max_attempts = n * max_attempts_multiplier

    print(f"Starting download: target={n} images")
    print(f"Saving into: {out_dir}")
    print("This can take a few minutes depending on SDSS server speed...\n")

    while count < n and attempts < max_attempts:
        attempts += 1

        # Rough SDSS-friendly random sky region
        ra = random.uniform(120, 240)
        dec = random.uniform(-1, 60)

        if attempts % progress_every == 0:
            print(f"[Progress] Attempts={attempts} | Saved={count}/{n}")

        try:
            r = download_sdss_cutout(ra, dec, timeout=timeout)
        except requests.exceptions.RequestException:
            # timeout / connection issue
            continue

        # Sometimes SDSS returns tiny placeholder bytes or invalid response
        if r.status_code != 200 or len(r.content) < 5000:
            continue

        out_path = os.path.join(out_dir, f"nonlens_{count:05d}.jpg")
        with open(out_path, "wb") as f:
            f.write(r.content)

        count += 1
        print(f"[{count}/{n}] Saved {out_path}")

        # Small pause to be polite to SDSS servers
        time.sleep(0.1)

    print("\nFinished.")
    print(f"Downloaded {count}/{n} non-lens images.")
    print(f"Total attempts: {attempts}")


if __name__ == "__main__":
    download_nonlenses(n=200)
