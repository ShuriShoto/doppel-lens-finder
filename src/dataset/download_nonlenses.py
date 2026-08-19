import os
import random
import time
import requests


def build_sdss_url(ra, dec, scale=0.396, width=256, height=256):
    return (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}"
    )


def download_sdss_cutout(ra, dec, timeout=10, retries=3):
    url = build_sdss_url(ra, dec)

    for _ in range(retries):
        try:
            r = requests.get(url, timeout=timeout)

            # Must be a JPEG
            ctype = r.headers.get("Content-Type", "")
            if r.status_code == 200 and "image/jpeg" in ctype and len(r.content) >= 1500:
                return r.content

        except requests.exceptions.RequestException:
            pass

        time.sleep(0.5)

    return None


def download_nonlenses(
    n=50,
    out_dir="data/processed/non_lens",
    progress_every=10
):
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    attempts = 0
    max_attempts = n * 50

    print(f"Target: {n} non-lens images (256x256 JPEG)")
    print(f"Saving to: {out_dir}\n")

    while count < n and attempts < max_attempts:
        attempts += 1

        # Better SDSS-heavy region (RA 150–230 tends to do better)
        ra = random.uniform(150, 230)
        dec = random.uniform(0, 60)

        if attempts % progress_every == 0:
            print(f"[Progress] Attempts={attempts} | Saved={count}/{n}")

        content = download_sdss_cutout(ra, dec)

        if content is None:
            continue

        out_path = os.path.join(out_dir, f"nonlens_{count:05d}.jpg")
        with open(out_path, "wb") as f:
            f.write(content)

        count += 1
        print(f"[{count}/{n}] Saved {out_path}")

        time.sleep(0.1)

    print("\nDone.")
    print(f"Downloaded {count}/{n} non-lens images.")
    print(f"Total attempts: {attempts}")


if __name__ == "__main__":
    download_nonlenses(n=1500)
