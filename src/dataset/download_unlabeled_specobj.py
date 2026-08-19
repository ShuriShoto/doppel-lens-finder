import os
import csv
import requests
from astroquery.sdss import SDSS
from astropy.coordinates import SkyCoord
import astropy.units as u

OUT_DIR = "data/unlabeled"
OUT_CSV = os.path.join(OUT_DIR, "unlabeled_coords.csv")

N = 500  # change later to 1500 if you want
WIDTH = 256
HEIGHT = 256
SCALE = 0.396

def download_cutout(ra, dec, width=WIDTH, height=HEIGHT, scale=SCALE, timeout=15):
    url = (
        "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale={scale}&width={width}&height={height}&opt=&query="
    )
    return requests.get(url, timeout=timeout)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Querying SDSS for spectroscopic objects...")
    query = f"""
    SELECT TOP {N*3}
        s.ra, s.dec
    FROM SpecObj AS sp
    JOIN SpecObjAll AS s ON sp.specObjID = s.specObjID
    WHERE sp.class = 'GALAXY'
    """

    res = SDSS.query_sql(query)
    if res is None or len(res) == 0:
        print("No results from SDSS SQL query.")
        return

    coords = [(float(r["ra"]), float(r["dec"])) for r in res]
    print(f"Got {len(coords)} spectroscopic galaxy coordinates.")

    saved = 0

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "ra", "dec"])

        for i, (ra, dec) in enumerate(coords):
            if saved >= N:
                break

            try:
                r = download_cutout(ra, dec)
                if r.status_code != 200 or len(r.content) < 3000:
                    continue

                fname = f"unlabeled_{saved:05d}.jpg"
                out_path = os.path.join(OUT_DIR, fname)

                with open(out_path, "wb") as imgf:
                    imgf.write(r.content)

                writer.writerow([fname, ra, dec])

                saved += 1
                if saved % 25 == 0:
                    print(f"[{saved}/{N}] downloaded")

            except Exception:
                continue

    print("Done.")
    print("Saved:", saved)
    print("CSV:", OUT_CSV)

if __name__ == "__main__":
    main()
