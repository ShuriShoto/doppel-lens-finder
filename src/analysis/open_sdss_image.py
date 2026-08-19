import os
import sys
import webbrowser
import pandas as pd
from PIL import Image

# ---------------- CONFIG ----------------
COORDS_CSV = "data/unlabeled/unlabeled_coords.csv"
IMAGE_DIR  = "data/unlabeled"
# ----------------------------------------


def open_image_with_sdss(filename):
    df = pd.read_csv(COORDS_CSV)

    row = df[df["filename"] == filename]

    if len(row) == 0:
        print("❌ Filename not found in coords CSV")
        return

    ra  = float(row.iloc[0]["ra"])
    dec = float(row.iloc[0]["dec"])

    print("\n✅ Image info")
    print("File:", filename)
    print("RA  :", ra)
    print("DEC :", dec)

    # -------- open local image ----------
    img_path = os.path.join(IMAGE_DIR, filename)

    if os.path.exists(img_path):
        Image.open(img_path).show()
    else:
        print("⚠️ Local image not found")

    # -------- open SDSS viewer ----------
    skyviewer = (
        f"https://skyserver.sdss.org/dr16/en/tools/chart/navi.aspx"
        f"?ra={ra}&dec={dec}&scale=0.2"
    )

    cutout = (
        f"https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
        f"?ra={ra}&dec={dec}&scale=0.396&width=512&height=512"
    )

    print("\nOpening SDSS browser links...")

    webbrowser.open(skyviewer)
    webbrowser.open(cutout)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage:")
        print("python -m src.analysis.open_sdss_image unlabeled_00529.jpg")
        sys.exit()

    open_image_with_sdss(sys.argv[1])
