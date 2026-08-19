import os
from PIL import Image
import numpy as np

# INPUT / OUTPUT
IN_DIR  = "data/raw/castles_png"
OUT_DIR = "data/processed/castles_clean"

# Crop fraction from each edge (8% is safe for CASTLE)
CROP_FRAC = 0.08


def clean_castle_image(img, frac=CROP_FRAC):
    """
    Remove borders (text, scale bars) by cropping edges.
    """
    w, h = img.size
    dx = int(w * frac)
    dy = int(h * frac)
    return img.crop((dx, dy, w - dx, h - dy))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    files = [
        f for f in os.listdir(IN_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(f"Found {len(files)} CASTLE images")

    saved = 0
    for fname in files:
        in_path  = os.path.join(IN_DIR, fname)
        out_path = os.path.join(OUT_DIR, fname)

        try:
            img = Image.open(in_path).convert("RGB")
            img = clean_castle_image(img)
            img.save(out_path)
            saved += 1
        except Exception as e:
            print(f"[SKIP] {fname}: {e}")

    print(f"✅ Cleaned CASTLE images saved: {saved}")


if __name__ == "__main__":
    main()
