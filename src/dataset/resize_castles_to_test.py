import os
import glob
from PIL import Image

inp = "data/raw/castles_png"
out = "data/processed/test/lens_real"

os.makedirs(out, exist_ok=True)

target_size = (128, 128)  # must match your preprocess size

files = glob.glob(os.path.join(inp, "*.png"))
print("PNGs found:", len(files))

saved = 0

for f in files:
    im = Image.open(f).convert("RGB")
    im = im.resize(target_size)

    base = os.path.splitext(os.path.basename(f))[0]
    out_path = os.path.join(out, base + ".jpg")

    im.save(out_path, quality=95)
    saved += 1

print("Saved JPGs:", saved)
