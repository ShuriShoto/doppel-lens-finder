import os
import glob
from PIL import Image

inp = "data/raw/castles_gif"
out = "data/raw/castles_png"

os.makedirs(out, exist_ok=True)

files = glob.glob(os.path.join(inp, "*.gif"))
print("GIFs found:", len(files))

for f in files:
    im = Image.open(f).convert("RGB")
    base = os.path.splitext(os.path.basename(f))[0]
    out_path = os.path.join(out, base + ".png")
    im.save(out_path)

pngs = glob.glob(os.path.join(out, "*.png"))
print("PNGs saved:", len(pngs))
