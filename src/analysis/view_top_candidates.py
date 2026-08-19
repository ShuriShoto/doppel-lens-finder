import os
import pandas as pd

RANK_FILE = "models/ranked_candidates.csv"
IMG_DIR = "data/unlabeled"
TOP_N = 10


df = pd.read_csv(RANK_FILE).head(TOP_N)

print(df)

for fname in df["filename"]:
    path = os.path.join(IMG_DIR, fname)
    os.startfile(path)   # Windows only
