import os
import pandas as pd

coords = pd.read_csv("data/unlabeled/unlabeled_coords.csv")
scores = pd.read_csv("models/ranked_candidates.csv")

df = scores.merge(coords, on="filename")

top = df.head(10)

print(top[["filename","probability","ra","dec"]])

for f in top["filename"]:
    os.startfile(os.path.join("data/unlabeled", f))
