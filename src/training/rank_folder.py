import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from model.lens_cnn import LensCNN
from dataset.preprocess import load_and_preprocess_image


MODEL_PATH = "models/lens_cnn.pth"


def rank_images(folder_path, output_csv="models/ranked_candidates.csv"):
    device = torch.device("cpu")

    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    results = []

    for fname in os.listdir(folder_path):
        if not fname.lower().endswith(".jpg"):
            continue

        path = os.path.join(folder_path, fname)
        x = load_and_preprocess_image(path).unsqueeze(0).to(device)

        with torch.no_grad():
            prob = model(x).item()

        results.append((fname, prob))

    results.sort(key=lambda x: x[1], reverse=True)

    os.makedirs("models", exist_ok=True)
    with open(output_csv, "w") as f:
        f.write("filename,probability\n")
        for fname, prob in results:
            f.write(f"{fname},{prob:.6f}\n")

    print(f"Saved ranking to {output_csv}")
    print("Top 5 candidates:")
    for row in results[:5]:
        print(row)


if __name__ == "__main__":
    folder = "data/processed/non_lens"
    if not os.path.exists(folder):
        print("Folder not found:", folder)
    else:
        rank_images(folder)