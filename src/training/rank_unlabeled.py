import os
import torch

from src.model.lens_cnn import LensCNN
from src.dataset.preprocess import load_and_preprocess_image
from src.analysis.sdss_photometry import quasar_color_veto

# ================== CONFIG ================== #

MODEL_PATH = "models/lens_cnn.pth"
UNLABELED_DIR = "data/unlabeled"

# CNN probability thresholds
STRONG_THRESHOLD = 0.95
WEAK_THRESHOLD   = 0.85

# Star / saturation rejection
SATURATION_MAXPIX_THRESHOLD = 0.98

# ============================================ #


def rank_unlabeled():
    device = torch.device("cpu")

    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    results = []

    files = [
        f for f in os.listdir(UNLABELED_DIR)
        if f.lower().endswith((".jpg", ".png"))
    ]

    print(f"Scanning {len(files)} unlabeled images...")

    for fname in files:
        path = os.path.join(UNLABELED_DIR, fname)

        # ---- Load image ----
        x = load_and_preprocess_image(path).to(device)

        # ---- Filter 0: saturated stars / spikes ----
        if float(x.max().item()) > SATURATION_MAXPIX_THRESHOLD:
            results.append((fname, 0.0))
            continue

        # ---- CNN inference ----
        with torch.no_grad():
            prob = model(x.unsqueeze(0)).item()

        # ---- Filter 1: quasar colour veto (SOFT) ----
        # NOTE: magnitudes not wired yet → placeholders
        u_mag = None
        g_mag = None
        r_mag = None

        if quasar_color_veto(u_mag, g_mag, r_mag):
            prob *= 0.5  # soft penalty, NOT rejection

        results.append((fname, prob))

    # ---- Sort results ----
    results.sort(key=lambda x: x[1], reverse=True)

    strong = [(f, p) for f, p in results if p >= STRONG_THRESHOLD]
    weak   = [(f, p) for f, p in results if WEAK_THRESHOLD <= p < STRONG_THRESHOLD]
    neg    = [(f, p) for f, p in results if p < WEAK_THRESHOLD]

    os.makedirs("models", exist_ok=True)

    # ---- Save CSVs ----
    def write_csv(path, rows):
        with open(path, "w") as f:
            f.write("filename,probability\n")
            for fname, prob in rows:
                f.write(f"{fname},{prob:.6f}\n")

    write_csv("models/ranked_candidates.csv", results)
    write_csv("models/strong_candidates.csv", strong)
    write_csv("models/weak_candidates.csv", weak)
    write_csv("models/negative_candidates.csv", neg)

    # ---- Summary ----
    print("\n✅ Ranking complete")
    print(f"Strong candidates: {len(strong)}")
    print(f"Weak candidates:   {len(weak)}")
    print(f"Negatives:         {len(neg)}")

    print("\nTop 10 candidates:")
    for row in results[:10]:
        print(row)


if __name__ == "__main__":
    rank_unlabeled()
