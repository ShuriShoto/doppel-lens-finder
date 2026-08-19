import sys
import os

# Add src/ to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from model.lens_cnn import LensCNN
from dataset.preprocess import load_and_preprocess_image


MODEL_PATH = "models/lens_cnn.pth"

def predict_image(image_path):
    device = torch.device("cpu")

    # Load model
    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Load and preprocess image
    x = load_and_preprocess_image(image_path).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = model(x).item()

    return prob


if __name__ == "__main__":
    test_path = "data/raw/example_sdss.jpg"

    if not os.path.exists(test_path):
        print("Test image not found:", test_path)
    else:
        p = predict_image(test_path)
        print(f"Predicted P(lens) for {test_path}: {p:.4f}")
