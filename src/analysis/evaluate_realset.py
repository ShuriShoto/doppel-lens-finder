import os
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

from src.model.lens_cnn import LensCNN
from src.dataset.preprocess import load_and_preprocess_image

MODEL_PATH = "models/lens_cnn.pth"

REAL_LENS_DIR = "data/processed/test_real/lens_real"
REAL_NONLENS_DIR = "data/processed/test_real/non_lens"

OUT_CONFUSION = "models/confusion_matrix_realset.png"
OUT_ROC = "models/roc_curve_realset.png"


def load_folder(folder, label):
    items = []
    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".png", ".gif", ".jpeg")):
            items.append((os.path.join(folder, f), label))
    return items


def main():
    device = torch.device("cpu")

    # Load model
    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Build dataset
    samples = []
    samples += load_folder(REAL_NONLENS_DIR, 0)
    samples += load_folder(REAL_LENS_DIR, 1)

    if len(samples) == 0:
        print("❌ No images found in test_real folders.")
        return

    y_true = []
    y_prob = []
    y_pred = []

    for path, label in samples:
        x = load_and_preprocess_image(path).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = model(x).item()

        pred = 1 if prob >= 0.5 else 0

        y_true.append(label)
        y_prob.append(prob)
        y_pred.append(pred)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\n✅ Confusion Matrix (rows=true, cols=pred):")
    print(cm)

    os.makedirs("models", exist_ok=True)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (Real Set)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.savefig(OUT_CONFUSION)
    plt.close()
    print(f"\n✅ Saved confusion matrix to {OUT_CONFUSION}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve (Real Set)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(OUT_ROC)
    plt.close()
    print(f"✅ Saved ROC curve to {OUT_ROC}")
    print(f"\n✅ AUC = {roc_auc:.6f}")


if __name__ == "__main__":
    main()
