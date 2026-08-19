import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

from src.model.lens_cnn import LensCNN
from src.dataset.preprocess import load_and_preprocess_image


MODEL_PATH = "models/lens_cnn.pth"
TEST_ROOT = "data/processed/test"

CLASSES = ["non_lens", "lens"]  # label 0 = non_lens, label 1 = lens


def load_test_files():
    samples = []

    for label, class_name in enumerate(CLASSES):
        class_dir = os.path.join(TEST_ROOT, class_name)
        if not os.path.exists(class_dir):
            raise FileNotFoundError(f"Missing folder: {class_dir}")

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg", ".gif")):
                samples.append((os.path.join(class_dir, fname), label))

    return samples


def main():
    device = torch.device("cpu")

    # Load model
    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    samples = load_test_files()
    print(f"✅ Loaded {len(samples)} test images")

    y_true = []
    y_prob = []
    y_pred = []

    for path, label in samples:
        x = load_and_preprocess_image(path).unsqueeze(0).to(device)

        with torch.no_grad():
            prob_lens = model(x).item()  # probability of lens

        pred = 1 if prob_lens >= 0.5 else 0

        y_true.append(label)
        y_prob.append(prob_lens)
        y_pred.append(pred)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = np.array(y_pred)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\n✅ Confusion Matrix (rows=true, cols=pred):")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot()
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png")
    print("\n✅ Saved confusion matrix to models/confusion_matrix.png")

    # ROC + AUC
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("models/roc_curve.png")
    print("✅ Saved ROC curve to models/roc_curve.png")
    print(f"\n✅ AUC = {roc_auc:.6f}")


if __name__ == "__main__":
    main()
