import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.model.lens_cnn import LensCNN
from src.dataset.preprocess import load_and_preprocess_image

MODEL_PATH = "models/lens_cnn.pth"

# test set folders (real SDSS lenses vs SDSS non-lens)
LENS_DIR = "data/processed/test_real/lens_real_sdss"
NONLENS_DIR = "data/processed/test_real/non_lens_sdss"

OUT_CM = "models/confusion_matrix_sdss_realset.png"
OUT_ROC = "models/roc_curve_sdss_realset.png"

THRESHOLD = 0.50


def roc_auc_score_manual(y_true, y_score, steps=500):
    # Compute ROC curve points
    thresholds = np.linspace(0, 1, steps)
    tpr_list = []
    fpr_list = []

    y_true = np.array(y_true)
    y_score = np.array(y_score)

    for t in thresholds:
        y_pred = (y_score >= t).astype(int)

        TP = np.sum((y_true == 1) & (y_pred == 1))
        TN = np.sum((y_true == 0) & (y_pred == 0))
        FP = np.sum((y_true == 0) & (y_pred == 1))
        FN = np.sum((y_true == 1) & (y_pred == 0))

        tpr = TP / (TP + FN) if (TP + FN) > 0 else 0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0

        tpr_list.append(tpr)
        fpr_list.append(fpr)

    # Sort by FPR so trapezoid area works
    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    order = np.argsort(fpr_arr)

    fpr_arr = fpr_arr[order]
    tpr_arr = tpr_arr[order]

    # AUC via trapezoidal rule
    auc = np.trapz(tpr_arr, fpr_arr)

    return fpr_arr, tpr_arr, auc


def confusion_matrix_manual(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    TP = np.sum((y_true == 1) & (y_pred == 1))

    return np.array([[TN, FP],
                     [FN, TP]])


def metrics_from_cm(cm):
    TN, FP = cm[0]
    FN, TP = cm[1]

    acc = (TP + TN) / (TP + TN + FP + FN + 1e-9)
    prec = TP / (TP + FP + 1e-9)
    rec = TP / (TP + FN + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    return acc, prec, rec, f1


def load_files(folder):
    if not os.path.exists(folder):
        return []
    return [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg", ".gif"))]


def main():
    device = torch.device("cpu")

    model = LensCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    lens_files = load_files(LENS_DIR)
    nonlens_files = load_files(NONLENS_DIR)

    if len(lens_files) == 0 or len(nonlens_files) == 0:
        print("❌ ERROR: One of the folders is empty.")
        print("Lens folder:", LENS_DIR, "count:", len(lens_files))
        print("Non-lens folder:", NONLENS_DIR, "count:", len(nonlens_files))
        return

    y_true = []
    y_score = []

    # Lenses = 1
    for f in lens_files:
        path = os.path.join(LENS_DIR, f)
        x = load_and_preprocess_image(path).unsqueeze(0).to(device)
        with torch.no_grad():
            p = model(x).item()
        y_true.append(1)
        y_score.append(p)

    # Non-lenses = 0
    for f in nonlens_files:
        path = os.path.join(NONLENS_DIR, f)
        x = load_and_preprocess_image(path).unsqueeze(0).to(device)
        with torch.no_grad():
            p = model(x).item()
        y_true.append(0)
        y_score.append(p)

    # Confusion matrix at threshold
    y_pred = [1 if p >= THRESHOLD else 0 for p in y_score]
    cm = confusion_matrix_manual(y_true, y_pred)

    print("\n✅ Confusion Matrix (rows=true, cols=pred):")
    print(cm)

    acc, prec, rec, f1 = metrics_from_cm(cm)
    print(f"\nThreshold = {THRESHOLD}")
    print(f"Accuracy  = {acc:.4f}")
    print(f"Precision = {prec:.4f}")
    print(f"Recall    = {rec:.4f}")
    print(f"F1 score  = {f1:.4f}")

    # Plot confusion matrix
    os.makedirs("models", exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix (SDSS Realset)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["Non-lens", "Lens"])
    plt.yticks([0, 1], ["Non-lens", "Lens"])

    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(OUT_CM, dpi=200)
    plt.close()
    print(f"\n✅ Saved confusion matrix to {OUT_CM}")

    # ROC + AUC
    fpr, tpr, auc = roc_auc_score_manual(y_true, y_score, steps=800)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (SDSS Realset)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_ROC, dpi=200)
    plt.close()
    print(f"✅ Saved ROC curve to {OUT_ROC}")
    print(f"\n✅ AUC = {auc:.6f}")


if __name__ == "__main__":
    main()
