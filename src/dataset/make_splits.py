import os
import random
import shutil

RANDOM_SEED = 42

SRC_LENS = "data/processed/lens"
SRC_NONLENS = "data/processed/non_lens"

OUT_ROOT = "data/splits"
SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}


def clear_and_make_dirs():
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)

    for split in SPLITS:
        os.makedirs(os.path.join(OUT_ROOT, split, "lens"), exist_ok=True)
        os.makedirs(os.path.join(OUT_ROOT, split, "non_lens"), exist_ok=True)


def split_and_copy(src_folder, class_name):
    files = [f for f in os.listdir(src_folder) if f.lower().endswith((".jpg", ".png"))]
    random.shuffle(files)

    n = len(files)
    n_train = int(SPLITS["train"] * n)
    n_val = int(SPLITS["val"] * n)
    n_test = n - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    mapping = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }

    for split, split_files in mapping.items():
        out_dir = os.path.join(OUT_ROOT, split, class_name)
        for fname in split_files:
            src_path = os.path.join(src_folder, fname)
            dst_path = os.path.join(out_dir, fname)
            shutil.copy(src_path, dst_path)

    return n_train, n_val, n_test


if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    clear_and_make_dirs()

    lens_split = split_and_copy(SRC_LENS, "lens")
    nonlens_split = split_and_copy(SRC_NONLENS, "non_lens")

    print("✅ Splits created in:", OUT_ROOT)
    print("Lens split (train/val/test):", lens_split)
    print("Non-lens split (train/val/test):", nonlens_split)
