import os
import random
import shutil

RANDOM_SEED = 42
TEST_RATIO = 0.10  # 10% test

SRC_ROOT = "data/processed"
TRAIN_ROOT = "data/processed/train"
TEST_ROOT = "data/processed/test"

CLASSES = ["lens", "non_lens"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".gif")


def ensure_dirs():
    for split_root in [TRAIN_ROOT, TEST_ROOT]:
        os.makedirs(split_root, exist_ok=True)
        for cls in CLASSES:
            os.makedirs(os.path.join(split_root, cls), exist_ok=True)


def split_class(class_name):
    src_dir = os.path.join(SRC_ROOT, class_name)
    if not os.path.exists(src_dir):
        print(f"[WARN] Missing folder: {src_dir}")
        return

    files = [f for f in os.listdir(src_dir) if f.lower().endswith(VALID_EXTS)]
    if len(files) == 0:
        print(f"[WARN] No images found in {src_dir}")
        return

    random.shuffle(files)
    n_total = len(files)
    n_test = int(n_total * TEST_RATIO)

    test_files = files[:n_test]
    train_files = files[n_test:]

    # Move into split folders
    for f in train_files:
        src = os.path.join(src_dir, f)
        dst = os.path.join(TRAIN_ROOT, class_name, f)
        if os.path.exists(src):
            shutil.move(src, dst)

    for f in test_files:
        src = os.path.join(src_dir, f)
        dst = os.path.join(TEST_ROOT, class_name, f)
        if os.path.exists(src):
            shutil.move(src, dst)

    print(f"[OK] {class_name}: total={n_total}, train={len(train_files)}, test={len(test_files)}")


def main():
    random.seed(RANDOM_SEED)
    ensure_dirs()

    for cls in CLASSES:
        split_class(cls)

    print("\n✅ Split complete.")
    print("Train folders:", TRAIN_ROOT)
    print("Test folders: ", TEST_ROOT)


if __name__ == "__main__":
    main()
