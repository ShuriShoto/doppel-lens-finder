import os
from torch.utils.data import Dataset
from src.dataset.preprocess import load_and_preprocess_image


class LensDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []

        # label 0 = non_lens, label 1 = lens
        class_map = {
            "non_lens": 0,
            "lens": 1,
            "lens_real": 1,
            "lens_real_sdss": 1,
            "lens_castles": 1,
        }

        for folder, label in class_map.items():
            class_dir = os.path.join(root_dir, folder)
            if not os.path.exists(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.samples.append((os.path.join(class_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = load_and_preprocess_image(img_path)
        return image, label