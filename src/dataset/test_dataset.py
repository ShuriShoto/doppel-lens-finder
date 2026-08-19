from lens_dataset import LensDataset

dataset = LensDataset("data/processed")

print("Total samples:", len(dataset))

image, label = dataset[0]
print("Image shape:", image.shape)
print("Label:", label)
