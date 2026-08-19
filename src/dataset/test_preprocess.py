from preprocess import load_and_preprocess_image

img_tensor = load_and_preprocess_image("data/raw/example_sdss.jpg")

print("Tensor shape:", img_tensor.shape)
print("Min pixel:", img_tensor.min().item())
print("Max pixel:", img_tensor.max().item())
