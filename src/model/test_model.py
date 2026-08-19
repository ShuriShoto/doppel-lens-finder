import torch
from lens_cnn import LensCNN

model = LensCNN()

dummy_input = torch.randn(1, 3, 100, 100)
output = model(dummy_input)

print("Model output:", output.item())
