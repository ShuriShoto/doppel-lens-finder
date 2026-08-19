from PIL import Image
import torch
from torchvision import transforms

# CNN input size
IMAGE_SIZE = 100

# Define transformations
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),  # Converts to [0,1] and C×H×W
])

def load_and_preprocess_image(path):
    """
    Load image and convert to CNN-ready tensor
    """
    image = Image.open(path).convert("RGB")
    tensor = transform(image)
    return tensor
