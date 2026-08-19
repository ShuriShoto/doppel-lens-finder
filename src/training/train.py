import sys
import os

# Add src/ to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset.lens_dataset import LensDataset
from src.model.lens_cnn import LensCNN
# Hyperparameters
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 1e-3

# Device (CPU for now)
device = torch.device("cpu")

# Load dataset
dataset = LensDataset("data/processed/train")
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Model
model = LensCNN().to(device)

# Loss and optimizer
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("Starting training...")

# Training loop
for epoch in range(EPOCHS):
    epoch_loss = 0.0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

print("Training complete.")

# Save model
torch.save(model.state_dict(), "models/lens_cnn.pth")
print("Model saved to models/lens_cnn.pth")
