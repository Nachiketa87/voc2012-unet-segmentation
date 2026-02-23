import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import VOCSegmentationDataset
from model import UNet
from tqdm import tqdm
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Dataset Paths
dataset_path = r"C:\Users\vitco\.cache\kagglehub\datasets\sovitrath\voc-2012-segmentation-data\versions\1\voc_2012_segmentation_data"

train_images = os.path.join(dataset_path, "train_images")
train_masks = os.path.join(dataset_path, "train_labels")

valid_images = os.path.join(dataset_path, "valid_images")
valid_masks = os.path.join(dataset_path, "valid_labels")

# Datasets & Loaders
train_dataset = VOCSegmentationDataset(train_images, train_masks)
valid_dataset = VOCSegmentationDataset(valid_images, valid_masks)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=8, shuffle=False)

# Model
model = UNet(num_classes=21).to(device)

# Loss & Optimizer
class_weights = torch.ones(21).to(device)
class_weights[0] = 0.3  

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    ignore_index=255
)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

if os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth", map_location=device))
    print("Resuming training from saved weights")

num_epochs = 30

for epoch in range(num_epochs):

    # Training
    model.train()
    train_loss = 0

    for images, masks in tqdm(train_loader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # Validation 
    model.eval()
    valid_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, masks in valid_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            valid_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            valid_mask = masks != 255
            correct += (preds[valid_mask] == masks[valid_mask]).sum().item()
            total += valid_mask.sum().item()

    avg_valid_loss = valid_loss / len(valid_loader)
    accuracy = correct / total

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {avg_train_loss:.4f} "
          f"Valid Loss: {avg_valid_loss:.4f} "
          f"Pixel Acc: {accuracy:.4f}")

    torch.save(model.state_dict(), "model.pth")
    print("Model saved successfully!")
