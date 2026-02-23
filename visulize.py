import torch
import matplotlib.pyplot as plt
from dataset import VOCSegmentationDataset
from model import UNet
from torch.utils.data import DataLoader
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset Path
dataset_path = r"C:\Users\vitco\.cache\kagglehub\datasets\sovitrath\voc-2012-segmentation-data\versions\1\voc_2012_segmentation_data"

valid_images = os.path.join(dataset_path, "valid_images")
valid_masks = os.path.join(dataset_path, "valid_labels")

dataset = VOCSegmentationDataset(valid_images, valid_masks)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# Load Model
model = UNet(num_classes=21).to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# One Sample
image, mask = next(iter(loader))
image = image.to(device)

with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1)

# Remove batch dimension
image = image.squeeze(0).cpu().permute(1, 2, 0)
mask = mask.squeeze(0)
prediction = prediction.squeeze(0).cpu()

# Plot
plt.figure()
plt.imshow(image)
plt.title("Original Image")
plt.show()

plt.figure()
plt.imshow(mask)
plt.title("Ground Truth Mask")
plt.show()

plt.figure()
plt.imshow(prediction)
plt.title("Predicted Mask")
plt.show()

print("Unique predicted classes:", torch.unique(prediction))
