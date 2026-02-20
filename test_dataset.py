import torch
from torch.utils.data import DataLoader
from dataset import VOCSegmentationDataset

dataset_path = r"C:\Users\vitco\.cache\kagglehub\datasets\sovitrath\voc-2012-segmentation-data\versions\1\voc_2012_segmentation_data"

train_images = dataset_path + "/train_images"
train_masks = dataset_path + "/train_labels"

dataset = VOCSegmentationDataset(train_images, train_masks)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

images, masks = next(iter(loader))

print("Image shape:", images.shape)
print("Mask shape:", masks.shape)
print("Unique mask values:", torch.unique(masks))
