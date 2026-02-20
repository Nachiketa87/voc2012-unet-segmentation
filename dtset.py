import kagglehub

# Download latest version
path = kagglehub.dataset_download("sovitrath/voc-2012-segmentation-data")

print("Path to dataset files:", path)