import torch
from model import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet(num_classes=21).to(device)

x = torch.randn(2, 3, 256, 256).to(device)
y = model(x)

print("Output shape:", y.shape)
