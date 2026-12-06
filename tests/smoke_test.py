
import sys
import torch
import torchvision
import numpy
import pandas
import sklearn
import cv2
import streamlit

print("=" * 50)
print("MX01 ENVIRONMENT CHECK")
print("=" * 50)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)
print("OpenCV:", cv2.__version__)
print("Streamlit:", streamlit.__version__)

# Check CPU execution
device = torch.device("cpu")

# Create a sample tensor
sample = torch.randn(3, 224, 224).to(device)

print("\nTensor shape:", sample.shape)
print("Execution device:", sample.device)

# Check model architecture availability
model = torchvision.models.resnet18(weights=None)

print("\nResNet18 model loaded successfully.")

# Check CPU inference
model.eval()

with torch.no_grad():
    output = model(sample.unsqueeze(0))

print("Model output shape:", output.shape)

print("\nENVIRONMENT CHECK PASSED!")
print("=" * 50)
