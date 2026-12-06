
import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights

from src.config import NUM_CLASSES


def build_model():

    # Load ResNet18 with pretrained ImageNet weights
    model = models.resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    # Freeze all pretrained parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze the final residual block
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Get the number of inputs to the final layer
    input_features = model.fc.in_features

    # Replace the original 1000-class ImageNet layer
    model.fc = nn.Linear(
        input_features,
        NUM_CLASSES
    )

    return model
