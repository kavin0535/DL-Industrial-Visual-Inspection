

import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights

from src.config import NUM_CLASSES


def build_model(pretrained=True):

    # Use pretrained ImageNet weights during training.
    # During inference, load weights from the trained checkpoint instead.
    weights = ResNet18_Weights.DEFAULT if pretrained else None

    model = models.resnet18(weights=weights)

    # Freeze all pretrained parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze the final residual block
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Replace the original 1000-class ImageNet layer
    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        NUM_CLASSES
    )

    return model
