
import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED
)


# ImageNet normalization values used by pretrained ResNet18
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Transformations applied to training images
train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


# Validation and test images must not be randomly augmented
evaluation_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


def load_datasets():

    train_dataset = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=train_transforms
    )

    val_dataset = datasets.ImageFolder(
        root=VAL_DIR,
        transform=evaluation_transforms
    )

    test_dataset = datasets.ImageFolder(
        root=TEST_DIR,
        transform=evaluation_transforms
    )

    # Confirm that class labels match our project configuration
    expected_mapping = {
        "defective": 0,
        "non_defective": 1
    }

    if train_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Unexpected class mapping: {train_dataset.class_to_idx}"
        )

    print("\nClass mapping:")
    print(train_dataset.class_to_idx)

    print("\nDataset sizes:")
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    return train_dataset, val_dataset, test_dataset


def create_data_loaders(
    train_dataset,
    val_dataset,
    test_dataset
):

    # Use a fixed generator for reproducible shuffling
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
