
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import (
    MODEL_DIR,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED
)

from src.dataset import (
    load_datasets,
    create_data_loaders
)

from src.model import build_model


# -------------------------------------------------
# 1. Reproducibility
# -------------------------------------------------

def set_seed():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


# -------------------------------------------------
# 2. Training function
# -------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0

    for images, labels in tqdm(
        loader,
        desc="Training",
        leave=False
    ):

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update trainable parameters
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(loader.dataset)

    return average_loss


# -------------------------------------------------
# 3. Validation function
# -------------------------------------------------

def validate_model(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in tqdm(
            loader,
            desc="Validation",
            leave=False
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(
                predictions.cpu().numpy()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    # Class 0 is defective
    precision = precision_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0
    )

    return average_loss, accuracy, precision, recall, f1


# -------------------------------------------------
# 4. Main training pipeline
# -------------------------------------------------

def main():

    set_seed()

    device = torch.device("cpu")

    print("Execution device:", device)

    # Load datasets
    train_dataset, val_dataset, test_dataset = load_datasets()

    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset,
        val_dataset,
        test_dataset
    )

    # Build model
    print("\nLoading pretrained ResNet18...")

    model = build_model()
    model = model.to(device)

    # Calculate class weights from training data only
    class_counts = np.bincount(
        train_dataset.targets,
        minlength=2
    )

    class_weights = (
        len(train_dataset) /
        (2.0 * class_counts)
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    print("\nTraining class counts:", class_counts)
    print("Class weights:", class_weights.tolist())

    # Weighted cross-entropy loss
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimize only trainable parameters
    trainable_parameters = filter(
        lambda parameter: parameter.requires_grad,
        model.parameters()
    )

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=LEARNING_RATE
    )

    # Save model in models directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0

    best_model_path = MODEL_DIR / "best_resnet18.pth"

    # Training loop
    for epoch in range(EPOCHS):

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_f1
        ) = validate_model(
            model,
            val_loader,
            criterion,
            device
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        print(f"Defect Precision: {val_precision:.4f}")
        print(f"Defect Recall: {val_recall:.4f}")
        print(f"Defect F1-score: {val_f1:.4f}")

        # Save the model with the best validation F1
        if val_f1 > best_f1:

            best_f1 = val_f1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_dataset.class_to_idx,
                    "class_names": train_dataset.classes,
                    "best_validation_f1": best_f1,
                    "epoch": epoch + 1
                },
                best_model_path
            )

            print("Best model saved!")

    print("\n========== TRAINING COMPLETED ==========")
    print("Best validation defect F1:", round(best_f1, 4))
    print("Model saved at:", best_model_path)


if __name__ == "__main__":
    main()
