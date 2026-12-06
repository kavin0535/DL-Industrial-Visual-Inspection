
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from src.config import (
    TEST_DIR,
    BEST_MODEL_PATH,
    OUTPUT_DIR,
    PLOT_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE
)

from src.model import build_model


def main():

    # ------------------------------------------------
    # 1. Create output directories
    # ------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(DEVICE)

    print("Evaluation device:", device)

    # ------------------------------------------------
    # 2. Prepare test dataset
    # ------------------------------------------------

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Test images:", len(test_dataset))
    print("Class mapping:", test_dataset.class_to_idx)
    
    # ------------------------------------------------
    # 3. Load trained model
    # ------------------------------------------------

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {BEST_MODEL_PATH}"
        )

    model = build_model()

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation F1:",
        checkpoint["best_validation_f1"]
    )


    # ------------------------------------------------
    # 4. Generate predictions
    # ------------------------------------------------

    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_paths = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())

            # Probability of defective class (class 0)
            all_probabilities.extend(
                probabilities[:, 0].cpu().numpy()
            )

    all_paths = [
        path for path, label in test_dataset.samples
    ]

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_score = np.array(all_probabilities)

    # ------------------------------------------------
    # 5. Calculate evaluation metrics
    # ------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    auc = roc_auc_score(
        (y_true == 0).astype(int),
        y_score
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    # ------------------------------------------------
    # 6. Classification report
    # ------------------------------------------------

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # ------------------------------------------------
    # 7. Confusion matrix
    # ------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print("Confusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("ResNet18 - Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "test_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------
    # 8. ROC curve
    # ------------------------------------------------

    RocCurveDisplay.from_predictions(
        (y_true == 0).astype(int),
        y_score,
        name="ResNet18"
    )

    plt.title("ROC Curve - Defect Detection")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "test_roc_curve.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------
    # 9. Save individual predictions
    # ------------------------------------------------

    results = pd.DataFrame({
        "image_path": all_paths,
        "actual_label": [
            CLASS_NAMES[label] for label in y_true
        ],
        "predicted_label": [
            CLASS_NAMES[label] for label in y_pred
        ],
        "defect_probability": y_score,
        "correct_prediction": y_true == y_pred
    })

    results.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # ------------------------------------------------
    # 10. Save metrics
    # ------------------------------------------------

    metrics = pd.DataFrame([{
        "accuracy": accuracy,
        "defect_precision": precision,
        "defect_recall": recall,
        "defect_f1": f1,
        "defect_roc_auc": auc
    }])

    metrics.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False
    )

    # ------------------------------------------------
    # 11. Show failure cases
    # ------------------------------------------------

    failures = results[
        results["correct_prediction"] == False
    ]

    # Calculate False Negatives
    false_negatives = results[
    (results["actual_label"] == "defective") &
    (results["predicted_label"] == "non_defective")
    ]


    print("\n========== FAILURE ANALYSIS ==========")
    print("Incorrect predictions:", len(failures))
    print("False Negatives:", len(false_negatives))

    print("\nFirst 10 failure cases:")
    print(failures.head(10).to_string(index=False))

    print("\nEvaluation completed successfully!")
    print("Predictions:", OUTPUT_DIR / "test_predictions.csv")
    print("Metrics:", OUTPUT_DIR / "test_metrics.csv")
    print("Plots:", PLOT_DIR)


if __name__ == "__main__":
    main()
