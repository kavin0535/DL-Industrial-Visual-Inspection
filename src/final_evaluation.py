
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)

from src.config import (
    TEST_DIR,
    BEST_MODEL_PATH,
    PLOT_DIR,
    REPORT_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    CLASS_NAMES
)

from src.model import build_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

# Keep this at 0.50 for the baseline evaluation.
# If Step 1 selected a different threshold using the
# validation set, enter that selected value here.
EVALUATION_THRESHOLD = 0.50

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TEST DATASET
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    root=str(TEST_DIR),
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Device:", DEVICE)
print("Class mapping:", test_dataset.class_to_idx)
print("Test images:", len(test_dataset))


# Confirm that class 0 represents defective products.
expected_mapping = {
    "defective": 0,
    "non_defective": 1
}

if test_dataset.class_to_idx != expected_mapping:
    raise ValueError(
        f"Unexpected class mapping: {test_dataset.class_to_idx}"
    )


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

model = build_model()

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Trained model loaded successfully!")
print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))


# --------------------------------------------------
# 4. GENERATE TEST PREDICTIONS
# --------------------------------------------------

all_labels = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        all_labels.extend(labels.numpy())

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


y_true = np.array(all_labels)

# Probability of class 0: defective
defective_probabilities = np.array(all_probabilities)[:, 0]

# Apply the selected threshold to defective probability.
# A product is predicted defective when probability >= threshold.
y_pred = (
    defective_probabilities >= EVALUATION_THRESHOLD
).astype(int)

# Convert actual class labels:
# 0 = defective -> positive class 1
# 1 = non_defective -> negative class 0
y_true_binary = (y_true == 0).astype(int)


# --------------------------------------------------
# 5. CALCULATE FINAL METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_true_binary, y_pred)

precision = precision_score(
    y_true_binary,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true_binary,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true_binary,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true_binary,
    defective_probabilities
)

average_precision = average_precision_score(
    y_true_binary,
    defective_probabilities
)

cm = confusion_matrix(
    y_true_binary,
    y_pred,
    labels=[1, 0]
)


# --------------------------------------------------
# 6. PRINT RESULTS
# --------------------------------------------------

print("\n========== FINAL TEST RESULTS ==========")

print(f"Evaluation threshold: {EVALUATION_THRESHOLD:.2f}")
print(f"Accuracy:              {accuracy:.4f}")
print(f"Defect Precision:      {precision:.4f}")
print(f"Defect Recall:         {recall:.4f}")
print(f"Defect F1-score:       {f1:.4f}")
print(f"ROC-AUC:               {roc_auc:.4f}")
print(f"Average Precision:     {average_precision:.4f}")

print("\nConfusion Matrix")
print("Rows: Actual [Defective, Non-defective]")
print("Columns: Predicted [Defective, Non-defective]")
print(cm)

print("\nClassification Report")

report = classification_report(
    y_true,
    np.where(y_pred == 1, 0, 1),
    labels=[0, 1],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_true,
        np.where(y_pred == 1, 0, 1),
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# --------------------------------------------------
# 7. SAVE METRICS CSV
# --------------------------------------------------

metrics = {
    "evaluation_threshold": EVALUATION_THRESHOLD,
    "accuracy": accuracy,
    "defect_precision": precision,
    "defect_recall": recall,
    "defect_f1_score": f1,
    "roc_auc": roc_auc,
    "average_precision": average_precision
}

metrics_df = pd.DataFrame(
    [metrics]
)

metrics_df.to_csv(
    REPORT_DIR / "final_metrics.csv",
    index=False
)


# Save per-class classification report.
report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "classification_report.csv"
)


# --------------------------------------------------
# 8. CONFUSION MATRIX PLOT
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, cmap="Blues")

ax.set_title("Final Test Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Defective", "Non-defective"])
ax.set_yticklabels(["Defective", "Non-defective"])

for row in range(2):
    for col in range(2):
        ax.text(
            col,
            row,
            str(cm[row, col]),
            ha="center",
            va="center",
            fontsize=14
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()

fig.savefig(
    PLOT_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 9. PRECISION-RECALL CURVE
# --------------------------------------------------

pr_precision, pr_recall, pr_thresholds = (
    precision_recall_curve(
        y_true_binary,
        defective_probabilities
    )
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    pr_recall,
    pr_precision,
    label=f"Average Precision = {average_precision:.4f}"
)

ax.set_title("Precision-Recall Curve")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

ax.grid(True)
ax.legend()

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 10. ROC CURVE
# --------------------------------------------------

fpr, tpr, roc_thresholds = roc_curve(
    y_true_binary,
    defective_probabilities
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_title("Final Test ROC Curve")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

ax.grid(True)
ax.legend()

fig.tight_layout()

fig.savefig(
    PLOT_DIR / "final_roc_curve.png",
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 11. GENERATE HUMAN-READABLE REPORT
# --------------------------------------------------

true_positives = int(cm[0, 0])
false_negatives = int(cm[0, 1])
false_positives = int(cm[1, 0])
true_negatives = int(cm[1, 1])

report_text = f"""
MX01 - INDUSTRIAL VISUAL INSPECTION
FINAL MODEL EVALUATION REPORT
========================================

Model: ResNet18 Transfer Learning
Evaluation device: CPU
Test images: {len(test_dataset)}
Evaluation threshold: {EVALUATION_THRESHOLD:.2f}

CLASSIFICATION METRICS
----------------------------------------
Accuracy:          {accuracy:.4f}
Defect Precision:  {precision:.4f}
Defect Recall:     {recall:.4f}
Defect F1-score:   {f1:.4f}
ROC-AUC:           {roc_auc:.4f}
Average Precision: {average_precision:.4f}

CONFUSION MATRIX COUNTS
----------------------------------------
True Positives:  {true_positives}
False Negatives: {false_negatives}
False Positives: {false_positives}
True Negatives:  {true_negatives}

BUSINESS INTERPRETATION
----------------------------------------
The model identifies defective products using
a defective-probability threshold of
{EVALUATION_THRESHOLD:.2f}.

False negatives represent defective products
incorrectly classified as non-defective.

False positives represent non-defective products
incorrectly classified as defective.

In industrial inspection, false negatives are
particularly important because defective products
may pass inspection.

LIMITATIONS
----------------------------------------
These results measure performance on this
particular test dataset.

They do not establish performance on all
factories, cameras, lighting conditions,
or product types.

Grad-CAM visualizations indicate model attention
and are not verified defect segmentation masks.

========================================
End of report
"""

with open(
    REPORT_DIR / "final_evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report_text)


# --------------------------------------------------
# 12. COMPLETION MESSAGE
# --------------------------------------------------

print("\n========== FILES GENERATED ==========")

print("Final metrics:")
print(REPORT_DIR / "final_metrics.csv")

print("Classification report:")
print(REPORT_DIR / "classification_report.csv")

print("Text report:")
print(REPORT_DIR / "final_evaluation_report.txt")

print("Confusion matrix:")
print(PLOT_DIR / "final_confusion_matrix.png")

print("Precision-Recall curve:")
print(PLOT_DIR / "precision_recall_curve.png")

print("ROC curve:")
print(PLOT_DIR / "final_roc_curve.png")

print("\nFinal evaluation completed successfully!")
