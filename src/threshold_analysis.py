
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import (
    VAL_DIR,
    BEST_MODEL_PATH,
    IMAGE_SIZE,
    BATCH_SIZE,
    DEVICE
)

from src.model import build_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path("outputs")
REPORT_DIR = OUTPUT_DIR / "reports"
PLOT_DIR = OUTPUT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(DEVICE)

print("Execution device:", device)


# --------------------------------------------------
# 2. LOAD VALIDATION DATASET
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nClass mapping:")
print(val_dataset.class_to_idx)

assert val_dataset.class_to_idx == {
    "defective": 0,
    "non_defective": 1
}


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

model = build_model()

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

print("\nTrained model loaded successfully!")


# --------------------------------------------------
# 4. GET DEFECTIVE PROBABILITIES
# --------------------------------------------------

actual_labels = []
defective_probabilities = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Class index 0 = defective
        defect_probs = probabilities[:, 0]

        actual_labels.extend(labels.numpy())

        defective_probabilities.extend(
            defect_probs.cpu().numpy()
        )


# Convert defective class to binary:
# 1 = defective
# 0 = non-defective

actual_defective = (
    np.array(actual_labels) == 0
).astype(int)

defective_probabilities = np.array(
    defective_probabilities
)

print("\nValidation images:", len(actual_defective))


# --------------------------------------------------
# 5. EVALUATE MULTIPLE THRESHOLDS
# --------------------------------------------------

thresholds = np.arange(
    0.10,
    0.91,
    0.05
)

results = []

for threshold in thresholds:

    # Predict defective when probability >= threshold
    predicted_defective = (
        defective_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        actual_defective,
        predicted_defective,
        zero_division=0
    )

    recall = recall_score(
        actual_defective,
        predicted_defective,
        zero_division=0
    )

    f1 = f1_score(
        actual_defective,
        predicted_defective,
        zero_division=0
    )

    false_negatives = int(
        np.sum(
            (actual_defective == 1) &
            (predicted_defective == 0)
        )
    )

    false_positives = int(
        np.sum(
            (actual_defective == 0) &
            (predicted_defective == 1)
        )
    )

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_negatives": false_negatives,
        "false_positives": false_positives
    })


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

csv_path = REPORT_DIR / "threshold_comparison.csv"

results_df.to_csv(
    csv_path,
    index=False
)

print("\n========== THRESHOLD COMPARISON ==========")

print(
    results_df.to_string(index=False)
)

print("\nResults saved to:", csv_path)


# --------------------------------------------------
# 7. PLOT PRECISION AND RECALL
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["threshold"],
    results_df["precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["threshold"],
    results_df["recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["threshold"],
    results_df["f1_score"],
    marker="o",
    label="F1-score"
)

plt.xlabel("Defective Probability Threshold")
plt.ylabel("Score")

plt.title(
    "Threshold Optimization - Validation Dataset"
)

plt.xticks(thresholds)

plt.ylim(0, 1.05)

plt.grid(True)

plt.legend()

plt.tight_layout()

plot_path = PLOT_DIR / "threshold_analysis.png"

plt.savefig(plot_path, dpi=300)

plt.close()

print("\nPlot saved to:", plot_path)


# --------------------------------------------------
# 8. DISPLAY BEST RECALL THRESHOLD
# --------------------------------------------------

best_recall_row = results_df.loc[
    results_df["recall"].idxmax()
]

print("\n========== BEST RECALL RESULT ==========")

print(
    "Threshold:",
    best_recall_row["threshold"]
)

print(
    "Precision:",
    round(best_recall_row["precision"], 4)
)

print(
    "Recall:",
    round(best_recall_row["recall"], 4)
)

print(
    "F1-score:",
    round(best_recall_row["f1_score"], 4)
)

print(
    "False Negatives:",
    int(best_recall_row["false_negatives"])
)

print("\nThreshold analysis completed successfully!")
