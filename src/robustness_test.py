
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance, ImageFilter
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import (
    TEST_DIR,
    BEST_MODEL_PATH,
    PLOT_DIR,
    REPORT_DIR,
    IMAGE_SIZE,
    CLASS_NAMES
)

from src.model import build_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

# Use the threshold selected using validation data
# in Phase 7, Step 1. Keep 0.50 if you have not
# selected a different validation threshold.
EVALUATION_THRESHOLD = 0.50

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "original",
    "low_brightness",
    "high_brightness",
    "low_contrast",
    "gaussian_blur",
    "gaussian_noise"
]


# --------------------------------------------------
# 2. IMAGE PREPROCESSING
# --------------------------------------------------

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. APPLY IMAGE CONDITIONS
# --------------------------------------------------

def apply_condition(image, condition, rng):
    """
    Apply a controlled visual change to an image.

    The original image is not modified on disk.
    """

    if condition == "original":
        return image.copy()

    elif condition == "low_brightness":

        return ImageEnhance.Brightness(
            image
        ).enhance(0.60)

    elif condition == "high_brightness":

        return ImageEnhance.Brightness(
            image
        ).enhance(1.40)

    elif condition == "low_contrast":

        return ImageEnhance.Contrast(
            image
        ).enhance(0.55)

    elif condition == "gaussian_blur":

        return image.filter(
            ImageFilter.GaussianBlur(radius=1.5)
        )

    elif condition == "gaussian_noise":

        image_array = np.asarray(
            image
        ).astype(np.float32)

        noise = rng.normal(
            loc=0.0,
            scale=18.0,
            size=image_array.shape
        )

        noisy_array = np.clip(
            image_array + noise,
            0,
            255
        ).astype(np.uint8)

        return Image.fromarray(noisy_array)

    else:
        raise ValueError(
            f"Unknown condition: {condition}"
        )


# --------------------------------------------------
# 4. LOAD TEST DATASET
# --------------------------------------------------

test_dataset = datasets.ImageFolder(
    root=str(TEST_DIR),
    transform=None
)

expected_mapping = {
    "defective": 0,
    "non_defective": 1
}

if test_dataset.class_to_idx != expected_mapping:
    raise ValueError(
        f"Unexpected class mapping: {test_dataset.class_to_idx}"
    )

print("Test images:", len(test_dataset))
print("Class mapping:", test_dataset.class_to_idx)


# --------------------------------------------------
# 5. LOAD TRAINED MODEL
# --------------------------------------------------

model = build_model()

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("Trained model loaded successfully!")


# --------------------------------------------------
# 6. EVALUATE ONE IMAGE CONDITION
# --------------------------------------------------

def evaluate_condition(condition):

    actual_labels = []
    predicted_labels = []
    defective_probabilities = []

    # Fixed seed makes the noise experiment reproducible.
    rng = np.random.default_rng(seed=42)

    with torch.no_grad():

        for image_path, actual_label in test_dataset.samples:

            # Load original RGB image.
            image = Image.open(
                image_path
            ).convert("RGB")

            # Apply one visual condition.
            changed_image = apply_condition(
                image,
                condition,
                rng
            )

            # Convert image into model input tensor.
            input_tensor = preprocess(
                changed_image
            ).unsqueeze(0).to(DEVICE)

            # Model prediction.
            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            defective_probability = (
                probabilities[0, 0].item()
            )

            # Class 0 = defective.
            predicted_label = (
                0
                if defective_probability >= EVALUATION_THRESHOLD
                else 1
            )

            actual_labels.append(actual_label)
            predicted_labels.append(predicted_label)

            defective_probabilities.append(
                defective_probability
            )

    actual_labels = np.array(actual_labels)
    predicted_labels = np.array(predicted_labels)

    # Convert class labels into binary targets:
    # 1 = defective, 0 = non-defective.
    actual_binary = (
        actual_labels == 0
    ).astype(int)

    predicted_binary = (
        predicted_labels == 0
    ).astype(int)

    accuracy = accuracy_score(
        actual_binary,
        predicted_binary
    )

    precision = precision_score(
        actual_binary,
        predicted_binary,
        zero_division=0
    )

    recall = recall_score(
        actual_binary,
        predicted_binary,
        zero_division=0
    )

    f1 = f1_score(
        actual_binary,
        predicted_binary,
        zero_division=0
    )

    false_negatives = int(
        np.sum(
            (actual_binary == 1)
            & (predicted_binary == 0)
        )
    )

    false_positives = int(
        np.sum(
            (actual_binary == 0)
            & (predicted_binary == 1)
        )
    )

    return {
        "condition": condition,
        "accuracy": accuracy,
        "defect_precision": precision,
        "defect_recall": recall,
        "defect_f1_score": f1,
        "false_negatives": false_negatives,
        "false_positives": false_positives
    }


# --------------------------------------------------
# 7. RUN ALL CONDITIONS
# --------------------------------------------------

print("\n========== ROBUSTNESS TESTING ==========")

results = []

for condition in CONDITIONS:

    print(
        f"\nTesting condition: {condition}"
    )

    result = evaluate_condition(
        condition
    )

    results.append(result)

    print(
        f"Accuracy: {result['accuracy']:.4f}"
    )

    print(
        f"Defect precision: {result['defect_precision']:.4f}"
    )

    print(
        f"Defect recall: {result['defect_recall']:.4f}"
    )

    print(
        f"Defect F1-score: {result['defect_f1_score']:.4f}"
    )

    print(
        f"False negatives: {result['false_negatives']}"
    )


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

csv_path = (
    REPORT_DIR / "robustness_test_results.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)


# --------------------------------------------------
# 9. CREATE COMPARISON CHART
# --------------------------------------------------

metrics_to_plot = [
    "accuracy",
    "defect_precision",
    "defect_recall",
    "defect_f1_score"
]

chart_df = results_df.set_index(
    "condition"
)[metrics_to_plot]

fig, ax = plt.subplots(figsize=(12, 6))

chart_df.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "Model Performance Under Different Image Conditions"
)

ax.set_xlabel("Image Condition")
ax.set_ylabel("Metric Score")

ax.set_ylim(0, 1.05)

ax.tick_params(
    axis="x",
    rotation=25
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.legend(
    loc="lower left"
)

fig.tight_layout()

plot_path = (
    PLOT_DIR / "robustness_comparison.png"
)

fig.savefig(
    plot_path,
    dpi=300
)

plt.close(fig)


# --------------------------------------------------
# 10. GENERATE TEXT REPORT
# --------------------------------------------------

report_lines = [
    "MX01 - INDUSTRIAL VISUAL INSPECTION",
    "ROBUSTNESS TEST REPORT",
    "=" * 50,
    f"Test images: {len(test_dataset)}",
    f"Evaluation threshold: {EVALUATION_THRESHOLD:.2f}",
    "",
    "RESULTS",
    "-" * 50
]

for result in results:

    report_lines.extend([
        f"Condition: {result['condition']}",
        f"Accuracy: {result['accuracy']:.4f}",
        f"Defect precision: {result['defect_precision']:.4f}",
        f"Defect recall: {result['defect_recall']:.4f}",
        f"Defect F1-score: {result['defect_f1_score']:.4f}",
        f"False negatives: {result['false_negatives']}",
        f"False positives: {result['false_positives']}",
        ""
    ])

report_lines.extend([
    "LIMITATIONS",
    "-" * 50,
    "These are synthetic image transformations of the",
    "existing test set, not independent factory images.",
    "The results measure sensitivity to the selected",
    "transformations and do not establish real-world",
    "production performance.",
    "",
    "End of report"
])

report_path = (
    REPORT_DIR / "robustness_test_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report_lines)
    )


# --------------------------------------------------
# 11. COMPLETION
# --------------------------------------------------

print("\n========== GENERATED FILES ==========")

print(csv_path)
print(plot_path)
print(report_path)

print("\nRobustness testing completed successfully!")
