
from pathlib import Path
import pandas as pd

from src.config import REPORT_DIR, BEST_MODEL_PATH


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

FINAL_METRICS = REPORT_DIR / "final_metrics.csv"
CLASSIFICATION_REPORT = REPORT_DIR / "classification_report.csv"

ROBUSTNESS_RESULTS = REPORT_DIR / "robustness_test_results.csv"

EXACT_DUPLICATES = REPORT_DIR / "exact_duplicate_pairs.csv"
NEAR_DUPLICATES = REPORT_DIR / "near_duplicate_pairs.csv"

MODEL_CARD_PATH = REPORT_DIR / "MX01_Model_Card.md"
READINESS_PATH = REPORT_DIR / "deployment_readiness.txt"


# --------------------------------------------------
# 2. HELPER FUNCTION TO READ REPORTS
# --------------------------------------------------

def read_csv_if_available(file_path):

    if file_path.exists():

        return pd.read_csv(file_path)

    print(f"Warning: Report not found: {file_path}")

    return None


# --------------------------------------------------
# 3. LOAD EXISTING EVALUATION RESULTS
# --------------------------------------------------

def load_results():

    metrics = read_csv_if_available(
        FINAL_METRICS
    )

    classification = read_csv_if_available(
        CLASSIFICATION_REPORT
    )

    robustness = read_csv_if_available(
        ROBUSTNESS_RESULTS
    )

    exact_duplicates = read_csv_if_available(
        EXACT_DUPLICATES
    )

    near_duplicates = read_csv_if_available(
        NEAR_DUPLICATES
    )

    return (
        metrics,
        classification,
        robustness,
        exact_duplicates,
        near_duplicates
    )


# --------------------------------------------------
# 4. FORMAT METRIC VALUES
# --------------------------------------------------

def format_metric(metrics, column):

    if metrics is None or metrics.empty:
        return "Not available"

    if column not in metrics.columns:
        return "Not available"

    value = metrics.iloc[0][column]

    if pd.isna(value):
        return "Not available"

    return f"{float(value):.4f}"


# --------------------------------------------------
# 5. CREATE MODEL CARD
# --------------------------------------------------

def create_model_card(
    metrics,
    classification,
    robustness,
    exact_duplicates,
    near_duplicates
):

    accuracy = format_metric(
        metrics, "accuracy"
    )

    precision = format_metric(
        metrics, "defect_precision"
    )

    recall = format_metric(
        metrics, "defect_recall"
    )

    f1 = format_metric(
        metrics, "defect_f1_score"
    )

    roc_auc = format_metric(
        metrics, "roc_auc"
    )

    average_precision = format_metric(
        metrics, "average_precision"
    )

    threshold = format_metric(
        metrics, "evaluation_threshold"
    )

    exact_count = (
        len(exact_duplicates)
        if exact_duplicates is not None
        else "Not available"
    )

    near_count = (
        len(near_duplicates)
        if near_duplicates is not None
        else "Not available"
    )

    # Format robustness results as a Markdown table.
    robustness_table = "Robustness results are not available."

    if robustness is not None and not robustness.empty:

        columns = [
            "condition",
            "accuracy",
            "defect_precision",
            "defect_recall",
            "defect_f1_score",
            "false_negatives"
        ]

        available_columns = [
            column
            for column in columns
            if column in robustness.columns
        ]

        robustness_table = robustness[
            available_columns
        ].to_markdown(
            index=False,
            floatfmt=".4f"
        )

    # Format per-class results.
    classification_summary = (
        "Classification report is not available."
    )

    if classification is not None and not classification.empty:

        classification_summary = classification.to_markdown(
            index=False
        )

    model_card = f"""
# MX01 – Industrial Visual Inspection

## 1. Project Overview

MX01 is an image-classification system designed to
identify defective and non-defective casting products.

The system uses a deep-learning model to classify
uploaded product images and provide a prediction
with a confidence score.

It also provides Grad-CAM visualizations to help
users understand which image regions influenced
the model's prediction.

## 2. Model Information

| Property | Description |
|---|---|
| Model architecture | ResNet18 |
| Learning approach | Transfer learning |
| Framework | PyTorch |
| Execution device | CPU |
| Input image size | 224 x 224 |
| Number of classes | 2 |
| Class 0 | Defective |
| Class 1 | Non-defective |
| Model checkpoint | best_resnet18.pth |

## 3. Dataset Information

Dataset: Casting Product Image Data for Quality Inspection

Source:
https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

The prepared dataset contains:

| Split | Images |
|---|---:|
| Training | 5,638 |
| Validation | 995 |
| Test | 715 |
| Total | 7,348 |

The official test split was retained for final evaluation.
A validation subset was created from the original training data.

The source dataset includes augmented images. Possible
relationships between augmented images across splits
must be considered when interpreting performance.

## 4. Evaluation Results

The following metrics were calculated on the test set.

| Metric | Result |
|---|---:|
| Evaluation threshold | {threshold} |
| Accuracy | {accuracy} |
| Defect precision | {precision} |
| Defect recall | {recall} |
| Defect F1-score | {f1} |
| ROC-AUC | {roc_auc} |
| Average Precision | {average_precision} |

## 5. Per-Class Classification Results

{classification_summary}

## 6. Robustness Evaluation

The model was evaluated under simulated image conditions,
including brightness, contrast, blur and noise changes.

These experiments measure sensitivity to selected
transformations of the existing test images.

{robustness_table}

## 7. Data Leakage Audit

| Audit | Result |
|---|---:|
| Exact duplicate pairs across splits | {exact_count} |
| Near-duplicate pairs across splits | {near_count} |

Near-duplicate matches require manual inspection.
Perceptual similarity alone does not prove that images
come from the same original product.

A clean result does not guarantee the absence of every
possible form of data leakage.

## 8. Explainability

Grad-CAM was used to generate visual heatmaps showing
regions that influenced the model's prediction.

Thresholded heatmaps and contours provide approximate
regions of model attention.

They are not verified defect segmentation masks and
should not be treated as exact defect boundaries.

## 9. Intended Use

Potential use cases include:

- Demonstration of automated visual quality inspection.
- Assisting a human operator in reviewing casting images.
- Educational demonstration of transfer learning,
  explainability and image classification.
- Generating inspection records for quality-control analysis.

The model is not validated as an autonomous
production-line quality-control system.

## 10. Limitations

- Evaluation uses a specific casting image dataset.
- Synthetic robustness tests do not replace independent
  factory image testing.
- Performance may change with different cameras,
  lighting, products and manufacturing environments.
- Grad-CAM does not provide verified defect boundaries.
- High test performance does not guarantee real-world
  generalization.
- Human review is required before making quality decisions.

## 11. Deployment Recommendations

Before production deployment:

1. Validate using genuinely new factory images.
2. Investigate all cross-split near-duplicate candidates.
3. Measure false-negative rates under real operating conditions.
4. Establish a human-review process for uncertain predictions.
5. Monitor model performance and data drift.
6. Revalidate the model when products or cameras change.

## 12. Conclusion

MX01 demonstrates an end-to-end industrial visual
inspection prototype using transfer learning,
model evaluation, Grad-CAM explainability,
robustness experiments and a Streamlit dashboard.

Its results should be interpreted within the
limitations of the available dataset and evaluation
conditions.
"""

    with open(
        MODEL_CARD_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(model_card.strip())

    print("Model Card generated:")
    print(MODEL_CARD_PATH)


# --------------------------------------------------
# 6. DEPLOYMENT READINESS ASSESSMENT
# --------------------------------------------------

def create_readiness_report(
    metrics,
    robustness,
    exact_duplicates,
    near_duplicates
):

    # This is a prototype readiness assessment.
    # It deliberately does not declare production readiness.

    checks = [
        (
            "Trained model checkpoint exists",
            BEST_MODEL_PATH.exists()
        ),
        (
            "Final test metrics report exists",
            FINAL_METRICS.exists()
        ),
        (
            "Robustness test report exists",
            ROBUSTNESS_RESULTS.exists()
        ),
        (
            "Exact duplicate audit report exists",
            EXACT_DUPLICATES.exists()
        ),
        (
            "Near duplicate audit report exists",
            NEAR_DUPLICATES.exists()
        )
    ]

    lines = [
        "MX01 - DEPLOYMENT READINESS ASSESSMENT",
        "=" * 55,
        "",
        "PROTOTYPE CHECKS"
    ]

    for description, passed in checks:

        status = "AVAILABLE" if passed else "MISSING"

        lines.append(
            f"[{status}] {description}"
        )

    lines.extend([
        "",
        "REMAINING PRODUCTION REQUIREMENTS",
        "-" * 55,
        "[PENDING] Review all near-duplicate candidates.",
        "[PENDING] Validate on independent factory images.",
        "[PENDING] Test across cameras and lighting conditions.",
        "[PENDING] Establish human review for uncertain cases.",
        "[PENDING] Define acceptable false-negative limits.",
        "[PENDING] Set up production monitoring and drift alerts.",
        "[PENDING] Validate performance before deployment.",
        "",
        "OVERALL ASSESSMENT",
        "-" * 55,
        "MX01 is an evaluated prototype.",
        "It is NOT certified or validated for autonomous",
        "industrial production decisions.",
        "",
        "A production deployment decision requires",
        "independent operational validation and approval.",
        "",
        "End of assessment"
    ])

    with open(
        READINESS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(lines)
        )

    print("\nDeployment readiness report generated:")
    print(READINESS_PATH)


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("\n========== MX01 MODEL DOCUMENTATION ==========")

    (
        metrics,
        classification,
        robustness,
        exact_duplicates,
        near_duplicates
    ) = load_results()

    create_model_card(
        metrics,
        classification,
        robustness,
        exact_duplicates,
        near_duplicates
    )

    create_readiness_report(
        metrics,
        robustness,
        exact_duplicates,
        near_duplicates
    )

    print("\nDocumentation generation completed!")


if __name__ == "__main__":
    main()
