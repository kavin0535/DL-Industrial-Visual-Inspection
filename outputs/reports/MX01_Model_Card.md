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
| Evaluation threshold | 0.5000 |
| Accuracy | 0.9958 |
| Defect precision | 1.0000 |
| Defect recall | 0.9934 |
| Defect F1-score | 0.9967 |
| ROC-AUC | 0.9998 |
| Average Precision | 0.9999 |

## 5. Per-Class Classification Results

| Unnamed: 0    |   precision |   recall |   f1-score |    support |
|:--------------|------------:|---------:|-----------:|-----------:|
| defective     |    1        | 0.993377 |   0.996678 | 453        |
| non_defective |    0.988679 | 1        |   0.994307 | 262        |
| accuracy      |    0.995804 | 0.995804 |   0.995804 |   0.995804 |
| macro avg     |    0.99434  | 0.996689 |   0.995493 | 715        |
| weighted avg  |    0.995852 | 0.995804 |   0.995809 | 715        |

## 6. Robustness Evaluation

The model was evaluated under simulated image conditions,
including brightness, contrast, blur and noise changes.

These experiments measure sensitivity to selected
transformations of the existing test images.

| condition       |   accuracy |   defect_precision |   defect_recall |   defect_f1_score |   false_negatives |
|:----------------|-----------:|-------------------:|----------------:|------------------:|------------------:|
| original        |     0.9958 |             1.0000 |          0.9934 |            0.9967 |                 3 |
| low_brightness  |     0.8615 |             0.8207 |          1.0000 |            0.9015 |                 0 |
| high_brightness |     0.4839 |             1.0000 |          0.1854 |            0.3128 |               369 |
| low_contrast    |     0.9958 |             0.9934 |          1.0000 |            0.9967 |                 0 |
| gaussian_blur   |     0.9790 |             0.9720 |          0.9956 |            0.9836 |                 2 |
| gaussian_noise  |     0.3664 |             0.0000 |          0.0000 |            0.0000 |               453 |

## 7. Data Leakage Audit

| Audit | Result |
|---|---:|
| Exact duplicate pairs across splits | 64 |
| Near-duplicate pairs across splits | 14814 |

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