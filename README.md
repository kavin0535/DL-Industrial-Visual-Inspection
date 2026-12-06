# MX01 – Industrial Visual Inspection

### AI-Powered Defect Detection for Industrial Casting Products

An end-to-end computer vision application that classifies industrial casting product images as **Defective** or **Non-Defective** using a fine-tuned ResNet18 model. The system combines image classification, Grad-CAM explainability, confidence-based inspection decisions, and a Streamlit dashboard with SQLite inspection history.

---

## 🚀 Live Demo

Try the deployed AI-powered industrial inspection application:

**[Launch MX01 – Industrial Visual Inspection](https://dl-industrial-visual-inspection-m7p8yimktvvaz6igqrbqrl.streamlit.app/)**

Explore image-based defect detection, model confidence, Grad-CAM visualizations, and inspection analytics.



## 1. Problem Statement

Manual visual inspection in manufacturing can be time-consuming and may produce inconsistent results. Detecting casting defects accurately is important for maintaining product quality and reducing the risk of defective products reaching customers.

MX01 explores an AI-assisted visual inspection workflow that analyzes product images and provides an automated classification to support quality-control decisions.

## 2. Project Objectives

- Classify casting product images into defective and non-defective categories.
- Apply transfer learning using a pretrained ResNet18 architecture.
- Visualize model attention using Grad-CAM.
- Generate confidence-based PASS, FAIL, and REVIEW inspection statuses.
- Maintain inspection records using SQLite.
- Provide an interactive Streamlit dashboard for inspection and performance analysis.
- Evaluate model performance, failure cases, data leakage risks, and robustness.

## 3. Key Features

| Feature | Description |
|---|---|
| Image Classification | Predicts defective or non-defective products |
| Confidence Analysis | Displays prediction confidence and class probabilities |
| Inspection Decision | Assigns PASS, FAIL, or REVIEW status |
| Grad-CAM | Highlights image regions influencing model predictions |
| Inspection History | Stores previous inspections in SQLite |
| Analytics Dashboard | Displays inspection statistics and visualizations |
| Model Evaluation | Includes classification metrics and confusion matrix |
| Failure Analysis | Examines false-negative predictions |
| Robustness Testing | Evaluates predictions under image variations |
| CSV Export | Supports exporting inspection history |


## System Architecture

The following diagram illustrates the complete MX01 workflow, from
industrial image preparation and model training to real-time
inspection, explainability, database storage, and dashboard analytics.

![MX01 System Architecture](docs/architecture.png)

See [architecture.md](docs/architecture.md) for the editable Mermaid source.

## 4. Technology Stack

- **Programming:** Python 3.10
- **Deep Learning:** PyTorch, Torchvision
- **Model Architecture:** ResNet18
- **Image Processing:** OpenCV, Pillow
- **Data Processing:** NumPy, Pandas
- **Machine Learning Evaluation:** Scikit-learn
- **Visualization:** Matplotlib, Altair
- **Dashboard:** Streamlit
- **Database:** SQLite

## 5. System Workflow

1. Acquire and organize industrial casting images.
2. Perform exploratory data analysis and preprocessing.
3. Split the dataset into training, validation, and testing sets.
4. Fine-tune a pretrained ResNet18 model.
5. Evaluate classification performance.
6. Generate Grad-CAM visualizations.
7. Integrate the model into a Streamlit inspection dashboard.
8. Store inspection results in SQLite.
9. Analyze failures, thresholds, and robustness.

## 6. Model Information

**Model:** ResNet18  
**Learning approach:** Transfer Learning  
**Task:** Binary Image Classification

| Dataset Split | Number of Images |
|---|---:|
| Training | 5,638 |
| Validation | 995 |
| Testing | 715 |
| **Total** | **7,348** |

### Test Set Evaluation

The following results were obtained during the project's recorded final evaluation at the 0.50 classification threshold.

| Metric | Result |
|---|---:|
| Accuracy | 99.58% |
| Precision | 100.00% |
| Recall | 99.34% |
| F1-Score | 99.67% |
| ROC-AUC | 0.9998 |

These results describe performance on the project's test split. They should not be interpreted as a guarantee of performance on new production environments. Dataset similarity, possible near-duplicate images, and domain differences must be considered when assessing generalization.

## 7. Inspection Decision Logic

The dashboard converts model predictions into three inspection statuses:

- **PASS:** The model predicts a non-defective product with sufficient confidence.
- **FAIL:** The model predicts a defective product with sufficient confidence.
- **REVIEW:** Prediction confidence is below the configured confidence threshold.

The confidence threshold is configurable through the project configuration.

These statuses are intended as AI-assisted inspection outputs, not as a replacement for validated industrial quality-control procedures.

## 8. Explainability with Grad-CAM

Grad-CAM is used to visualize image regions that contribute to the model's prediction.

This provides a visual aid for understanding model attention and inspecting potentially relevant regions.

Grad-CAM highlights should not be interpreted as precise defect segmentation or proof that the model has identified the physical defect correctly.

## 9. Project Structure

```text
MX01_Industrial_Visual_Inspection/
│
├── dashboard/
│   ├── app.py
│   ├── assets/
│   └── ui/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── plots/
│   ├── heatmaps/
│   ├── reports/
│   └── failure_cases/
│
├── src/
│   ├── config.py
│   ├── database.py
│   ├── dataset.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── failure_analysis.py
│   ├── final_evaluation.py
│   ├── gradcam.py
│   ├── leakage_audit.py
│   ├── model.py
│   ├── model_card.py
│   ├── prepare_data.py
│   ├── robustness_test.py
│   ├── threshold_analysis.py
│   └── train.py
│
├── tests/
├── tools/
├── requirements.txt
├── README.md
└── .gitignore
```

Dataset files, trained model weights, and inspection database files are excluded from the Git repository.

## 10. Installation and Setup

### Prerequisites

- Python 3.10
- Windows, Linux, or macOS
- Git
- CPU or compatible GPU

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MX01_Industrial_Visual_Inspection
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install PyTorch CPU dependencies

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

### Step 4: Install the remaining dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Prepare the dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Organize the extracted images according to the directory structure expected by the project configuration and data preparation scripts.

The dataset is not included in this repository.

### Step 6: Train the model

```bash
python -m src.train
```

The trained model checkpoint is saved under the `models/` directory according to the project configuration.

### Step 7: Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard opens in your browser.

**Note:** The dashboard requires a trained model checkpoint and the expected project data directories to be available.

## 11. Testing and Evaluation

The project includes additional evaluation and testing scripts for:

- Database operations
- Model evaluation
- Classification threshold analysis
- False-negative analysis
- Duplicate and near-duplicate image auditing
- Image robustness testing
- Regression consistency checks

These checks help assess the system beyond basic classification accuracy.

## 12. Limitations

- The model is trained on a specific casting-product image dataset.
- Performance on other manufacturing products and imaging conditions has not been established.
- Grad-CAM provides attention visualization, not exact defect localization.
- The current system is an AI-assisted prototype, not a certified industrial inspection solution.
- Independent production validation and testing on new manufacturing data are required.

## 13. Future Improvements

- Expand training using additional industrial defect datasets.
- Validate performance on images from unseen production environments.
- Explore object detection and pixel-level defect segmentation.
- Improve robustness to lighting, camera, and background variations.
- Integrate real-time camera-based inspection.
- Add model monitoring and inspection-quality tracking.

## 14. Dataset Attribution

Dataset: **Real Life Industrial Dataset of Casting Product**

Creator: Ravirajsinh Dabhi  
Source: Kaggle

https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Review the dataset's CC BY-NC-ND 4.0 license before redistributing the dataset or using it commercially.

## 15. Project Status

**Status:** Prototype completed – portfolio and documentation preparation.

Developed as an end-to-end AI and computer vision project focused on industrial quality inspection.

---

### Author

Kavin Prasad S

B.Tech – Artificial Intelligence and Data Science

