
from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_DIR = PROCESSED_DATA_DIR / "test"

# Model directory
MODEL_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = MODEL_DIR / "best_resnet18.pth"

# Output directories
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
HEATMAP_DIR = OUTPUT_DIR / "heatmaps"
REPORT_DIR = OUTPUT_DIR / "reports"

# Model settings
IMAGE_SIZE = 224
NUM_CLASSES = 2
CLASS_NAMES = ["defective", "non_defective"]

# Decision threshold
CONFIDENCE_THRESHOLD = 0.50

# Training settings
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.0001

# Reproducibility
RANDOM_SEED = 42

# Hardware
DEVICE = "cpu"
