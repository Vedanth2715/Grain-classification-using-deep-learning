"""Central configuration for the grain classification project."""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATASET_DIR = PROJECT_ROOT / "dataset"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
NEW_TEST_IMAGES_DIR = PROJECT_ROOT / "new_test_images"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

# Grain classes (fixed order for label encoding)
CLASS_NAMES = ["Barley", "Maize", "Oats", "Rice", "Wheat"]
NUM_CLASSES = len(CLASS_NAMES)

# Image settings
IMAGE_SIZE = (224, 224)
IMAGE_CHANNELS = 3

# Data split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Training settings
BATCH_SIZE = 32
MAX_EPOCHS = 50
LEARNING_RATE = 1e-3
RANDOM_SEED = 42
TARGET_IMAGES_PER_CLASS = 1000

# Quality filtering thresholds
MIN_IMAGE_SIZE = 32  # minimum width/height in pixels
BLUR_THRESHOLD = 50.0  # Laplacian variance threshold
MIN_FILE_SIZE_BYTES = 1024  # 1 KB

# Output file paths
BEST_MODEL_PATH = SAVED_MODELS_DIR / "best_model.keras"
TRAINING_HISTORY_PATH = SAVED_MODELS_DIR / "training_history.pkl"
LABEL_ENCODER_PATH = SAVED_MODELS_DIR / "label_encoder.pkl"
CLASS_NAMES_PATH = SAVED_MODELS_DIR / "class_names.json"
TRAINING_LOG_PATH = OUTPUTS_DIR / "training.log"
PREPROCESS_LOG_PATH = OUTPUTS_DIR / "preprocessing.log"

# Evaluation output paths
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
ACCURACY_CURVE_PATH = OUTPUTS_DIR / "accuracy_curve.png"
LOSS_CURVE_PATH = OUTPUTS_DIR / "loss_curve.png"
CLASSIFICATION_REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"
ROC_CURVE_PATH = OUTPUTS_DIR / "roc_curve.png"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
PREDICTION_RESULTS_PATH = OUTPUTS_DIR / "prediction_results.csv"

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ImageNet normalization (used for transfer learning models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
