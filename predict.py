#!/usr/bin/env python3
"""
Prediction script for unseen grain images.

Scans new_test_images/ folder, predicts grain class for each image,
and saves results to outputs/prediction_results.csv.

Usage:
    python predict.py
    python predict.py --input path/to/images
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    BEST_MODEL_PATH,
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    NEW_TEST_IMAGES_DIR,
    PREDICTION_RESULTS_PATH,
)
from src.utils.image_utils import collect_image_paths, is_valid_image_extension
from src.utils.logging_setup import setup_logging

logger = setup_logging("predict")


def load_model_and_classes() -> tuple[tf.keras.Model, list[str]]:
    """Load the trained model and class names."""
    if not BEST_MODEL_PATH.exists():
        logger.error("Model not found: %s", BEST_MODEL_PATH)
        logger.error("Run 'python train.py' first.")
        sys.exit(1)

    model = tf.keras.models.load_model(str(BEST_MODEL_PATH))

    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        logger.error("Class names file not found: %s", CLASS_NAMES_PATH)
        sys.exit(1)

    return model, class_names


def preprocess_for_prediction(image_path: Path) -> np.ndarray | None:
    """Load and preprocess a single image for model prediction."""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32) / 255.0
        return np.expand_dims(image, axis=0)
    except Exception as exc:
        logger.warning("Failed to preprocess %s: %s", image_path.name, exc)
        return None


def predict_images(input_dir: Path) -> pd.DataFrame:
    """
    Predict grain class for all images in the input directory.

    Returns:
        DataFrame with filename, predicted class, confidence, and per-class probabilities.
    """
    model, class_names = load_model_and_classes()

    if not input_dir.exists():
        logger.warning("Input directory not found: %s", input_dir)
        input_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Created empty directory. Place test images in: %s", input_dir)
        return pd.DataFrame()

    image_paths = collect_image_paths(input_dir)
    if not image_paths:
        logger.warning("No images found in: %s", input_dir)
        logger.info("Place grain kernel images (.jpg, .png) in new_test_images/ and re-run.")
        return pd.DataFrame()

    logger.info("Found %d images to predict", len(image_paths))

    results = []
    for path in image_paths:
        batch = preprocess_for_prediction(path)
        if batch is None:
            logger.warning("Skipping unreadable image: %s", path.name)
            continue

        probabilities = model.predict(batch, verbose=0)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_class = class_names[predicted_idx]
        confidence = float(probabilities[predicted_idx])

        result = {
            "filename": path.name,
            "predicted_grain": predicted_class,
            "confidence": round(confidence, 4),
        }

        # Add per-class probabilities
        for i, class_name in enumerate(class_names):
            result[f"prob_{class_name}"] = round(float(probabilities[i]), 4)

        results.append(result)

        logger.info(
            "  %s -> %s (%.2f%%)",
            path.name,
            predicted_class,
            confidence * 100,
        )

    df = pd.DataFrame(results)
    return df


def run_prediction(input_dir: Path | None = None) -> None:
    """Run prediction on unseen images and save results."""
    logger.info("=" * 60)
    logger.info("GRAIN CLASSIFICATION - PREDICTION")
    logger.info("=" * 60)

    target_dir = input_dir or NEW_TEST_IMAGES_DIR
    df = predict_images(target_dir)

    if df.empty:
        logger.info("No predictions made.")
        return

    PREDICTION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PREDICTION_RESULTS_PATH, index=False)
    logger.info("")
    logger.info("Prediction results saved to: %s", PREDICTION_RESULTS_PATH)
    logger.info("Total predictions: %d", len(df))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Predict grain class for unseen images")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input directory (default: new_test_images/)",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for prediction."""
    args = parse_args()
    run_prediction(input_dir=args.input)


if __name__ == "__main__":
    main()
