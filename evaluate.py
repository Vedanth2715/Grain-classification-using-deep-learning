#!/usr/bin/env python3
"""
Model evaluation script for the Grain Classification System.

Generates:
    - Confusion Matrix
    - Classification Report
    - Accuracy, Precision, Recall, F1 Score
    - ROC Curves
    - Training/Validation Accuracy and Loss Graphs

Usage:
    python evaluate.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    ACCURACY_CURVE_PATH,
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASSIFICATION_REPORT_PATH,
    CLASS_NAMES_PATH,
    CONFUSION_MATRIX_PATH,
    LOSS_CURVE_PATH,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    ROC_CURVE_PATH,
    TRAINING_HISTORY_PATH,
)
from src.utils.logging_setup import setup_logging
from src.utils.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)

logger = setup_logging("evaluate")


def load_class_names() -> list[str]:
    """Load class names from saved JSON file."""
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            return json.load(f)
    return []


def run_evaluation() -> None:
    """Execute the full model evaluation pipeline."""
    logger.info("=" * 60)
    logger.info("GRAIN CLASSIFICATION - MODEL EVALUATION")
    logger.info("=" * 60)

    if not BEST_MODEL_PATH.exists():
        logger.error("Best model not found: %s", BEST_MODEL_PATH)
        logger.error("Run 'python train.py' first.")
        sys.exit(1)

    test_dir = PROCESSED_DIR / "test"
    if not test_dir.exists():
        logger.error("Test data not found. Run 'python preprocess.py' first.")
        sys.exit(1)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load model
    logger.info("Loading best model from: %s", BEST_MODEL_PATH)
    model = tf.keras.models.load_model(str(BEST_MODEL_PATH))
    class_names = load_class_names()

    # Create test generator
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_generator = test_datagen.flow_from_directory(
        str(test_dir),
        target_size=(224, 224),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    if not class_names:
        class_indices = test_generator.class_indices
        class_names = sorted(class_indices, key=lambda x: class_indices[x])

    logger.info("Evaluating on %d test images...", test_generator.samples)

    # Predict
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    y_prob = predictions

    # Compute metrics
    metrics = compute_classification_metrics(y_true, y_pred, class_names)

    logger.info("")
    logger.info("Evaluation Results:")
    logger.info("  Accuracy:  %.4f", metrics["accuracy"])
    logger.info("  Precision: %.4f", metrics["precision"])
    logger.info("  Recall:    %.4f", metrics["recall"])
    logger.info("  F1 Score:  %.4f", metrics["f1_score"])

    # Save classification report
    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Grain Classification - Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall:    {metrics['recall']:.4f}\n")
        f.write(f"F1 Score:  {metrics['f1_score']:.4f}\n\n")
        f.write(str(metrics["classification_report"]))

    logger.info("Classification report saved to: %s", CLASSIFICATION_REPORT_PATH)

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, class_names, CONFUSION_MATRIX_PATH)
    logger.info("Confusion matrix saved to: %s", CONFUSION_MATRIX_PATH)

    # ROC curves
    try:
        plot_roc_curve(y_true, y_prob, class_names, ROC_CURVE_PATH)
        logger.info("ROC curves saved to: %s", ROC_CURVE_PATH)
    except Exception as exc:
        logger.warning("Could not generate ROC curves: %s", exc)

    # Training curves from saved history
    if TRAINING_HISTORY_PATH.exists():
        with open(TRAINING_HISTORY_PATH, "rb") as f:
            history_data = pickle.load(f)

        best_model_name = history_data.get("best_model", "Unknown")
        histories = history_data.get("histories", {})

        if best_model_name in histories:
            plot_training_curves(histories[best_model_name], OUTPUTS_DIR)
            logger.info("Training curves saved to: %s", OUTPUTS_DIR)
            logger.info("  - %s", ACCURACY_CURVE_PATH.name)
            logger.info("  - %s", LOSS_CURVE_PATH.name)

    logger.info("")
    logger.info("Evaluation complete!")


def main() -> None:
    """Entry point for evaluation."""
    run_evaluation()


if __name__ == "__main__":
    main()
