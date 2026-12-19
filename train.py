#!/usr/bin/env python3
"""
Model training and comparison script for the Grain Classification System.

Trains three models:
    1. Custom CNN
    2. MobileNetV2 (Transfer Learning)
    3. ResNet50 (Transfer Learning)

Compares models on accuracy, precision, recall, F1, training time,
validation accuracy, and validation loss. Saves only the best model.

Usage:
    python train.py
    python train.py --epochs 10  # Override max epochs for quick testing
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.custom_cnn import build_custom_cnn
from src.models.mobilenet_model import build_mobilenet_model
from src.models.resnet_model import build_resnet_model
from src.utils.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES_PATH,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODEL_COMPARISON_PATH,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    SAVED_MODELS_DIR,
    TRAINING_HISTORY_PATH,
    TRAINING_LOG_PATH,
)
from src.utils.logging_setup import setup_logging
from src.utils.metrics import plot_training_curves, save_model_comparison_table, select_best_model
from src.utils.training_utils import (
    create_generators_from_directories,
    get_callbacks,
    set_random_seeds,
    train_single_model,
)

logger = setup_logging("train", log_file=TRAINING_LOG_PATH)


def evaluate_model_on_test(
    model: tf.keras.Model,
    test_dir: Path,
) -> dict[str, float]:
    """Evaluate a trained model on the test set."""
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_generator = test_datagen.flow_from_directory(
        str(test_dir),
        target_size=(224, 224),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    # Predict
    predictions = model.predict(test_generator, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def print_comparison_table(df: pd.DataFrame) -> None:
    """Print a formatted model comparison table."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("MODEL COMPARISON RESULTS")
    logger.info("=" * 80)

    columns = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "val_accuracy",
        "val_loss",
        "training_time_sec",
    ]
    display_df = df[columns].copy()
    display_df.columns = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Val Accuracy",
        "Val Loss",
        "Training Time (s)",
    ]

    logger.info("\n%s", display_df.to_string(index=False, float_format="%.4f"))
    logger.info("=" * 80)


def run_training(max_epochs_override: int | None = None) -> None:
    """Execute the full training and model comparison pipeline."""
    global MAX_EPOCHS
    if max_epochs_override:
        import src.utils.config as config
        config.MAX_EPOCHS = max_epochs_override

    logger.info("=" * 60)
    logger.info("GRAIN CLASSIFICATION - MODEL TRAINING")
    logger.info("=" * 60)

    set_random_seeds(RANDOM_SEED)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dir = PROCESSED_DIR / "train"
    val_dir = PROCESSED_DIR / "val"
    test_dir = PROCESSED_DIR / "test"

    if not train_dir.exists() or not val_dir.exists():
        logger.error("Processed data not found. Run 'python preprocess.py' first.")
        sys.exit(1)

    train_generator, val_generator = create_generators_from_directories(train_dir, val_dir)

    models_to_train = [
        ("CustomCNN", build_custom_cnn),
        ("MobileNetV2", build_mobilenet_model),
        ("ResNet50", build_resnet_model),
    ]

    results: list[dict] = []
    trained_models: dict[str, tuple] = {}
    best_histories: dict[str, dict] = {}

    for model_name, model_builder in models_to_train:
        logger.info("")
        logger.info("-" * 60)
        logger.info("Training model: %s", model_name)
        logger.info("-" * 60)

        try:
            model, history, training_time = train_single_model(
                model_builder,
                model_name,
                train_generator,
                val_generator,
                learning_rate=LEARNING_RATE,
            )

            val_accuracy = max(history.get("val_accuracy", [0.0]))
            val_loss = min(history.get("val_loss", [float("inf")]))

            # Evaluate on test set
            test_metrics = evaluate_model_on_test(model, test_dir)

            result = {
                "model_name": model_name,
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1_score": test_metrics["f1_score"],
                "val_accuracy": val_accuracy,
                "val_loss": val_loss,
                "training_time_sec": round(training_time, 2),
            }
            results.append(result)
            trained_models[model_name] = (model, history)
            best_histories[model_name] = history

            logger.info(
                "%s - Val Acc: %.4f | Test Acc: %.4f | Time: %.1fs",
                model_name,
                val_accuracy,
                test_metrics["accuracy"],
                training_time,
            )

        except Exception as exc:
            logger.error("Failed to train %s: %s", model_name, exc, exc_info=True)

    if not results:
        logger.error("No models were trained successfully.")
        sys.exit(1)

    # Model comparison
    comparison_df = save_model_comparison_table(results, MODEL_COMPARISON_PATH)
    print_comparison_table(comparison_df)

    # Select and save best model
    best_model_name = select_best_model(results)
    logger.info("")
    logger.info("Best model selected: %s", best_model_name)

    best_model, best_history = trained_models[best_model_name]
    best_model.save(str(BEST_MODEL_PATH))
    logger.info("Best model saved to: %s", BEST_MODEL_PATH)

    # Save training history
    all_histories = {name: hist for name, hist in best_histories.items()}
    with open(TRAINING_HISTORY_PATH, "wb") as f:
        pickle.dump(
            {
                "best_model": best_model_name,
                "histories": all_histories,
                "comparison": results,
            },
            f,
        )

    # Plot training curves for best model
    plot_training_curves(best_history, OUTPUTS_DIR)
    logger.info("Training curves saved to: %s", OUTPUTS_DIR)

    # Save class names if not already present
    if not CLASS_NAMES_PATH.exists():
        class_indices = train_generator.class_indices
        sorted_classes = sorted(class_indices, key=lambda x: class_indices[x])
        with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted_classes, f, indent=2)

    logger.info("")
    logger.info("Training complete!")
    logger.info("Next step: python evaluate.py")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train and compare grain classification models")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Override max epochs (default: {MAX_EPOCHS})",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for training."""
    args = parse_args()
    run_training(max_epochs_override=args.epochs)


if __name__ == "__main__":
    main()
