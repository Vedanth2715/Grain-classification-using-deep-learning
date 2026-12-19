#!/usr/bin/env python3
"""
Data preprocessing pipeline for the Grain Classification System.

Stages:
    1. Load raw images from dataset/
    2. Remove duplicates, corrupted, blurred, and low-quality images
    3. Resize to 224x224, convert to RGB, normalize
    4. Apply label encoding
    5. Split into train (70%), validation (15%), test (15%)
    6. Save processed splits and preprocessing logs

Usage:
    python preprocess.py
    python preprocess.py --skip-quality-filter  # Skip blur/quality checks (faster)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    CLASS_NAMES,
    CLASS_NAMES_PATH,
    DATASET_DIR,
    LABEL_ENCODER_PATH,
    PREPROCESS_LOG_PATH,
    PROCESSED_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.utils.image_utils import (
    collect_image_paths,
    compute_image_hash,
    is_blurry_image,
    is_corrupted_image,
    is_low_quality_image,
    load_and_preprocess_image,
    save_processed_image,
)
from src.utils.logging_setup import setup_logging

logger = setup_logging("preprocess", log_file=PREPROCESS_LOG_PATH)


def filter_images(
    image_paths: list[Path],
    skip_quality_filter: bool = False,
) -> tuple[list[Path], dict[str, int]]:
    """
    Filter out duplicate, corrupted, blurred, and low-quality images.

    Returns:
        Tuple of (valid_paths, removal_stats).
    """
    stats = {
        "total": len(image_paths),
        "duplicates": 0,
        "corrupted": 0,
        "blurred": 0,
        "low_quality": 0,
        "preprocess_failed": 0,
        "valid": 0,
    }

    seen_hashes: set[str] = set()
    valid_paths: list[Path] = []

    for path in tqdm(image_paths, desc="Filtering images"):
        if is_corrupted_image(path):
            stats["corrupted"] += 1
            continue

        if not skip_quality_filter:
            if is_blurry_image(path):
                stats["blurred"] += 1
                continue
            if is_low_quality_image(path):
                stats["low_quality"] += 1
                continue

        # Duplicate detection via image hash
        try:
            import cv2
            img = cv2.imread(str(path))
            if img is None:
                stats["corrupted"] += 1
                continue
            img_hash = compute_image_hash(img)
            if img_hash in seen_hashes:
                stats["duplicates"] += 1
                continue
            seen_hashes.add(img_hash)
        except Exception:
            stats["corrupted"] += 1
            continue

        valid_paths.append(path)

    stats["valid"] = len(valid_paths)
    return valid_paths, stats


def preprocess_and_save(
    image_paths: list[Path],
    labels: list[str],
    output_dir: Path,
    split_name: str,
) -> int:
    """Preprocess images and save to the output directory."""
    saved = 0
    for path, label in tqdm(
        zip(image_paths, labels),
        total=len(image_paths),
        desc=f"Processing {split_name}",
    ):
        processed = load_and_preprocess_image(path)
        if processed is None:
            continue

        label_dir = output_dir / split_name / label
        output_path = label_dir / f"{path.stem}.png"
        if save_processed_image(processed, output_path):
            saved += 1

    return saved


def run_preprocessing(skip_quality_filter: bool = False) -> None:
    """Execute the full preprocessing pipeline."""
    logger.info("=" * 60)
    logger.info("GRAIN CLASSIFICATION - DATA PREPROCESSING")
    logger.info("=" * 60)

    if not DATASET_DIR.exists():
        logger.error("Dataset directory not found: %s", DATASET_DIR)
        logger.error("Run 'python collect_dataset.py' first to create the dataset.")
        sys.exit(1)

    # Collect all images with labels
    all_paths: list[Path] = []
    all_labels: list[str] = []
    class_counts: Counter = Counter()

    for class_name in CLASS_NAMES:
        class_dir = DATASET_DIR / class_name
        if not class_dir.exists():
            logger.warning("Class directory missing: %s", class_dir)
            continue

        paths = collect_image_paths(class_dir)
        all_paths.extend(paths)
        all_labels.extend([class_name] * len(paths))
        class_counts[class_name] = len(paths)
        logger.info("Found %d images in %s/", len(paths), class_name)

    if not all_paths:
        logger.error("No images found in dataset/. Run collect_dataset.py first.")
        sys.exit(1)

    logger.info("Total raw images: %d", len(all_paths))

    # Filter images
    valid_paths, filter_stats = filter_images(all_paths, skip_quality_filter)
    valid_labels = [
        label for path, label in zip(all_paths, all_labels) if path in set(valid_paths)
    ]

    logger.info("Filtering results:")
    logger.info("  Duplicates removed: %d", filter_stats["duplicates"])
    logger.info("  Corrupted removed:  %d", filter_stats["corrupted"])
    logger.info("  Blurred removed:    %d", filter_stats["blurred"])
    logger.info("  Low quality removed:%d", filter_stats["low_quality"])
    logger.info("  Valid images:       %d", filter_stats["valid"])

    if filter_stats["valid"] < 50:
        logger.error("Too few valid images (%d). Need at least 50.", filter_stats["valid"])
        sys.exit(1)

    # Label encoding
    label_encoder = LabelEncoder()
    label_encoder.fit(CLASS_NAMES)
    encoded_labels = label_encoder.transform(valid_labels)

    # Save label encoder and class names
    import pickle
    SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(list(label_encoder.classes_), f, indent=2)

    logger.info("Label encoder saved. Classes: %s", list(label_encoder.classes_))

    # Train / validation / test split (70 / 15 / 15)
    # First split: train vs (val + test)
    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        valid_paths,
        encoded_labels,
        test_size=val_test_ratio,
        random_state=RANDOM_SEED,
        stratify=encoded_labels,
    )

    # Second split: val vs test
    relative_test_ratio = TEST_RATIO / val_test_ratio
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test_ratio,
        random_state=RANDOM_SEED,
        stratify=temp_labels,
    )

    logger.info("Data split:")
    logger.info("  Training:   %d images (%.0f%%)", len(train_paths), TRAIN_RATIO * 100)
    logger.info("  Validation: %d images (%.0f%%)", len(val_paths), VAL_RATIO * 100)
    logger.info("  Testing:    %d images (%.0f%%)", len(test_paths), TEST_RATIO * 100)

    # Clean and recreate processed directory
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Convert encoded labels back to class names for directory structure
    train_class_labels = [CLASS_NAMES[l] for l in train_labels]
    val_class_labels = [CLASS_NAMES[l] for l in val_labels]
    test_class_labels = [CLASS_NAMES[l] for l in test_labels]

    train_saved = preprocess_and_save(train_paths, train_class_labels, PROCESSED_DIR, "train")
    val_saved = preprocess_and_save(val_paths, val_class_labels, PROCESSED_DIR, "val")
    test_saved = preprocess_and_save(test_paths, test_class_labels, PROCESSED_DIR, "test")

    # Final class distribution
    final_distribution = Counter()
    for split in ["train", "val", "test"]:
        split_dir = PROCESSED_DIR / split
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.png")))
                final_distribution[f"{split}/{class_name}"] = count

    logger.info("Preprocessing complete:")
    logger.info("  Train saved: %d", train_saved)
    logger.info("  Val saved:   %d", val_saved)
    logger.info("  Test saved:  %d", test_saved)
    logger.info("Final class distribution:")
    for key, count in sorted(final_distribution.items()):
        logger.info("  %s: %d", key, count)

    # Save preprocessing summary
    summary = {
        "total_raw": len(all_paths),
        "filter_stats": filter_stats,
        "split_sizes": {
            "train": train_saved,
            "val": val_saved,
            "test": test_saved,
        },
        "class_distribution": dict(final_distribution),
    }
    summary_path = PROCESSED_DIR / "preprocessing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Summary saved to: %s", summary_path)
    logger.info("Processed data saved to: %s", PROCESSED_DIR)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Preprocess grain classification dataset")
    parser.add_argument(
        "--skip-quality-filter",
        action="store_true",
        help="Skip blur and quality filtering (faster for synthetic data)",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for preprocessing."""
    args = parse_args()
    run_preprocessing(skip_quality_filter=args.skip_quality_filter)


if __name__ == "__main__":
    main()
