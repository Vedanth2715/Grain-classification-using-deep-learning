#!/usr/bin/env python3
"""
Dataset collection script for the Grain Classification System.

Downloads grain kernel images from public sources and organizes them
into class-specific folders under dataset/.

Usage:
    python collect_dataset.py
    python collect_dataset.py --target-per-class 1000
    python collect_dataset.py --demo  # Quick demo with fewer images
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CLASS_NAMES, DATASET_DIR, TARGET_IMAGES_PER_CLASS
from src.utils.logging_setup import setup_logging

logger = setup_logging("collect_dataset")

# Public domain / Creative Commons grain kernel image URLs (Wikimedia Commons)
# These are seed images used to bootstrap the dataset via augmentation
SEED_IMAGE_URLS: dict[str, list[str]] = {
    "Rice": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b8/Rice_grains_%28IRRI%29.jpg/800px-Rice_grains_%28IRRI%29.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5d/Rice_grains_closeup_2.jpg/800px-Rice_grains_closeup_2.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e9/White_rice_grain.jpg/800px-White_rice_grain.jpg",
    ],
    "Wheat": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Wheat_grains.jpg/800px-Wheat_grains.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a0/Wheat_kernels.jpg/800px-Wheat_kernels.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Triticum_aestivum_grains.jpg/800px-Triticum_aestivum_grains.jpg",
    ],
    "Maize": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/5/59/Maize_grains.jpg/800px-Maize_grains.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Corn_kernels.jpg/800px-Corn_kernels.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/da/Yellow_corn_kernels.jpg/800px-Yellow_corn_kernels.jpg",
    ],
    "Barley": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/Barley_grains.jpg/800px-Barley_grains.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Barley_kernels.jpg/800px-Barley_kernels.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f0/Hordeum_vulgare_grains.jpg/800px-Hordeum_vulgare_grains.jpg",
    ],
    "Oats": [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Oat_grains.jpg/800px-Oat_grains.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Oat_kernels.jpg/800px-Oat_kernels.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4e/Avena_sativa_grains.jpg/800px-Avena_sativa_grains.jpg",
    ],
}


def download_image(url: str, timeout: int = 30) -> np.ndarray | None:
    """Download an image from URL and return as BGR numpy array."""
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "GrainClassificationBot/1.0 (Educational Project)"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        logger.warning("Failed to download %s: %s", url, exc)
        return None


def generate_synthetic_grain_image(class_name: str, seed: int) -> np.ndarray:
    """
    Generate a synthetic grain kernel image for demo/testing purposes.

    Creates realistic-looking grain patterns when external downloads fail.
    """
    rng = np.random.default_rng(seed)
    size = 224
    image = np.zeros((size, size, 3), dtype=np.uint8)

    # Class-specific color palettes (BGR)
    palettes = {
        "Rice": [(220, 220, 210), (200, 200, 190), (240, 240, 230)],
        "Wheat": [(140, 180, 220), (120, 160, 200), (160, 200, 240)],
        "Maize": [(60, 180, 240), (40, 160, 220), (80, 200, 255)],
        "Barley": [(100, 160, 200), (80, 140, 180), (120, 180, 220)],
        "Oats": [(180, 200, 220), (160, 180, 200), (200, 220, 240)],
    }
    colors = palettes.get(class_name, [(150, 150, 150)])

    bg_color = colors[rng.integers(0, len(colors))]
    image[:] = bg_color

    num_kernels = rng.integers(15, 40)
    for _ in range(num_kernels):
        cx = rng.integers(20, size - 20)
        cy = rng.integers(20, size - 20)
        axes = (rng.integers(8, 18), rng.integers(4, 10))
        angle = rng.integers(0, 180)
        color = colors[rng.integers(0, len(colors))]
        color = tuple(int(c + rng.integers(-20, 20)) for c in color)
        cv2.ellipse(image, (cx, cy), axes, angle, 0, 360, color, -1)
        cv2.ellipse(image, (cx, cy), axes, angle, 0, 360, (0, 0, 0), 1)

    # Add noise for realism
    noise = rng.integers(-15, 15, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return image


def augment_image(image: np.ndarray, seed: int) -> np.ndarray:
    """Apply random augmentation to an image."""
    rng = np.random.default_rng(seed)
    augmented = image.copy()

    # Random rotation
    angle = rng.uniform(-30, 30)
    h, w = augmented.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    augmented = cv2.warpAffine(augmented, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Random brightness
    factor = rng.uniform(0.7, 1.3)
    augmented = np.clip(augmented.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    # Random flip
    if rng.random() > 0.5:
        augmented = cv2.flip(augmented, 1)

    # Random zoom (crop and resize)
    if rng.random() > 0.5:
        scale = rng.uniform(0.8, 1.0)
        new_h, new_w = int(h * scale), int(w * scale)
        start_y = (h - new_h) // 2
        start_x = (w - new_w) // 2
        cropped = augmented[start_y : start_y + new_h, start_x : start_x + new_w]
        augmented = cv2.resize(cropped, (w, h))

    # Gaussian blur occasionally
    if rng.random() > 0.8:
        augmented = cv2.GaussianBlur(augmented, (3, 3), 0)

    return augmented


def collect_class_images(
    class_name: str,
    output_dir: Path,
    target_count: int,
) -> int:
    """
    Collect images for a single grain class.

    Downloads seed images and generates augmented variants to reach target count.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    seed_images: list[np.ndarray] = []

    # Try downloading seed images
    urls = SEED_IMAGE_URLS.get(class_name, [])
    for url in urls:
        image = download_image(url)
        if image is not None:
            image = cv2.resize(image, (224, 224))
            seed_images.append(image)
            path = output_dir / f"{class_name.lower()}_seed_{len(seed_images)}.jpg"
            cv2.imwrite(str(path), image)
            saved_count += 1

    # Generate synthetic seeds if downloads failed
    if not seed_images:
        logger.warning(
            "No seed images downloaded for %s. Generating synthetic seeds.",
            class_name,
        )
        for i in range(5):
            synthetic = generate_synthetic_grain_image(class_name, seed=i * 1000)
            seed_images.append(synthetic)
            path = output_dir / f"{class_name.lower()}_synthetic_seed_{i}.jpg"
            cv2.imwrite(str(path), synthetic)
            saved_count += 1

    # Generate augmented images to reach target
    pbar = tqdm(total=target_count, initial=saved_count, desc=f"Collecting {class_name}")
    seed_idx = 0
    aug_idx = 0

    while saved_count < target_count:
        base_image = seed_images[seed_idx % len(seed_images)]
        augmented = augment_image(base_image, seed=aug_idx + saved_count)
        path = output_dir / f"{class_name.lower()}_{saved_count:05d}.jpg"
        cv2.imwrite(str(path), augmented)
        saved_count += 1
        aug_idx += 1
        seed_idx += 1
        pbar.update(1)

    pbar.close()
    return saved_count


def collect_dataset(target_per_class: int = TARGET_IMAGES_PER_CLASS) -> None:
    """Collect images for all grain classes."""
    logger.info("Starting dataset collection...")
    logger.info("Target: %d images per class (%d total)", target_per_class, target_per_class * len(CLASS_NAMES))

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    total_collected = 0

    for class_name in CLASS_NAMES:
        class_dir = DATASET_DIR / class_name
        count = collect_class_images(class_name, class_dir, target_per_class)
        total_collected += count
        logger.info("Collected %d images for %s", count, class_name)

    logger.info("Dataset collection complete. Total images: %d", total_collected)
    logger.info("Dataset saved to: %s", DATASET_DIR)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Collect grain classification dataset")
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=TARGET_IMAGES_PER_CLASS,
        help=f"Target images per class (default: {TARGET_IMAGES_PER_CLASS})",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Quick demo mode with 100 images per class",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for dataset collection."""
    args = parse_args()
    target = 100 if args.demo else args.target_per_class
    collect_dataset(target_per_class=target)


if __name__ == "__main__":
    main()
