"""Image validation, quality filtering, and preprocessing utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.utils.config import (
    BLUR_THRESHOLD,
    IMAGE_CHANNELS,
    IMAGE_EXTENSIONS,
    IMAGE_SIZE,
    MIN_FILE_SIZE_BYTES,
    MIN_IMAGE_SIZE,
)


def is_valid_image_extension(path: Path) -> bool:
    """Return True if the file has a supported image extension."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def compute_image_hash(image_array: np.ndarray) -> str:
    """Compute a perceptual hash for duplicate detection."""
    resized = cv2.resize(image_array, (8, 8), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized
    return hashlib.md5(gray.tobytes()).hexdigest()


def is_corrupted_image(path: Path) -> bool:
    """Detect corrupted or unreadable image files."""
    try:
        if not path.exists() or path.stat().st_size < MIN_FILE_SIZE_BYTES:
            return True

        with Image.open(path) as img:
            img.verify()

        # Re-open after verify (verify closes the file internally)
        with Image.open(path) as img:
            img.load()
            if img.width < MIN_IMAGE_SIZE or img.height < MIN_IMAGE_SIZE:
                return True

        array = cv2.imread(str(path))
        return array is None
    except Exception:
        return True


def is_blurry_image(path: Path, threshold: float = BLUR_THRESHOLD) -> bool:
    """
    Detect blurred images using Laplacian variance.

    Lower variance indicates more blur.
    """
    try:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return True
        variance = cv2.Laplacian(image, cv2.CV_64F).var()
        return variance < threshold
    except Exception:
        return True


def is_low_quality_image(path: Path) -> bool:
    """Detect low-quality images based on resolution and contrast."""
    try:
        image = cv2.imread(str(path))
        if image is None:
            return True

        height, width = image.shape[:2]
        if width < MIN_IMAGE_SIZE or height < MIN_IMAGE_SIZE:
            return True

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = gray.std()
        if contrast < 10:
            return True

        return False
    except Exception:
        return True


def load_and_preprocess_image(path: Path) -> np.ndarray | None:
    """
    Load an image, convert to RGB, resize, and normalize to [0, 1].

    Returns:
        Preprocessed float32 array of shape (224, 224, 3) or None on failure.
    """
    try:
        image = cv2.imread(str(path))
        if image is None:
            return None

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32) / 255.0

        if image.shape != (*IMAGE_SIZE, IMAGE_CHANNELS):
            return None

        return image
    except Exception:
        return None


def save_processed_image(image: np.ndarray, output_path: Path) -> bool:
    """Save a normalized float image as uint8 PNG."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        uint8_image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(uint8_image, cv2.COLOR_RGB2BGR)
        return cv2.imwrite(str(output_path), bgr)
    except Exception:
        return False


def collect_image_paths(directory: Path) -> list[Path]:
    """Recursively collect all valid image paths from a directory."""
    if not directory.exists():
        return []

    paths: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and is_valid_image_extension(path):
            paths.append(path)
    return paths
