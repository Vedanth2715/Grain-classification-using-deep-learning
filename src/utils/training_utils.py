"""Shared training utilities for model comparison."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils.config import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    RANDOM_SEED,
    SAVED_MODELS_DIR,
)


def set_random_seeds(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_data_generators(
    train_dir: Path,
    val_dir: Path,
) -> tuple[ImageDataGenerator, ImageDataGenerator]:
    """
    Create training and validation ImageDataGenerators with augmentation.

    Training augmentation includes rotation, zoom, brightness, shear,
    horizontal flip, width shift, and height shift.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=30,
        zoom_range=0.2,
        brightness_range=[0.7, 1.3],
        shear_range=0.2,
        horizontal_flip=True,
        width_shift_range=0.15,
        height_shift_range=0.15,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    return train_datagen, val_datagen


def create_generators_from_directories(
    train_dir: Path,
    val_dir: Path,
    batch_size: int = BATCH_SIZE,
) -> tuple:
    """Create flow_from_directory generators for training and validation."""
    train_datagen, val_datagen = create_data_generators(train_dir, val_dir)

    train_generator = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=RANDOM_SEED,
    )

    val_generator = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, val_generator


def get_callbacks(model_name: str) -> list:
    """Return standard training callbacks."""
    checkpoint_path = SAVED_MODELS_DIR / f"{model_name}_checkpoint.keras"

    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def train_single_model(
    model_builder: Callable,
    model_name: str,
    train_generator,
    val_generator,
    learning_rate: float = LEARNING_RATE,
) -> tuple[tf.keras.Model, dict, float]:
    """
    Train a single model and return the model, history, and training time.

    Returns:
        Tuple of (trained_model, history_dict, training_time_seconds).
    """
    model = model_builder()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    steps_per_epoch = max(1, train_generator.samples // train_generator.batch_size)
    validation_steps = max(1, val_generator.samples // val_generator.batch_size)

    start_time = time.time()
    history = model.fit(
        train_generator,
        epochs=MAX_EPOCHS,
        validation_data=val_generator,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=get_callbacks(model_name),
        verbose=1,
    )
    training_time = time.time() - start_time

    history_dict = {key: [float(v) for v in values] for key, values in history.history.items()}
    return model, history_dict, training_time
