"""ResNet50 transfer learning model for grain classification."""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50

from src.utils.config import IMAGE_SIZE, NUM_CLASSES


def build_resnet_model(
    input_shape: tuple = (*IMAGE_SIZE, 3),
    trainable_base: bool = False,
) -> tf.keras.Model:
    """
    Build a ResNet50-based transfer learning model.

    The base model is frozen by default; unfreeze for fine-tuning if needed.
    """
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.resnet50.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="ResNet50")
    return model
