"""Configurable custom CNN for six-class vehicle image classification."""
from __future__ import annotations

from typing import Any

import tensorflow as tf


def build_custom_cnn(config: dict[str, Any]) -> tf.keras.Model:
    """Create and compile a convolutional classifier from one config mapping."""
    height, width = (int(value) for value in config["image_size"])
    filters = [int(value) for value in config["filters"]]
    if height <= 0 or width <= 0 or not filters or any(value <= 0 for value in filters):
        raise ValueError("Image dimensions and convolution filter counts must be positive.")
    number_of_classes = int(config["number_of_classes"])
    if number_of_classes < 2:
        raise ValueError("A classification model must have at least two classes.")
    dropout_rate = float(config["dropout"])
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("Dropout must be at least 0 and less than 1.")
    dense_units = int(config["dense_units"])
    if dense_units <= 0:
        raise ValueError("dense_units must be positive.")

    inputs = tf.keras.Input(shape=(height, width, 3), name="vehicle_rgb_image")
    x = inputs
    for block_number, filter_count in enumerate(filters, start=1):
        x = tf.keras.layers.Conv2D(
            filter_count,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"conv_{block_number}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"batch_norm_{block_number}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{block_number}")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{block_number}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(
        number_of_classes,
        activation="softmax",
        name="vehicle_class_probabilities",
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="custom_vehicle_cnn")

    optimizer_name = str(config.get("optimizer", "adam")).lower()
    optimizer_types = {
        "adam": tf.keras.optimizers.Adam,
        "rmsprop": tf.keras.optimizers.RMSprop,
        "sgd": tf.keras.optimizers.SGD,
    }
    if optimizer_name not in optimizer_types:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; choose one of {sorted(optimizer_types)}.")
    learning_rate = float(config["learning_rate"])
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    optimizer = optimizer_types[optimizer_name](learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model
