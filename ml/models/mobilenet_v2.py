"""ImageNet MobileNetV2 transfer-learning classifier."""
from __future__ import annotations

from typing import Any

import tensorflow as tf


def build_mobilenet_v2_classifier(
    config: dict[str, Any],
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2 feature extractor and a configured softmax head."""
    height, width = (int(value) for value in config["image_size"])
    classes = int(config["number_of_classes"])
    dropout = float(config["dropout"])
    if min(height, width, classes) <= 0 or classes < 2:
        raise ValueError("Image dimensions must be positive and at least two classes are required.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("Dropout must be at least 0 and less than 1.")
    if str(config.get("normalization", "mobilenet_v2")) != "mobilenet_v2":
        raise ValueError("MobileNetV2 requires its [-1, 1] preprocessing mode.")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(height, width, 3),
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(height, width, 3), name="mobilenet_v2_preprocessed_rgb")
    features = base_model(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(features)
    features = tf.keras.layers.Dropout(dropout, name="classifier_dropout")(features)
    outputs = tf.keras.layers.Dense(
        classes,
        activation="softmax",
        name="vehicle_class_probabilities",
    )(features)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenet_v2_vehicle_classifier")
    compile_mobilenet_model(
        model,
        learning_rate=float(config["learning_rate"]),
        optimizer_name=str(config.get("optimizer", "adam")),
    )
    return model, base_model


def compile_mobilenet_model(
    model: tf.keras.Model,
    learning_rate: float,
    optimizer_name: str = "adam",
) -> None:
    """Compile for sparse integer labels using the configured optimizer."""
    optimizer_types = {
        "adam": tf.keras.optimizers.Adam,
        "rmsprop": tf.keras.optimizers.RMSprop,
        "sgd": tf.keras.optimizers.SGD,
    }
    name = optimizer_name.lower()
    if name not in optimizer_types:
        raise ValueError(f"Unsupported optimizer {name!r}; choose one of {sorted(optimizer_types)}.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    model.compile(
        optimizer=optimizer_types[name](learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def unfreeze_upper_layers(base_model: tf.keras.Model, layer_count: int) -> list[str]:
    """Unfreeze only the selected upper layers and keep BatchNorm frozen."""
    if layer_count < 1 or layer_count > len(base_model.layers):
        raise ValueError(f"fine_tune_layers must be between 1 and {len(base_model.layers)}.")
    base_model.trainable = True
    boundary = len(base_model.layers) - layer_count
    trainable_names = []
    for index, layer in enumerate(base_model.layers):
        layer.trainable = index >= boundary and not isinstance(layer, tf.keras.layers.BatchNormalization)
        if layer.trainable:
            trainable_names.append(layer.name)
    return trainable_names
