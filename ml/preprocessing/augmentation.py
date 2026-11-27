"""Training-only TensorFlow augmentation utilities."""
from __future__ import annotations


def build_training_augmentation(
    seed: int = 42,
    settings: dict | None = None,
    value_range: tuple[float, float] = (0.0, 1.0),
):
    """Create mild augmentation layers; call only from the training input pipeline.

    Inputs and outputs use RGB float values in [0, 1]. Validation, test, and
    inference pipelines must call preprocess_image directly and never this layer.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build training augmentation.") from exc
    settings = settings or {}
    lower_bound, upper_bound = (float(value) for value in value_range)
    if lower_bound >= upper_bound:
        raise ValueError("value_range must have an increasing lower and upper bound.")

    class RandomBrightness(tf.keras.layers.Layer):
        """Apply a small seeded brightness change during training only."""

        def __init__(self, max_delta: float, layer_seed: int, bounds: tuple[float, float], **kwargs):
            super().__init__(**kwargs)
            self.max_delta = max_delta
            self.layer_seed = layer_seed
            self.bounds = bounds
            self.counter = tf.Variable(0, trainable=False, dtype=tf.int32)

        def call(self, inputs, training=None):
            if not training:
                return inputs
            current_seed = tf.stack([tf.cast(self.layer_seed, tf.int32), self.counter])
            self.counter.assign_add(1)
            return tf.clip_by_value(
                tf.image.stateless_random_brightness(inputs, max_delta=self.max_delta, seed=current_seed),
                self.bounds[0],
                self.bounds[1],
            )

        def get_config(self):
            config = super().get_config()
            config.update(
                {"max_delta": self.max_delta, "layer_seed": self.layer_seed, "bounds": self.bounds}
            )
            return config

    layers = []
    if settings.get("horizontal_flip", True):
        layers.append(tf.keras.layers.RandomFlip("horizontal", seed=seed))
    layers.extend(
        [
            tf.keras.layers.RandomRotation(
                float(settings.get("rotation_factor", 0.025)),
                fill_mode="reflect",
                seed=seed + 1,
            ),
            tf.keras.layers.RandomZoom(
                float(settings.get("zoom_factor", 0.08)),
                fill_mode="reflect",
                seed=seed + 2,
            ),
            tf.keras.layers.RandomTranslation(
                float(settings.get("translation_factor", 0.04)),
                float(settings.get("translation_factor", 0.04)),
                fill_mode="reflect",
                seed=seed + 3,
            ),
            RandomBrightness(
                float(settings.get("brightness_delta", 0.12)) * (upper_bound - lower_bound),
                seed + 4,
                (lower_bound, upper_bound),
            ),
        ]
    )
    return tf.keras.Sequential(layers, name="training_only_augmentation")
