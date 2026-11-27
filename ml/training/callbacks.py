"""Keras training callbacks and learning-rate history capture."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorflow as tf


class LearningRateHistory(tf.keras.callbacks.Callback):
    """Record the optimizer learning rate after each epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        learning_rate = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
        self.values.append(float(learning_rate))


def build_callbacks(config: dict[str, Any], best_model_path: Path) -> tuple[list[tf.keras.callbacks.Callback], LearningRateHistory]:
    """Build checkpoint, early-stop, learning-rate, and LR-history callbacks."""
    early = config["early_stopping"]
    schedule = config["learning_rate_schedule"]
    learning_rate_history = LearningRateHistory()
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor=str(early["monitor"]),
            mode="min",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=str(schedule["monitor"]),
            factor=float(schedule["factor"]),
            patience=int(schedule["patience"]),
            min_delta=float(schedule["min_delta"]),
            min_lr=float(schedule["minimum_learning_rate"]),
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=str(early["monitor"]),
            patience=int(early["patience"]),
            min_delta=float(early["min_delta"]),
            mode="min",
            restore_best_weights=False,
            verbose=1,
        ),
        learning_rate_history,
    ]
    return callbacks, learning_rate_history
