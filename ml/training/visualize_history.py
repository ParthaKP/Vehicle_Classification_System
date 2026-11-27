"""Plot real Keras training history values."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def plot_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    """Save accuracy, loss, and learning-rate curves from completed training."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history.get("loss"):
        raise ValueError("Training history contains no epochs to plot.")
    epochs = range(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(epochs, history.get("accuracy", []), label="Training")
    axes[0].plot(epochs, history.get("val_accuracy", []), label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Sparse categorical accuracy")
    axes[0].legend()
    axes[1].plot(epochs, history["loss"], label="Training")
    axes[1].plot(epochs, history.get("val_loss", []), label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Sparse categorical crossentropy")
    axes[1].legend()
    if history.get("learning_rate"):
        axes[2].plot(epochs, history["learning_rate"], label="Learning rate")
        axes[2].set_yscale("log")
        axes[2].legend()
    axes[2].set(title="Learning rate", xlabel="Epoch", ylabel="Adam learning rate")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
