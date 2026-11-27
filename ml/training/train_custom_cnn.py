"""Train the custom CNN: python -m ml.training.train_custom_cnn."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from backend.app.core.config import get_settings
from ml.models.custom_cnn import build_custom_cnn
from ml.preprocessing.augmentation import build_training_augmentation
from ml.training.callbacks import build_callbacks
from ml.training.data import build_dataset, validate_split_manifests
from ml.training.visualize_history import plot_training_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_CONFIG = PROJECT_ROOT / "ml" / "config" / "cnn_training.json"
DEFAULT_PREPROCESSING_CONFIG = PROJECT_ROOT / "dataset" / "processed" / "preprocessing_config.json"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "dataset" / "processed" / "class_mapping.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_history(history: dict[str, list[float]], artifact_dir: Path) -> None:
    (artifact_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    keys = list(history)
    with (artifact_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", *keys])
        writer.writeheader()
        for index in range(len(history["loss"])):
            writer.writerow({"epoch": index + 1, **{key: history[key][index] for key in keys}})


def train_custom_cnn(
    training_config: dict[str, Any],
    preprocessing_config: dict[str, Any],
    class_mapping: dict[str, int],
    split_dir: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    """Fit on the real training split, monitor validation, and persist artifacts."""
    if len(class_mapping) != int(training_config["number_of_classes"]):
        raise ValueError(
            f"Configured class count {training_config['number_of_classes']} does not match "
            f"the saved class mapping ({len(class_mapping)})."
        )
    if class_mapping != preprocessing_config.get("class_mapping"):
        raise ValueError("The class mapping differs from the preprocessing configuration.")
    image_size = tuple(int(value) for value in training_config["image_size"])
    if list(image_size) != list(preprocessing_config["image_size"]):
        raise ValueError("Training image_size must match the preprocessing configuration.")
    normalization = str(training_config["normalization"])
    if normalization != preprocessing_config["normalization"]:
        raise ValueError("Training normalization must match the preprocessing configuration.")
    if normalization != "zero_one":
        raise ValueError("The custom CNN training pipeline currently requires zero_one normalization.")

    dataset_root = Path(preprocessing_config["dataset_root"]).resolve()
    train_rows, validation_rows, test_rows = validate_split_manifests(
        split_dir, dataset_root, class_mapping
    )
    seed = int(training_config["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.keras.backend.clear_session()

    augmentation = build_training_augmentation(
        seed=seed,
        settings=training_config["augmentation"],
    )
    train_data = build_dataset(
        train_rows,
        dataset_root,
        class_mapping,
        image_size,
        normalization,
        int(training_config["batch_size"]),
        True,
        seed,
        int(training_config["data_parallel_calls"]),
        augmentation,
    )
    validation_data = build_dataset(
        validation_rows,
        dataset_root,
        class_mapping,
        image_size,
        normalization,
        int(training_config["batch_size"]),
        False,
        seed,
        int(training_config["data_parallel_calls"]),
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = artifact_dir / "best_validation_model.h5"
    callbacks, learning_rate_history = build_callbacks(training_config, best_model_path)
    model = build_custom_cnn(training_config)
    fitted_history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=int(training_config["epochs"]),
        callbacks=callbacks,
        verbose=2,
    )

    final_model_path = artifact_dir / "final_model.h5"
    model.save(final_model_path, include_optimizer=True, save_format="h5")
    history = {
        key: [float(value) for value in values]
        for key, values in fitted_history.history.items()
        if key != "lr"
    }
    history["learning_rate"] = learning_rate_history.values
    _write_history(history, artifact_dir)
    plot_training_history(history, artifact_dir / "training_curves.png")

    model_config = {
        **training_config,
        "class_mapping": class_mapping,
        "class_names_by_index": [name for name, _ in sorted(class_mapping.items(), key=lambda item: item[1])],
        "training_image_count": len(train_rows),
        "validation_image_count": len(validation_rows),
        "held_out_test_image_count": len(test_rows),
        "architecture": "Conv2D/BatchNormalization/ReLU/MaxPool blocks, GlobalAveragePooling2D, Dense, Dropout, Softmax",
    }
    (artifact_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (artifact_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")
    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)
    (artifact_dir / "model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    best_model = tf.keras.models.load_model(best_model_path)
    first_validation_image = next(iter(validation_data))[0][:1]
    probabilities = best_model.predict(first_validation_image, verbose=0)[0]
    if probabilities.shape != (len(class_mapping),) or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-4):
        raise RuntimeError("Loaded model returned an invalid probability vector.")
    validation_record = validation_rows[0]
    prediction_check = {
        "relative_path": validation_record["relative_path"],
        "true_label": validation_record["label"],
        "predicted_label": next(name for name, index in class_mapping.items() if index == int(np.argmax(probabilities))),
        "class_probabilities": {
            name: float(probabilities[index]) for name, index in class_mapping.items()
        },
        "prediction_source": "loaded best-validation model",
    }
    (artifact_dir / "prediction_smoke_check.json").write_text(
        json.dumps(prediction_check, indent=2), encoding="utf-8"
    )
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    return {
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "epochs_completed": len(history["loss"]),
        "best_validation_epoch": best_epoch,
        "best_validation_loss": history["val_loss"][best_epoch - 1],
        "best_validation_accuracy": history["val_accuracy"][best_epoch - 1],
        "training_images": len(train_rows),
        "validation_images": len(validation_rows),
        "held_out_test_images": len(test_rows),
        "prediction_check": prediction_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--preprocessing-config", type=Path, default=DEFAULT_PREPROCESSING_CONFIG)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models" / "custom_cnn")
    args = parser.parse_args()
    try:
        training_config = _load_json(args.config)
        preprocessing_config = _load_json(args.preprocessing_config)
        class_mapping = _load_json(args.class_mapping)
        result = train_custom_cnn(
            training_config,
            preprocessing_config,
            class_mapping,
            args.split_dir,
            args.artifact_dir,
        )
    except (FileNotFoundError, ValueError, OSError, KeyError, ImportError) as exc:
        print(f"Custom CNN training failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
