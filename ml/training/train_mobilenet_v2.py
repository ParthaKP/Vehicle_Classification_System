"""Train ImageNet MobileNetV2: python -m ml.training.train_mobilenet_v2."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from ml.models.mobilenet_v2 import (
    build_mobilenet_v2_classifier,
    compile_mobilenet_model,
    unfreeze_upper_layers,
)
from ml.preprocessing.augmentation import build_training_augmentation
from ml.training.callbacks import build_callbacks
from ml.training.data import build_dataset, validate_split_manifests
from ml.training.visualize_history import plot_training_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "ml" / "config" / "mobilenet_v2_training.json"
DEFAULT_PREPROCESSING_CONFIG = PROJECT_ROOT / "dataset" / "processed" / "preprocessing_config.json"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "dataset" / "processed" / "class_mapping.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _stage_callbacks_config(config: dict[str, Any], phase: str) -> dict[str, Any]:
    return {
        "early_stopping": config[f"{phase}_early_stopping"],
        "learning_rate_schedule": config[f"{phase}_learning_rate_schedule"],
    }


def _history_dict(fitted: tf.keras.callbacks.History, learning_rates: list[float]) -> dict[str, list[float]]:
    values = {
        key: [float(item) for item in series]
        for key, series in fitted.history.items()
        if key != "lr"
    }
    values["learning_rate"] = [float(rate) for rate in learning_rates]
    return values


def _merge_histories(*histories: dict[str, list[float]]) -> dict[str, list[float]]:
    keys = ("loss", "accuracy", "val_loss", "val_accuracy", "learning_rate")
    merged = {key: [] for key in keys}
    for history in histories:
        for key in keys:
            merged[key].extend(history.get(key, []))
    return merged


def _write_history(history: dict[str, list[float]], artifact_dir: Path) -> None:
    (artifact_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    with (artifact_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", *history])
        writer.writeheader()
        for index in range(len(history["loss"])):
            writer.writerow(
                {"epoch": index + 1, **{key: history[key][index] for key in history}}
            )


def train_mobilenet_v2(
    config: dict[str, Any],
    preprocessing_config: dict[str, Any],
    class_mapping: dict[str, int],
    split_dir: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    """Train the head, fine-tune upper MobileNetV2 layers, and save real artifacts."""
    class_count = int(config["number_of_classes"])
    if len(class_mapping) != class_count or set(class_mapping.values()) != set(range(class_count)):
        raise ValueError("The saved class mapping must contain contiguous indices matching the class count.")
    if class_mapping != preprocessing_config.get("class_mapping"):
        raise ValueError("The MobileNetV2 class mapping differs from dataset preparation.")
    image_size = [int(value) for value in config["image_size"]]
    if image_size != [int(value) for value in preprocessing_config["image_size"]]:
        raise ValueError("MobileNetV2 input dimensions must match the prepared dataset dimensions.")
    if config.get("normalization") != "mobilenet_v2":
        raise ValueError("MobileNetV2 must use the mobilenet_v2 [-1, 1] input normalization.")
    if config.get("pretrained_weights") != "imagenet":
        raise ValueError("This transfer-learning run requires pretrained ImageNet weights.")
    if int(config["head_epochs"]) < 1 or int(config["fine_tune_epochs"]) < 1:
        raise ValueError("Both training stages must have at least one configured epoch.")

    dataset_root = Path(preprocessing_config["dataset_root"]).resolve()
    train_rows, validation_rows, test_rows = validate_split_manifests(
        split_dir, dataset_root, class_mapping
    )
    seed = int(config["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.keras.backend.clear_session()

    augmentation = build_training_augmentation(
        seed=seed,
        settings=config["augmentation"],
        value_range=(-1.0, 1.0),
    )
    input_size = tuple(image_size)
    common_dataset_args = {
        "dataset_root": dataset_root,
        "class_mapping": class_mapping,
        "image_size": input_size,
        "normalization": "mobilenet_v2",
        "batch_size": int(config["batch_size"]),
        "random_seed": seed,
        "parallel_calls": int(config["data_parallel_calls"]),
    }
    training_data = build_dataset(
        train_rows,
        training=True,
        augmentation=augmentation,
        **common_dataset_args,
    )
    validation_data = build_dataset(
        validation_rows,
        training=False,
        **common_dataset_args,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    head_checkpoint = artifact_dir / "head_best_checkpoint.h5"
    fine_tune_checkpoint = artifact_dir / "fine_tune_best_checkpoint.h5"

    model, base_model = build_mobilenet_v2_classifier(config, weights="imagenet")
    head_callbacks, head_lr = build_callbacks(
        _stage_callbacks_config(config, "head"),
        head_checkpoint,
    )
    head_fit = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=int(config["head_epochs"]),
        callbacks=head_callbacks,
        verbose=2,
    )
    head_history = _history_dict(head_fit, head_lr.values)
    (artifact_dir / "head_training_history.json").write_text(
        json.dumps(head_history, indent=2), encoding="utf-8"
    )

    model = tf.keras.models.load_model(head_checkpoint)
    base_model = model.get_layer(base_model.name)
    trainable_layers = unfreeze_upper_layers(base_model, int(config["fine_tune_layers"]))
    compile_mobilenet_model(
        model,
        learning_rate=float(config["fine_tune_learning_rate"]),
        optimizer_name=str(config["optimizer"]),
    )
    fine_callbacks, fine_lr = build_callbacks(
        _stage_callbacks_config(config, "fine_tune"),
        fine_tune_checkpoint,
    )
    fine_fit = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=int(config["fine_tune_epochs"]),
        callbacks=fine_callbacks,
        verbose=2,
    )
    fine_history = _history_dict(fine_fit, fine_lr.values)
    (artifact_dir / "fine_tuning_history.json").write_text(
        json.dumps(fine_history, indent=2), encoding="utf-8"
    )

    final_model_path = artifact_dir / "final_model.h5"
    model.save(final_model_path, include_optimizer=True, save_format="h5")
    candidate_paths = (head_checkpoint, fine_tune_checkpoint)
    validation_losses = {}
    for path in candidate_paths:
        candidate = tf.keras.models.load_model(path)
        validation_losses[path.name] = float(candidate.evaluate(validation_data, verbose=0)[0])
        del candidate
    selected_candidate = min(candidate_paths, key=lambda path: validation_losses[path.name])
    best_model_path = artifact_dir / "best_validation_model.h5"
    shutil.copy2(selected_candidate, best_model_path)
    combined_history = _merge_histories(head_history, fine_history)
    _write_history(combined_history, artifact_dir)
    plot_training_history(combined_history, artifact_dir / "training_curves.png")

    model_config = {
        **config,
        "class_mapping": class_mapping,
        "class_names_by_index": [
            name for name, _ in sorted(class_mapping.items(), key=lambda item: item[1])
        ],
        "training_image_count": len(train_rows),
        "validation_image_count": len(validation_rows),
        "held_out_test_image_count": len(test_rows),
        "fine_tuned_layer_names": trainable_layers,
        "validation_loss_by_candidate": validation_losses,
        "selected_best_candidate": selected_candidate.name,
        "architecture": "ImageNet MobileNetV2 feature extractor, global average pooling, dropout, six-class softmax",
    }
    (artifact_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (artifact_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")
    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)
    (artifact_dir / "model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    best_model = tf.keras.models.load_model(best_model_path)
    image, _ = next(iter(validation_data))
    probabilities = best_model.predict(image[:1], verbose=0)[0]
    if probabilities.shape != (class_count,) or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-4):
        raise RuntimeError("The selected MobileNetV2 checkpoint produced an invalid probability vector.")
    smoke_record = {
        "relative_path": validation_rows[0]["relative_path"],
        "true_label": validation_rows[0]["label"],
        "predicted_label": next(
            label for label, index in class_mapping.items() if index == int(np.argmax(probabilities))
        ),
        "class_probabilities": {
            label: float(probabilities[index]) for label, index in class_mapping.items()
        },
        "prediction_source": "reloaded best-validation MobileNetV2 model",
    }
    (artifact_dir / "prediction_smoke_check.json").write_text(
        json.dumps(smoke_record, indent=2), encoding="utf-8"
    )
    best_epoch = int(np.argmin(combined_history["val_loss"])) + 1
    return {
        "best_model_path": str(best_model_path),
        "final_model_path": str(final_model_path),
        "head_epochs_completed": len(head_history["loss"]),
        "fine_tune_epochs_completed": len(fine_history["loss"]),
        "best_combined_epoch": best_epoch,
        "best_validation_loss": float(min(validation_losses.values())),
        "selected_candidate": selected_candidate.name,
        "training_images": len(train_rows),
        "validation_images": len(validation_rows),
        "held_out_test_images": len(test_rows),
        "prediction_check": smoke_record,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--preprocessing-config", type=Path, default=DEFAULT_PREPROCESSING_CONFIG)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models" / "mobilenet_v2")
    args = parser.parse_args()
    try:
        result = train_mobilenet_v2(
            _load_json(args.config),
            _load_json(args.preprocessing_config),
            _load_json(args.class_mapping),
            args.split_dir,
            args.artifact_dir,
        )
    except (FileNotFoundError, ValueError, OSError, KeyError, ImportError) as exc:
        print(f"MobileNetV2 training failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
