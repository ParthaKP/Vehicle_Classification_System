from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from ml.models.custom_cnn import build_custom_cnn
from ml.training.train_custom_cnn import train_custom_cnn


def _small_config() -> dict:
    return {
        "image_size": [32, 32],
        "normalization": "zero_one",
        "batch_size": 6,
        "epochs": 1,
        "learning_rate": 0.001,
        "optimizer": "adam",
        "dropout": 0.0,
        "random_seed": 7,
        "number_of_classes": 6,
        "filters": [4],
        "dense_units": 8,
        "data_parallel_calls": 1,
        "early_stopping": {"monitor": "val_loss", "patience": 1, "min_delta": 0.0},
        "learning_rate_schedule": {
            "monitor": "val_loss",
            "factor": 0.5,
            "patience": 1,
            "min_delta": 0.0,
            "minimum_learning_rate": 0.00001,
        },
        "augmentation": {
            "horizontal_flip": True,
            "rotation_factor": 0.01,
            "zoom_factor": 0.02,
            "translation_factor": 0.01,
            "brightness_delta": 0.02,
        },
    }


def test_model_input_and_output_shapes_and_save_load(tmp_path: Path) -> None:
    model = build_custom_cnn(_small_config())
    assert model.input_shape == (None, 32, 32, 3)
    assert model.output_shape == (None, 6)

    path = tmp_path / "roundtrip.h5"
    model.save(path, save_format="h5")
    loaded = tf.keras.models.load_model(path)
    predictions = loaded.predict(np.zeros((1, 32, 32, 3), dtype=np.float32), verbose=0)
    assert predictions.shape == (1, 6)
    assert np.isclose(predictions.sum(), 1.0, atol=1e-5)


def test_optimizer_is_configurable() -> None:
    config = _small_config()
    config["optimizer"] = "sgd"
    model = build_custom_cnn(config)
    assert isinstance(model.optimizer, tf.keras.optimizers.SGD)


def test_one_epoch_training_saves_real_artifacts_and_prediction(tmp_path: Path) -> None:
    dataset_root = tmp_path / "images"
    class_names = ["bike", "car", "juggernaut", "minibus", "pickup", "truck"]
    mapping = {name: index for index, name in enumerate(class_names)}
    color_index = 0
    manifests = {}
    for split in ("train", "validation", "test"):
        rows = []
        for class_index, label in enumerate(class_names):
            relative_path = Path(label) / f"{split}.jpg"
            image_path = dataset_root / relative_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            color = (
                (class_index * 31 + color_index + 15) % 255,
                (class_index * 47 + color_index + 25) % 255,
                (class_index * 59 + color_index + 35) % 255,
            )
            Image.new("RGB", (40, 40), color).save(image_path, format="JPEG")
            rows.append({
                "relative_path": relative_path.as_posix(),
                "label": label,
                "sha256": f"{split}-{label}",
                "split": split,
            })
            color_index += 1
        manifests[split] = rows

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    for split, rows in manifests.items():
        with (split_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    preprocessing_config = {
        "dataset_root": str(dataset_root),
        "image_size": [32, 32],
        "normalization": "zero_one",
        "class_mapping": mapping,
    }
    artifacts = tmp_path / "artifacts"
    result = train_custom_cnn(
        _small_config(),
        preprocessing_config,
        mapping,
        split_dir,
        artifacts,
    )
    assert result["epochs_completed"] == 1
    assert Path(result["best_model_path"]).is_file()
    assert Path(result["final_model_path"]).is_file()
    for artifact_name in (
        "training_history.json",
        "training_history.csv",
        "model_config.json",
        "class_mapping.json",
        "training_curves.png",
        "prediction_smoke_check.json",
    ):
        assert (artifacts / artifact_name).is_file()
    prediction = json.loads((artifacts / "prediction_smoke_check.json").read_text(encoding="utf-8"))
    assert prediction["true_label"] in mapping
    assert set(prediction["class_probabilities"]) == set(mapping)
    assert np.isclose(sum(prediction["class_probabilities"].values()), 1.0, atol=1e-4)
    history = json.loads((artifacts / "training_history.json").read_text(encoding="utf-8"))
    assert len(history["learning_rate"]) == result["epochs_completed"]
    assert all(rate > 0 for rate in history["learning_rate"])
