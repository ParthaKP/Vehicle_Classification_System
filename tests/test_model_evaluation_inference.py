from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from ml.inference.prediction_engine import PredictionEngine, PredictionError
from ml.models.custom_cnn import build_custom_cnn
from ml.models.mobilenet_v2 import build_mobilenet_v2_classifier, unfreeze_upper_layers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["bike", "car", "juggernaut", "minibus", "pickup", "truck"]


def test_mobilenet_architecture_and_fine_tune_layer_selection() -> None:
    config = {
        "image_size": [96, 96],
        "normalization": "mobilenet_v2",
        "number_of_classes": 6,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "optimizer": "adam",
    }
    model, backbone = build_mobilenet_v2_classifier(config, weights=None)
    assert model.input_shape == (None, 96, 96, 3)
    assert model.output_shape == (None, 6)
    assert backbone.trainable is False
    trainable_names = unfreeze_upper_layers(backbone, 20)
    assert trainable_names
    assert all(
        not layer.trainable
        for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.BatchNormalization)
    )


def _write_model_bundle(tmp_path: Path) -> tuple[Path, Path]:
    config = {
        "image_size": [32, 32],
        "normalization": "zero_one",
        "number_of_classes": 6,
        "filters": [4],
        "dense_units": 8,
        "dropout": 0.0,
        "optimizer": "adam",
        "learning_rate": 0.001,
    }
    model_path = tmp_path / "small_model.h5"
    build_custom_cnn(config).save(model_path, save_format="h5")
    mapping_path = tmp_path / "class_mapping.json"
    mapping_path.write_text(
        json.dumps({name: index for index, name in enumerate(CLASS_NAMES)}),
        encoding="utf-8",
    )
    return model_path, mapping_path


def test_engine_loads_model_and_returns_six_scores_and_top_three(tmp_path: Path) -> None:
    model_path, mapping_path = _write_model_bundle(tmp_path)
    engine = PredictionEngine.from_model_files(
        model_path,
        mapping_path,
        image_size=(32, 32),
        normalization="zero_one",
    )
    image = Image.new("RGB", (40, 40), (80, 130, 220))
    result = engine.predict_image(image)
    assert result["success"] is True
    assert result["predicted_class"] in CLASS_NAMES
    assert set(result["class_scores"]) == set(CLASS_NAMES)
    assert len(result["top_three"]) == 3
    assert np.isclose(sum(result["class_scores"].values()), 1.0, atol=1e-5)
    assert result["inference_time_ms"] >= 0


def test_batch_prediction_reports_invalid_items_and_predicts_valid_images(tmp_path: Path) -> None:
    model_path, mapping_path = _write_model_bundle(tmp_path)
    engine = PredictionEngine.from_model_files(
        model_path,
        mapping_path,
        image_size=(32, 32),
        normalization="zero_one",
    )
    valid_path = tmp_path / "valid.jpg"
    Image.new("RGB", (40, 40), (20, 180, 60)).save(valid_path)
    invalid_path = tmp_path / "broken.jpg"
    invalid_path.write_bytes(b"not an image")
    results = engine.predict_batch([valid_path, invalid_path])
    assert results[0]["success"] is True
    assert results[1]["success"] is False
    assert results[1]["index"] == 1
    with pytest.raises(PredictionError, match="Invalid image"):
        engine.predict_image(invalid_path)


def test_engine_reports_missing_model_and_mapping(tmp_path: Path) -> None:
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps({name: index for index, name in enumerate(CLASS_NAMES)}))
    with pytest.raises(FileNotFoundError, match="model artifact is missing"):
        PredictionEngine.from_model_files(
            tmp_path / "missing.h5",
            mapping_path,
            image_size=(32, 32),
            normalization="zero_one",
        )


def test_both_trained_models_predict_on_real_unseen_test_images() -> None:
    custom_path = PROJECT_ROOT / "artifacts" / "models" / "custom_cnn" / "best_validation_model.h5"
    mobile_path = PROJECT_ROOT / "artifacts" / "models" / "mobilenet_v2" / "best_validation_model.h5"
    test_manifest = PROJECT_ROOT / "dataset" / "splits" / "test.csv"
    if not custom_path.is_file() or not mobile_path.is_file() or not test_manifest.is_file():
        pytest.skip("Trained model artifacts or the supplied held-out test split are not available.")
    with test_manifest.open(newline="", encoding="utf-8-sig") as stream:
        test_rows = list(csv.DictReader(stream))
    assert test_rows
    image_path = Path(json.loads(
        (PROJECT_ROOT / "dataset" / "processed" / "preprocessing_config.json").read_text(encoding="utf-8")
    )["dataset_root"]) / test_rows[0]["relative_path"]
    expected_names = set(json.loads(
        (PROJECT_ROOT / "dataset" / "processed" / "class_mapping.json").read_text(encoding="utf-8")
    ))
    preprocessing = json.loads(
        (PROJECT_ROOT / "dataset" / "processed" / "preprocessing_config.json").read_text(encoding="utf-8")
    )
    for model_name in ("custom_cnn", "mobilenet_v2"):
        model_dir = PROJECT_ROOT / "artifacts" / "models" / model_name
        config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
        engine = PredictionEngine.from_model_files(
            model_dir / "best_validation_model.h5",
            model_dir / "class_mapping.json",
            image_size=preprocessing["image_size"],
            normalization=config["normalization"],
            model_name=model_name,
        )
        prediction = engine.predict_image(image_path)
        assert prediction["predicted_class"] in expected_names
        assert set(prediction["class_scores"]) == expected_names
