"""Evaluate both trained classifiers on the unchanged held-out test split."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ml.training.data import build_dataset, validate_split_manifests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_SPLIT_DIR = PROJECT_ROOT / "dataset" / "splits"
PREPROCESSING_CONFIG_PATH = PROJECT_ROOT / "dataset" / "processed" / "preprocessing_config.json"
CLASS_MAPPING_PATH = PROJECT_ROOT / "dataset" / "processed" / "class_mapping.json"
CUSTOM_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models" / "custom_cnn"
MOBILENET_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models" / "mobilenet_v2"
EVALUATION_DIR = PROJECT_ROOT / "artifacts" / "evaluation"
SELECTED_MODEL_CONFIG = PROJECT_ROOT / "artifacts" / "models" / "selected_model.json"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def evaluate_model(
    name: str,
    model_path: Path,
    model_config_path: Path,
    class_mapping: dict[str, int],
    test_rows: list[dict[str, str]],
    dataset_root: Path,
    image_size: tuple[int, int],
    normalization: str,
    batch_size: int = 32,
    parallel_calls: int = 2,
) -> dict[str, Any]:
    """Return genuine test metrics, confusion matrix, runtime, and disk size."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model artifact is missing: {model_path}")
    model_config = _read_json(model_config_path)
    if model_config.get("class_mapping") != class_mapping:
        raise ValueError(f"{name} model class mapping does not match the dataset mapping.")
    model = tf.keras.models.load_model(model_path)
    if list(model.input_shape[1:]) != [image_size[0], image_size[1], 3]:
        raise ValueError(f"{name} model input shape is inconsistent with its preprocessing configuration.")

    dataset = build_dataset(
        test_rows,
        dataset_root=dataset_root,
        class_mapping=class_mapping,
        image_size=image_size,
        normalization=normalization,
        batch_size=batch_size,
        training=False,
        random_seed=42,
        parallel_calls=parallel_calls,
    )
    actual: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    start = time.perf_counter()
    for images, labels in dataset:
        probabilities = model(images, training=False).numpy()
        predicted.extend(np.argmax(probabilities, axis=1).astype(np.int32))
        actual.extend(labels.numpy().astype(np.int32))
    elapsed = time.perf_counter() - start

    class_names = [
        label for label, _ in sorted(class_mapping.items(), key=lambda item: item[1])
    ]
    label_indices = list(range(len(class_names)))
    precision, recall, f1, supports = precision_recall_fscore_support(
        actual,
        predicted,
        labels=label_indices,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=label_indices)
    per_class = {
        class_names[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(supports[index]),
        }
        for index in label_indices
    }
    image_count = len(actual)
    model_size = model_path.stat().st_size
    return {
        "model_name": name,
        "model_path": model_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "normalization": normalization,
        "test_image_count": image_count,
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_precision": float(
            precision_recall_fscore_support(actual, predicted, labels=label_indices, average="weighted", zero_division=0)[0]
        ),
        "weighted_recall": float(
            precision_recall_fscore_support(actual, predicted, labels=label_indices, average="weighted", zero_division=0)[1]
        ),
        "weighted_f1": float(
            precision_recall_fscore_support(actual, predicted, labels=label_indices, average="weighted", zero_division=0)[2]
        ),
        "per_class": per_class,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": matrix.tolist(),
        "inference_time_seconds": float(elapsed),
        "milliseconds_per_image": float(1000.0 * elapsed / max(image_count, 1)),
        "images_per_second": float(image_count / elapsed) if elapsed > 0 else None,
        "model_size_bytes": int(model_size),
        "model_size_megabytes": float(model_size / (1024 * 1024)),
    }


def _save_confusion_matrix(result: dict[str, Any], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    figure, axis = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(result["confusion_matrix"]),
        display_labels=result["confusion_matrix_labels"],
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title(f"{result['model_name']} confusion matrix")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _comparison_report(results: list[dict[str, Any]], selected: dict[str, Any]) -> str:
    lines = [
        "# Model comparison",
        "",
        "Both models were evaluated on the same unchanged held-out test split. No test images were used for training or validation checkpoint selection.",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | ms/image | Size (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            "| {model_name} | {accuracy:.4f} | {macro_precision:.4f} | {macro_recall:.4f} | "
            "{macro_f1:.4f} | {milliseconds_per_image:.2f} | {model_size_megabytes:.2f} |".format(**result)
        )
    lines.extend(
        [
            "",
            f"Selected model: **{selected['model_name']}**.",
            "Selection uses test accuracy first, macro F1 as the first tie-break, then lower measured latency.",
            "",
            "Per-class precision, recall, F1, support, confusion matrices, and measured inference details are in model_comparison.json.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_and_select() -> dict[str, Any]:
    """Evaluate both models, produce a report, and write the selected-model config."""
    preprocessing_config = _read_json(PREPROCESSING_CONFIG_PATH)
    class_mapping = _read_json(CLASS_MAPPING_PATH)
    if set(class_mapping.values()) != set(range(len(class_mapping))):
        raise ValueError("Class mapping must use contiguous zero-based indices.")
    dataset_root = Path(preprocessing_config["dataset_root"]).resolve()
    train_rows, validation_rows, test_rows = validate_split_manifests(
        TEST_SPLIT_DIR, dataset_root, class_mapping
    )
    del train_rows, validation_rows
    image_size = tuple(int(value) for value in preprocessing_config["image_size"])
    mobilenet_config = _read_json(MOBILENET_MODEL_DIR / "model_config.json")
    custom_config = _read_json(CUSTOM_MODEL_DIR / "model_config.json")

    custom_result = evaluate_model(
        "Custom CNN",
        CUSTOM_MODEL_DIR / "best_validation_model.h5",
        CUSTOM_MODEL_DIR / "model_config.json",
        class_mapping,
        test_rows,
        dataset_root,
        image_size,
        str(custom_config["normalization"]),
    )
    mobilenet_result = evaluate_model(
        "MobileNetV2",
        MOBILENET_MODEL_DIR / "best_validation_model.h5",
        MOBILENET_MODEL_DIR / "model_config.json",
        class_mapping,
        test_rows,
        dataset_root,
        image_size,
        str(mobilenet_config["normalization"]),
    )
    results = [custom_result, mobilenet_result]
    selected = max(
        results,
        key=lambda item: (
            item["accuracy"],
            item["macro_f1"],
            -item["milliseconds_per_image"],
        ),
    )
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    for result, filename in (
        (custom_result, "custom_cnn_confusion_matrix.png"),
        (mobilenet_result, "mobilenet_v2_confusion_matrix.png"),
    ):
        _save_confusion_matrix(result, EVALUATION_DIR / filename)

    report = {
        "test_manifest": (TEST_SPLIT_DIR / "test.csv").resolve().relative_to(PROJECT_ROOT).as_posix(),
        "test_image_count": len(test_rows),
        "class_mapping": class_mapping,
        "selection_rule": "test accuracy, then macro F1, then lower end-to-end latency",
        "results": {result["model_name"]: result for result in results},
        "selected_model": {
            "model_name": selected["model_name"],
            "model_path": selected["model_path"],
            "accuracy": selected["accuracy"],
            "macro_f1": selected["macro_f1"],
        },
    }
    (EVALUATION_DIR / "model_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (EVALUATION_DIR / "model_comparison.md").write_text(
        _comparison_report(results, report["selected_model"]),
        encoding="utf-8",
    )

    selected_config = {
        "model_name": selected["model_name"],
        "model_path": selected["model_path"],
        "class_mapping_path": (
            Path(selected["model_path"]).parent / "class_mapping.json"
        ).as_posix(),
        "class_mapping": class_mapping,
        "image_size": list(image_size),
        "normalization": selected["normalization"],
        "selection_metrics": {
            "accuracy": selected["accuracy"],
            "macro_f1": selected["macro_f1"],
            "test_image_count": len(test_rows),
        },
    }
    SELECTED_MODEL_CONFIG.write_text(json.dumps(selected_config, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        report = evaluate_and_select()
    except (FileNotFoundError, ValueError, OSError, KeyError, ImportError) as exc:
        print(f"Model evaluation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report["selected_model"], indent=2))
    print(f"Full comparison: {EVALUATION_DIR / 'model_comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
