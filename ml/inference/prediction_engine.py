"""Reusable selected-model inference for images and image batches."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import tensorflow as tf
from PIL import Image

from ml.preprocessing.image import ImagePreprocessingError, preprocess_image
from ml.models.mobilenet_v2 import build_mobilenet_v2_classifier

class _CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config = dict(config)
        groups = config.pop("groups", 1)
        if groups != 1:
            raise ValueError(f"Unsupported DepthwiseConv2D groups value: {groups}")
        return super().from_config(config)
    
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTED_MODEL_CONFIG = PROJECT_ROOT / "artifacts" / "models" / "selected_model.json"


class PredictionError(RuntimeError):
    """Raised when a model cannot be loaded or an image cannot be predicted."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required prediction configuration is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _restore_h5_weights_by_layer_name(model: tf.keras.Model, model_path: Path) -> None:
    """Restore legacy H5 tensors by their layer and variable names."""
    restored_layers: list[str] = []
    with h5py.File(model_path, "r") as archive:
        root = archive["model_weights"] if "model_weights" in archive else archive

        def restore_layer(layer: tf.keras.layers.Layer, parent: h5py.Group) -> None:
            if layer.name not in parent:
                if layer.weights:
                    raise ValueError(f"H5 weights are missing layer {layer.name!r}.")
                return
            group = parent[layer.name]
            children = getattr(layer, "layers", [])
            if layer.weights and not children:
                saved: dict[str, np.ndarray] = {}

                def collect(name: str, item: h5py.Dataset | h5py.Group) -> None:
                    if isinstance(item, h5py.Dataset):
                        variable = name.rsplit("/", 1)[-1].split(":", 1)[0]
                        saved[variable] = np.asarray(item)

                group.visititems(collect)
                values: list[np.ndarray] = []
                used: set[str] = set()
                for variable in layer.weights:
                    variable_name = variable.name.rsplit("/", 1)[-1].split(":", 1)[0]
                    candidates = [variable_name]
                    if variable_name == "kernel" and layer.__class__.__name__ == "DepthwiseConv2D":
                        candidates.insert(0, "depthwise_kernel")
                    selected = next((name for name in candidates if name in saved and name not in used), None)
                    if selected is None:
                        shape_matches = [
                            name for name, array in saved.items()
                            if name not in used and tuple(array.shape) == tuple(variable.shape)
                        ]
                        if len(shape_matches) != 1:
                            raise ValueError(
                                f"Cannot uniquely match H5 tensor for {layer.name}/{variable_name}."
                            )
                        selected = shape_matches[0]
                    array = saved[selected]
                    if tuple(array.shape) != tuple(variable.shape):
                        raise ValueError(
                            f"H5 shape mismatch for {layer.name}/{variable_name}: "
                            f"expected {tuple(variable.shape)}, got {tuple(array.shape)}."
                        )
                    values.append(array)
                    used.add(selected)
                layer.set_weights(values)
                restored_layers.append(layer.name)
            for child in children:
                restore_layer(child, group)

        for top_level_layer in model.layers:
            restore_layer(top_level_layer, root)
    if not restored_layers:
        raise ValueError("No model weights were restored from the H5 file.")

def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class PredictionEngine:
    """Load one selected Keras model and produce actual class probabilities."""

    def __init__(self, selected_config_path: Path = DEFAULT_SELECTED_MODEL_CONFIG) -> None:
        selected_config_path = selected_config_path.expanduser().resolve()
        config = _read_json(selected_config_path)
        self.model_name = str(config["model_name"])
        self.model_path = _resolve_project_path(config["model_path"])
        self.class_mapping_path = _resolve_project_path(config["class_mapping_path"])
        self.image_size = tuple(int(value) for value in config["image_size"])
        self.normalization = str(config["normalization"])
        self._initialize(config.get("class_mapping"))

    @classmethod
    def from_model_files(
        cls,
        model_path: Path,
        class_mapping_path: Path,
        image_size: Sequence[int],
        normalization: str,
        model_name: str | None = None,
    ) -> "PredictionEngine":
        """Load a specific trained artifact, useful for evaluation and tests."""
        instance = cls.__new__(cls)
        instance.model_name = model_name or Path(model_path).stem
        instance.model_path = Path(model_path).expanduser().resolve()
        instance.class_mapping_path = Path(class_mapping_path).expanduser().resolve()
        instance.image_size = tuple(int(value) for value in image_size)
        instance.normalization = str(normalization)
        instance._initialize(None)
        return instance

    def _initialize(self, inline_mapping: dict[str, int] | None) -> None:
        if len(self.image_size) != 2 or any(value <= 0 for value in self.image_size):
            raise ValueError("The selected model config must provide two positive image dimensions.")
        if self.normalization not in ("zero_one", "mobilenet_v2"):
            raise ValueError(f"Unsupported model normalization: {self.normalization}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Selected model artifact is missing: {self.model_path}")
        mapping_config = _read_json(self.class_mapping_path)
        if inline_mapping is not None and inline_mapping != mapping_config:
            raise ValueError("Selected model class mapping does not match its mapping file.")
        self.class_mapping = {str(name): int(index) for name, index in mapping_config.items()}
        if not self.class_mapping or set(self.class_mapping.values()) != set(range(len(self.class_mapping))):
            raise ValueError("Class mapping must contain contiguous zero-based indices.")
        self.class_names = [
            name for name, _ in sorted(self.class_mapping.items(), key=lambda item: item[1])
        ]
        try:
            self.model = tf.keras.models.load_model(
                self.model_path,
                custom_objects={
                    "DepthwiseConv2D": _CompatibleDepthwiseConv2D,
                    "keras.layers.DepthwiseConv2D": _CompatibleDepthwiseConv2D,
                },
                compile=False,
            )
        except Exception as load_error:
            # Recover valid trained weights when an older H5 Functional graph
            # cannot be reconstructed by the installed Keras deserializer.
            if self.model_name.casefold() != "mobilenetv2":
                raise PredictionError(
                    f"Could not load selected Keras model: {load_error}"
                ) from load_error
            try:
                model_config = _read_json(self.model_path.parent / "model_config.json")
                recovered_model, _ = build_mobilenet_v2_classifier(
                    model_config, weights=None
                )
                _restore_h5_weights_by_layer_name(recovered_model, self.model_path)
                self.model = recovered_model
            except Exception as recovery_error:
                raise PredictionError(
                    "Keras could not deserialize the selected model, and restoring its "
                    f"MobileNetV2 weights also failed. Deserialization: {load_error}; "
                    f"weight recovery: {recovery_error}"
                ) from recovery_error
        output_shape = self.model.output_shape
        if output_shape[-1] != len(self.class_mapping):
            raise PredictionError(
                f"Model returns {output_shape[-1]} outputs but the mapping has {len(self.class_mapping)} classes."
            )

    def predict_image(self, source: str | Path | Image.Image | np.ndarray) -> dict[str, Any]:
        """Predict one image or raise PredictionError with a readable cause."""
        result = self.predict_batch([source])[0]
        if not result["success"]:
            raise PredictionError(result["error"])
        return result

    def predict_batch(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
    ) -> list[dict[str, Any]]:
        """Predict valid images in one model call and report bad inputs by index."""
        if not sources:
            return []
        results: list[dict[str, Any] | None] = [None] * len(sources)
        tensors: list[np.ndarray] = []
        valid_indices: list[int] = []
        preprocessing_ms: dict[int, float] = {}
        for index, source in enumerate(sources):
            start = time.perf_counter()
            try:
                tensor = preprocess_image(
                    source,
                    image_size=self.image_size,
                    normalization=self.normalization,  # same shared path used during model training
                )
            except (ImagePreprocessingError, OSError, ValueError, TypeError) as exc:
                results[index] = {
                    "success": False,
                    "index": index,
                    "error": f"Invalid image: {exc}",
                }
                continue
            preprocessing_ms[index] = (time.perf_counter() - start) * 1000.0
            tensors.append(tensor)
            valid_indices.append(index)
        if not tensors:
            return [item for item in results if item is not None]

        batch = np.stack(tensors, axis=0).astype(np.float32, copy=False)
        start = time.perf_counter()
        try:
            probability_batch = self.model(batch, training=False).numpy()
        except Exception as exc:
            raise PredictionError(f"Model inference failed: {exc}") from exc
        model_batch_ms = (time.perf_counter() - start) * 1000.0
        if probability_batch.shape != (len(valid_indices), len(self.class_mapping)):
            raise PredictionError(
                f"Model returned unexpected probability shape {probability_batch.shape}."
            )

        for batch_index, original_index in enumerate(valid_indices):
            probabilities = probability_batch[batch_index]
            ranked_indices = np.argsort(probabilities)[::-1]
            class_scores = {
                name: float(probabilities[index]) for index, name in enumerate(self.class_names)
            }
            top_three = [
                {
                    "class_name": self.class_names[int(index)],
                    "confidence": float(probabilities[int(index)]),
                }
                for index in ranked_indices[: min(3, len(self.class_names))]
            ]
            results[original_index] = {
                "success": True,
                "index": original_index,
                "model_name": self.model_name,
                "predicted_class": top_three[0]["class_name"],
                "confidence": top_three[0]["confidence"],
                "class_scores": class_scores,
                "top_three": top_three,
                "preprocessing_time_ms": preprocessing_ms[original_index],
                "model_inference_time_ms": model_batch_ms / len(valid_indices),
                "inference_time_ms": preprocessing_ms[original_index] + model_batch_ms / len(valid_indices),
            }
        return [item for item in results if item is not None]






