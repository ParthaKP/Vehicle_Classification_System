"""Manifest-backed tf.data loaders using the shared Pillow preprocessing path."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from ml.preprocessing.image import preprocess_image


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read a generated split CSV and validate required fields."""
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest is missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"relative_path", "label", "sha256"}
    if not rows:
        raise ValueError(f"Split manifest has no image rows: {path}")
    if not required.issubset(rows[0]):
        raise ValueError(f"Split manifest must contain columns: {sorted(required)}")
    return rows


def validate_split_manifests(
    split_dir: Path,
    dataset_root: Path,
    class_mapping: dict[str, int],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load all splits and verify labels, source files, and duplicate isolation."""
    manifests = tuple(read_manifest(split_dir / f"{name}.csv") for name in ("train", "validation", "test"))
    seen_hashes: dict[str, str] = {}
    for split_name, rows in zip(("train", "validation", "test"), manifests):
        for row in rows:
            if row["label"] not in class_mapping:
                raise ValueError(f"Unknown class label in split manifest: {row['label']}")
            image_path = dataset_root / row["relative_path"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Image from split manifest is missing: {image_path}")
            digest = row["sha256"]
            previous_split = seen_hashes.get(digest)
            if previous_split is not None:
                raise ValueError(
                    f"Duplicate content appears in both {previous_split} and {split_name} splits: {row['relative_path']}"
                )
            seen_hashes[digest] = split_name
    return manifests


def _load_preprocessed_path(path_value: np.ndarray, size: tuple[int, int], normalization: str) -> np.ndarray:
    """NumPy bridge callback for deterministic shared image preprocessing."""
    value = path_value.item() if isinstance(path_value, np.ndarray) else path_value
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    tensor = preprocess_image(Path(str(value)), image_size=size, normalization=normalization)
    return np.asarray(tensor, dtype=np.float32)


def build_dataset(
    rows: list[dict[str, str]],
    dataset_root: Path,
    class_mapping: dict[str, int],
    image_size: tuple[int, int],
    normalization: str,
    batch_size: int,
    training: bool,
    random_seed: int,
    parallel_calls: int,
    augmentation: tf.keras.layers.Layer | None = None,
) -> tf.data.Dataset:
    """Build a bounded-memory dataset; augment only the training stream."""
    paths = [str((dataset_root / row["relative_path"]).resolve()) for row in rows]
    labels = [class_mapping[row["label"]] for row in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, np.asarray(labels, dtype=np.int32)))
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(rows), 4096),
            seed=random_seed,
            reshuffle_each_iteration=True,
        )

    image_shape = (int(image_size[0]), int(image_size[1]), 3)

    def load_one(path: tf.Tensor, label: tf.Tensor):
        image = tf.numpy_function(
            func=lambda raw_path: _load_preprocessed_path(raw_path, image_size, normalization),
            inp=[path],
            Tout=tf.float32,
        )
        image.set_shape(image_shape)
        if training and augmentation is not None:
            image = augmentation(image, training=True)
            image.set_shape(image_shape)
        return image, label

    dataset = dataset.map(
        load_one,
        num_parallel_calls=max(1, int(parallel_calls)),
        deterministic=True,
    )
    dataset = dataset.batch(int(batch_size), drop_remainder=False)
    return dataset.prefetch(1)
