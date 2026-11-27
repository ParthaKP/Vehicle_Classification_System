from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.preprocessing.clean_dataset import clean_inventory
from ml.preprocessing.image import ImagePreprocessingError, load_rgb_image, preprocess_image
from ml.preprocessing.inspect_dataset import build_class_mapping, discover_classes, inspect_dataset
from ml.preprocessing.split_dataset import split_dataset


def _save_image(path: Path, color=(255, 0, 0), size=(80, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def test_image_loading_converts_to_rgb(tmp_path: Path) -> None:
    image_path = tmp_path / "gray.png"
    Image.new("L", (12, 8), 125).save(image_path)
    image = load_rgb_image(image_path)
    assert image.mode == "RGB"
    assert image.size == (12, 8)
    assert image.getpixel((0, 0)) == (125, 125, 125)


def test_preprocessing_resizes_and_normalizes(tmp_path: Path) -> None:
    image_path = tmp_path / "rgb.jpg"
    _save_image(image_path)
    result = preprocess_image(image_path, image_size=(32, 24))
    assert result.shape == (32, 24, 3)
    assert result.dtype == np.float32
    assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0
    mobilenet = preprocess_image(image_path, 16, "mobilenet_v2")
    assert mobilenet.shape == (16, 16, 3)
    assert float(mobilenet.min()) >= -1.0 and float(mobilenet.max()) <= 1.0


def test_float_image_arrays_in_zero_one_range_are_scaled_correctly() -> None:
    pixels = np.full((4, 5, 3), 0.5, dtype=np.float32)
    result = preprocess_image(pixels, 8)
    assert result.shape == (8, 8, 3)
    assert np.allclose(result, 0.5, atol=0.02)


def test_corrupted_image_raises_clear_error(tmp_path: Path) -> None:
    bad_path = tmp_path / "broken.jpg"
    bad_path.write_bytes(b"not an image")
    with pytest.raises(ImagePreprocessingError, match="Could not load image"):
        load_rgb_image(bad_path)
    root = tmp_path / "data"
    bad_in_class = root / "bike" / "broken.jpg"
    bad_in_class.parent.mkdir(parents=True)
    bad_in_class.write_bytes(b"not an image")
    inspection = inspect_dataset(root)
    assert inspection["summary"]["corrupted_supported_image_count"] == 1
    eligible, report = clean_inventory(inspection["records"])
    assert eligible == []
    assert report["exclusions_by_reason"] == {"corrupted_image": 1}


def test_duplicate_detection_and_cleaning_excludes_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "data"
    first = root / "bike" / "a.jpg"
    second = root / "bike" / "b.jpg"
    _save_image(first)
    second.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(first, second)
    result = inspect_dataset(root)
    assert result["summary"]["duplicate_group_count"] == 1
    eligible, report = clean_inventory(result["records"])
    assert eligible == []
    assert report["exclusions_by_reason"]["duplicate_content"] == 2


def test_class_discovery_includes_empty_and_orders_known_classes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "truck").mkdir(parents=True)
    (root / "bike").mkdir()
    (root / "custom").mkdir()
    assert discover_classes(root) == ["bike", "truck", "custom"]


def test_class_discovery_fails_for_missing_dataset(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_classes(tmp_path / "missing")


def test_inspection_reports_unsupported_and_missing_expected_classes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "bike").mkdir(parents=True)
    (root / "bike" / "odd.gif").write_bytes(b"unsupported format")
    result = inspect_dataset(root)
    assert result["summary"]["unsupported_image_count"] == 1
    assert result["summary"]["empty_classes"] == []
    assert "truck" in result["summary"]["missing_expected_classes"]
    eligible, report = clean_inventory(result["records"])
    assert eligible == []
    assert report["exclusions_by_reason"] == {"unsupported_format": 1}


def test_split_is_stratified_reproducible_and_disjoint() -> None:
    records = []
    for label in ("bike", "car"):
        for index in range(100):
            records.append({
                "relative_path": f"{label}/{index}.jpg",
                "label": label,
                "sha256": f"{label}-{index}",
            })
    first, metadata = split_dataset(records, random_seed=11)
    second, _ = split_dataset(records, random_seed=11)
    assert [(row["relative_path"], row["split"]) for row in first] == [
        (row["relative_path"], row["split"]) for row in second
    ]
    assert metadata["split_counts"] == {"train": 140, "validation": 30, "test": 30}
    for counts in metadata["class_counts"].values():
        assert counts == {"train": 70, "validation": 15, "test": 15}


def test_duplicate_hashes_are_rejected_before_splitting() -> None:
    rows = [
        {"relative_path": "bike/1.jpg", "label": "bike", "sha256": "same"},
        {"relative_path": "bike/2.jpg", "label": "bike", "sha256": "same"},
    ]
    with pytest.raises(ValueError, match="Duplicate content"):
        split_dataset(rows)


def test_source_groups_never_cross_splits() -> None:
    records = []
    for group_index in range(70):
        for label in ("bike", "car"):
            records.append({
                "relative_path": f"{label}/sequence_{group_index}_frame.jpg",
                "label": label,
                "sha256": f"{label}-{group_index}",
            })
    rows, metadata = split_dataset(records, source_group_regex=r"sequence_(\d+)")
    assignments = {}
    for row in rows:
        group = row["source_group"]
        assignments.setdefault(group, set()).add(row["split"])
    assert all(len(splits) == 1 for splits in assignments.values())
    assert metadata["split_method"] == "stratified_group_folds"


def test_class_mapping_is_consistent_with_discovery(tmp_path: Path) -> None:
    root = tmp_path / "data"
    for name in ("truck", "bike", "car"):
        (root / name).mkdir(parents=True)
    classes = discover_classes(root)
    mapping = build_class_mapping(classes)
    assert list(mapping) == classes
    assert list(mapping.values()) == list(range(len(classes)))
