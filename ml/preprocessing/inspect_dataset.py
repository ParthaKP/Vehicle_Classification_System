"""Recursive dataset inventory, integrity checks, and inspection outputs."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
KNOWN_UNSUPPORTED_IMAGE_EXTENSIONS = {".gif", ".heic", ".heif", ".avif", ".ico", ".svg", ".jp2"}
PREFERRED_CLASS_ORDER = ("bike", "car", "juggernaut", "minibus", "pickup", "truck")


@dataclass
class ImageRecord:
    """Metadata collected for one candidate image."""
    relative_path: str
    label: str
    extension: str
    supported: bool
    sha256: str
    width: int | None = None
    height: int | None = None
    corrupted: bool = False
    error: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_classes(dataset_root: Path) -> list[str]:
    """Return immediate class-folder names, including folders that are empty."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")
    directories = [path for path in dataset_root.iterdir() if path.is_dir()]
    names = [path.name for path in directories]
    order = {name: index for index, name in enumerate(PREFERRED_CLASS_ORDER)}
    return sorted(names, key=lambda name: (order.get(name.lower(), len(order)), name.casefold()))


def build_class_mapping(class_names: list[str]) -> dict[str, int]:
    """Create a stable zero-based mapping in the discovered class order."""
    return {name: index for index, name in enumerate(class_names)}


def inspect_dataset(
    dataset_root: Path,
    supported_extensions: set[str] | None = None,
    unsupported_extensions: set[str] | None = None,
) -> dict[str, Any]:
    """Inspect supported and known unsupported image files without changing the source."""
    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    supported = {ext.lower() for ext in (supported_extensions or SUPPORTED_EXTENSIONS)}
    unsupported = {ext.lower() for ext in (unsupported_extensions or KNOWN_UNSUPPORTED_IMAGE_EXTENSIONS)}
    class_dirs = [path for path in root.iterdir() if path.is_dir()]
    classes = sorted(
        [path.name for path in class_dirs],
        key=lambda name: (PREFERRED_CLASS_ORDER.index(name.lower()) if name.lower() in PREFERRED_CLASS_ORDER else len(PREFERRED_CLASS_ORDER), name.casefold()),
    )
    counts = Counter()
    records: list[ImageRecord] = []
    unsupported_files: list[dict[str, str]] = []
    ignored_files = 0
    duplicate_paths: dict[str, list[str]] = defaultdict(list)

    for class_dir in sorted(class_dirs, key=lambda item: item.name.casefold()):
        label = class_dir.name
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file():
                continue
            extension = path.suffix.lower()
            unsupported_image = extension in unsupported
            if extension not in supported and not unsupported_image:
                # Detect image content with an unrecognized extension without
                # treating ordinary metadata files as unsupported images.
                try:
                    with Image.open(path) as probe:
                        detected_format = probe.format
                except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                    ignored_files += 1
                    continue
                unsupported_image = True
                if not extension:
                    extension = f".detected-{(detected_format or 'unknown').lower()}"
            relative_path = path.relative_to(root).as_posix()
            counts[label] += 1
            record = ImageRecord(
                relative_path=relative_path,
                label=label,
                extension=extension,
                supported=extension in supported,
                sha256=_sha256(path),
            )
            if unsupported_image:
                unsupported_files.append({"path": relative_path, "extension": extension})
            else:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        record.width, record.height = image.size
                except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                    record.corrupted = True
                    record.error = f"{type(exc).__name__}: {exc}"
            records.append(record)
            duplicate_paths[record.sha256].append(relative_path)

    duplicates = [
        {"sha256": digest, "paths": sorted(paths)}
        for digest, paths in sorted(duplicate_paths.items())
        if len(paths) > 1
    ]
    corrupt = [record.relative_path for record in records if record.corrupted]
    empty_classes = [name for name in classes if counts[name] == 0]
    missing_expected_classes = [
        name for name in PREFERRED_CLASS_ORDER if name not in {item.lower() for item in classes}
    ]
    distribution = {name: counts[name] for name in classes}
    dimensions = [
        (record.width, record.height)
        for record in records
        if record.supported and not record.corrupted and record.width is not None and record.height is not None
    ]
    dimension_summary = {
        "width": {
            "minimum": min((item[0] for item in dimensions), default=None),
            "median": median(item[0] for item in dimensions) if dimensions else None,
            "maximum": max((item[0] for item in dimensions), default=None),
        },
        "height": {
            "minimum": min((item[1] for item in dimensions), default=None),
            "median": median(item[1] for item in dimensions) if dimensions else None,
            "maximum": max((item[1] for item in dimensions), default=None),
        },
    }
    summary = {
        "dataset_root": str(root),
        "class_names": classes,
        "class_count": len(classes),
        "image_file_count": sum(counts.values()),
        "supported_image_count": sum(1 for record in records if record.supported),
        "unsupported_image_count": len(unsupported_files),
        "corrupted_supported_image_count": len(corrupt),
        "duplicate_group_count": len(duplicates),
        "duplicate_file_count": sum(len(group["paths"]) for group in duplicates),
        "empty_classes": empty_classes,
        "missing_expected_classes": missing_expected_classes,
        "images_per_class": distribution,
        "valid_image_dimensions": dimension_summary,
        "ignored_non_image_file_count": ignored_files,
        "unsupported_files": unsupported_files,
        "corrupted_files": corrupt,
        "duplicate_groups": duplicates,
    }
    return {
        "summary": summary,
        "records": [asdict(record) for record in records],
    }


def write_inspection_report(result: dict[str, Any], output_dir: Path) -> None:
    """Write the actual inspection summary and inventory as JSON/CSV."""
    import csv

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "inspection_inventory.csv").open("w", newline="", encoding="utf-8") as stream:
        records = result["records"]
        fields = list(records[0]) if records else list(ImageRecord.__dataclass_fields__)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
