"""Command line entry point: python -m ml.preprocessing.prepare_dataset."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from ml.preprocessing.clean_dataset import clean_inventory
from ml.preprocessing.inspect_dataset import build_class_mapping, inspect_dataset, write_inspection_report
from ml.preprocessing.split_dataset import split_dataset
from ml.preprocessing.visualize import create_dataset_visualizations

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "ml" / "config" / "dataset_config.json"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else [
        "relative_path", "label", "extension", "supported", "sha256",
        "width", "height", "corrupted", "error", "source_group", "split",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_dataset(
    dataset_root: Path,
    output_dir: Path,
    config_path: Path = DEFAULT_CONFIG,
    source_group_regex: str | None = None,
    split_output_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect, clean, split, and report without copying or modifying source data."""
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    dataset_root = dataset_root.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inspection = inspect_dataset(
        dataset_root,
        supported_extensions=set(config["supported_extensions"]),
        unsupported_extensions=set(config["known_unsupported_image_extensions"]),
    )
    write_inspection_report(inspection, output_dir)
    eligible, cleaning_report = clean_inventory(
        inspection["records"],
        minimum_width=int(config["minimum_width"]),
        minimum_height=int(config["minimum_height"]),
    )
    splits, split_metadata = split_dataset(
        eligible,
        random_seed=int(config["random_seed"]),
        train_fraction=float(config["train_fraction"]),
        validation_fraction=float(config["validation_fraction"]),
        test_fraction=float(config["test_fraction"]),
        source_group_regex=source_group_regex or config.get("source_group_regex"),
    )
    class_names = inspection["summary"]["class_names"]
    class_mapping = build_class_mapping(class_names)
    split_dir = split_output_dir or output_dir.parent / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "clean_manifest.csv", eligible)
    _write_csv(split_dir / "split_manifest.csv", splits)
    for split_name in ("train", "validation", "test"):
        _write_csv(split_dir / f"{split_name}.csv", [row for row in splits if row["split"] == split_name])

    (output_dir / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, indent=2), encoding="utf-8"
    )
    (output_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2), encoding="utf-8"
    )
    (output_dir / "split_metadata.json").write_text(
        json.dumps(
            {
                **split_metadata,
                "dataset_root": str(dataset_root),
                "manifest_paths_are_relative_to_dataset_root": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    preprocessing_config = {
        **config,
        "image_size": list(config["image_size"]),
        "dataset_root": str(dataset_root),
        "class_mapping": class_mapping,
    }
    (output_dir / "preprocessing_config.json").write_text(
        json.dumps(preprocessing_config, indent=2), encoding="utf-8"
    )
    summary = {
        **inspection["summary"],
        "eligible_image_count": len(eligible),
        "excluded_image_count": cleaning_report["excluded_image_count"],
        "eligible_images_per_class": cleaning_report["eligible_images_per_class"],
        "split_counts": split_metadata["split_counts"],
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    create_dataset_visualizations(
        dataset_root, inspection["records"], class_names, output_dir / "visualizations"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Folder whose immediate subdirectories are class folders; defaults to DATASET_ROOT in .env.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "dataset" / "processed")
    parser.add_argument("--split-output-dir", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--source-group-regex",
        default=None,
        help="Optional regex for relative paths; capture group 1 becomes source sequence ID.",
    )
    args = parser.parse_args()
    try:
        from backend.app.core.config import get_settings

        dataset_root = args.dataset_root or get_settings().dataset_root
        summary = prepare_dataset(
            dataset_root,
            args.output_dir,
            args.config,
            args.source_group_regex,
            args.split_output_dir,
        )
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
