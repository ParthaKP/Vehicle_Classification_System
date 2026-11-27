"""Render class counts and representative samples from the configured dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from ml.preprocessing.inspect_dataset import inspect_dataset
from ml.preprocessing.visualize import create_dataset_visualizations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "dataset" / "processed" / "visualizations")
    args = parser.parse_args()
    try:
        dataset_root = args.dataset_root or get_settings().dataset_root
        result = inspect_dataset(dataset_root)
        create_dataset_visualizations(
            dataset_root,
            result["records"],
            result["summary"]["class_names"],
            args.output_dir,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Dataset visualization failed: {exc}", file=sys.stderr)
        return 2
    print(f"Visualizations written to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
