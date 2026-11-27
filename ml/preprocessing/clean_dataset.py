"""Build a clean manifest while leaving original data untouched."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any


def clean_inventory(
    inventory: list[dict[str, Any]],
    minimum_width: int = 32,
    minimum_height: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exclude unsupported, corrupt, undersized, and duplicate files from eligibility."""
    digest_counts = Counter(row["sha256"] for row in inventory if row["supported"])
    eligible: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    for source in inventory:
        row = dict(source)
        reason = None
        if not row["supported"]:
            reason = "unsupported_format"
        elif row["corrupted"]:
            reason = "corrupted_image"
        elif row["width"] is None or row["height"] is None:
            reason = "missing_dimensions"
        elif row["width"] < minimum_width or row["height"] < minimum_height:
            reason = "too_small"
        elif digest_counts[row["sha256"]] > 1:
            reason = "duplicate_content"
        if reason:
            exclusions.append({"relative_path": row["relative_path"], "label": row["label"], "reason": reason})
        else:
            eligible.append(row)

    class_counts = Counter(row["label"] for row in eligible)
    all_classes = sorted({row["label"] for row in inventory}, key=str.casefold)
    report = {
        "minimum_width": minimum_width,
        "minimum_height": minimum_height,
        "inventory_count": len(inventory),
        "eligible_image_count": len(eligible),
        "excluded_image_count": len(exclusions),
        "exclusions_by_reason": dict(sorted(Counter(row["reason"] for row in exclusions).items())),
        "eligible_images_per_class": {label: class_counts[label] for label in all_classes},
        "empty_or_missing_classes_after_cleaning": [label for label in all_classes if class_counts[label] == 0],
        "excluded_files": exclusions,
    }
    return eligible, report
