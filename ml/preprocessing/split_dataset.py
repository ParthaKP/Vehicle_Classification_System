"""Reproducible class-stratified splitting with optional source grouping."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np


def _source_group(relative_path: str, pattern: str | None) -> str:
    if not pattern:
        return "image:" + relative_path
    match = re.search(pattern, relative_path)
    if not match:
        return "image:" + relative_path
    return match.group(1) if match.groups() else match.group(0)


def split_dataset(
    records: list[dict[str, Any]],
    random_seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    source_group_regex: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign each clean row to exactly one split with stable stratification.

    Per-class shuffled allocation gives exact 70/15/15 fractions for class
    sizes divisible by 20. If a source-group regex is configured, grouped
    folds preserve source boundaries and approximate the requested fractions.
    """
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(value <= 0 for value in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1.")
    if source_group_regex:
        try:
            re.compile(source_group_regex)
        except re.error as exc:
            raise ValueError(f"Invalid source-group regular expression: {exc}") from exc
    hashes = [row["sha256"] for row in records if row.get("sha256")]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate content is present; clean duplicate images before splitting.")

    rng = np.random.default_rng(random_seed)
    assignments: dict[str, str] = {}
    grouped = bool(source_group_regex)
    group_by_path = {
        row["relative_path"]: _source_group(row["relative_path"], source_group_regex)
        for row in records
    }

    if grouped and records:
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            labels = np.asarray([row["label"] for row in records])
            groups = np.asarray([group_by_path[row["relative_path"]] for row in records])
            outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=random_seed)
            remaining, test_indices = next(outer.split(np.zeros(len(records)), labels, groups))
            inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=random_seed + 1)
            inner_train, validation_local = next(
                inner.split(np.zeros(len(remaining)), labels[remaining], groups[remaining])
            )
            train_indices = remaining[inner_train]
            validation_indices = remaining[validation_local]
            for index in train_indices:
                assignments[records[index]["relative_path"]] = "train"
            for index in validation_indices:
                assignments[records[index]["relative_path"]] = "validation"
            for index in test_indices:
                assignments[records[index]["relative_path"]] = "test"
        except (ValueError, ImportError) as exc:
            raise ValueError(
                "Source-group splitting needs at least seven usable groups and sufficient class diversity; "
                "adjust the grouping regex or provide more source groups."
            ) from exc
        split_method = "stratified_group_folds"
    else:
        by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            by_class[row["label"]].append(row)
        for label in sorted(by_class, key=str.casefold):
            rows = by_class[label]
            order = rng.permutation(len(rows))
            count = len(rows)
            n_train = int(round(count * train_fraction))
            n_validation = int(round(count * validation_fraction))
            if count >= 3:
                n_train = min(max(n_train, 1), count - 2)
                n_validation = min(max(n_validation, 1), count - n_train - 1)
            else:
                n_train = min(max(n_train, 1 if count else 0), count)
                n_validation = min(n_validation, count - n_train)
            for position, index in enumerate(order):
                split = "train" if position < n_train else (
                    "validation" if position < n_train + n_validation else "test"
                )
                assignments[rows[int(index)]["relative_path"]] = split
        split_method = "per_class_seeded_shuffle"

    output = []
    for row in records:
        result = dict(row)
        result["source_group"] = group_by_path[row["relative_path"]] if grouped else None
        result["split"] = assignments[row["relative_path"]]
        output.append(result)

    class_counts: dict[str, dict[str, int]] = {}
    for label in sorted({row["label"] for row in output}, key=str.casefold):
        counts = Counter(row["split"] for row in output if row["label"] == label)
        class_counts[label] = {name: counts[name] for name in ("train", "validation", "test")}
    split_counts = Counter(row["split"] for row in output)
    metadata = {
        "random_seed": random_seed,
        "requested_fractions": {"train": train_fraction, "validation": validation_fraction, "test": test_fraction},
        "split_method": split_method,
        "source_group_regex": source_group_regex,
        "row_count": len(output),
        "split_counts": {name: split_counts[name] for name in ("train", "validation", "test")},
        "class_counts": class_counts,
    }
    return output, metadata
