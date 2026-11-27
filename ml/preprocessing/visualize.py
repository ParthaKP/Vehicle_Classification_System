"""Render real dataset class-distribution and sample-image figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError


def create_dataset_visualizations(
    dataset_root: Path,
    records: list[dict[str, Any]],
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Create a class histogram and one sample-image panel per discovered class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        name: sum(row["label"] == name and row["supported"] for row in records)
        for name in class_names
    }
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(x=list(counts), y=list(counts.values()), hue=list(counts), legend=False, ax=axis, palette="crest")
    axis.set(title="Supported image files by class", xlabel="Class", ylabel="Image count")
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(figure)

    columns = 3
    rows = max(1, (len(class_names) + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows), squeeze=False)
    for index, name in enumerate(class_names):
        axis = axes[index // columns][index % columns]
        axis.set_title(name)
        axis.axis("off")
        candidate = next(
            (row for row in records if row["label"] == name and row["supported"] and not row["corrupted"]),
            None,
        )
        if candidate:
            try:
                with Image.open(dataset_root / candidate["relative_path"]) as image:
                    axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            except (OSError, UnidentifiedImageError):
                axis.text(0.5, 0.5, "Image could not be reopened", ha="center", va="center")
        else:
            axis.text(0.5, 0.5, "No valid sample found", ha="center", va="center")
    for index in range(len(class_names), rows * columns):
        axes[index // columns][index % columns].axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / "class_samples.png", dpi=160)
    plt.close(figure)
