"""Shared image decoding, RGB conversion, resizing, and normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

Normalization = Literal["zero_one", "mobilenet_v2"]


class ImagePreprocessingError(ValueError):
    """Raised when an input cannot be safely decoded or transformed."""


def load_rgb_image(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
    """Decode an image and return a detached RGB Pillow image."""
    try:
        if isinstance(source, Image.Image):
            image = source.copy()
        elif isinstance(source, np.ndarray):
            if source.ndim == 2:
                image = Image.fromarray(source)
            elif source.ndim == 3 and source.shape[2] in (1, 3, 4):
                array = source[:, :, 0] if source.shape[2] == 1 else source
                if array.dtype != np.uint8:
                    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                        raise ImagePreprocessingError("Image array must contain finite numeric pixels.")
                    if array.min() < 0 or array.max() > 255:
                        raise ImagePreprocessingError("Image array pixel values must be between 0 and 255.")
                    if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1.0:
                        array = array * 255.0
                    array = array.astype(np.uint8)
                image = Image.fromarray(array)
            else:
                raise ImagePreprocessingError("Image array must have shape HxW, HxWx1, HxWx3, or HxWx4.")
        else:
            with Image.open(Path(source)) as opened:
                image = ImageOps.exif_transpose(opened).copy()
        if image.width < 1 or image.height < 1:
            raise ImagePreprocessingError("Image has invalid dimensions.")
        return image.convert("RGB")
    except ImagePreprocessingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, TypeError) as exc:
        raise ImagePreprocessingError(f"Could not load image: {exc}") from exc


def preprocess_image(
    source: str | Path | Image.Image | np.ndarray,
    image_size: int | tuple[int, int] = (224, 224),
    normalization: Normalization = "zero_one",
) -> np.ndarray:
    """Return an RGB float32 tensor in [0,1] or MobileNetV2's [-1,1] range."""
    image = load_rgb_image(source)
    size = (image_size, image_size) if isinstance(image_size, int) else image_size
    if len(size) != 2 or any(not isinstance(value, int) or value <= 0 for value in size):
        raise ImagePreprocessingError("image_size must contain two positive integers.")
    resized = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    if normalization == "zero_one":
        return array / 255.0
    if normalization == "mobilenet_v2":
        return array / 127.5 - 1.0
    raise ImagePreprocessingError(f"Unsupported normalization mode: {normalization}")
