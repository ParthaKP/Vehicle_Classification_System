from __future__ import annotations
import io
import logging
from pathlib import PurePosixPath
from typing import Any
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload
from backend.app.core.config import Settings
from backend.app.database.models import Prediction, PredictionProbability
from ml.inference.prediction_engine import PredictionEngine

logger = logging.getLogger(__name__)
_FORMAT_BY_EXTENSION = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".bmp": "BMP"}

def safe_filename(filename: str | None) -> str:
    """Discard client-supplied directory components."""
    normalized = (filename or "upload").replace(chr(92), "/")
    return PurePosixPath(normalized).name[:255] or "upload"

async def decode_upload(upload: UploadFile, settings: Settings) -> tuple[Image.Image, str]:
    """Limit file size, verify content and return detached RGB pixels."""
    filename = safe_filename(upload.filename)
    suffix = PurePosixPath(filename).suffix.casefold()
    if suffix not in settings.image_extensions or suffix not in _FORMAT_BY_EXTENSION:
        raise HTTPException(status_code=415, detail="Unsupported image extension.")
    content = await upload.read(settings.max_upload_bytes + 1)
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded image is empty.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {settings.max_upload_bytes}-byte upload limit.")
    try:
        with Image.open(io.BytesIO(content)) as candidate:
            if (candidate.format or "").upper() != _FORMAT_BY_EXTENSION[suffix]:
                raise HTTPException(status_code=415, detail="File extension does not match its image format.")
            candidate.verify()
        with Image.open(io.BytesIO(content)) as decoded:
            image = ImageOps.exif_transpose(decoded).convert("RGB").copy()
            if image.width < 1 or image.height < 1:
                raise HTTPException(status_code=422, detail="Image has invalid dimensions.")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid or corrupted image: {exc}") from exc
    return image, filename

def prediction_payload(record: Prediction) -> dict[str, Any]:
    """Serialize a prediction and its related probability rows."""
    probabilities = {item.class_name: item.probability for item in record.class_probabilities}
    ranked = sorted(probabilities.items(), key=lambda pair: pair[1], reverse=True)[:3]
    return {
        "id": record.id, "original_filename": record.original_filename,
        "predicted_class": record.predicted_class, "confidence": record.confidence,
        "probabilities": probabilities,
        "top_three": [{"class_name": name, "confidence": value} for name, value in ranked],
        "model_name": record.model_name, "processing_time_ms": record.processing_time_ms,
        "timestamp": record.created_at,
    }

def save_predictions(db: Session, entries: list[tuple[str, dict[str, Any], float]]) -> list[dict[str, Any]]:
    """Atomically store successful inference outputs and class probabilities."""
    records: list[Prediction] = []
    try:
        for filename, result, processing_ms in entries:
            record = Prediction(
                original_filename=filename, predicted_class=result["predicted_class"],
                confidence=float(result["confidence"]), model_name=result["model_name"],
                processing_time_ms=float(processing_ms),
            )
            for index, (name, probability) in enumerate(result["class_scores"].items()):
                record.class_probabilities.append(PredictionProbability(
                    class_index=index, class_name=name, probability=float(probability)))
            db.add(record)
            records.append(record)
        db.flush()
        identifiers = [record.id for record in records]
        db.commit()
        loaded = db.scalars(
            select(Prediction).where(Prediction.id.in_(identifiers))
            .options(selectinload(Prediction.class_probabilities)).order_by(Prediction.id)
        ).all()
        by_id = {record.id: record for record in loaded}
        return [prediction_payload(by_id[identifier]) for identifier in identifiers]
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not persist prediction history")
        raise HTTPException(status_code=503, detail="Prediction succeeded but history could not be saved.") from exc

def get_prediction(db: Session, prediction_id: int) -> Prediction | None:
    """Fetch a prediction and its probability rows."""
    return db.scalar(
        select(Prediction).where(Prediction.id == prediction_id)
        .options(selectinload(Prediction.class_probabilities)))

def prediction_to_result(engine: PredictionEngine, image: Image.Image) -> dict[str, Any]:
    """Call the shared ML inference pipeline."""
    return engine.predict_image(image)
