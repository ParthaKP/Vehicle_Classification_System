import logging
import time
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from sqlalchemy import String, cast, func, or_, select
from sqlalchemy.orm import Session, selectinload
from backend.app.core.dependencies import get_db, get_prediction_engine
from backend.app.database.models import Prediction
from backend.app.schemas.predictions import BatchPredictionResponse, PredictionPage, PredictionResponse
from backend.app.services.prediction_service import decode_upload, get_prediction, prediction_payload, prediction_to_result, safe_filename, save_predictions
from ml.inference.prediction_engine import PredictionEngine, PredictionError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["predictions"])

def _model_failure(exc: Exception) -> HTTPException:
    logger.exception("Model prediction failed")
    return HTTPException(status_code=503, detail="The selected model could not complete inference.")

@router.post("/predict", response_model=PredictionResponse)
async def predict_image(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db), engine: PredictionEngine = Depends(get_prediction_engine)) -> dict:
    """Classify one image with the selected model and store its result."""
    started = time.perf_counter()
    image, filename = await decode_upload(file, request.app.state.settings)
    try:
        result = prediction_to_result(engine, image)
    except PredictionError as exc:
        raise _model_failure(exc) from exc
    elapsed = (time.perf_counter() - started) * 1000.0
    return save_predictions(db, [(filename, result, elapsed)])[0]

@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: Request, files: list[UploadFile] = File(...), db: Session = Depends(get_db), engine: PredictionEngine = Depends(get_prediction_engine)) -> dict:
    """Classify a batch and report file-level validation errors."""
    settings = request.app.state.settings
    if len(files) > settings.max_batch_files:
        raise HTTPException(status_code=413, detail=f"Batch exceeds the {settings.max_batch_files}-file limit.")
    decoded: list[tuple[str, object, float, int]] = []
    output: list[dict | None] = [None] * len(files)
    for original_index, upload in enumerate(files):
        started = time.perf_counter()
        try:
            image, filename = await decode_upload(upload, settings)
            decoded.append((filename, image, (time.perf_counter() - started) * 1000.0, original_index))
        except HTTPException as exc:
            output[original_index] = {
                "filename": safe_filename(upload.filename), "success": False,
                "prediction": None, "error": str(exc.detail),
            }
    if decoded:
        try:
            predictions = engine.predict_batch([item[1] for item in decoded])
        except PredictionError as exc:
            raise _model_failure(exc) from exc
        entries = [
            (item[0], prediction, item[2] + float(prediction["inference_time_ms"]))
            for item, prediction in zip(decoded, predictions)
        ]
        stored = save_predictions(db, entries)
        for item, prediction, record in zip(decoded, predictions, stored):
            output[item[3]] = {
                "filename": item[0], "success": True, "prediction": record, "error": None,
            }
    results = [item for item in output if item is not None]
    successful = sum(bool(item["success"]) for item in results)
    return {"results": results, "successful": successful, "failed": len(results) - successful}

@router.get("/predictions", response_model=PredictionPage)
def prediction_history(class_name: str | None = None, search: str | None = Query(None, min_length=1, max_length=100), offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)) -> dict:
    """Return paged database history with optional class filtering."""
    filters = [Prediction.predicted_class == class_name] if class_name else []
    if search:
        term = f"%{search.strip()}%"
        filters.append(or_(Prediction.original_filename.ilike(term), Prediction.predicted_class.ilike(term), cast(Prediction.id, String).ilike(term)))
    total = db.scalar(select(func.count(Prediction.id)).where(*filters)) or 0
    rows = db.scalars(
        select(Prediction).where(*filters).options(selectinload(Prediction.class_probabilities))
        .order_by(Prediction.created_at.desc(), Prediction.id.desc()).offset(offset).limit(limit)
    ).all()
    return {"items": [prediction_payload(row) for row in rows], "total": total, "offset": offset, "limit": limit}

@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
def prediction_detail(prediction_id: int, db: Session = Depends(get_db)) -> dict:
    """Return one prediction and all saved class scores."""
    record = get_prediction(db, prediction_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return prediction_payload(record)
