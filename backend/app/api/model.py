import json
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from backend.app.core.config import Settings
from backend.app.core.dependencies import get_prediction_engine
from ml.inference.prediction_engine import PredictionEngine

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/model", tags=["model"])

@router.get("/info")
def model_info(engine: PredictionEngine = Depends(get_prediction_engine)) -> dict[str, object]:
    """Return active model, class names and input shape."""
    return {"active_model": engine.model_name, "supported_classes": engine.class_names,
            "input_dimensions": list(engine.model.input_shape[1:]),
            "normalization": engine.normalization}

@router.get("/metrics")
def model_metrics(request: Request, engine: PredictionEngine = Depends(get_prediction_engine)) -> dict[str, object]:
    """Return saved test metrics for the active model."""
    settings: Settings = request.app.state.settings
    try:
        report = json.loads(settings.evaluation_report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Saved model metrics are unavailable")
        raise HTTPException(status_code=503, detail="Saved model evaluation metrics are unavailable.") from exc
    result = report.get("results", {}).get(engine.model_name)
    if not isinstance(result, dict):
        raise HTTPException(status_code=503, detail=f"No saved metrics for {engine.model_name}.")
    return {**result, "comparison": report.get("results", {})}
