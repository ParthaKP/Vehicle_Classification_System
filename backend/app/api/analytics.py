from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, selectinload
from backend.app.core.dependencies import get_db, get_prediction_engine
from backend.app.database.models import Prediction
from backend.app.services.prediction_service import prediction_payload
from ml.inference.prediction_engine import PredictionEngine

router = APIRouter(prefix="/analytics", tags=["analytics"])

@router.get("/overview")
def analytics_overview(db: Session = Depends(get_db), engine: PredictionEngine = Depends(get_prediction_engine)) -> dict[str, object]:
    """Calculate dashboard statistics only from stored predictions."""
    total = db.scalar(select(func.count(Prediction.id))) or 0
    grouped = db.execute(select(Prediction.predicted_class, func.count(Prediction.id)).group_by(Prediction.predicted_class)).all()
    counts = {name: 0 for name in engine.class_names}
    counts.update({name: int(value) for name, value in grouped})
    average = db.scalar(select(func.avg(Prediction.confidence)))
    labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    bucket = case(
        (Prediction.confidence < 0.2, labels[0]),
        (Prediction.confidence < 0.4, labels[1]),
        (Prediction.confidence < 0.6, labels[2]),
        (Prediction.confidence < 0.8, labels[3]),
        else_=labels[4])
    bucket_rows = db.execute(
        select(bucket.label("bucket"), func.count(Prediction.id)).group_by(bucket)).all()
    confidence_distribution = {label: 0 for label in labels}
    confidence_distribution.update({name: int(count) for name, count in bucket_rows})
    recent = db.scalars(
        select(Prediction).options(selectinload(Prediction.class_probabilities))
        .order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(10)
    ).all()
    return {"total_predictions": int(total), "vehicle_counts": counts,
            "average_confidence": float(average) if average is not None else None,
            "confidence_distribution": confidence_distribution,
            "recent_activity": [prediction_payload(row) for row in recent]}

@router.get("/trends")
def analytics_trends(days: int = Query(30, ge=1, le=365), db: Session = Depends(get_db), engine: PredictionEngine = Depends(get_prediction_engine)) -> dict[str, object]:
    """Return daily volumes grouped from stored database timestamps."""
    start = (datetime.now(timezone.utc) - timedelta(days=days - 1)).date()
    day_column = func.date(Prediction.created_at)
    rows = db.execute(
        select(day_column, Prediction.predicted_class, func.count(Prediction.id))
        .where(day_column >= start.isoformat())
        .group_by(day_column, Prediction.predicted_class).order_by(day_column)
    ).all()
    grouped: dict[str, dict[str, int]] = {}
    for day, name, count in rows:
        counts = grouped.setdefault(str(day), {class_name: 0 for class_name in engine.class_names})
        counts[name] = int(count)
    series = [{"date": day, "total": sum(counts.values()), "vehicle_counts": counts}
              for day, counts in sorted(grouped.items())]
    return {"interval": "day", "days": days, "series": series}
