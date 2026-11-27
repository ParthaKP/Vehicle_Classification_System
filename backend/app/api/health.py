import logging
from fastapi import APIRouter, Request
from sqlalchemy import text
from backend.app.core.dependencies import get_prediction_engine

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

@router.get("/health")
def health_check(request: Request) -> dict[str, object]:
    """Report backend, SQLite, and model readiness."""
    try:
        with request.app.state.database_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        database_status = "ok"
    except Exception:
        logger.exception("Health check could not reach the database")
        database_status = "unavailable"
    try:
        get_prediction_engine(request)
        available, error = True, None
    except Exception as exc:
        available = False
        error = str(getattr(exc, "detail", exc))
    return {
        "backend_status": "ok", "database_status": database_status,
        "model_available": available, "model_status": "ok" if available else "unavailable",
        "model_error": error,
        "status": "ok" if database_status == "ok" and available else "degraded",
    }
