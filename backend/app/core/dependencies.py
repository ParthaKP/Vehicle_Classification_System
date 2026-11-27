import logging
from collections.abc import Generator
from fastapi import HTTPException, Request
from sqlalchemy.orm import Session
from ml.inference.prediction_engine import PredictionEngine

logger = logging.getLogger(__name__)

def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a request-scoped database session."""
    session: Session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()

def get_prediction_engine(request: Request) -> PredictionEngine:
    """Load and cache the selected trained model."""
    if request.app.state.prediction_engine is not None:
        return request.app.state.prediction_engine
    with request.app.state.model_lock:
        if request.app.state.prediction_engine is not None:
            return request.app.state.prediction_engine
        try:
            engine = PredictionEngine(request.app.state.settings.selected_model_config)
            request.app.state.prediction_engine = engine
            request.app.state.model_load_error = None
            return engine
        except Exception as exc:
            request.app.state.model_load_error = str(exc)
            logger.exception("Selected model could not be loaded")
            raise HTTPException(status_code=503, detail="The selected trained model is not available.") from exc
