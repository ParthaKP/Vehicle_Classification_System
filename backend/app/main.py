import logging
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from backend.app.api.analytics import router as analytics_router
from backend.app.api.health import router as health_router
from backend.app.api.model import router as model_router
from backend.app.api.predictions import router as predictions_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging
from backend.app.database.base import Base
from backend.app.database.session import create_database

logger = logging.getLogger(__name__)

def create_app(settings: Settings | None = None) -> FastAPI:
    """Create an API app with its own database engine and model cache."""
    active = settings or get_settings()
    configure_logging(active.log_level)
    engine, sessions = create_database(active.database_url)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        Base.metadata.create_all(bind=engine)
        yield
        engine.dispose()

    application = FastAPI(title=active.app_name, version="0.2.0", lifespan=lifespan)
    application.state.settings = active
    application.state.database_engine = engine
    application.state.session_factory = sessions
    application.state.prediction_engine = None
    application.state.model_load_error = None
    application.state.model_lock = threading.Lock()
    application.add_middleware(
        CORSMiddleware, allow_origins=active.allowed_origins, allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"])
    for router in (health_router, model_router, predictions_router, analytics_router):
        application.include_router(router, prefix=active.api_prefix)

    @application.exception_handler(SQLAlchemyError)
    async def database_error_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.exception("Database operation failed on %s", request.url.path)
        return JSONResponse(status_code=503, content={"detail": "The database could not complete the request."})

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "The backend could not complete the request."})
    return application

app = create_app()
