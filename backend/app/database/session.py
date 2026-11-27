from pathlib import Path
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from backend.app.core.config import PROJECT_ROOT

def normalize_database_url(database_url: str) -> str:
    """Resolve relative SQLite paths from the repository root."""
    if not database_url.startswith("sqlite:///"):
        return database_url
    raw = database_url[len("sqlite:///"):]
    if raw == ":memory:":
        return database_url
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return f"sqlite:///{path.resolve().as_posix()}"

def create_database(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Create an engine and session factory."""
    url = normalize_database_url(database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite:") else {}
    options = {}
    if url == "sqlite:///:memory:":
        options["poolclass"] = StaticPool
    elif url.startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        if raw != ":memory:":
            Path(raw).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True, **options)
    return engine, sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
