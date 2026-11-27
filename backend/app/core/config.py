from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    """Central runtime configuration for API and model integration."""
    app_name: str = "Vehicle Classification System"
    app_env: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = "sqlite:///./artifacts/predictions.sqlite3"
    selected_model_config: Path = PROJECT_ROOT / "artifacts/models/selected_model.json"
    evaluation_report: Path = PROJECT_ROOT / "artifacts/evaluation/model_comparison.json"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_batch_files: int = 16
    allowed_image_extensions: str = ".jpg,.jpeg,.png,.webp,.bmp"
    image_size: int = 224
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def allowed_origins(self) -> list[str]:
        return [part.strip() for part in self.cors_origins.split(",") if part.strip()]

    @property
    def image_extensions(self) -> set[str]:
        return {v.strip().casefold() for v in self.allowed_image_extensions.split(",") if v.strip()}

@lru_cache
def get_settings() -> Settings:
    """Return process-wide settings."""
    return Settings()

