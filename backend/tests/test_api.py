from __future__ import annotations
import csv
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from backend.app.core.config import PROJECT_ROOT, Settings
from backend.app.database.models import Prediction
from backend.app.main import create_app

MODEL_CONFIG = PROJECT_ROOT / "artifacts/models/selected_model.json"
EVALUATION_REPORT = PROJECT_ROOT / "artifacts/evaluation/model_comparison.json"

def held_out_image() -> tuple[Path, str]:
    """Load an image listed by the existing held-out test split."""
    with (PROJECT_ROOT / "dataset/splits/test.csv").open(newline="", encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    prep = json.loads((PROJECT_ROOT / "dataset/processed/preprocessing_config.json").read_text(encoding="utf-8"))
    path = Path(prep["dataset_root"]) / row["relative_path"]
    assert path.is_file(), f"Test split image is missing: {path}"
    return path, path.name

@pytest.fixture(scope="module")
def api_client(tmp_path_factory: pytest.TempPathFactory):
    database = tmp_path_factory.mktemp("api-db") / "predictions.sqlite3"
    settings = Settings(
        database_url=f"sqlite:///{database.as_posix()}",
        selected_model_config=MODEL_CONFIG, evaluation_report=EVALUATION_REPORT,
        max_upload_bytes=10 * 1024 * 1024, max_batch_files=4)
    with TestClient(create_app(settings)) as client:
        yield client

def test_readiness_info_metrics_and_real_prediction(api_client: TestClient) -> None:
    health = api_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["database_status"] == "ok"
    assert health.json()["model_available"] is True

    info = api_client.get("/api/model/info")
    assert info.status_code == 200
    assert info.json()["active_model"] == "MobileNetV2"
    assert len(info.json()["supported_classes"]) == 6
    assert info.json()["input_dimensions"] == [224, 224, 3]

    metrics = api_client.get("/api/model/metrics")
    assert metrics.status_code == 200
    saved = json.loads(EVALUATION_REPORT.read_text(encoding="utf-8"))
    assert metrics.json()["accuracy"] == saved["results"]["MobileNetV2"]["accuracy"]
    assert set(metrics.json()["comparison"]) == set(saved["results"])

    path, filename = held_out_image()
    with path.open("rb") as stream:
        response = api_client.post("/api/predict", files={"file": (filename, stream, "image/jpeg")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["original_filename"] == filename
    assert body["predicted_class"] in info.json()["supported_classes"]
    assert len(body["probabilities"]) == 6
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)

    # Compare API output to the same cached inference engine used by its route.
    with Image.open(path) as image:
        expected = api_client.app.state.prediction_engine.predict_image(image.convert("RGB"))
    assert body["predicted_class"] == expected["predicted_class"]
    for name, score in expected["class_scores"].items():
        assert body["probabilities"][name] == pytest.approx(score, abs=1e-6)

    session = api_client.app.state.session_factory()
    try:
        row = session.scalar(select(Prediction).where(Prediction.id == body["id"]))
        assert row is not None and row.predicted_class == expected["predicted_class"]
        assert len(row.class_probabilities) == 6
    finally:
        session.close()

def test_batch_validation_history_and_filter(api_client: TestClient) -> None:
    path, filename = held_out_image()
    content = path.read_bytes()
    response = api_client.post("/api/predict/batch", files=[
        ("files", (filename, content, "image/jpeg")),
        ("files", ("broken.jpg", b"not an image", "image/jpeg")),
        ("files", ("wrong.gif", b"GIF89a", "image/gif")),
    ])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["successful"] == 1 and body["failed"] == 2
    assert body["results"][0]["prediction"]["probabilities"]
    assert body["results"][1]["success"] is False
    assert body["results"][2]["success"] is False
    filename_search = api_client.get("/api/predictions", params={"search": filename})
    assert filename_search.status_code == 200
    assert filename_search.json()["total"] == 2
    corrupt = api_client.post("/api/predict", files={
        "file": ("broken.jpg", b"not an image", "image/jpeg")})
    assert corrupt.status_code == 422
    unsupported = api_client.post("/api/predict", files={
        "file": ("unsupported.gif", b"GIF89a", "image/gif")})
    assert unsupported.status_code == 415

    predicted = body["results"][0]["prediction"]["predicted_class"]
    history = api_client.get("/api/predictions", params={"offset": 0, "limit": 1})
    assert history.status_code == 200 and history.json()["total"] == 2
    assert len(history.json()["items"]) == 1
    filtered = api_client.get("/api/predictions", params={"class_name": predicted, "limit": 10})
    assert filtered.status_code == 200
    assert all(item["predicted_class"] == predicted for item in filtered.json()["items"])
    identifier = body["results"][0]["prediction"]["id"]
    assert api_client.get(f"/api/predictions/{identifier}").json()["id"] == identifier
    assert api_client.get("/api/predictions/999999").status_code == 404

def test_analytics_are_db_derived_and_upload_limit_is_enforced(api_client: TestClient) -> None:
    overview = api_client.get("/api/analytics/overview")
    assert overview.status_code == 200
    body = overview.json()
    assert body["total_predictions"] == 2
    assert sum(body["vehicle_counts"].values()) == 2
    assert sum(body["confidence_distribution"].values()) == 2
    assert 0 <= body["average_confidence"] <= 1
    assert len(body["recent_activity"]) == 2

    trends = api_client.get("/api/analytics/trends", params={"days": 30})
    assert trends.status_code == 200
    assert trends.json()["interval"] == "day"
    assert sum(day["total"] for day in trends.json()["series"]) == 2

    oversized = api_client.post("/api/predict", files={
        "file": ("large.jpg", b"x" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert oversized.status_code == 413

def test_missing_model_is_reported_without_fake_predictions(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'missing-model.sqlite3').as_posix()}",
        selected_model_config=tmp_path / "missing-model.json",
        evaluation_report=EVALUATION_REPORT)
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_available"] is False
        assert health.json()["status"] == "degraded"
        assert client.get("/api/model/info").status_code == 503

def test_prediction_history_survives_application_restart(tmp_path: Path) -> None:
    database = tmp_path / "restart.sqlite3"
    settings = Settings(
        database_url=f"sqlite:///{database.as_posix()}",
        selected_model_config=MODEL_CONFIG,
        evaluation_report=EVALUATION_REPORT,
    )
    path, filename = held_out_image()
    with TestClient(create_app(settings)) as first_app:
        with path.open("rb") as image:
            created = first_app.post(
                "/api/predict", files={"file": (filename, image, "image/jpeg")})
        assert created.status_code == 200, created.text
        prediction_id = created.json()["id"]

    # A fresh app and engine point at the same on-disk SQLite database.
    with TestClient(create_app(settings)) as restarted_app:
        detail = restarted_app.get(f"/api/predictions/{prediction_id}")
        assert detail.status_code == 200
        assert detail.json()["id"] == prediction_id
        assert detail.json()["original_filename"] == filename
        assert len(detail.json()["probabilities"]) == 6
