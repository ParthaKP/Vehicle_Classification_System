from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["backend_status"] == "ok"
    assert body["database_status"] == "ok"
    assert isinstance(body["model_available"], bool)
