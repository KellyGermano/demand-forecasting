import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/static/script.js" in response.text


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "app_name" in data
    assert "version" in data
    assert "model_available" in data


def test_forecast_without_model(tmp_path, monkeypatch):
    from app.core.settings import settings

    monkeypatch.setattr(settings, "registry_path", str(tmp_path / "registry.json"))
    response = client.get("/api/v1/forecast?horizon=7")
    assert response.status_code == 503


@pytest.mark.parametrize("query,horizon", [("", 7), ("?horizon=3", 3)])
def test_forecast_with_bundled_model(query, horizon):
    response = client.get(f"/api/v1/forecast{query}")
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["horizon"] == horizon
    assert len(data["predictions"]) == horizon
    assert all(isinstance(value, (int, float)) for value in data["predictions"])
    assert data["model_id"] == client.get("/api/v1/models/current").json()["model_id"]
    assert "mae" in data["metrics"]


def test_forecast_with_invalid_horizon():
    response = client.get("/api/v1/forecast?horizon=0")
    assert response.status_code == 422

    response = client.get("/api/v1/forecast?horizon=1000")
    assert response.status_code == 422


def test_train_model_endpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    response = client.post(
        "/api/v1/models/train",
        json={"test_size": 0.2, "n_estimators": 10, "max_depth": 10, "random_state": 42},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "success"
    assert "mae" in data["metrics"]
    assert "mape" in data["metrics"]
    current = client.get("/api/v1/models/current")
    assert current.status_code == 200
    assert current.json()["model_id"] == data["model_id"]
    assert client.get("/api/v1/forecast").status_code == 200


def test_get_metrics():
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200, response.text
    assert {"metrics", "model_id", "model_type"} <= response.json().keys()


def test_openapi_docs():
    response = client.get("/docs")
    assert response.status_code == 200

    response = client.get("/redoc")
    assert response.status_code == 200

    response = client.get("/openapi.json")
    assert response.status_code == 200
    data = response.json()
    assert "openapi" in data
    assert "info" in data
    assert "paths" in data


def test_not_found_endpoint():
    response = client.get("/api/v1/nonexistent")
    assert response.status_code == 404
