from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict() -> None:
    resp = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_bad_input() -> None:
    resp = client.post("/predict", json={"features": "not-a-list"})
    assert resp.status_code == 422
