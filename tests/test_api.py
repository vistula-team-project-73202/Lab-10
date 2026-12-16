import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.monitoring as monitoring
from app.main import app


@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    """Send logs to a temp file so tests don't pollute logs/requests.jsonl."""
    monkeypatch.setattr(monitoring, "LOG_FILE", tmp_path / "requests.jsonl")


@pytest.fixture
def client():
    # The 'with' block runs the startup code, so the model gets loaded
    with TestClient(app) as c:
        yield c


def good_image():
    data = np.load("model/fixed_test_1000.npz")
    return data["X"][0].reshape(28, 28).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_predict_valid(client):
    r = client.post("/predict", json={"image": good_image()})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["prediction"] <= 9
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4


def test_predict_wrong_shape_returns_400(client):
    r = client.post("/predict", json={"image": [[1, 2], [3, 4]]})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_predict_out_of_range_returns_400(client):
    img = np.full((28, 28), 255).tolist()
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_predict_missing_field_returns_400(client):
    r = client.post("/predict", json={"wrong_key": 1})
    assert r.status_code == 400


def test_predict_writes_log_line(client):
    client.post("/predict", json={"image": good_image()})
    lines = monitoring.LOG_FILE.read_text().strip().splitlines()
    assert len(lines) == 1