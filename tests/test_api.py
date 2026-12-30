import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

FIXTURE_PATH = Path(__file__).resolve().parent / "test_fixture.json"
TEST_API_KEY = "unit-test-secret-key"


@pytest.fixture(autouse=True)
def set_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", TEST_API_KEY)


def test_health():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert "X-Process-Time-Ms" in resp.headers
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["sklearn_version"] == body["trained_sklearn_version"]


def test_score_requires_api_key():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        resp = client.post("/score", json={"features": fixture["normal_sample"]["features"]})
        assert resp.status_code == 401


def test_score_rejects_invalid_api_key():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        resp = client.post(
            "/score",
            json={"features": fixture["normal_sample"]["features"]},
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 403


def test_score_normal_and_fraud_parity():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        for key in ("normal_sample", "fraud_sample"):
            sample = fixture[key]
            resp = client.post(
                "/score",
                json={"features": sample["features"]},
                headers={"X-API-Key": TEST_API_KEY},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["risk_tier"] == sample["expected_tier"]
            assert abs(body["fraud_probability"] - round(sample["expected_probability"], 4)) <= 0.001


def test_score_rejects_missing_features():
    with TestClient(app) as client:
        resp = client.post(
            "/score",
            json={"features": {"Time": 100.0}},
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert resp.status_code == 422
