"""Serving checks against a tiny ONNX model built in-test."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from fraud import serve, train


@pytest.fixture()
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    model = XGBClassifier(n_estimators=10, max_depth=2, tree_method="hist")
    model.fit(X, y)
    (tmp_path / "model.onnx").write_bytes(train.to_onnx(model, 3))
    (tmp_path / "category_mapping.json").write_text(json.dumps({"os": ["linux", "windows"]}))
    (tmp_path / "features.json").write_text("amount\nage\nos")
    (tmp_path / "VERSION").write_text("1")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    serve._state.clear()
    return TestClient(serve.app)


def test_predict(client):
    r = client.post("/predict", json={"amount": 1.5, "age": 0.2, "os": "windows"})
    assert r.status_code == 200
    assert 0.0 <= r.json()["fraud_probability"] <= 1.0
    # unseen category must not 500
    assert client.post("/predict", json={"amount": 1.5, "age": 0.2, "os": "beos"}).status_code == 200


def test_missing_feature_is_422(client):
    r = client.post("/predict", json={"amount": 1.5})
    assert r.status_code == 422
    assert "os" in r.json()["detail"]


def test_non_numeric_is_422(client):
    assert client.post("/predict", json={"amount": "lots", "age": 0.2, "os": "linux"}).status_code == 422


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] == "1"
