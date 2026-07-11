"""FastAPI + ONNX Runtime scoring service. Same app runs under uvicorn and AWS Lambda.

Local:  uvicorn fraud.serve:app
Lambda: handler = Mangum(app), model baked into the image by infra/Dockerfile.

Deliberately free of pandas/mlflow/xgboost — the serving image only needs
numpy + onnxruntime + fastapi + mangum. Model artifacts come from MODEL_DIR
(default ./models), populated by `python -m fraud.pull_model`.
"""

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from mangum import Mangum

app = FastAPI(title="fraud-serve")
_state: dict = {}


def _load():
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    _state["session"] = ort.InferenceSession(str(next(model_dir.glob("*.onnx"))))
    _state["mapping"] = json.loads((model_dir / "category_mapping.json").read_text())
    _state["features"] = (model_dir / "features.json").read_text().splitlines()
    _state["version"] = (model_dir / "VERSION").read_text().strip()


def encode_row(row: dict) -> np.ndarray:
    missing = [f for f in _state["features"] if f not in row]
    if missing:
        raise HTTPException(422, f"missing features: {missing}")
    vals = []
    for f in _state["features"]:
        v = row[f]
        if f in _state["mapping"]:
            cats = _state["mapping"][f]
            v = cats.index(v) if v in cats else -1
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            raise HTTPException(422, f"feature {f!r}: expected number, got {v!r}")
    return np.array([vals], dtype=np.float32)


@app.get("/")
def root():
    return {
        "service": "fraud-serve",
        "endpoints": {"health": "GET /health", "predict": "POST /predict", "docs": "GET /docs"},
        "source": "https://github.com/gowthyreddy/Fraud_detection_mlops",
    }


@app.get("/health")
def health():
    if not _state:
        _load()
    return {"status": "ok", "model_version": _state["version"]}


@app.post("/predict")
def predict(row: dict):
    if not _state:
        _load()
    probs = _state["session"].run(None, {"input": encode_row(row)})[1]
    return {"fraud_probability": float(probs[0][1]), "model_version": _state["version"]}


handler = Mangum(app)
