"""Pull the latest registered fraud-xgb version from MLflow into models/.

Run before building the serving image: python -m fraud.pull_model
Writes model.onnx, category_mapping.json, features.json, VERSION.
"""

import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from fraud.train import MODEL_NAME

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def main() -> None:
    client = MlflowClient()
    latest = max(
        client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)
    )
    MODELS_DIR.mkdir(exist_ok=True)

    model_dir = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{latest.version}"))
    shutil.copy(next(model_dir.rglob("*.onnx")), MODELS_DIR / "model.onnx")
    mlflow.artifacts.download_artifacts(
        run_id=latest.run_id, artifact_path="preprocessing", dst_path=str(MODELS_DIR)
    )
    for f in (MODELS_DIR / "preprocessing").iterdir():
        shutil.copy(f, MODELS_DIR / f.name)
    shutil.rmtree(MODELS_DIR / "preprocessing")
    (MODELS_DIR / "VERSION").write_text(str(latest.version))
    print(f"pulled {MODEL_NAME} v{latest.version} -> {MODELS_DIR}")


if __name__ == "__main__":
    main()
