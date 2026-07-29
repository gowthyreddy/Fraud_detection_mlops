"""Train XGBoost on months 0-2, export to ONNX with parity check, log to MLflow.

Run: python -m fraud.train
"""

import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
from onnxmltools.convert import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from fraud import data

MODEL_NAME = "fraud-xgb"
PARITY_TOL = 1e-4  # float32 ONNX vs float64 xgboost
CHALLENGER_PATH = Path(__file__).resolve().parents[2] / "challenger.json"


def train_model(X, y) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        scale_pos_weight=(y == 0).sum() / (y == 1).sum(),  # ~1% fraud rate
        n_jobs=-1,
        eval_metric="auc",
    )
    model.fit(X, y)
    return model


def to_onnx(model: XGBClassifier, n_features: int) -> bytes:
    onnx_model = convert_xgboost(
        model, initial_types=[("input", FloatTensorType([None, n_features]))]
    )
    return onnx_model.SerializeToString()


def onnx_predict(onnx_bytes: bytes, X: np.ndarray) -> np.ndarray:
    """Fraud probability from the ONNX model."""
    sess = ort.InferenceSession(onnx_bytes)
    probs = sess.run(None, {"input": X.astype(np.float32)})[1]
    return np.array([p[1] for p in probs])


def assert_parity(model: XGBClassifier, onnx_bytes: bytes, X: np.ndarray) -> float:
    diff = float(np.abs(model.predict_proba(X)[:, 1] - onnx_predict(onnx_bytes, X)).max())
    assert diff < PARITY_TOL, f"ONNX parity failed: max diff {diff:.2e}"
    return diff


def main() -> None:
    df = data.load()
    df, mapping = data.encode(df)
    splits = data.split(df)
    features = data.feature_columns(df)

    X_train = splits["train"][features].to_numpy(dtype=np.float32)
    y_train = splits["train"][data.TARGET].to_numpy()
    X_eval = splits["eval"][features].to_numpy(dtype=np.float32)
    y_eval = splits["eval"][data.TARGET].to_numpy()

    mlflow.set_experiment("fraud-baseline")
    with mlflow.start_run():
        model = train_model(X_train, y_train)
        onnx_bytes = to_onnx(model, len(features))
        parity = assert_parity(model, onnx_bytes, X_eval[:1000])

        auc_train = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        auc_eval = roc_auc_score(y_eval, onnx_predict(onnx_bytes, X_eval))
        mlflow.log_params({"n_estimators": 300, "max_depth": 6, "train_months": "0-2"})
        mlflow.log_metrics(
            {"auc_train": auc_train, "auc_eval_month3": auc_eval, "onnx_parity_maxdiff": parity}
        )

        mlflow.onnx.log_model(
            onnx.load_model_from_string(onnx_bytes),
            name="model",
            registered_model_name=MODEL_NAME,
        )
        with tempfile.TemporaryDirectory() as tmp:
            data.save_mapping(mapping, Path(tmp) / "category_mapping.json")
            (Path(tmp) / "features.json").write_text("\n".join(features))
            mlflow.log_artifacts(tmp, artifact_path="preprocessing")

        CHALLENGER_PATH.write_text(
            json.dumps(
                {"auc_eval_month3": float(auc_eval), "onnx_parity_maxdiff": parity}, indent=2
            )
        )
        print(f"train AUC {auc_train:.4f} | month-3 AUC (via ONNX) {auc_eval:.4f}")
        print(f"ONNX parity max diff {parity:.2e} | registered as {MODEL_NAME}")


if __name__ == "__main__":
    main()
