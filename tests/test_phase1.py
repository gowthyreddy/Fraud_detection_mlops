"""Smallest checks that fail if Phase 1 logic breaks. No dataset download needed."""

import json

import numpy as np
import pandas as pd

from fraud import data, train


def _fake_df(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "amount": rng.normal(100, 30, n),
            "device_os": rng.choice(["windows", "linux", "mac"], n),
            "month": rng.integers(0, 8, n),
            "fraud_bool": rng.integers(0, 2, n),
        }
    )


def test_encode_stable_and_handles_unseen():
    df, mapping = data.encode(_fake_df())
    assert df["device_os"].dtype.kind in "iu"
    df2, _ = data.encode(pd.DataFrame({"device_os": ["mac", "beos"]}), mapping)
    assert df2["device_os"].tolist() == [mapping["device_os"].index("mac"), -1]


def test_split_is_chronological():
    splits = data.split(_fake_df())
    assert splits["train"]["month"].max() == 2
    assert (splits["eval"]["month"] == 3).all()
    assert splits["replay"]["month"].min() == 3


def test_onnx_parity_on_tiny_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.5, size=500) > 0).astype(int)
    model = train.XGBClassifier(n_estimators=20, max_depth=3, tree_method="hist")
    model.fit(X, y)
    onnx_bytes = train.to_onnx(model, 4)
    diff = train.assert_parity(model, onnx_bytes, X)
    assert diff < train.PARITY_TOL
    json.dumps({"onnx_parity_maxdiff": diff})  # must survive the gate's metrics write
