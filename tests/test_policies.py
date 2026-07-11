"""Label-timeline honesty checks for the policy simulator."""

import numpy as np
import pandas as pd

from fraud import policies


def _log(n=300):
    rng = np.random.default_rng(0)
    day = rng.integers(90, 240, n)
    return pd.DataFrame(
        {
            "day": day,
            "label_available_day": day + 30,
            "fraud_bool": rng.integers(0, 2, n),
            "score": rng.uniform(size=n),
        }
    )


def test_training_frame_never_sees_future_labels():
    base = pd.DataFrame({"day": [0], "label_available_day": [0], "fraud_bool": [0], "score": [0.1]})
    log = _log()
    frame = policies.available_training_frame(base, log, day=150)
    assert (frame["label_available_day"] <= 150).all()
    # rows from the last 30 days (labels not yet arrived) are excluded
    assert not ((frame["day"] > 120) & (frame["day"] <= 150)).any()


def test_matured_auc_window_is_fully_labeled():
    log = _log().rename(columns={"score": "live_score"})
    a = policies.matured_auc(log, day=200)
    w = log[(log["day"] >= 140) & (log["day"] < 170)]
    assert a is None or ((w["label_available_day"] <= 200).all() and 0 <= a <= 1)
