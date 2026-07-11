"""Replay simulator logic checks — no model or dataset needed."""

import numpy as np
import pandas as pd

from fraud import replay


def _frame(n=1000, days_spread=True):
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "month": rng.integers(3, 8, n),
            "fraud_bool": rng.integers(0, 2, n),
        }
    )


def test_assign_days_reproducible_and_bounded():
    months = np.array([3, 3, 7])
    d1, d2 = replay.assign_days(months), replay.assign_days(months)
    assert (d1 == d2).all()
    assert (d1 >= months * 30).all() and (d1 < (months + 1) * 30).all()


def test_simulate_alert_budget_and_delay():
    df = _frame()
    scores = np.random.default_rng(2).uniform(size=len(df))
    log = replay.simulate(df, scores)

    for _, day_df in log.groupby("day"):
        k = max(1, int(np.ceil(len(day_df) * replay.ALERT_RATE)))
        assert day_df["alerted"].sum() == k
        # alerted rows are exactly the top-k scores that day
        assert day_df[day_df["alerted"]]["score"].min() >= day_df[~day_df["alerted"]]["score"].max() or k == len(day_df)

    fb = log[log["alerted"]]
    rest = log[~log["alerted"]]
    assert (fb["label_available_day"] == fb["day"]).all()
    assert (rest["label_available_day"] == rest["day"] + replay.LABEL_DELAY_DAYS).all()
