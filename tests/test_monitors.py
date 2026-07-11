"""Monitor logic checks on synthetic data — no dataset or trained model needed."""

import numpy as np
import pandas as pd

from fraud import monitors


def test_to_week_is_weekly_and_monotone():
    weeks = monitors.to_week(pd.Series([90, 96, 97, 120]))
    assert weeks.is_monotonic_increasing
    assert (weeks.diff().dropna() % pd.Timedelta("7D") == pd.Timedelta(0)).all()


def test_psi_detects_injected_shift():
    rng = np.random.default_rng(0)
    n = 2000
    ref = pd.DataFrame({"x": rng.normal(0, 1, n), "score": rng.uniform(0, 1, n)})
    stable = pd.DataFrame({"x": rng.normal(0, 1, n), "score": rng.uniform(0, 1, n)})
    shifted = pd.DataFrame({"x": rng.normal(3, 1, n), "score": rng.uniform(0, 1, n)})
    log = pd.concat(
        [stable.assign(week=pd.Timestamp("2020-01-06")),
         shifted.assign(week=pd.Timestamp("2020-01-13"))]
    )

    out = monitors.psi_per_window(ref, log, ["x"]).sort_values("week")
    assert not out.iloc[0]["feature_alert"]
    assert out.iloc[1]["feature_alert"]
    assert out.iloc[1]["max_feature_psi"] > monitors.PSI_ALERT
