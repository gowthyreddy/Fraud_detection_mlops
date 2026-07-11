"""Three-layer monitoring over the replay log, weekly windows.

Layer 1 - feature drift:    per-feature PSI vs training reference (Evidently)
Layer 2 - prediction drift: PSI on the score distribution (same report)
Layer 3 - estimated AUC:    NannyML CBPE, label-free (calibrates on reference)

Raw PSI values and estimated AUC are stored per window so Phase 5 can score
alert quality and re-derive alerts at any threshold. Default alerts here use
PSI > 0.25 (industry "major shift") and NannyML's own AUC alert band.

Run: python -m fraud.monitors
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud import data, replay

REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
WINDOWS_PATH = REPORTS_DIR / "monitor_windows.parquet"
EPOCH = pd.Timestamp("2020-01-06")  # a Monday: simulated day 0 -> clean calendar weeks
PSI_ALERT = 0.25
REF_SAMPLE = 100_000


def to_week(days: pd.Series) -> pd.Series:
    ts = EPOCH + pd.to_timedelta(days, "D")
    return ts.dt.to_period("W").dt.start_time


def reference(features: list[str]) -> pd.DataFrame:
    """Training-months sample, encoded with the served mapping, with scores."""
    df = data.load()
    mapping = data.load_mapping(replay.MODELS_DIR / "category_mapping.json")
    encoded, _ = data.encode(df, mapping)
    ref = (
        encoded[encoded[data.MONTH].isin(data.TRAIN_MONTHS)]
        .sample(REF_SAMPLE, random_state=0)
        .reset_index(drop=True)
    )
    ref["score"] = replay.score_batch(ref[features].to_numpy(np.float32))
    ref["day"] = replay.assign_days(ref[data.MONTH].to_numpy())
    return ref


def psi_per_window(ref: pd.DataFrame, log: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Evidently PSI for every feature + the score column, one row per week."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    cols = features + ["score"]
    rows = []
    for week, cur in log.groupby("week"):
        result = Report([DataDriftPreset(method="psi")]).run(
            current_data=cur[cols], reference_data=ref[cols]
        )
        psi = {
            m["config"]["column"]: m["value"]
            for m in result.dict()["metrics"]
            if m["config"]["type"].endswith("ValueDrift")
        }
        feature_psi = {c: v for c, v in psi.items() if c != "score"}
        rows.append(
            {
                "week": week,
                "n": len(cur),
                "max_feature_psi": max(feature_psi.values()),
                "n_features_drifted": sum(v > PSI_ALERT for v in feature_psi.values()),
                "score_psi": psi["score"],
                "feature_alert": any(v > PSI_ALERT for v in feature_psi.values()),
                "score_alert": psi["score"] > PSI_ALERT,
                "psi_json": json.dumps(psi),
            }
        )
    return pd.DataFrame(rows)


def estimated_auc(log: pd.DataFrame) -> pd.DataFrame:
    """NannyML CBPE estimated ROC-AUC per calendar week, no labels used.

    Reference = month 3 (out-of-sample for the model, and its delayed labels
    have all arrived before monitoring of month 4+ begins - timeline-honest).
    Fitting on training months would calibrate on in-sample scores and
    inflate the estimate, which NannyML explicitly warns against.
    """
    import nannyml as nml

    def prep(df):
        return df.assign(
            ts=EPOCH + pd.to_timedelta(df["day"], "D"),
            pred=(df["score"] > 0.5).astype(int),
        )

    cbpe = nml.CBPE(
        y_pred_proba="score",
        y_pred="pred",
        y_true=data.TARGET,
        problem_type="classification_binary",
        metrics=["roc_auc"],
        timestamp_column_name="ts",
        chunk_period="W",
    )
    cbpe.fit(prep(log[log[data.MONTH] == 3]))
    res = cbpe.estimate(prep(log[log[data.MONTH] >= 4])).to_df()
    res = res[res[("chunk", "period")] == "analysis"]  # drop echoed reference chunks
    est = pd.DataFrame(
        {
            "week": to_week(
                (pd.to_datetime(res[("chunk", "start_date")]) - EPOCH).dt.days
            ),
            "estimated_auc": res[("roc_auc", "value")],
            "est_auc_lower_threshold": res[("roc_auc", "lower_threshold")],
            "est_auc_alert": res[("roc_auc", "alert")],
        }
    )
    # partial chunks at range edges can share a calendar week -> collapse
    return est.groupby("week", as_index=False).agg(
        estimated_auc=("estimated_auc", "mean"),
        est_auc_lower_threshold=("est_auc_lower_threshold", "first"),
        est_auc_alert=("est_auc_alert", "any"),
    )


def main() -> None:
    features = (replay.MODELS_DIR / "features.json").read_text().splitlines()
    log = pd.read_parquet(replay.LOG_PATH)
    log["week"] = to_week(log["day"])

    ref = reference(features)
    drift = psi_per_window(ref, log, features)
    est = estimated_auc(log)
    windows = drift.merge(est, on="week", how="left").sort_values("week")

    REPORTS_DIR.mkdir(exist_ok=True)
    windows.to_parquet(WINDOWS_PATH, index=False)

    show = windows[
        ["week", "max_feature_psi", "n_features_drifted", "score_psi", "estimated_auc",
         "feature_alert", "score_alert", "est_auc_alert"]
    ]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n{len(windows)} weekly windows -> {WINDOWS_PATH}")
    for kind in ("feature_alert", "score_alert", "est_auc_alert"):
        print(f"{kind}: {int(windows[kind].fillna(False).sum())} alert weeks")


if __name__ == "__main__":
    main()
