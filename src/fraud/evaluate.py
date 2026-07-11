"""Phase 5: score each monitor's alerts against realized AUC drops.

Realized weekly AUC uses full ground truth (retrospective - in production it
is only knowable ~30 days later; the monitors had to call it in real time).
A "drop week" is realized AUC more than DROP_PTS below the early-replay
baseline. Each monitor (feature PSI, score PSI, CBPE estimated AUC) is scored
as a same-week forecaster of drop weeks: precision / recall / F1. CBPE also
gets an estimation-error report (MAE vs realized).

Run: python -m fraud.evaluate
"""


import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud import data, monitors, replay

BASELINE_WEEKS = 4  # baseline = mean realized AUC of the first N replay weeks
DROP_PTS = 0.02
ALERTS = ["feature_alert", "score_alert", "est_auc_alert"]
QUALITY_PATH = monitors.REPORTS_DIR / "alarm_quality.csv"
PLOT_PATH = monitors.REPORTS_DIR / "monitoring_timeline.png"


def realized_auc_per_week(log: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"week": week, "realized_auc": roc_auc_score(g[data.TARGET], g["score"])}
        for week, g in log.groupby("week")
        if g[data.TARGET].nunique() == 2
    ]
    return pd.DataFrame(rows)


def alarm_quality(windows: pd.DataFrame) -> pd.DataFrame:
    """Same-week precision/recall/F1 of each alert stream vs drop weeks."""
    out = []
    for alert in ALERTS:
        a = windows[alert].astype("boolean").fillna(False).astype(bool)
        d = windows["drop"]
        tp, fp, fn = (a & d).sum(), (a & ~d).sum(), (~a & d).sum()
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        out.append(
            {"monitor": alert, "alert_weeks": int(a.sum()), "drop_weeks": int(d.sum()),
             "tp": int(tp), "precision": precision, "recall": recall, "f1": f1}
        )
    return pd.DataFrame(out)


def plot(windows: pd.DataFrame, baseline: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(windows["week"], windows["realized_auc"], "o-", label="realized AUC (ground truth)")
    ax.plot(windows["week"], windows["estimated_auc"], "s--", label="CBPE estimated AUC (no labels)")
    ax.axhline(baseline - DROP_PTS, color="red", lw=1, ls=":", label=f"drop threshold ({DROP_PTS:.0%} below baseline)")
    ymin = windows["realized_auc"].min() - 0.02
    for i, alert in enumerate(ALERTS):
        weeks = windows.loc[windows[alert].astype("boolean").fillna(False).astype(bool), "week"]
        ax.plot(weeks, [ymin - 0.008 * i] * len(weeks), "|", ms=10,
                label=f"{alert} weeks")
    ax.set_ylabel("weekly ROC-AUC")
    ax.set_title("Monitoring under verification latency: months 3-7 replay")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)


def main() -> None:
    windows = pd.read_parquet(monitors.WINDOWS_PATH)
    log = pd.read_parquet(replay.LOG_PATH)
    log["week"] = monitors.to_week(log["day"])

    windows = windows.merge(realized_auc_per_week(log), on="week", how="left").sort_values("week")
    baseline = windows.head(BASELINE_WEEKS)["realized_auc"].mean()
    windows["drop"] = windows["realized_auc"] < baseline - DROP_PTS

    # fair comparison: score every monitor only on weeks CBPE was live (months 4-7)
    scored = windows[windows["estimated_auc"].notna()]
    quality = alarm_quality(scored)
    cbpe_mae = (scored["estimated_auc"] - scored["realized_auc"]).abs().mean()

    monitors.REPORTS_DIR.mkdir(exist_ok=True)
    quality.to_csv(QUALITY_PATH, index=False)
    plot(windows, baseline)

    print(windows[["week", "realized_auc", "estimated_auc", "drop"] + ALERTS]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nbaseline (first {BASELINE_WEEKS} weeks) = {baseline:.4f}, "
          f"drop = below {baseline - DROP_PTS:.4f}")
    print(quality.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nCBPE estimated-vs-realized AUC MAE: {cbpe_mae:.4f}")
    print(f"saved {QUALITY_PATH} and {PLOT_PATH}")


if __name__ == "__main__":
    main()
