"""Phase 6a: retraining policy comparison over the replay, label-timeline-honest.

Policies (decisions every 7 days from day 120, i.e. month 4 on):
  none          - keep the month 0-2 model (== CBPE-triggered: it never alerted)
  monthly       - retrain every 30 days
  psi_triggered - retrain when the weekly feature-PSI alert fired (30d cooldown)
  auc_triggered - retrain when AUC over rows with ALL labels arrived (day in
                  [D-60, D-30)) falls below baseline - 2pts (30d cooldown)

Retraining at day D uses only labels available by D: train months 0-2 plus
replay rows with label_available_day <= D (same-day investigator feedback +
matured 30-day labels). New model scores only future rows. No leakage.

Run: python -m fraud.policies
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud import data, monitors, replay, train

POLICY_CSV = monitors.REPORTS_DIR / "retraining_policies.csv"
POLICY_PLOT = monitors.REPORTS_DIR / "retraining_policies.png"
START_DAY = 120  # month 4: monitoring/decision period
COOLDOWN = 30
AUC_THRESHOLD_DROP = 0.02


def available_training_frame(base: pd.DataFrame, log: pd.DataFrame, day: int) -> pd.DataFrame:
    return pd.concat([base, log[log["label_available_day"] <= day]], ignore_index=True)


def matured_auc(scored: pd.DataFrame, day: int) -> float | None:
    """AUC over the window whose delayed labels have fully arrived by `day`."""
    w = scored[(scored["day"] >= day - 60) & (scored["day"] < day - COOLDOWN)]
    if w.empty or w[data.TARGET].nunique() < 2:
        return None
    return roc_auc_score(w[data.TARGET], w["live_score"])


def run_policy(name, trigger, base, log, features, baseline):
    """Walk decision days; retrain when trigger says so; return live scores."""
    scored = log.copy()
    scored["live_score"] = scored["score"]  # baseline model's scores
    retrain_days, last = [], -(10**9)
    for day in range(START_DAY, int(log["day"].max()), 7):
        if day - last < COOLDOWN:
            continue
        if trigger(scored, day, baseline):
            frame = available_training_frame(base, scored, day)
            model = train.train_model(
                frame[features].to_numpy(np.float32), frame[data.TARGET].to_numpy()
            )
            future = scored["day"] > day
            scored.loc[future, "live_score"] = model.predict_proba(
                scored.loc[future, features].to_numpy(np.float32)
            )[:, 1]
            retrain_days.append(day)
            last = day
    return scored, retrain_days


def make_triggers(psi_alert_days: set):
    return {
        "none": lambda s, d, b: False,
        "monthly": lambda s, d, b: True,  # cooldown turns "always" into every 30d
        "psi_triggered": lambda s, d, b: any(d - 7 <= a < d for a in psi_alert_days) or d in psi_alert_days,
        "auc_triggered": lambda s, d, b: (a := matured_auc(s, d)) is not None
        and a < b - AUC_THRESHOLD_DROP,
    }


def main() -> None:
    features = (replay.MODELS_DIR / "features.json").read_text().splitlines()
    log = pd.read_parquet(replay.LOG_PATH)
    log["week"] = monitors.to_week(log["day"])

    df = data.load()
    mapping = data.load_mapping(replay.MODELS_DIR / "category_mapping.json")
    encoded, _ = data.encode(df, mapping)
    base = encoded[encoded[data.MONTH].isin(data.TRAIN_MONTHS)]

    windows = pd.read_parquet(monitors.WINDOWS_PATH)
    psi_days = {
        int((pd.Timestamp(w) - monitors.EPOCH).days)
        for w in windows.loc[windows["feature_alert"].astype(bool), "week"]
    }
    first_weeks = sorted(log["week"].unique())[:4]
    baseline = roc_auc_score(
        log[log["week"].isin(first_weeks)][data.TARGET],
        log[log["week"].isin(first_weeks)]["score"],
    )

    results, weekly = [], {}
    for name, trig in make_triggers(psi_days).items():
        scored, retrains = run_policy(name, trig, base, log, features, baseline)
        ev = scored[scored["day"] >= START_DAY]
        wk = ev.groupby("week").apply(
            lambda g: roc_auc_score(g[data.TARGET], g["live_score"]), include_groups=False
        )
        weekly[name] = wk
        results.append(
            {"policy": name, "retrains": len(retrains), "retrain_days": retrains,
             "mean_auc": ev.pipe(lambda g: roc_auc_score(g[data.TARGET], g["live_score"])),
             "worst_week_auc": wk.min(),
             "drop_weeks": int((wk < baseline - AUC_THRESHOLD_DROP).sum())}
        )
        print(f"{name}: {len(retrains)} retrains {retrains}, mean AUC {results[-1]['mean_auc']:.4f}")

    res = pd.DataFrame(results)
    monitors.REPORTS_DIR.mkdir(exist_ok=True)
    res.to_csv(POLICY_CSV, index=False)
    pd.DataFrame(weekly).to_parquet(monitors.REPORTS_DIR / "policy_weekly_auc.parquet")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"none": ("#888", ":", 3.0), "monthly": ("tab:orange", "-", 3.0),
              "psi_triggered": ("tab:green", "--", 1.6), "auc_triggered": ("tab:red", "-", 1.2)}
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, wk in weekly.items():
        c, ls, lw = styles[name]
        ax.plot(wk.index, wk.values, ls, color=c, lw=lw, label=name)
    ax.axhline(baseline - AUC_THRESHOLD_DROP, color="red", lw=1, ls=":", label="drop threshold")
    ax.set_ylabel("weekly ROC-AUC (months 4-7)")
    ax.set_title("Retraining policies under 30-day verification latency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(POLICY_PLOT, dpi=150)

    print(f"\nbaseline {baseline:.4f}")
    print(res.drop(columns="retrain_days").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"saved {POLICY_CSV} and {POLICY_PLOT}")


if __name__ == "__main__":
    main()
