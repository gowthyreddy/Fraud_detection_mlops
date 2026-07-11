"""Chronological replay of months 3-7 with two-channel label arrival.

Implements the Dal Pozzolo (TNNLS 2017) realistic label mechanism:
  - each simulated day, the top ALERT_RATE of transactions by score are
    "investigated" -> label available same day (investigator feedback)
  - everyone else -> label available LABEL_DELAY_DAYS later (chargeback channel)

BAF has no timestamps, only `month` (0-7); a uniform day-of-month is
synthesized (seeded, reproducible). Output: data/replay_log.parquet with
features + score + day + label_available_day, the single artifact every
later phase (monitors, alarm scoring, retraining policies) reads.

Run: python -m fraud.replay
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from fraud import data

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
LOG_PATH = data.DATA_DIR / "replay_log.parquet"
ALERT_RATE = 0.01  # daily investigation budget: top 1% of scores
LABEL_DELAY_DAYS = 30
DAYS_PER_MONTH = 30
SEED = 0


def assign_days(months: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Global simulated day: month*30 + uniform day-of-month."""
    rng = np.random.default_rng(seed)
    return months * DAYS_PER_MONTH + rng.integers(0, DAYS_PER_MONTH, len(months))


def score_batch(X: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(MODELS_DIR / "model.onnx"))
    probs = sess.run(None, {"input": X.astype(np.float32)})[1]
    return np.array([p[1] for p in probs])


def simulate(df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Add score, day, alert flag, and label availability to the replay frame."""
    out = df.copy()
    out["score"] = scores
    out["day"] = assign_days(out[data.MONTH].to_numpy())
    out["alerted"] = False
    for _, idx in out.groupby("day").groups.items():
        k = max(1, int(np.ceil(len(idx) * ALERT_RATE)))
        top = out.loc[idx, "score"].nlargest(k).index
        out.loc[top, "alerted"] = True
    out["label_available_day"] = np.where(
        out["alerted"], out["day"], out["day"] + LABEL_DELAY_DAYS
    )
    return out


def _check_service_parity(raw: pd.DataFrame, features: list[str], scores, n: int = 100):
    """Score a sample of RAW rows through the real FastAPI code path (which does
    its own encoding); must match the batch scores."""
    import os

    from fastapi.testclient import TestClient

    from fraud import serve

    os.environ["MODEL_DIR"] = str(MODELS_DIR)
    serve._state.clear()
    client = TestClient(serve.app)
    for i, row in raw.sample(n, random_state=SEED).iterrows():
        payload = {
            f: row[f].item() if isinstance(row[f], np.generic) else row[f] for f in features
        }
        p = client.post("/predict", json=payload).json()
        assert abs(p["fraud_probability"] - scores[i]) < 1e-6, f"row {i}: {p} vs {scores[i]}"
    return n


def main() -> None:
    df = data.load()
    mapping = data.load_mapping(MODELS_DIR / "category_mapping.json")
    features = (MODELS_DIR / "features.json").read_text().splitlines()

    replay_raw = data.split(df)["replay"].reset_index(drop=True)
    encoded, _ = data.encode(replay_raw, mapping)
    scores = score_batch(encoded[features].to_numpy(dtype=np.float32))
    n_checked = _check_service_parity(replay_raw, features, scores)

    log = simulate(encoded, scores)
    log["model_version"] = (MODELS_DIR / "VERSION").read_text().strip()
    data.DATA_DIR.mkdir(exist_ok=True)
    log.to_parquet(LOG_PATH, index=False)

    fb = log[log["alerted"]]
    print(f"replayed {len(log):,} txns over days {log['day'].min()}-{log['day'].max()}")
    print(f"service parity checked on {n_checked} rows via FastAPI code path")
    print(f"alerts/day ~{len(fb) / log['day'].nunique():.0f}, "
          f"feedback channel catches {fb[data.TARGET].sum() / log[data.TARGET].sum():.1%} of fraud")
    print(json.dumps({"log": str(LOG_PATH), "rows": len(log)}))


if __name__ == "__main__":
    main()
