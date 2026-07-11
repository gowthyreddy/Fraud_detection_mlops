"""Measure serving latency: python -m fraud.loadtest [n_requests]

Sends real month-3 rows sequentially, reports p50/p95/p99. Dev-machine only.
"""

import sys
import time

import numpy as np
import requests

from fraud import data

URL = "http://127.0.0.1:8000/predict"


def main(n: int = 500) -> None:
    df = data.load()
    rows = df[df[data.MONTH] == 3].head(n)
    features = data.feature_columns(df)

    latencies = []
    for _, row in rows.iterrows():
        payload = {f: v.item() if isinstance(v, np.generic) else v for f, v in row[features].items()}
        t0 = time.perf_counter()
        r = requests.post(URL, json=payload)
        latencies.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()

    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(f"n={len(latencies)}  p50={p50:.1f}ms  p95={p95:.1f}ms  p99={p99:.1f}ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
