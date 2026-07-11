"""BAF dataset: download, categorical encoding, chronological split.

Bank Account Fraud (NeurIPS 2022): 1M rows, `month` 0-7, target `fraud_bool`.
Train on months 0-2; months 3-7 are "the future" used for replay/monitoring.
"""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CSV_PATH = DATA_DIR / "Base.csv"
TARGET = "fraud_bool"
MONTH = "month"
TRAIN_MONTHS = (0, 1, 2)


def download() -> Path:
    """Download BAF from Kaggle (public, no auth needed) and copy Base.csv into data/."""
    import kagglehub

    src = Path(kagglehub.dataset_download("sgpjesus/bank-account-fraud-dataset-neurips-2022"))
    DATA_DIR.mkdir(exist_ok=True)
    CSV_PATH.write_bytes((src / "Base.csv").read_bytes())
    return CSV_PATH


def load(path: Path = CSV_PATH) -> pd.DataFrame:
    if not path.exists():
        download()
    return pd.read_csv(path)


def encode(df: pd.DataFrame, mapping: dict[str, list[str]] | None = None):
    """Ordinal-encode object columns (ONNX-safe: model sees only floats).

    Returns (encoded_df, mapping). Pass a saved mapping at inference time so
    codes are stable; unseen categories become -1.
    """
    df = df.copy()
    if mapping is None:
        mapping = {c: sorted(df[c].dropna().unique()) for c in df.select_dtypes("object")}
    for col, cats in mapping.items():
        df[col] = pd.Categorical(df[col], categories=cats).codes
    return df, mapping


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological split: never train on the future."""
    return {
        "train": df[df[MONTH].isin(TRAIN_MONTHS)],
        "eval": df[df[MONTH] == TRAIN_MONTHS[-1] + 1],  # first unseen month
        "replay": df[df[MONTH] > TRAIN_MONTHS[-1]],
    }


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (TARGET, MONTH)]


def save_mapping(mapping: dict, path: Path) -> None:
    path.write_text(json.dumps(mapping, indent=2))


def load_mapping(path: Path) -> dict:
    return json.loads(path.read_text())
