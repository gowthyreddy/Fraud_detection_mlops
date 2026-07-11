# Fraud MLOps: Monitoring & Automated Retraining on Time-Drifting Data

Production-style fraud detection with a twist: the model is deployed once, then 5 months of
transactions are replayed chronologically through it to study **monitoring under verification
latency** — comparing feature-drift alerts (PSI/KS) against label-free performance estimation
(CBPE/PAPE), scored against realized AUC once delayed labels arrive.

**Stack**: XGBoost → ONNX Runtime · FastAPI · Evidently · NannyML · MLflow · GitHub Actions · AWS Lambda + SageMaker

## Data

[Bank Account Fraud (NeurIPS 2022)](https://github.com/feedzai/bank-account-fraud) — 1M rows,
8 months, engineered temporal drift, ~1% fraud rate. Train on months 0–2, replay months 3–7.

## Quickstart

```
python -m venv .venv && .venv\Scripts\activate
pip install -e . --group dev
pytest -q                  # unit tests, no data needed
python -m fraud.train      # downloads BAF (~200MB), trains, exports ONNX, logs to MLflow
mlflow ui                  # inspect runs & registry
```

## References

- Dal Pozzolo et al., *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning
  Strategy*, IEEE TNNLS 2017 — two-channel label arrival (investigator feedback + delayed labels)
- Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
  Evaluation*, NeurIPS 2022 — the BAF dataset suite
- *Estimating Model Performance Under Covariate Shift Without Labels* (PAPE), arXiv:2401.08348
