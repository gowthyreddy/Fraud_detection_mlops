# Fraud MLOps: Monitoring & Automated Retraining on Time-Drifting Data

A fraud-detection model is deployed once, then **five months of transactions are replayed
chronologically** through it to answer a question most MLOps tutorials skip: *when your
labels arrive 30 days late, which monitoring signals can you actually trust, and when
should you retrain?*

**Headline results** (full analysis in [reports/RESULTS.md](reports/RESULTS.md)):

1. **Label-free performance estimation (NannyML CBPE) missed a 3-point AUC decay
   entirely** — its estimate rose 0.88→0.90 while realized AUC fell 0.87→0.845. Concept
   drift breaks its core assumption, exactly as theory predicts, now with receipts.
2. **Feature-drift alarms (PSI) saturated** — 18/18 weeks alerting, precision 0.44 —
   while prediction-drift fired once, precisely on a real drop week.
3. **"Drift-triggered" retraining picked the exact same retrain days as a monthly cron**
   once alarms saturated. Monthly retraining recovered +2.6 AUC pts over a frozen model;
   a delayed-label AUC trigger got 47% of that with 1 retrain instead of 4.

**Stack**: XGBoost → ONNX Runtime (p95 3.1 ms) · FastAPI · AWS Lambda (container) ·
MLflow registry · Evidently · NannyML · GitHub Actions (train → gate → ECR → Lambda,
per-run image tags for rollback)

## How it works

```
months 0-2          months 3-7 (replayed chronologically, day by day)
    │                   │
  train ──► ONNX ──► score via FastAPI/ONNX Runtime (Lambda image)
    │                   │
 MLflow registry        ├─► top 1%/day alerted ──► labels same day (17.3% of fraud)
    │                   └─► everyone else      ──► labels +30 days
    │                   │
    │              weekly monitors: PSI (Evidently) · score drift · CBPE (NannyML)
    │                   │
    └── retrain ◄── policies: none / monthly / drift-triggered / delayed-label-AUC
        (GitHub Actions: train ► AUC gate ► ECR ► Lambda)
```

The label mechanism follows Dal Pozzolo et al. (TNNLS 2017); no component ever sees a
label before its arrival day.

## Quickstart

```
python -m venv .venv            # Python 3.11/3.12 (nannyml requires <3.13)
.venv\Scripts\activate
pip install -U pip && pip install -e . --group dev
pytest -q                       # 15 unit tests, no dataset needed
python -m fraud.train           # downloads BAF (~500MB, public), trains, registers
```

Then the pipeline in order: `pull_model` → `replay` → `monitors` → `evaluate` →
`policies` (see [reports/RESULTS.md](reports/RESULTS.md#reproduce)). Serving:
`uvicorn fraud.serve:app` + `python -m fraud.loadtest`. AWS deploy:
`bash infra/deploy.sh`.

## Data

[Bank Account Fraud (NeurIPS 2022, Feedzai)](https://github.com/feedzai/bank-account-fraud):
1M account-opening applications over 8 months with engineered temporal drift and ~1%
fraud rate. Chosen over IEEE-CIS because drift dynamics are documented and intended for
exactly this kind of temporal evaluation.

## References

- Dal Pozzolo et al., *Credit Card Fraud Detection: A Realistic Modeling and a Novel
  Learning Strategy*, IEEE TNNLS 2017 — two-channel label arrival under verification latency
- Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
  Evaluation*, NeurIPS 2022 — the BAF suite
- *Estimating Model Performance Under Covariate Shift Without Labels* (PAPE),
  arXiv:2401.08348 — the label-free estimation family evaluated here via NannyML CBPE
