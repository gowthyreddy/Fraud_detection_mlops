# Fraud MLOps: Monitoring & Automated Retraining on Time-Drifting Data

A fraud-detection model is deployed once, then **five months of transactions are replayed
chronologically** through it to answer a question most MLOps tutorials skip: *when your
labels arrive 30 days late, which monitoring signals can you actually trust, and when
should you retrain?*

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

The two-channel label mechanism follows Dal Pozzolo et al. (TNNLS 2017): each simulated
day, the top 1% of scores are "investigated" and labeled immediately (catching 17.3% of
fraud); the other 99% of transactions get their label 30 days later. No monitor or
retraining decision ever sees a label before its arrival day.

## Findings

**1. Label-free performance estimation misses concept drift entirely.** NannyML CBPE
(calibrated out-of-sample on month 3, no labels afterward) estimated AUC *rising*
0.88→0.90 while realized AUC *fell* 0.87→0.845 — zero alerts across 8 real drop weeks.
CBPE trusts the model's calibrated probabilities, so it tracks covariate shift but is
structurally blind to concept drift; the model got more confident as it got more wrong.

![monitoring timeline](reports/monitoring_timeline.png)

**2. Feature-drift alarms saturate and carry almost no signal.**

| monitor | alert weeks | precision | recall |
|---|---|---|---|
| feature PSI (>0.25) | 18/18 | 0.44 | 1.00 |
| score PSI (>0.25) | 1 | 1.00 | 0.125 |
| CBPE estimated-AUC | 0 | — | 0.00 |

BAF's velocity features hit PSI 4–6.5 from week one, so the feature monitor never turns
off; prediction-distribution drift was the only discriminating real-time signal.

**3. Under continuous drift, "drift-triggered" retraining degenerates to a cron job.**
Four policies replayed label-timeline-honestly (decisions every 7 days, 30-day cooldown):

| policy | retrains | mean AUC (months 4–7) | drop weeks |
|---|---|---|---|
| none (≡ CBPE-triggered: never fired) | 0 | 0.8499 | 10 |
| monthly scheduled | 4 | **0.8761** | 1 |
| PSI drift-triggered | 4 | 0.8761 | 1 |
| delayed-label AUC-triggered | 1 | 0.8622 | 6 |

PSI-triggered retraining picked the **exact same retrain days** as the monthly schedule —
saturated alarms mean the cooldown sets the cadence, not the monitor. Monthly retraining
recovered +2.6 AUC pts over the frozen model; the delayed-label trigger got 47% of that
with a quarter of the retrains, bounded by the 30-day label latency.

![retraining policies](reports/retraining_policies.png)

Retraining runs unattended: `retrain.yml` trains on a fresh runner, then a
champion/challenger gate deploys the new model **only if it clears an absolute floor and
does not regress against the model currently serving** (scored on the same hold-out
month; the champion's score is tracked in `champion.json` and committed back after a
successful deploy). Passing models go out as a per-run-tagged ECR image; rollback =
repoint the function at the previous tag.

## Quickstart

```
python -m venv .venv            # Python 3.11/3.12 (nannyml requires <3.13)
.venv\Scripts\activate
pip install -U pip && pip install -e . --group dev
pytest -q                       # unit tests, no dataset needed
python -m fraud.train           # phase 1: downloads BAF (~500MB, public), trains, registers
python -m fraud.pull_model      # phase 2: bake registry model into models/
python -m fraud.replay          # phase 3: chronological replay, two-channel labels
python -m fraud.monitors        # phase 4: PSI / score drift / CBPE per week
python -m fraud.evaluate        # phase 5: alarm quality vs realized AUC
python -m fraud.policies        # phase 6: retraining policy comparison
```

Serving: `uvicorn fraud.serve:app` + `python -m fraud.loadtest`. AWS deploy:
`bash infra/deploy.sh`.

## Data

[Bank Account Fraud (NeurIPS 2022, Feedzai)](https://github.com/feedzai/bank-account-fraud):
1M account-opening applications over 8 months with engineered temporal drift and ~1%
fraud rate. Chosen over IEEE-CIS because drift dynamics are documented and intended for
exactly this kind of temporal evaluation. Caveats: BAF is synthetic
(privacy-preserving), day-of-month is synthesized uniformly (BAF provides only `month`),
and the 1%/day alert budget + 30-day delay follow literature convention.

## References

- Dal Pozzolo et al., *Credit Card Fraud Detection: A Realistic Modeling and a Novel
  Learning Strategy*, IEEE TNNLS 2017 — two-channel label arrival under verification latency
- Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
  Evaluation*, NeurIPS 2022 — the BAF suite
- *Estimating Model Performance Under Covariate Shift Without Labels* (PAPE),
  arXiv:2401.08348 — the label-free estimation family evaluated here via NannyML CBPE
