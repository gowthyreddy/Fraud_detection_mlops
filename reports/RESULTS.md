# Results: Monitoring & Retraining Under Verification Latency

**Setup.** XGBoost fraud model (exported to ONNX, served via FastAPI/ONNX Runtime on AWS
Lambda) trained on months 0–2 of the [Bank Account Fraud suite (NeurIPS 2022)](https://github.com/feedzai/bank-account-fraud),
then **602,961 transactions from months 3–7 replayed chronologically** through the scorer.
Labels arrive through two channels, following Dal Pozzolo et al. (TNNLS 2017): the top 1%
of scores each day (~41 alerts) are "investigated" and labeled same-day — catching 17.3%
of fraud — while the remaining 99% of transactions are labeled **30 days later**. All
monitoring and retraining decisions respect this timeline; nothing sees a label before it
would have arrived.

| | |
|---|---|
| Baseline model | train AUC 0.9868, first-unseen-month AUC 0.8848 (ONNX parity 3.6e-07) |
| Serving latency (local, 500 real rows) | p50 2.2 ms · p95 3.1 ms · p99 3.9 ms |
| Replay | 602,961 txns, 150 simulated days, 23 weekly windows |
| Realized AUC over replay | 0.873 (month 3) → ~0.845 (month 7), 8 drop weeks (>2 pts below baseline) |

## Finding 1 — Label-free performance estimation misses concept drift entirely

NannyML CBPE (calibrated on out-of-sample month 3) was given months 4–7 with no labels.
Its estimate **rose** from 0.88 to 0.90 while realized AUC **fell** from 0.87 to 0.845
(MAE 0.029, directionally wrong, 0 alerts, 0 of 8 drop weeks caught).

![monitoring timeline](monitoring_timeline.png)

This is the method's documented assumption surfacing empirically: CBPE trusts the model's
calibrated probabilities, so it tracks covariate shift but is structurally blind to
concept drift — P(y|x) changing — which is exactly what BAF's engineered dynamics produce.
The model became *more confident* as it became *more wrong*. Estimated-performance
monitoring cannot replace delayed-label reconciliation in adversarial domains.

## Finding 2 — Feature-drift alarms saturate and carry almost no signal

PSI on BAF's velocity features exceeded 4.0 in the **first replay week** and climbed to
6.5; the feature-drift monitor alerted in 18/18 scored weeks (precision 0.44, recall 1.0
— trivially, since it never turns off). Prediction-distribution drift was the only
discriminating real-time signal: 1 alert, on a genuine drop week (precision 1.0,
recall 0.125).

| monitor | alert weeks | precision | recall |
|---|---|---|---|
| feature PSI (>0.25) | 18/18 | 0.44 | 1.00 |
| score PSI (>0.25) | 1 | 1.00 | 0.125 |
| CBPE estimated-AUC | 0 | — | 0.00 |

## Finding 3 — Under continuous drift, "drift-triggered" retraining degenerates to a cron job

Four retraining policies replayed with decisions every 7 days (30-day cooldown), training
only on labels available at decision time:

| policy | retrains | mean AUC (months 4–7) | drop weeks |
|---|---|---|---|
| none (≡ CBPE-triggered: it never fired) | 0 | 0.8499 | 10 |
| monthly scheduled | 4 | **0.8761** | 1 |
| PSI drift-triggered | 4 | 0.8761 | 1 |
| delayed-label AUC-triggered | 1 | 0.8622 | 6 |

![retraining policies](retraining_policies.png)

Monthly retraining recovered **+2.6 AUC points** over the frozen model. PSI-triggered
retraining chose the **exact same four retrain days** as the schedule — when alarms are
always on, the cooldown sets the cadence, not the monitor. The delayed-label trigger
recovered 47% of the achievable gain with 25% of the retrains, its reaction time bounded
by the 30-day label latency. The honest conclusion: in this regime the choice is between
retraining cost and reaction latency; drift alarms contributed nothing beyond a calendar.

Retraining is automated end-to-end: GitHub Actions (`retrain.yml`) trains on a fresh
runner, gates on eval AUC > 0.85 and ONNX parity, pushes a per-run-tagged image to ECR,
and updates the Lambda — verified live (run `run-1`, ~4 minutes). Rollback = repointing
the function at the previous tag.

## Limitations

- BAF is a **synthetic** (privacy-preserving, GAN-generated) suite; drift is engineered,
  not adversarial. Day-of-month is synthesized uniformly (BAF only provides `month`).
- Single seed, single train/serve split; weekly windows chosen for label efficiency, not tuned.
- CBPE's reference is month 3; a poorly chosen reference period would change Finding 1's
  magnitudes (not its direction, which is forced by the method's assumptions).
- The alert budget (top 1%/day) and 30-day delay follow literature convention, not a
  fitted operational model.

## Reproduce

```
python -m fraud.train      # phase 1: train, ONNX export + parity, MLflow registry
python -m fraud.pull_model # phase 2: bake registry model into models/
python -m fraud.replay     # phase 3: chronological replay, two-channel labels
python -m fraud.monitors   # phase 4: PSI / score drift / CBPE per week
python -m fraud.evaluate   # phase 5: alarm quality vs realized AUC
python -m fraud.policies   # phase 6: retraining policy comparison
```
