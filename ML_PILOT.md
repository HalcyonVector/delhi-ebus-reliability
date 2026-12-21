# Real-data trace review and model evaluation

The pilot reviewed 400 candidates from the October 15, 2026 DTC GPS archive. It used the original queue and a deterministic 1-in-16 vehicle sample. Every row has a trace-based label, recorded evidence and a reason. Twenty-three cases have individual adjudication notes. [Public Transport Stack data catalogue](https://delhi.transportstack.in/hackathon/)

| Review label | Count |
| --- | ---: |
| Continued service observed | 269 |
| GPS gap with evidence of telemetry loss or same-trip recovery | 47 |
| Terminal layover supported | 2 |
| Cause uncertain | 82 |
| Mechanical failure supported | 0 |
| Early withdrawal supported | 0 |

The trace review found 303 immediate route-code changes. In 206 cases the trace showed continuous tracking and matched movement of at least 300 m within three minutes of the anchor. Seven queued cases cluster around the 21:47 IST telemetry drop, when the sampled fleet count fell from 171 to 2 in a minute and then recovered. The most pronounced stationary candidate stayed fixed near 05:00 and subsequently stopped reporting. That trace leaves parking, frozen telemetry and an in-service failure unresolved.

The original mechanical-failure classifier requires positive labels. It remains gated because this queue contains none. The implemented improvements mark rapid GPS-supported route changes as continuation evidence and censor gaps that overlap a sustained fleet-wide decline. Failure-rate estimates remain unavailable.

## GPS follow-up model

The trained model prioritizes candidates when 15 minutes of subsequent GPS show either no vehicle fixes or a sustained position cluster without validated movement over 300 m. A position cluster describes the recorded fixes. It can reflect a physical hold or a telemetry issue. Positives and negatives come from the later part of each trace. Model inputs use only observations through the anchor, including pre-anchor displacement, dwell, cadence, route changes, and distance to stops and termini. The model excludes ambiguous outcomes and overlapping fleet outages from training and evaluation. Its probabilities and flags are stored separately from failure results.

Of the 400 reviewed cases, 376 were eligible for this target. Model selection compared logistic regression and LightGBM using four grouped folds in the development set. Average precision was 0.510 for logistic regression and 0.654 for LightGBM. The decision threshold of 0.281 maximized development out-of-fold F1. Seventy-four cases from held-out vehicles stayed outside model selection and threshold selection. The second-day test used a fresh October 16 archive extract, with the fitted booster and threshold frozen.

| Evaluation | Cases | Positive | Average precision | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot vehicle holdout | 74 | 13 | 0.759 | 73.3% | 84.6% |
| October 16, all evaluable candidates | 544 | 110 | 0.690 | 64.2% | 70.0% |
| October 16, vehicles unseen in development | 252 | 53 | 0.736 | 63.9% | 73.6% |
| Five-minute off-stop dwell rule, October 16 unseen vehicles | 252 | 53 | 0.284 | 64.3% | 17.0% |

On the October 16 unseen-vehicle subset, the model flagged 61 cases and found 39 of 53 positives. The dwell rule flagged 14 cases and found 9. The vehicle-bootstrap 95% interval for the model's average precision was 0.597–0.848. Of the 53 positives, 46 had no fixes and 7 had a recorded hold. The pilot and external tests measure retrospective candidate triage. Prospective streaming performance and physical breakdown accuracy require independent validation.

## Reproduce

```powershell
ebus --output artifacts/october-pilot review-traces artifacts/october-pilot/review --overrides inputs/pilot_review_overrides.csv
ebus train-followup artifacts/october-pilot/review/reviewed.csv --destination artifacts/october-pilot/followup
ebus --output artifacts/october-validation evaluate-followup --model artifacts/october-pilot/followup --day 2026-10-16 --destination artifacts/october-validation/followup-evaluation
ebus --output artifacts/october-pilot score-followup --model artifacts/october-pilot/followup
```

Reproducing the exact pilot requires the local review files and `inputs/pilot_review_overrides.csv`. Omit `--overrides` when generating a fresh trace review and record adjudication before training. The review and both evaluation sets are local because the internal files retain actual bus registration IDs and GPS. The FastAPI endpoint `GET /events/{event_id}/followup` returns a release-scoped review priority where one was computed.

The realtime collector is `ebus collect --feed chartr` or `ebus collect --feed otd`, with a provider credential in `.env`. It polls every 30 seconds and records feed health and Parquet-ready samples. The historical importer range-downloads individual public days using `ebus fetch-stack-day`. The pilot used the public archive, so realtime capture and score transfer to those feeds remain unverified.
