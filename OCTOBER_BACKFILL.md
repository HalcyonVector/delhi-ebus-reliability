# October backfill and breakdown evidence

The October 2026 DTC GPS release now includes six additional calendar days, October 17–20, 28 and 30. The backfill retains the original deterministic 1-in-16 vehicle cohort. The combined release covers eight eligible service days and has **2,985 eligible vehicle-days and 405,839 matched service kilometres**. Three additional service-day fragments created by the 03:00 IST boundary failed the full-day eligibility check. [Transport Stack archive](https://delhi.transportstack.in/hackathon/)

| Service day | Eligible vehicle-days |
| --- | ---: |
| October 15 | 375 |
| October 16 | 371 |
| October 17 | 369 |
| October 18 | 365 |
| October 19 | 375 |
| October 20 | 365 |
| October 28 | 380 |
| October 30 | 385 |

The backfill is in `artifacts/october-backfill`. Its [coverage and findings](artifacts/october-backfill/analysis/FINDINGS.md) reflect the existing vehicle-level fuel gate and keep failure rates pending.

## Independently reported breakdowns

On October 30 at 09:56 IST, Delhi Traffic Police identified a specific DTC bus in a breakdown alert opposite SDA Market on Outer Ring Road. A targeted query of the full October 30 archive found 215 fixes for the bus in the hour around the report, including **128 within 350 m** of the reported site. The closest fix in time came three seconds after the published time. The GPS positions included a continuous recorded hold of about 20 minutes near the site. The bus falls outside the 1-in-16 audit cohort. [Traffic Police alert](https://xitter.cf/dtptraffic/status/2116023892078907638)

The previous event rules produced zero matching candidates in a targeted replay of this bus during the report window. The new tracked-hold signal fired at **09:59:54 IST** while fresh positions were still arriving. It uses GPS displacement and a moving approach, plus a longer dwell threshold near stops. This is a retrospective replay of the incident that motivated the rule. It supplies an incident test case for future work.

A second police alert identified a DTC breakdown on October 28 at DCM Loop. It lacks a bus identifier and remains unlinked. The named October 30 alert corroborates an operational breakdown. The operator's mechanical cause and job or dispatch record are still unavailable. The linkage therefore has zero qualified mechanical training positives. [October 28 alert](https://teapaw.org/dtptraffic/status/2115335522700898485)

The public sources reviewed identify DTC's Breakdown Management System and depot reports. The catalogue, published reports and traffic alerts searched did not provide a vehicle-level operator extract with occurrence times and confirmed causes for this sample. The [DTC records request](DTC_INCIDENT_RECORDS_REQUEST.md) is drafted for October. The importer retains unmatched and ambiguous cases, recognizes the difference between official alerts and operator causes, and builds verified training labels when qualifying records and independent controls are supplied. [Delhi Assembly report](https://delhiassembly.delhi.gov.in/sites/default/files/2026-04/pollutionn.pdf#page=53) · [Delhi RTI portal](https://rtionline.delhi.gov.in/)

## Independent random-window audit

The seeded sample drew 1,200 windows from 105,585 route-tagged, fresh GPS anchors across the six new days. It drew 50 windows per day in each of four time bands. The sampler used data through the anchor. Of the sample, 1,027 windows had enough pre-anchor shape and GPS evidence to support service at the anchor. The evidence, case notes, traces and inclusion probabilities are stored in [the audit directory](artifacts/october-backfill/audit).

| Observed outcome in service-supported windows | Windows |
| --- | ---: |
| Movement verified within 15 minutes | 870 |
| Recorded position hold | 111 |
| Ambiguous follow-up | 44 |
| No further fixes within 15 minutes | 2 |

Eighty of the 111 holds occurred near termini. Twenty-one were both away from a stop and away from the matched route's termini. The GPS-only review recorded no substantiated mechanical failures. Forty windows across the full sample lacked sufficient follow-up coverage, and 44 overlapped a fleet outage. In the 111 hold windows, five overlapped an observable detector candidate within the ensuing 15 minutes, compared with two when the new tracked-hold signals are removed. This measures overlap within an audit window. Some candidates occur before the sampled anchor, and many holds have everyday operating explanations.

## Forward-in-time model evaluation

The original candidate-trained model and a survey-weighted model trained on randomly sampled October 17–19 anchors were scored against the **same 474 evaluable October 20, 28 and 30 windows**. Of the 61 positives, 60 were recorded holds and one had no fixes. Vehicle-grouped development folds selected regularized logistic regression for the random-window model. The three later dates were reserved for testing. Inputs for the audit model use only pre-anchor GPS and map-match information.

| Method on the same 474 windows | Average precision | Precision | Recall |
| --- | ---: | ---: | ---: |
| Five-minute off-stop dwell rule | 0.250 | 50.0% | 32.8% |
| Frozen October pilot model | 0.476 | 38.1% | 52.5% |
| Random-window model | 0.588 | 53.9% | 78.7% |

The design-weighted average precision values were 0.255, 0.482 and 0.596 respectively. The paired vehicle-bootstrap 95% interval for the weighted average-precision gain over the pilot model was −0.015 to 0.259 (1,500 resamples). Compared on the same cases, the random-window model found **48 of 61** positives with 41 false flags, versus 32 positives and 52 false flags for the pilot model. On the new model's separate subset of 162 test windows from unseen vehicles, average precision was 0.640, with 56.3% precision and 78.3% recall. These estimates describe a GPS follow-up outcome dominated by recorded holds. Confirmed breakdown prediction remains a separate supervised task.

The [trained model](artifacts/october-backfill/random-window-model/model.json), [frozen-model test](artifacts/october-backfill/candidate-model-audit/external_evaluation.json), and [random-window test](artifacts/october-backfill/random-window-model-test/external_evaluation.json) retain the inputs, threshold, feed scope, outcome counts and evaluation results.
