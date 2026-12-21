# Delhi E-Bus Reliability

*(replaces the dropped Delhi bus ghost-trips idea)*

Delhi is rapidly moving its bus fleet to electric buses, and the press regularly reports e-bus breakdowns from RTI data, but there is no open, fleet-wide measurement of how electric buses actually perform in service compared with CNG buses. This project uses Delhi's bus GPS to measure fleet observability and identify potential in-service interruptions and early withdrawals. It uses independent incident records to verify breakdowns before estimating and comparing failure rates across fuels, routes, depots, heat and time.

Depends on: `00_Open_Gov_Data_Layer.md`.

## Why this angle (and not the old one)

- ETA prediction, bunching and schedule adherence on Delhi's open transit data are already studied (IIIT-Delhi, IIT Delhi). The published timetable may not reflect real operations, which undermines "ghost trip" counts. So this spec avoids both.
- Real-world e-bus performance data from Indian government fleets is scarce. ICCT's Indore study is described as the first comprehensive one, and it used operator telematics. **Doing it for Delhi, at fleet scale, from open public GPS** is the new part.
- Novelty: about 7.5/10. Be honest about that in the README.

## Data sources

| Source | Notes |
|---|---|
| **Delhi Open Transit Data (OTD)** | GTFS static + GTFS-RT VehiclePositions (`/api/realtime/VehiclePositions.pb?key=...`). Register for a key. Positions roughly every 10 s. Check which operators (DTC, DIMTS cluster) are included today. |
| **Delhi Transport Stack / Chartr GTFS-RT** | Alternative or extra feed claimed to cover 3,500+ DTC and DIMTS buses. Compare coverage with OTD. |
| **Historical GPS** | [Transport Stack's October 2026 DTC archive](https://delhi.transportstack.in/hackathon/). Backfill adjacent calendar days to cover the 03:00 IST service-day boundary. Document archive, operator, sampling fraction, observed dates and data gaps. |
| **Fleet type (electric vs CNG)** | Keep dated vehicle-level fuel, age and depot evidence in `fleet_registry.csv` with source and confidence. Route-only DEVI evidence helps prioritize research. Fuel stays unknown where direct evidence is missing or conflicting. |
| **Weather** | IMD / Open-Meteo hourly temperature for Delhi (heat effects on batteries and AC load). |
| **Incident records** | Seek DTC Breakdown Management System, depot workshop and dispatch records with bus registration, occurrence time, location, resolution and cause. Keep public traffic alerts with a specific vehicle and time as corroboration, with source authority and match quality recorded. |
| **Reported breakdown totals** | Monthly and depot aggregates from RTI, audit reports and news provide a coarse external comparison. Incident-level labels require individual records. |

## Pipeline

1. **Collection and fleet observability.** Poll GTFS-RT every 30 seconds on an always-on machine and persist compressed daily Parquet. Measure storage in the pilot. Track publisher, vehicle and receipt clocks, stale and repeated observations, GPS gaps, malformed payloads and vehicle counts. Measure DTC/DIMTS coverage over simultaneous intervals across feeds. Censor candidate gaps during documented fleet-wide drops and use route or depot peers where sufficient. [GTFS Realtime best practices](https://gtfs.org/documentation/realtime/realtime-best-practices/)
2. **Trip and duty reconstruction.** Map-match to dated GTFS shapes and segment depot departures, service and depot arrivals. Follow movement, heading, route family and terminal geometry across trip and route-code changes. Retain matched movement across descriptor changes as a review control. Use an observed depot return, a comparable prior duty and healthy subsequent tracking to support an early withdrawal. Keep the uncertainty for short turns and terminal layovers.
3. **Interruption detection and audit.** Look for sustained off-stop holds, apparent abandoned runs, early withdrawals and possible takeover events. Sample both triggered cases and a seeded, stratified draw of service windows with anchors chosen from information available at the time. Store sample denominators and weights. Review trace evidence for continuing movement, recorded holds, telemetry gaps, terminal layovers and ambiguous cases. Review a subset independently when a second reviewer is available. Use a GPS follow-up model to prioritize review of observed interruptions or tracking gaps.
4. **Verified failure model.** Join incident records to traces with a normalized bus identifier, a timestamp tolerance that reflects the source, and location when available. Keep unmatched and ambiguous incidents, source scope and coverage, and record the kind and cause of each incident. Train the failure classifier on verified positives and independently supported negatives. A record's absence from incomplete logs leaves the case unlabeled. Compare against a simple rule and report precision, recall, average precision, vehicle-clustered intervals, sample prevalence and the percentage of cases censored. Freeze model and threshold selection before tests on disjoint vehicles, future dates and additional depots, routes or feeds where support allows. Use independently sampled windows for prospective validation and to assess missed observable interruptions.
5. **Reliability and powertrain analysis.** Report observed service hours versus prior comparable duties and observed daily kilometres. Release failures per 10,000 km and distance per failure once incident validation supports them. Establish high-confidence fuel coverage and common operator, route and time support. Fit count or survival models controlling for route characteristics, depot, vehicle age, time and temperature as available. Report midday depot dwell as a possible interruption. Charging attribution and battery-range estimates require charging, dispatch or state-of-charge evidence.

## Outputs

- Pseudonymized vehicle-day and event data with feed coverage, censoring, and evidence status, released as source terms permit.
- Audit and model reports with random-window denominators, incident linkage coverage, out-of-time metrics and operator/depot summaries. Add fuel, heat and failure-rate findings as their evidence gates are met.
- Dashboard: live fleet reliability map, per-depot trends, heat vs range chart.

## Milestones

1. Obtain provider credentials and verify simultaneous live operator coverage. Use public archived days for offline work when live access is pending.
2. Backfill multiple weekdays and weekend days, reconstruct service and produce probabilistically sampled audit windows. Quantify route transitions, tracking gaps and audit coverage.
3. Acquire and link verified incidents and adjudicated negative examples. Keep GPS follow-up in review use while failure training or held-out validation is pending.
4. Use operator and depot reporting when high-confidence fuel coverage or comparable fuel exposure is insufficient. The pilot gate is at least 40% of eligible vehicle-days classified with high confidence and at least 10 vehicles per fuel, plus overlap for the fitted comparison.
5. Collect observations through at least one hot spell and sufficient comparable cooler days for the heat analysis.

## Risks

- GPS dropouts, descriptor changes and short turns can resemble failures. Keep outcome and source provenance through the audit and model.
- Fleet type labelling may be incomplete; report confidence.
- Feed terms of use: follow OTD's terms and attribute.

The October 15–16 baseline and frozen follow-up evaluation are recorded in [ML_PILOT.md](ML_PILOT.md). [SPEC_REVIEW.md](SPEC_REVIEW.md) records the original recommendations and their motivation.
