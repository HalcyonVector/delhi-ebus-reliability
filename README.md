# Delhi E-Bus Reliability

This project reconstructs bus service from GPS observations and looks for disruptions that can be reviewed against the traces. The research question is whether electric and CNG buses have different in-service reliability on comparable routes and whether heat changes daily driving distance or depot dwell.

The novelty estimate is **about 7.5/10**, as proposed in the spec. Delhi transit GPS is already used for trip planning and traffic modelling, and ICCT has measured Indore e-bus performance from operator telematics. This project tests how much reliability can be measured fleet-wide in Delhi using public GPS. [Delhi Transport Stack research datasets](https://delhi.transportstack.in/hackathon/) · [ICCT Indore study](https://theicct.org/publication/evidence-from-real-world-operation-of-electric-buses-and-waste-collection-trucks-in-indore-india-oct26/)

## Run locally

Use Python 3.12. These PowerShell commands run the complete workflow offline with synthetic data.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,archive]'
.\.venv\Scripts\ebus.exe demo
.\.venv\Scripts\ebus.exe --data data/demo --output data/demo/results serve
```

The demo trains on fixture labels and produces findings in `data/demo/analysis` and a data package in `data/demo/dataset`. Its manifest marks the inputs as synthetic. See the API contract at [localhost:8000/openapi.json](http://127.0.0.1:8000/openapi.json).

## Collect

1. Request permission and an API key for vehicle positions through Delhi Transport Stack. The legacy OTD pages currently redirect to Transport Stack. The collector supports the legacy OTD query-key configuration and the Transport Stack gateway's `x-api-key` configuration. Copy `.env.example` to `.env` and fill the relevant settings from the provider. [Transport Stack access](https://delhi.transportstack.in/howtojoin) · [OTD terms](https://otd.delhi.gov.in/static/assets/terms-and-conditions.pdf) · [ONDC gateway configuration](https://github.com/ONDC-Official/gtfs-poc#connecting-the-live-feed)
2. Download and retain the matching static GTFS version. The public Transport Stack archive includes routes from DTC and DIMTS. Current realtime operator coverage is a measurement to make from actual snapshots. [Static GTFS listing and download](https://mobilitydatabase.org/feeds/gtfs/mdb-3666) · [Realtime feed listing](https://mobilitydatabase.org/feeds/gtfs_rt/mdb-3669) · [Chartr coverage description](https://www.chartr.in/products/transport-stack/)
3. Run these commands from the project directory with the environment activated.

```powershell
ebus collect --feed chartr --once
ebus collect --feed chartr
ebus coverage --feeds otd chartr --day 2026-12-21 --gtfs data/inputs/delhi-static.zip
```

The collector runs every 30 seconds on an always-on machine. Compose can run the API and the collector as services with `docker compose --profile live up --build -d`. Set `EBUS_FEED=otd` to choose the OTD collector. To measure both feeds over the same interval, run a collector per feed. The published API port binds to localhost.

Successful and failed poll receipts are retained in SQLite. Complete local service days roll over at 03:00 IST and export to Zstandard Parquet. Use `ebus export-day --feed chartr YYYY-MM-DD` to snapshot an open day or repeat an export. Retries back off on invalid responses or upstream failures, and the runtime honors `Retry-After`. A receipt links to the original content-addressed payload by SHA-256. Use `--hash-only` if payload retention is outside the provider grant. GPS samples repeated with the same vehicle ID and source timestamp contribute one position.

Measure storage during the pilot before setting a retention period. Raw snapshots, the SQLite spool and retained Parquet generations each use disk space. Back up the raw snapshots and verified Parquet partitions to storage covered by the source grant. Stop the matching collector before removing a spool so that SQLite can close its WAL. The referenced Open Gov Data Layer exists here as a spec. The local adapter exposes equivalent fetch provenance through the `polls` table and links position rows using `poll_ts`. The current snapshot pointer makes the positions and receipt files readable as a pair.

## Historical backfill

Transport Stack released October 2026 DTC GPS as one SQLite database per calendar day. The optional archive extra supports extracting one day by HTTP range instead of downloading the entire archive. One extracted day can still require several GB of disk. The archive contains observation timestamps. Availability is estimated from observed 30-second bins, since original poll receipts were unavailable. [Archive release notes](https://pub-091bd9e794bb4877b10b29e6df80f065.r2.dev/2026-10/README.md)

```powershell
ebus fetch-stack-day 2026-10-15
ebus import-stack data/inputs/bus_movements_2026_10_15.db
ebus weather 2026-10-14 2026-10-16 --destination data/inputs/october-weather.csv
ebus process --feed stack_archive --gtfs data/inputs/delhi-static.zip --gtfs-source https://mobilitydatabase.org/feeds/gtfs/mdb-3666 --weather data/inputs/october-weather.csv
```

For a lighter pilot use `import-stack --sample-every 16` and `process --feed stack_archive_sample`. The sample keeps all observations for the selected vehicle IDs. Import the next calendar day to complete the 00:00–03:00 section of the final service day. Open-Meteo uses an hourly ERA5-Land grid cell in Delhi by default. Request an extra calendar day to cover the final service day. [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

## Review and estimation

The completed real-data review, the follow-up model and the independent October 16 evaluation are documented in [ML_PILOT.md](ML_PILOT.md). The [October backfill report](OCTOBER_BACKFILL.md) covers the random-window evaluation and incident linkage. The pilot's recommendations are in [SPEC_REVIEW.md](SPEC_REVIEW.md) and the updated requirements are in [SPEC.md](SPEC.md).

For an independent audit, run `ebus --output artifacts/october-backfill audit-windows --days 2026-10-17 2026-10-18 2026-10-19 2026-10-20 2026-10-28 2026-10-30 --per-day 200 --gtfs data/inputs/delhi-static.zip --destination artifacts/october-backfill/audit`. The sampler draws route-tagged, fresh fixes before checking outcomes. It records the full sampling frame by date and time band and verifies service at the anchor using only the preceding trace. Limited or inconclusive follow-up stays visible in the outputs. The overlap with the detector describes observed holds and tracking gaps, rather than recall of mechanical failures.

To join incident evidence, run `ebus --output artifacts/october-backfill link-incidents data/inputs/breakdown_incidents.csv --archive data/inputs --gtfs data/inputs/delhi-static.zip --destination artifacts/october-incidents`. This queries the full archived file for an identified bus and can replay the detector even when that vehicle is outside the probability sample. `verified-labels` assembles confirmed mechanical positives and supplied independently supported controls. Keep the incident CSV and raw GPS in local storage. The CSV format and records used for verification are documented in [DTC_INCIDENT_RECORDS_REQUEST.md](DTC_INCIDENT_RECORDS_REQUEST.md).

Pass `--community-archive data/inputs/community-gps` to check GPS corroboration on days covered by dated community Parquet files. This fallback uses the archive's original sampling cadence. Detector replay requires the full SQLite archive and matching peer coverage. [Community GPS archive](https://huggingface.co/datasets/Vishall211/Delhi_Bus_GTFS-RT_Position)

1. Run `process` on the desired feed first. It uses the same flags as the historical example and accepts `--stationary-minutes` to change the five-minute default. For live data, export the day first if the collector is still on that service day.
2. Run `ebus label-batch --size 400`. Review `artifacts/review/labels.csv` alongside its `traces.csv`. The review queue rotates across candidate mechanisms, including terminal and GPS-gap controls. Use `--existing-labels` for additional batches.
3. Fill the label column, save a reviewed CSV, then run `ebus train path/to/labels.csv`. The training command stores a LightGBM booster, threshold, vehicle-disjoint held-out precision and recall, confusion counts, and average precision. It uses a fixed threshold specified before evaluation. Scores on a mechanism-stratified review set describe that review set. Fleet-wide recall requires an audit of randomly selected vehicle time windows beyond the candidate queue.
4. Repeat `process` with `--model artifacts/model --labels path/to/labels.csv`, then run `ebus analyze`. `artifacts/analysis/FINDINGS.md` and `findings.json` give the measured denominators, data gates, held-out metrics and model estimates when estimable. `ebus release` builds the local data package. Review attribution and redistribution terms before publishing.

### Labels

| Label | Trace evidence |
| --- | --- |
| `failure` | Sustained abnormal halt, incomplete run and loss of service consistent with an in-service incident. |
| `withdrawal` | Evidence of an early depot return or exit from service with insufficient evidence of a failure. |
| `layover` | Terminal, turnback, stop or depot dwell consistent with a normal break. |
| `traffic` | Slow or stopped travel followed by service continuation, especially with surrounding traffic evidence. |
| `gps_dropout` | Positions resume on the same run or a feed outage explains missing points. |
| `normal_service` | Trace provides positive evidence of normal continued operation. |
| `uncertain` | The available trace cannot distinguish causes. Excluded from supervised training. |

Record the reason and any surrounding context in `notes`. A failure label is an inference from GPS. Repair records provide a different evidence source. The external breakdown CSV accepts inclusive date ranges, operators, optional depot IDs, totals and source URLs. It produces coarse comparisons with the observed window and never supplies training labels. [Delhi Assembly breakdown totals](https://delhiassembly.delhi.gov.in/sites/default/files/2026-04/pollutionn.pdf#page=53) · [DTC RTI reporting](https://thepatriot.in/reports/delhi-bus-breakdown-1-lakh-in-9-months-the-state-public-buses-arvind-kejriwal-atishi-62092/amp)

### Inputs and eligibility

- **Fleet registry.** Add feed-scoped `vehicle_id` or normalized `registration` rows to `inputs/fleet_registry.csv` with a source, confidence, applicable dates and optional depot and in-service date. Conflicting direct labels yield unknown fuel. The seed DEVI route evidence applies only to vehicle-days observed exclusively on sourced routes and is kept below the 0.8 comparison threshold. There is no default CNG assignment. [DTC DEVI routes circular](https://dtc.delhi.gov.in/sites/default/files/DTC/circulars-orders/devi_buses_circular.pdf#page=1)
- **Depots.** The starter file has three sourced locations and approximate radii. Geofence detection requires at least seven minutes of continuous evidence. Populate more geofences with sources as coverage improves. Record permanent assignment in the fleet registry when independently verified. [DTC depot locator](https://dtc.delhi.gov.in/depot-locator)
- **Geometry.** Match a known trip's GTFS shape first. For route-only positions, choose from the route's plausible patterns using proximity and forward progress. When a shape is missing, a stop-to-stop polyline provides approximate geometry. Unknown routes, feed-wide drops, short matches and end-of-window events surface in coverage and censoring.
- **Exposure.** Service hours and kilometres come from successive on-route observations with bounded time gaps and plausible movement. Daily kilometres sum valid GPS distances across the day, including observed travel outside service. Gaps stay unfilled. The personal baseline is the median of at least five prior eligible days of the same weekday/weekend category, within 56 days.
- **Fuel gate.** A comparison needs high-confidence electric or CNG evidence for at least 40% of eligible vehicle-days and at least 10 observed vehicles of each fuel type. Pending that gate, the findings report directs interpretation to operator and depot data.
- **Comparisons.** The Poisson model uses observed route-hour kilometres as exposure and compares fuels within shared operator, route and time bands, with vehicle-clustered intervals. Route effects absorb fixed gradient differences. Add `--route-context` with `route_id,hour_local,congestion_index,source` to enable the age/depot/congestion complete-case model when that data and overlap exist. The report records missing controls. The heat analysis uses a three-day spell at or above 40 °C by default and compares changes within vehicle, route and depot. Midday depot visits indicate a possible service gap. Causal attribution to charging requires charging or dispatch records.

## Output tables and API

The current release points to an immutable set of Zstandard Parquet files and a provenance manifest. Times are Unix seconds in UTC. `service_day` starts at 03:00 IST. Counts and rates are null until a classifier is available or when a row lacks sufficient coverage.

| Table | Contents |
| --- | --- |
| `vehicle_days` | One row per feed, service day and bus with distance, hours, baseline, fuel evidence, depot visits and failure metrics. |
| `events` | Detected disruptions and review controls with evidence, visibility, classification and optional review labels. |
| `duties` | Periods of observed service bounded by depot observations or available GPS. |
| `exposure` | Per-bus, per-route, per-hour service kilometres, hours, temperature and count-model outcome. |
| `event_traces` | Review windows with raw bus IDs and positions in the internal release. |
| `fetch_manifest` | Poll receipts and payload provenance, or observation time bins for the historical SQLite release. |

The shareable package pseudonymizes vehicle and event IDs and drops incident coordinates by default. Omit `EBUS_EXPORT_KEY` for release-specific IDs. Set a persistent secret to preserve joins across packages. Each package retains source terms and attribution. The API can read internal traces on localhost.

| Endpoint | Use |
| --- | --- |
| `GET /health`, `GET /dataset` | Service status and dataset metadata |
| `GET /coverage?day=YYYY-MM-DD` | Feed receipts, operators and identifier overlap |
| `GET /fleet/latest?feed=chartr` | Fresh fleet positions for a live map |
| `GET /vehicle-days`, `GET /events` | Filtered and paginated observations and candidate data |
| `GET /events/{event_id}/trace` | Review trace for an individual candidate |
| `GET /trends/depot`, `GET /trends/route` | Daily service and estimated reliability aggregates |
| `GET /heat/range` | Temperature-bin summaries for distance and observed midday depot dwell |

```powershell
python -m pytest
python -m ruff check src tests
```
