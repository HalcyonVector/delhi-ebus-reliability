# Delhi E-Bus Reliability: What Public Bus GPS Can Prove About Breakdowns

Delhi's DTC buses publish their position every few seconds. This project asks how far that public GPS alone can go in telling an in-service breakdown apart from a traffic jam, a terminal layover or a tracker that went quiet, and whether it can ever support the question behind it: do electric and CNG buses differ in reliability on comparable routes, and does heat change how far they drive? It reconstructs service from eight October 2026 days of the Transport Stack GPS archive, matches every fix to static GTFS routes, audits a probability sample of random bus-time windows, tests a frozen follow-up model against simple rules, and joins public police breakdown reports back to the traces.

Built with Python 3.12, pandas, Parquet, scikit-learn and LightGBM for the pipeline and models, FastAPI for the local API, and React 19 with Astryx for the analysis page.

> **What it's for:** measuring, honestly and with denominators, which parts of bus reliability public GPS can observe today (stops, disappearances, early turnbacks) and which it cannot yet (why a bus stopped), so the next data request to the operator is a specific one.

Live demo: [halcyonvector.github.io/delhi-ebus-reliability](https://halcyonvector.github.io/delhi-ebus-reliability/)

![The live analysis page: a DTC destination board asking "Did this bus break down?", the verdict in plain words, and 28 October GPS fixes replayed hour by hour over Delhi, here at 09:00 with 375 buses reporting](docs/screenshots/hero.png)

---

## Disclaimer

This is an independent analysis of public data. It is not affiliated with DTC, DIMTS, Delhi Transport Stack or Delhi Traffic Police, and **no figure here is a verified breakdown rate**. A "hold" or "candidate" is a pattern in GPS, not a confirmed mechanical failure: none of the public incident reports used here carries an operator-verified cause. The sample is a deterministic 1-in-16 vehicle cohort of the public archive, not the whole fleet.

---

## Findings

Eight service days (15 to 20, 28 and 30 October 2026), 3,336 vehicle-days, 2,985 of them eligible, 405,839 matched service km on 779 routes.

- **GPS sees disruptions well.** The detector raised 8,387 candidate events: 4,561 live candidates, 1,594 tracked holds sent for review and 2,232 censored by a feed gap. Most are not breakdowns. Of 400 hand-reviewed 15 October candidates, 269 were continued service, 47 a GPS gap followed by recovery, 2 terminal layovers and 82 uncertain. 303 of the 400 were instant route-code changes, and 206 of those buses simply kept moving.
- **Zero verified mechanical positives.** None of the 400 reviewed candidates, and none of the 8 public Delhi Traffic Police breakdown reports matched to traces, has a verified cause. Any classifier trained here learns "needed follow-up", not "broke down".
- **A random-window audit gives the denominator.** From 105,585 eligible bus-time windows on six days, 1,200 were sampled before outcomes were looked at, and 1,027 had service at the anchor. Weighted by the sampling frame, 84.7% showed movement within 15 minutes, 10.9% a tracked hold, 4.2% were ambiguous and 0.1% had no fixes. 80 of 111 holds sat near a route terminus; 21 were away from both stops and termini.
- **A small model beats the five-minute dwell rule, with a wide interval.** On 474 frozen 20, 28 and 30 October windows (61 needing follow-up, prevalence 12.9%), a logistic model trained on random windows reached average precision 0.588 (precision 54%, recall 79%) against 0.476 for the frozen pilot LightGBM model and 0.250 for the dwell rule. The bootstrap interval on the gain over the pilot model is -0.015 to 0.259, so the improvement is plausible, not proven.
- **One public report lines up cleanly.** Bus DL1PD5595 was reported broken down on route 764 at 09:56 IST on 30 October. Its trace shows a hold of about 20 minutes, 14 m from the IIT Gate GTFS stop, and the tracked-hold signal fired at 09:59:54. The older rules raised no candidate for it.
- **The feed itself drops out, fleet-wide.** On 15 October the number of reporting buses fell from 265 to 1 at 19:54:30 IST for 3.5 minutes, and from 176 to 2 at 21:47:30 for 3 minutes. Any event touching those windows is censored rather than counted.
- **Two research questions stay blocked by data, not code.** Fuel type is known with high confidence for 0% of eligible vehicle-days against a 40% gate, so electric versus CNG cannot be compared. October's hottest day reached 30.9 °C, so no day met the 40 °C heat-spell threshold; median daily distance ranged from 154.5 km (30 October) to 182.3 km (18 October).
- **Public benchmarks with real outcomes show the method works where labels exist.** The same evaluation code on datasets with independently recorded failures gives average precision 0.643 on engineer-confirmed EV battery faults (14 of 87), 0.920 on Scania air pressure system failures (375 of 16,000) and 0.048 on Scania Component X repairs (142 of 5,045). A Toronto GPS-plus-fault overlap was attempted but 0 of 7,829 fault records fall inside the GPS window yet.

---

## Features

### Service reconstruction
Fixes are deduplicated by vehicle and source timestamp, matched to the trip's GTFS shape (or the route's most plausible pattern by proximity and forward progress), and turned into vehicle-days, duties and per-route-hour exposure with bounded time gaps. Service days start at 03:00 IST.

### Disruption detection and censoring
Stationary holds, disappearances and early turnbacks become candidate events with their evidence. Feed-wide drops, unknown routes, short matches and end-of-window events are marked as censored, so they never inflate a rate.

### Random-window audit
A probability sample of route-tagged, fresh bus-time windows is drawn before outcomes are checked, stratified by date and time band, with service at the anchor verified from the preceding trace only.

### Follow-up model and frozen evaluation
A logistic model on standardised trace features (share of recent fixes stationary, dwell at the anchor, distance to the route terminus and others) is compared with the frozen pilot LightGBM model and the dwell rule, at thresholds fixed before evaluation, with bootstrap intervals.

### Incident linkage
Public breakdown reports are matched to the reported bus's full archived trace and the detector is replayed on it, including vehicles outside the sample. Community GTFS-RT archives can corroborate later reports.

### Analysis page
A single dark page in the look of a DTC night controller's screen: an LED destination board, a day of fixes replayed as sodium light over Delhi (play, pause and scrub by hour), the feed dropouts, the review and audit breakdowns, an interactive precision-recall chart with a threshold slider and model toggle, route 764's breakdown traced against its GTFS stops, the heat check and the gates still open.

---

## Data Source

- **[Delhi Transport Stack](https://delhi.transportstack.in/hackathon/)**: the October 2026 DTC GPS archive, one SQLite database per day, read by HTTP range. Live collection needs an API key from [Transport Stack](https://delhi.transportstack.in/howtojoin).
- **[Delhi static GTFS on Mobility Database](https://mobilitydatabase.org/feeds/gtfs/mdb-3666)**: routes, shapes and stops for map matching.
- **[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)**: hourly ERA5-Land temperature for Delhi.
- **[Delhi Traffic Police](https://x.com/dtptraffic)**: public breakdown alerts; the 8 incident reports, each linked to its source post in the page's ledger.
- **[Community Delhi GTFS-RT archive](https://huggingface.co/datasets/Vishall211/Delhi_Bus_GTFS-RT_Position)**: GPS corroboration for reports outside the October archive.
- Public benchmarks with recorded outcomes are documented in [PUBLIC_FAILURE_BENCHMARK.md](PUBLIC_FAILURE_BENCHMARK.md), and the audit of candidate GPS and breakdown sources in [PUBLIC_GPS_BREAKDOWN_SOURCES.md](PUBLIC_GPS_BREAKDOWN_SOURCES.md).

Cleaning and joins: duplicate fixes collapse to one per vehicle and source timestamp; implausible jumps and stale fixes are dropped; positions join GTFS by trip and route; weather joins by hour; incidents join by registration and time window. Raw bus IDs stay in the internal release, and the shareable package pseudonymises vehicle and event IDs and drops incident coordinates.

---

## Tech Stack

- **Pipeline:** Python 3.12, pandas, PyArrow (Zstandard Parquet), SQLite, httpx
- **Models:** scikit-learn (logistic regression, metrics, bootstrap), LightGBM
- **API:** FastAPI on localhost
- **Page:** React 19.3, Vite, Astryx with a custom dark theme, hand-drawn SVG and canvas charts, Doto and Golos Text fonts
- **Quality:** pytest, ruff

---

## Prerequisites

- Python 3.12
- Node.js 20 or newer (for the page)
- For real data: several GB of free disk per extracted archive day, and a Transport Stack API key only if you collect live positions

---

## Quick Start

Offline demo on synthetic data:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,archive]'
.\.venv\Scripts\ebus.exe demo
.\.venv\Scripts\ebus.exe --data data/demo --output data/demo/results serve
```

Historical backfill for one day:

```powershell
ebus fetch-stack-day 2026-10-15
ebus import-stack data/inputs/bus_movements_2026_10_15.db --sample-every 16
ebus weather 2026-10-14 2026-10-16 --destination data/inputs/october-weather.csv
ebus process --feed stack_archive_sample --gtfs data/inputs/delhi-static.zip --gtfs-source https://mobilitydatabase.org/feeds/gtfs/mdb-3666 --weather data/inputs/october-weather.csv
```

Import the next calendar day too, to complete the 00:00 to 03:00 part of the final service day.

Random-window audit and incident linkage:

```powershell
ebus --output artifacts/october-backfill audit-windows --days 2026-10-17 2026-10-18 2026-10-19 2026-10-20 2026-10-28 2026-10-30 --per-day 200 --gtfs data/inputs/delhi-static.zip --destination artifacts/october-backfill/audit
ebus --output artifacts/october-backfill link-incidents data/inputs/breakdown_incidents.csv --archive data/inputs --gtfs data/inputs/delhi-static.zip --destination artifacts/october-incidents
```

Review, train and analyse: `ebus label-batch --size 400`, fill the label column, then `ebus train path/to/labels.csv`, rerun `process` with `--model artifacts/model --labels path/to/labels.csv`, and run `ebus analyze` and `ebus release`. The label definitions and review protocol are in [ML_PILOT.md](ML_PILOT.md).

The analysis page:

```powershell
ebus --output artifacts/october-backfill web-export --destination web/public/data --hero-day 2026-10-28
npm --prefix web install
npm --prefix web run dev
```

Live collection (needs a key in `.env`, copied from `.env.example`): `ebus collect --feed chartr` polls every 30 seconds, or `docker compose --profile live up --build -d` runs the API and collector together.

---

## Project Structure

```
src/ebus/
  collector.py, storage.py     live polling, SQLite receipts, daily Parquet rollover
  historical.py                Transport Stack archive import by HTTP range
  gtfs.py, reconstruct.py      GTFS matching, vehicle-days, duties, exposure
  events.py, coverage.py       disruption candidates, censoring, feed coverage
  audit.py                     random-window probability audit
  review.py, classifier.py     review batches and the pilot LightGBM model
  followup.py                  random-window follow-up model and frozen evaluations
  incidents.py                 public incident linkage and detector replay
  analysis.py, release.py      findings, gates and the shareable data package
  ev_battery.py, scania*.py, ttc*.py   public benchmarks with recorded outcomes
  webexport.py                 builds web/public/data/analysis.json for the page
  api.py, cli.py               FastAPI service and the ebus command
tests/                         pytest suite
inputs/                        sourced fleet registry and depot seeds
web/                           the React analysis page
docs/screenshots/              README screenshots
```

---

## Architecture

1. **Ingest.** Live polls (OTD or the Transport Stack gateway) are stored as content-addressed receipts in SQLite and roll over to Zstandard Parquet at 03:00 IST. Historical days come from the archive by HTTP range, with availability estimated from observed 30-second bins.
2. **Process.** Positions are reconstructed into service, exposure and candidate events, then written as an immutable release with a provenance manifest.
3. **Evaluate.** The audit, the follow-up model and the incident linkage read a release and write their own artifacts under `artifacts/`.
4. **Publish.** `ebus web-export` condenses a release and its artifacts into one JSON bundle (about 1.25 MB: an hourly density grid for the hero day, telemetry, review and audit counts, precision-recall curves, the incident trace and its GTFS context). The page is a static Vite build. The build renders the text and charts into the HTML with every figure except the hero map's hourly grid, so they show before any script loads; the browser then fetches the bundle to draw the map. A GitHub Actions workflow builds it and deploys it to GitHub Pages on every push to main that touches web/. The FastAPI service stays on localhost for internal traces.

---

## Testing or Validation

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
npm --prefix web run build
```

Model thresholds were fixed before each frozen evaluation, and test sets are vehicle-disjoint or date-disjoint from training. The audit sample is drawn before outcomes are checked. The page was checked at 1280 by 800 and 375 wide, with reduced motion, and against the hallmark, Web Interface Guidelines and unslop reviews.

---

## Honest Limitations

- No verified mechanical failures: every model here predicts "needed follow-up", and its precision is not a breakdown detection rate.
- The 1-in-16 cohort keeps all fixes for the selected buses but is still a sample; route-level estimates are thin.
- Fuel type is unknown for almost every bus, so the electric versus CNG comparison has not run.
- October had no 40 °C day, so the heat question needs a summer collection.
- The bootstrap interval on the model gain includes zero.
- Police reports are public posts, not operator records, and only 8 matched the archive.
- Archive availability is inferred from observed bins, since original poll receipts were not released.

---

## Suggested Future Features

- Operator incident and repair records, requested through the template in [DTC_INCIDENT_RECORDS_REQUEST.md](DTC_INCIDENT_RECORDS_REQUEST.md), to create verified positives.
- A sourced fleet registry with fuel type per registration, to open the fuel gate.
- A May to June collection to test the heat-spell hypothesis.
- Route-level congestion context, to separate traffic holds from mechanical ones.

---

## Author

**Sagnik**

GitHub: [@HalcyonVector](https://github.com/HalcyonVector)

---

## License

MIT. See [LICENSE](LICENSE).
