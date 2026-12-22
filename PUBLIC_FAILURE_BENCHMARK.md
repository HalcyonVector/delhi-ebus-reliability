# Public vehicle failure benchmarks

Public vehicle telemetry supports supervised fault diagnosis and predictive-maintenance research without an RTI. The models use battery-management or truck sensor readings. Delhi’s GPS data does not contain these readings, and the public labels do not identify DTC incidents.

## EV battery fault detection

Zhang et al. publish charging time series and vehicle-level battery fault labels from three anonymized manufacturers. Drivers reported the issues and engineers confirmed them case by case. The authors removed readings at or near failure. The public release provides binary vehicle labels and does not supply a usable calendar timestamp for each confirmed fault. It cannot establish how many days in advance a model would flag a vehicle or whether the fault caused an in-service breakdown. [Data paper](https://www.nature.com/articles/s41467-023-41226-5) · [Public data](https://doi.org/10.6084/m9.figshare.23659323)

The pipeline verifies all three archives against the publisher's checksums and joins charging telemetry to the vehicle labels. It excludes one brand-two vehicle label with no matching public telemetry. The model uses summary statistics from up to 64 of the latest available charging snippets per vehicle. Elapsed snippet time, mileage, vehicle identifiers and outcome metadata are excluded from the model features. The fit, validation and test sets are vehicle-disjoint and stratified by manufacturer and outcome. Validation determines early stopping and the F1 threshold. The test set evaluates vehicles from the three manufacturers represented during development.

The usable dataset contained 347 vehicles with 55 confirmed faults.

| Held-out result | Value |
| --- | ---: |
| Vehicles and positive labels | 87 and 14 |
| Average precision | 0.643 |
| Average precision bootstrap 95% interval | 0.426–0.872 |
| Positive prevalence baseline | 0.161 |
| Precision at the validation threshold | 69.2% |
| Recall at the validation threshold | 64.3% |
| Confirmed faults detected | 9 of 14 |
| False positives | 4 of 73 comparison vehicles |

The cohort is enriched for known faults. Field precision will depend on the fault rate in the fleet and requires a new evaluation. The publisher transforms pack voltage differently across brands. The held-out result covers the released population and does not measure transfer to unseen manufacturers or use with a real-time telemetry feed. [Independent data validation](https://astrolabe-analytics.github.io/public-battery-field-data/dashboard/#zhang2023)

## Scania air pressure system fault diagnosis

The official UCI release contains 60,000 training records and 16,000 test records. Scania selected positive examples with a confirmed failure in a specific air pressure system (APS) component. The comparison group contains trucks with failures in other components. The release contains summarized operational readings and omits vehicle IDs and event timestamps. This supports diagnosis among recorded failures and does not establish an advance warning horizon. [UCI APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks)

LightGBM trained on 48,000 rows. A stratified 12,000-row validation split determined early stopping and the threshold that minimized the benchmark cost of 10 per false positive and 500 per missed APS failure. The official test split supplied 375 positives.

| Held-out result | Value |
| --- | ---: |
| Average precision | 0.920 |
| Positive prevalence | 2.34% |
| Precision at the validation threshold | 52.8% |
| Recall at the validation threshold | 94.9% |
| APS failures detected | 356 of 375 |
| False positives | 318 |
| Challenge cost | 12,680 |
| Always predict other failure cost | 187,500 |

## Scania Component X repair forecasting

Scania links anonymized heavy-truck ECU counters and histograms to workshop records for an anonymized engine component. The binary target combines the publisher's four positive classes, representing a recorded repair within 48 time units. The time units are anonymized, and repair and readout frequencies may have been perturbed. Any recorded repair or replacement of the component counts as a positive event. The release does not establish when a truck stopped on the road. [Version 3 data](https://researchdata.se/en/catalogue/dataset/2024-34/3) · [Data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11933314/)

The pipeline verified that the published train, validation and test sets share no vehicle IDs. It used 51,573 training readouts from 23,549 trucks, including 4,506 positive readouts from 2,262 trucks. It removed training anchors with unknown follow-up before the horizon and derived rates solely from earlier readouts on the same truck. The model used 105 sensor values, their most recent rates, the preceding readout gap and component age. Validation on 5,046 trucks selected the F1 threshold. The benchmark evaluates one final published readout per test truck.

| Held-out result | Value |
| --- | ---: |
| Trucks and positive labels | 5,045 and 142 |
| Average precision | 0.048 |
| Average precision bootstrap 95% interval | 0.037–0.073 |
| Positive prevalence baseline | 0.028 |
| Component age baseline average precision | 0.025 |
| Precision at the validation threshold | 5.0% |
| Recall at the validation threshold | 21.1% |
| Recorded repairs detected | 30 of 142 |
| False positives | 575 |

This baseline missed 112 repairs and generated about 19 false positives per correct alert at the selected threshold. Its absolute performance is too low for deployment.

## Reproduce

Place all three `battery_brand*.tar.gz` files from the Figshare release in `data/inputs/tsinghua-ev-battery`. Download the UCI archive as `data/inputs/scania-aps/aps-421.zip`. From the Scania Component X release, place the three split-specific `*_operational_readouts.csv` files, `train_tte.csv`, `validation_labels.csv` and `test_labels.csv` in `data/inputs/scania-component-x-v3`.

```powershell
python -m ebus.ev_battery
python -m ebus.scania_aps
python -m ebus.scania
```

Each run saves a LightGBM model, held-out predictions and metrics with input and model checksums to its own directory under `artifacts/`.

## Bus data checked

- TU Delft's RET bus thesis describes real e-bus telemetry and workshop records. The repository publishes the thesis and provides no download for the joined records. [TU Delft repository](https://repository.tudelft.nl/record/uuid:e555318a-9767-4306-92ba-d07e71d9cfc4)
- The public hybrid-bus data release covers 164 buses and labels diesel particulate filter soot zones and duration. Those labels cannot confirm on-road breakdowns. [Mendeley Data](https://data.mendeley.com/datasets/3sk43brs4p/1)
- Durham's published transit data provides fleet numbers for joining preventative maintenance work orders to vehicle records. The documented work orders track scheduled inspections. [Durham dataset README](https://github.com/Jatin-Bagga1/Durham-Hackathon-2026)
