# Draft request for DTC breakdown and dispatch extracts

Public authority: Delhi Transport Corporation, Traffic Department and Breakdown Management System or workshop record custodian.

Please provide electronic copies of existing DTC in-service breakdown and dispatch records for **1–31 October 2026**, preferably as CSV or XLSX. If a full month cannot be supplied, please provide **15–20 October and 28–30 October 2026**. This request is for existing records and fields.

For each incident, please include the stable incident identifier, bus registration or fleet identifier that can be joined to the public Transport Stack vehicle-position archive, operator, depot, route or duty if recorded, reported occurrence time, report time, location, incident category and recorded cause, and the time the bus resumed service, was replaced, returned to depot or was cleared. Please preserve the time zone in the export or state it in the accompanying metadata.

Please also provide any existing data dictionary or category code list, documentation of depot and date coverage, and the existing dispatch, vehicle replacement or trip outcome records for the same period where these can be exported. These records will help distinguish a breakdown from a planned withdrawal, short turn, tracking loss or shift end. Please omit driver, conductor and passenger names, phone numbers, and other personal details.

The Delhi Assembly report identifies the DTC Breakdown Management System as the system for real-time reporting and GPS tracking of vehicle breakdowns. [Delhi Assembly report](https://delhiassembly.delhi.gov.in/sites/default/files/2026-04/pollutionn.pdf#page=53)

DTC’s procurement documents give two more precise record names to look for. The Regional Control Room **Breakdown Form** calls for a bus number, depot, breakdown time and location, breakdown category, service-provider arrival, return-to-service time and work performed. The **Incident Details Report** and monthly operational reports may help locate case-level records or identify coverage. The newer BMS specification assigns logging and closing breakdowns to the Workshop Section. These are descriptions of requested system functions. The underlying October records are still to be obtained. [Regional Control Room form and report list](https://dtc.delhi.gov.in/sites/default/files/tenderdocument_002.pdf#page=10) · [BMS responsibilities and reports](https://dtc.delhi.gov.in/sites/default/files/DTC/tender/rfp_bms.pdf#page=49)

Submission route for an eligible applicant is the Government of NCT of Delhi RTI portal with Delhi Transport Corporation as the public authority. The DTC PIO list identifies the headquarters and Traffic Department office at Scindia House. [Delhi RTI Online](https://rtionline.delhi.gov.in/) · [DTC information officers](https://dtc.delhi.gov.in/dtc/list-pios-and-apios-rti)

## Local linkage input

Normalize case-level records into a local CSV using this header.

```csv
incident_id,source_kind,cause_class,vehicle_id,occurred_at,reported_at,start_at,end_at,lat,lon,radius_m,location,source_url
```

Use the issuer’s stable incident ID and a bus identifier available in the GPS archive. Record a source URL pointing to the issuing document or correspondence, with the original record retained separately. Use ISO 8601 times with an offset, such as `+05:30`. Supply at least an occurrence or report time, and set `start_at` and `end_at` to bracket the search. If the exact site is unknown, leave `lat`, `lon` and `radius_m` blank together.

Set `cause_class` to `mechanical` only when a case-level `operator_incident`, `operator_workshop` or `operator_dispatch` record supports that cause. Use `unspecified` when an alert or record confirms a breakdown without identifying the cause. Independently verify service continuation or nonmechanical outcomes when building controls. Keep ambiguous matches for review.
