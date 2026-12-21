"""Link independent incident reports without turning missing records into negative labels."""

import json
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .enrichment import Depots, registration
from .events import detect, tracked_holds
from .gtfs import GTFS, xy
from .pipeline import _fingerprint, current_release, parquet
from .reconstruct import FeedHealth, Rules, reconstruct_vehicle
from .review import write_csv
from .storage import DELHI, connect_readonly, service_day, write_json

FAILURE_AUTHORITIES = {"operator_incident", "operator_workshop", "operator_dispatch"}
REQUIRED = {
    "incident_id",
    "source_kind",
    "cause_class",
    "vehicle_id",
    "start_at",
    "end_at",
    "lat",
    "lon",
    "radius_m",
    "location",
    "source_url",
}
CONTROL_LABELS = {"withdrawal", "normal_service", "layover", "traffic", "gps_dropout"}
TRACE_COLUMNS = ["vehicle_id", "ts", "lat", "lon", "speed", "route_id", "trip_id"]
COMMUNITY_COLUMNS = {
    "vehicle_id": "vehicle_id",
    "timestamp": "ts",
    "position_latitude": "lat",
    "position_longitude": "lon",
    "position_speed": "speed",
    "trip_route_id": "route_id",
    "trip_trip_id": "trip_id",
}


def _timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Incident timestamps require timezone offsets")
    return int(stamp.timestamp())


def read_incidents(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not REQUIRED <= set(frame):
        raise ValueError("Incident CSV requires columns: " + ", ".join(sorted(REQUIRED)))
    if frame.incident_id.eq("").any() or frame.incident_id.duplicated().any():
        raise ValueError("Incident IDs must be populated and unique")
    if not frame.source_url.str.startswith("https://").all() or frame.source_kind.eq("").any():
        raise ValueError("Each incident requires a source kind and HTTPS source URL")
    for key in ("reported_at", "occurred_at"):
        if key not in frame:
            frame[key] = ""
        frame[key] = frame[key].str.strip()
    if (frame.reported_at.eq("") & frame.occurred_at.eq("")).any():
        raise ValueError("Each incident requires a report time or occurrence time")
    frame["reference_at"] = frame.occurred_at.where(frame.occurred_at.ne(""), frame.reported_at)
    frame["reference_kind"] = np.where(frame.occurred_at.ne(""), "occurrence", "report")
    frame["reference_ts"] = frame.reference_at.map(_timestamp)
    frame["reported_ts"] = frame.reported_at.map(lambda value: _timestamp(value) if value else np.nan)
    frame["start_ts"] = frame.start_at.map(_timestamp)
    frame["end_ts"] = frame.end_at.map(_timestamp)
    if frame.end_ts.lt(frame.start_ts).any():
        raise ValueError("Incident search window ends before it starts")
    frame["vehicle_key"] = frame.vehicle_id.map(registration)
    for column in ["lat", "lon", "radius_m"]:
        frame[column] = pd.to_numeric(frame[column].where(frame[column].ne("")), errors="raise")
    coord_count = frame[["lat", "lon", "radius_m"]].notna().sum(axis=1)
    complete = coord_count.eq(3)
    if not (
        coord_count.isin([0, 3])
        & (~complete | (frame.lat.abs().le(90) & frame.lon.abs().le(180) & frame.radius_m.between(1, 2000)))
    ).all():
        raise ValueError("Incident location requires valid coordinates and a 1–2000 metre match radius")
    return frame


def _community_rows(path, key, start, end):
    frame = pd.read_parquet(
        path,
        columns=list(COMMUNITY_COLUMNS),
        filters=[("timestamp", ">=", start), ("timestamp", "<=", end)],
    ).rename(columns=COMMUNITY_COLUMNS)
    return frame.loc[frame.vehicle_id.map(registration).eq(key), TRACE_COLUMNS].itertuples(
        index=False, name=None
    )


def _archive_trace(directory, key, start, end, community_archive=None):
    rows, names = [], []
    calendar_day = datetime.fromtimestamp(start, DELHI).date()
    last_day = datetime.fromtimestamp(end, DELHI).date()
    while calendar_day <= last_day:
        path = directory / f"bus_movements_{calendar_day:%Y_%m_%d}.db"
        community_path = (
            community_archive / f"{calendar_day.isoformat()}.parquet" if community_archive else None
        )
        if path.is_file():
            with closing(connect_readonly(path)) as connection:
                rows.extend(
                    connection.execute(
                        """SELECT vehicle_id, CAST(timestamp AS INTEGER), CAST(lat AS REAL), CAST(lng AS REAL),
                              speed,
                              CASE WHEN typeof(route_id) IN ('integer', 'real')
                                  THEN CAST(CAST(route_id AS INTEGER) AS TEXT)
                                  ELSE route_id END,
                              trip_id
                       FROM vehicle_feed WHERE
                         upper(replace(replace(trim(vehicle_id), ' ', ''), '-', '')) = ?
                         AND CAST(timestamp AS INTEGER) BETWEEN ? AND ?""",
                        (key, start, end),
                    )
                )
            names.append(path.name)
        elif community_path is not None and community_path.is_file():
            rows.extend(_community_rows(community_path, key, start, end))
            names.append(community_path.name)
        calendar_day += timedelta(days=1)
    trace = pd.DataFrame(rows, columns=TRACE_COLUMNS).drop_duplicates("ts").sort_values("ts")
    trace = trace[trace.lat.abs().le(90) & trace.lon.abs().le(180) & (trace.lat.ne(0) | trace.lon.ne(0))]
    return trace.astype({"route_id": "string", "trip_id": "string"}), names


def _distance(lat, lon, incident):
    if pd.isna(incident.radius_m):
        return np.full(len(lat), np.nan)
    return np.linalg.norm(xy(lat, lon) - xy([incident.lat], [incident.lon]), axis=1)


def _site_dwell(trace, incident):
    if trace.empty or pd.isna(incident.radius_m):
        return 0
    points = xy(trace.lat, trace.lon)
    ts = trace.ts.to_numpy()
    nearby = _distance(trace.lat, trace.lon, incident) <= incident.radius_m
    first, longest = None, 0
    for index in range(len(trace)):
        if not nearby[index]:
            first = None
            continue
        if (
            first is None
            or ts[index] - ts[index - 1] > 180
            or np.linalg.norm(points[index] - points[first]) > 80
        ):
            first = index
        longest = max(longest, int(ts[index] - ts[first]))
    return longest


def _replay(trace, incident, mapping, depots, rules, polls, source):
    day = service_day(incident.reference_ts)
    raw = trace[trace.ts.map(service_day).eq(day)].copy()
    if raw.empty or polls.empty:
        return []
    raw = raw.assign(direction=-1, start_date=None, start_time=None, timestamp_kind="vehicle")
    matched, _ = reconstruct_vehicle(raw, mapping, depots, rules)
    health = FeedHealth(polls, day, rules)
    targeted_source = f"{source.removesuffix('_sample')}_targeted"
    old, _, _ = detect(matched, health, rules, targeted_source, day, incident.vehicle_key, None)
    holds, _ = tracked_holds(matched, health, rules, targeted_source, day, incident.vehicle_key)
    found = []
    for candidate in old + holds:
        anchor = candidate["event_ts"]
        if not incident.start_ts <= anchor <= incident.end_ts:
            continue
        distance = _distance([candidate["lat"]], [candidate["lon"]], incident)[0]
        if pd.notna(incident.radius_m) and distance > incident.radius_m:
            continue
        found.append(
            {
                **candidate,
                "incident_id": incident.incident_id,
                "selection": "identified_vehicle_from_full_archive",
                "peer_coverage_feed": source,
                "anchor_ist": datetime.fromtimestamp(anchor, DELHI).isoformat(),
                "seconds_from_reference": anchor - incident.reference_ts,
                "seconds_from_police_report": int(anchor - incident.reported_ts)
                if incident.source_kind == "traffic_police_alert" and pd.notna(incident.reported_ts)
                else None,
            }
        )
    return found


def link(
    reports: Path,
    output: Path,
    archive: Path,
    destination: Path,
    *,
    static=None,
    depot_path=None,
    community_archive=None,
):
    incidents = read_incidents(reports)
    release = current_release(output)
    candidates = pd.read_parquet(release / "events.parquet")
    candidates["vehicle_key"] = candidates.vehicle_id.map(registration)
    day_file = release / "vehicle_days.parquet"
    present = set()
    if day_file.is_file():
        day_table = pd.read_parquet(day_file, columns=["vehicle_id", "service_day"])
        present = set(zip(day_table.vehicle_id.map(registration), day_table.service_day))
    links, traces, replays = [], [], []
    if static is not None:
        manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
        if (
            _fingerprint(static) != manifest["inputs_sha256"]["static_gtfs"]
            or _fingerprint(depot_path) != manifest["inputs_sha256"]["depots"]
        ):
            raise ValueError("Incident replay requires the static GTFS and depot inputs used in the release")
        mapping, depots = GTFS(static), Depots(depot_path)
        rules = Rules(**manifest["rules"])
        receipts = pd.read_parquet(release / "fetch_manifest.parquet")
    for incident in incidents.itertuples(index=False):
        candidates_for_bus = candidates.iloc[0:0]
        trace = pd.DataFrame(columns=TRACE_COLUMNS)
        archives = []
        if incident.vehicle_key:
            candidates_for_bus = candidates[
                candidates.vehicle_key.eq(incident.vehicle_key)
                & (
                    candidates.last_in_service_ts.between(incident.start_ts, incident.end_ts)
                    | candidates.event_ts.between(incident.start_ts, incident.end_ts)
                )
            ].copy()
            if pd.notna(incident.radius_m):
                candidates_for_bus = candidates_for_bus[
                    _distance(candidates_for_bus.lat, candidates_for_bus.lon, incident) <= incident.radius_m
                ]
            trace, archives = _archive_trace(
                archive,
                incident.vehicle_key,
                incident.start_ts - 1800,
                incident.end_ts + 1800,
                community_archive,
            )
        local = trace[trace.ts.between(incident.start_ts, incident.end_ts)].copy()
        distances = _distance(local.lat, local.lon, incident)
        near = local[distances <= incident.radius_m] if pd.notna(incident.radius_m) else local.iloc[0:0]
        if trace.empty:
            nearest_fix = None
        else:
            closest = trace.loc[trace.ts.sub(incident.reference_ts).abs().idxmin()]
            nearest_fix = int(closest.ts) - incident.reference_ts
            traces.append(trace.assign(incident_id=incident.incident_id))
        if not incident.vehicle_key:
            status = "missing_vehicle_id"
        elif len(candidates_for_bus) > 1:
            status = "multiple_candidate_matches"
        elif len(candidates_for_bus) == 1:
            status = "unique_candidate_match"
        elif len(near):
            status = "gps_at_site_no_candidate_match"
        elif len(local):
            status = "gps_elsewhere_or_site_unspecified"
        elif not archives:
            status = "no_archive_for_search_window"
        else:
            status = "no_gps_in_search_window"
        event_id = candidates_for_bus.event_id.iat[0] if len(candidates_for_bus) == 1 else ""
        eligible = (
            bool(event_id)
            and bool(candidates_for_bus.observable.iat[0])
            and incident.source_kind in FAILURE_AUTHORITIES
            and incident.cause_class == "mechanical"
        )
        replay = []
        if static is not None and not trace.empty and all(name.endswith(".db") for name in archives):
            day_receipts = receipts[receipts.service_day.eq(str(service_day(incident.reference_ts)))]
            replay = _replay(trace, incident, mapping, depots, rules, day_receipts, manifest["feed"])
            replays.extend(replay)
        links.append(
            {
                "incident_id": incident.incident_id,
                "vehicle_id": incident.vehicle_key or "",
                "source_kind": incident.source_kind,
                "cause_class": incident.cause_class,
                "source_url": incident.source_url,
                "reported_at": incident.reported_at,
                "occurred_at": incident.occurred_at,
                "reference_kind": incident.reference_kind,
                "search_start": incident.start_at,
                "search_end": incident.end_at,
                "status": status,
                "vehicle_observed_on_report_day_in_release": (
                    incident.vehicle_key,
                    str(service_day(incident.reference_ts)),
                )
                in present
                or not candidates_for_bus.empty,
                "event_id": event_id,
                "candidate_matches": len(candidates_for_bus),
                "targeted_replay_matches": len(replay),
                "targeted_hold_matches": sum(event["tracked_stationary_hold"] for event in replay),
                "candidate_ids": "|".join(candidates_for_bus.event_id),
                "qualified_mechanical_positive": eligible,
                "archive_files": "|".join(archives),
                "event_service_day": str(service_day(incident.reference_ts)),
                "fixes_in_search_window": len(local),
                "fixes_near_reported_site": len(near),
                "distance_to_site_m": float(np.nanmin(distances))
                if len(distances) and np.isfinite(distances).any()
                else None,
                "closest_fix_seconds_from_reference": nearest_fix,
                "closest_fix_seconds_from_report": (
                    nearest_fix + incident.reference_ts - int(incident.reported_ts)
                    if nearest_fix is not None and pd.notna(incident.reported_ts)
                    else None
                ),
                "near_site_dwell_seconds": _site_dwell(local, incident),
                "first_fix_near_site_ist": datetime.fromtimestamp(near.ts.min(), DELHI).isoformat()
                if len(near)
                else None,
                "last_fix_near_site_ist": datetime.fromtimestamp(near.ts.max(), DELHI).isoformat()
                if len(near)
                else None,
            }
        )
    frame = pd.DataFrame(links)
    write_csv(frame, destination / "incident_links.csv")
    parquet(
        pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(columns=TRACE_COLUMNS),
        destination / "incident_traces.parquet",
    )
    if replays:
        parquet(pd.DataFrame(replays), destination / "targeted_replay.parquet")
    report = {
        "release": release.name,
        "reports": len(frame),
        "qualified_mechanical_positives": int(frame.qualified_mechanical_positive.sum()),
        "targeted_hold_matches": int(frame.targeted_hold_matches.sum()),
        "match_status": {str(k): int(v) for k, v in frame.status.value_counts().items()},
    }
    write_json(destination / "incident_linkage.json", report)
    return report


def assemble_verified_labels(links_file: Path, controls_file: Path | None, destination: Path):
    links = pd.read_csv(links_file, keep_default_na=False)
    selected = links[
        links.qualified_mechanical_positive.eq(True)
        & links.source_kind.isin(FAILURE_AUTHORITIES)
        & links.cause_class.eq("mechanical")
        & links.status.eq("unique_candidate_match")
        & links.event_id.ne("")
    ]
    positives = selected.groupby("event_id", as_index=False).agg(source_url=("source_url", "first"))
    controls = pd.DataFrame(columns=["event_id", "label", "source_url"])
    if controls_file:
        controls = pd.read_csv(controls_file, dtype=str, keep_default_na=False)
        if (
            not {"event_id", "label", "source_url"} <= set(controls)
            or not set(controls.label) <= CONTROL_LABELS
        ):
            raise ValueError(
                "Controls need an event_id, independently supported non-failure label and source_url"
            )
        if not controls.source_url.str.startswith("https://").all():
            raise ValueError("Each control requires an independent evidence URL")
        if controls.event_id.duplicated().any() or set(controls.event_id) & set(positives.event_id):
            raise ValueError("Control IDs must be unique and independent of positive incident matches")
    labeled = pd.concat([positives.assign(label="failure"), controls], ignore_index=True)
    write_csv(labeled, destination)
    return {"labels": destination, "verified_positive": len(positives), "independent_controls": len(controls)}
