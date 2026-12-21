import json
import logging
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .enrichment import Depots, Registry, observation_hours
from .events import FEATURES, detect, mark_replacements, score, tracked_holds
from .gtfs import GTFS
from .reconstruct import FeedHealth, Rules, midday_visits, reconstruct_vehicle
from .storage import DELHI, atomic_path, day_start, iso, partition_paths, write_json

LOG = logging.getLogger(__name__)
BASE = ["feed", "service_day", "vehicle_id"]
DAY_COLUMNS = BASE + [
    "fuel",
    "fuel_confidence",
    "fuel_source",
    "fuel_evidence",
    "operator",
    "depot_id",
    "depot_basis",
    "first_service_ts",
    "last_service_ts",
    "service_hours",
    "service_km",
    "daily_km",
    "match_share",
    "start_hour",
    "vehicle_age_years",
    "feed_coverage",
    "coverage_mode",
    "eligible",
    "observations",
    "normal_service_hours",
    "service_hours_fraction",
    "midday_depot_visits",
    "midday_depot_minutes",
    "daily_max_c",
    "mean_in_service_c",
    "weather_hours",
    "failures",
    "probable_failures",
    "reviewed_failures",
    "candidate_events",
    "failures_per_10000_km",
    "km_per_failure",
    "dominant_route",
]
EVENT_COLUMNS = (
    BASE
    + [
        "event_id",
        "route_id",
        "pattern_id",
        "event_ts",
        "last_in_service_ts",
        "lat",
        "lon",
        "coverage_mode",
        "observable",
        "quick_descriptor_continuation",
        "fleet_wide_gap",
        "tracked_stationary_hold",
        "fuel",
        "fuel_confidence",
        "operator",
        "depot_id",
        "eligible",
    ]
    + FEATURES
)
EXPOSURE_COLUMNS = BASE + [
    "route_id",
    "hour_ts",
    "hour_local",
    "exposure_km",
    "service_hours",
    "temperature_c",
    "fuel",
    "fuel_confidence",
    "operator",
    "depot_id",
    "vehicle_age_years",
    "eligible",
    "failures",
]
DUTY_COLUMNS = BASE + [
    "duty_id",
    "start_ts",
    "end_ts",
    "depot_out",
    "depot_in",
    "service_hours",
    "service_km",
]
TRACE_COLUMNS = [
    "event_id",
    "ts",
    "lat",
    "lon",
    "speed",
    "route_id",
    "trip_id",
    "depot_id",
    "in_service",
    "progress",
    "stop_m",
]


def current_release(output: Path):
    pointer = json.loads((output / "current.json").read_text(encoding="utf-8"))
    return output / "releases" / pointer["release"]


def parquet(frame, path):
    with atomic_path(path) as temporary:
        frame.to_parquet(temporary, index=False, compression="zstd")


def vehicles(path: Path):
    """Read sorted exported rows one batch at a time and keep split vehicles together."""
    pending = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65_536):
        frame = batch.to_pandas()
        if pending is not None:
            frame = pd.concat([pending, frame], ignore_index=True)
        last = frame.vehicle_id.iat[-1]
        mask = frame.vehicle_id.eq(last)
        yield from frame[~mask].groupby("vehicle_id", sort=False)
        pending = frame[mask]
    if pending is not None:
        yield pending.vehicle_id.iat[-1], pending


def weather_series(path):
    if path is None:
        return pd.Series(dtype=float)
    frame = pd.read_csv(path)
    if frame.hour_ts.duplicated().any():
        raise ValueError("Weather must contain at most one value per hour")
    return frame.set_index("hour_ts").temperature_c


def time_exposure(trace, weather):
    observed = trace[trace.service_seconds > 0][["route_id", "ts", "service_seconds", "service_m"]].copy()
    if observed.empty:
        return observed.assign(hour_ts=pd.Series(dtype=int), hour_local=pd.Series(dtype=int))
    end = observed.ts.to_numpy()
    duration = observed.service_seconds.to_numpy()
    hours = observation_hours(end - 1)
    prev = np.maximum(0, hours - (end - duration))
    # Split distance and delivered seconds proportionally at hourly boundaries.
    crossing = prev > 0
    previous = observed[crossing].copy()
    previous["hour_ts"] = hours[crossing] - 3600
    previous["service_m"] *= prev[crossing] / duration[crossing]
    previous["service_seconds"] = prev[crossing]
    observed["hour_ts"] = hours
    observed["service_m"] *= (duration - prev) / duration
    observed["service_seconds"] = duration - prev
    if crossing.any():
        observed = pd.concat([previous, observed], ignore_index=True)
    bins = observed.groupby(["route_id", "hour_ts"], as_index=False)[["service_m", "service_seconds"]].sum()
    bins["temperature_c"] = bins.hour_ts.map(weather)
    bins["hour_local"] = ((bins.hour_ts + 19_800) // 3600) % 24
    bins["exposure_km"] = bins.service_m / 1000
    bins["service_hours"] = bins.service_seconds / 3600
    return bins


def analyze_day(source, day, position_path, poll_path, gtfs, registry, depots, weather, history, rules):
    polls = pd.read_parquet(poll_path)
    health = FeedHealth(polls, day, rules)
    observation_day = day_start(day)
    weather_values = weather.reindex(np.arange(observation_day, observation_day + 86_400, 3_600))
    daily_max = float(weather_values.max()) if weather_values.notna().sum() >= 22 else np.nan
    day_rows, candidates, traces, starts, exposure, duties = [], [], [], [], [], []
    for vehicle, frame in vehicles(position_path):
        trace, duty_rows = reconstruct_vehicle(frame, gtfs, depots, rules)
        trace.attrs["day"] = str(day)
        mapped = trace[trace.in_service]
        route_ids = mapped.route_id.map(lambda item: gtfs.routes[item].name if item in gtfs.routes else item)
        fleet = registry.match(source, vehicle, day, route_ids.tolist())
        eligible_history = [
            entry
            for entry in history[vehicle]
            if (day - entry[0]).days <= 56 and (day.weekday() >= 5) == (entry[0].weekday() >= 5)
        ]
        end_baseline = (
            float(np.median([row[2] for row in eligible_history]))
            if (len(eligible_history) >= rules.early_history_days)
            else None
        )
        normal_hours = (
            float(np.median([row[1] for row in eligible_history])) if end_baseline is not None else np.nan
        )
        bins = time_exposure(trace, weather)
        start, end = (int(mapped.ts.min()), int(mapped.ts.max())) if len(mapped) else (None, None)
        tagged = trace.route_id.ne("") & trace.depot_id.eq("")
        match_share = float(trace.in_service.sum() / tagged.sum()) if tagged.any() else 0.0
        service_hours = float(trace.service_seconds.sum() / 3600)
        service_km = float(trace.service_m.sum() / 1000)
        eligible = bool(health.eligible and match_share >= rules.match_share_min and service_km > 0)
        if eligible and end is not None:
            history[vehicle] = (
                eligible_history
                + [
                    row
                    for row in history[vehicle]
                    if (day - row[0]).days <= 56 and row not in eligible_history
                ]
                + [(day, service_hours, end - observation_day)]
            )
        depot = fleet.depot_id or next(
            (
                duty["depot_out"] or duty["depot_in"]
                for duty in duty_rows
                if duty["depot_out"] or duty["depot_in"]
            ),
            None,
        )
        gtfs_operators = {
            gtfs.routes[route].operator
            for route in mapped.route_id.unique()
            if route in gtfs.routes and gtfs.routes[route].operator != "unknown"
        }
        operator = fleet.operator or (
            "DTC"
            if source.startswith("stack_archive")
            else (next(iter(gtfs_operators)) if len(gtfs_operators) == 1 else "unknown")
        )
        meta = {"feed": source, "service_day": str(day), "vehicle_id": vehicle}
        context = {
            "fuel": fleet.fuel,
            "fuel_confidence": fleet.confidence,
            "operator": operator,
            "depot_id": depot,
            "eligible": eligible,
        }
        age = fleet.age(day)
        midday_count, midday_minutes = midday_visits(trace)
        known = bins.dropna(subset="temperature_c") if not bins.empty else bins
        mean = float(np.average(known.temperature_c, weights=known.service_seconds)) if len(known) else np.nan
        dominant = bins.groupby("route_id").service_m.sum().idxmax() if len(bins) else None
        day_rows.append(
            {
                **meta,
                **context,
                "fuel_source": fleet.source,
                "fuel_evidence": fleet.kind,
                "depot_basis": "registry" if fleet.depot_id else "observed_geofence" if depot else "unknown",
                "first_service_ts": start,
                "last_service_ts": end,
                "service_hours": service_hours,
                "service_km": service_km,
                "daily_km": float(trace.observed_m.sum() / 1000),
                "match_share": match_share,
                "start_hour": datetime.fromtimestamp(start, DELHI).hour if start else None,
                "vehicle_age_years": age,
                "feed_coverage": health.service_coverage,
                "coverage_mode": health.mode,
                "observations": len(trace),
                "normal_service_hours": normal_hours,
                "service_hours_fraction": service_hours / normal_hours if normal_hours > 0 else np.nan,
                "midday_depot_visits": midday_count,
                "midday_depot_minutes": midday_minutes,
                "daily_max_c": daily_max,
                "mean_in_service_c": mean,
                "weather_hours": int(weather_values.notna().sum()),
                "dominant_route": dominant,
            }
        )
        events, windows, run_starts = detect(trace, health, rules, source, day, vehicle, end_baseline)
        hold_events, hold_windows = tracked_holds(trace, health, rules, source, day, vehicle)
        events.extend(hold_events)
        windows.extend(hold_windows)
        candidates.extend(dict(event, **context) for event in events)
        traces.extend(windows)
        starts.extend(run_starts)
        duties.extend(dict(duty, **meta) for duty in duty_rows)
        if len(bins):
            exposure.append(bins.assign(**meta, **context, vehicle_age_years=age))
    mark_replacements(candidates, starts)
    return (
        day_rows,
        candidates,
        traces,
        exposure,
        duties,
        {
            "service_day": str(day),
            "feed": source,
            "position_file": position_path.name,
            "poll_file": poll_path.name,
            "service_coverage": health.service_coverage,
            "coverage_mode": health.mode,
            "polls": len(polls),
            "valid_polls": int(polls.status.isin(["ok", "archive"]).sum()),
            "typical_vehicles_per_poll": float(polls.vehicle_count.median()) if len(polls) else 0,
            "source_urls": sorted(polls.source_url.dropna().unique().tolist()),
            "licenses": sorted(polls.license.dropna().unique().tolist()),
            "archive_sampling": sorted(
                polls.loc[polls.status.eq("archive"), "message"].dropna().unique().tolist()
            ),
            "source_payloads": int(polls.raw_sha256.nunique()),
            "archive_payload_sha256": sorted(
                polls.loc[polls.status.eq("archive"), "raw_sha256"].dropna().unique()
            ),
            "parquet_sha256": _fingerprint(position_path) | _fingerprint(poll_path),
        },
        polls.assign(service_day=str(day)),
    )


def metrics(days, exposure, events, scored):
    failure = (
        events.status.isin(["probable_failure", "reviewed_failure"]) & events.observable & events.eligible
    )
    accepted = events[failure].copy()
    grouped = accepted.groupby(BASE).size()
    indices = pd.MultiIndex.from_frame(days[BASE])
    days["failures"] = grouped.reindex(indices, fill_value=0).to_numpy()
    for status, field in (
        ("probable_failure", "probable_failures"),
        ("reviewed_failure", "reviewed_failures"),
    ):
        days[field] = (
            accepted[accepted.status.eq(status)]
            .groupby(BASE)
            .size()
            .reindex(indices, fill_value=0)
            .to_numpy()
        )
    days["candidate_events"] = events.groupby(BASE).size().reindex(indices, fill_value=0).to_numpy()
    days["failures"] = days.failures.astype("Int64").where(days.eligible.astype(bool) & scored)
    days["failures_per_10000_km"] = days.failures * 10_000 / days.service_km.where(days.service_km > 0)
    days["km_per_failure"] = days.service_km / days.failures.where(days.failures > 0)
    if len(accepted) and len(exposure):
        accepted["hour_ts"] = observation_hours(accepted.last_in_service_ts.to_numpy())
        # Exposure intervals are half-open. Fall back to the preceding hour at an exact hour edge.
        key = BASE + ["route_id", "hour_ts"]
        bins = pd.MultiIndex.from_frame(exposure[key])
        missing = ~pd.MultiIndex.from_frame(accepted[key]).isin(bins)
        exact = accepted.last_in_service_ts.eq(accepted.hour_ts)
        accepted.loc[missing & exact, "hour_ts"] -= 3600
        counts = accepted.groupby(key).size()
        unattached = int(counts[~counts.index.isin(bins)].sum())
        if unattached:
            LOG.warning("%d accepted events have no exposure in their route-hour bin", unattached)
        exposure["failures"] = counts.reindex(bins, fill_value=0).to_numpy()
    else:
        exposure["failures"] = 0
    exposure["failures"] = exposure.failures.astype("Int64").where(exposure.eligible.astype(bool) & scored)
    return days, exposure


def _fingerprint(path: Path | None):
    if path is None:
        return None
    paths = sorted(path.glob("*.txt")) if path.is_dir() else [path]
    output = {}
    for item in paths:
        with item.open("rb") as stream:
            output[item.name] = file_digest(stream, "sha256").hexdigest()
    return output


def run(
    root: Path,
    output: Path,
    source: str,
    static: Path,
    static_source: str,
    registry_path: Path | None,
    depot_path: Path | None,
    weather_path: Path | None,
    rules: Rules,
    *,
    end: date | None = None,
    model=None,
    labels=None,
):
    if model is not None and source.removesuffix("_sample") not in {
        item.removesuffix("_sample") for item in model.metadata["feeds"]
    }:
        raise ValueError("The classifier must have evaluation data from the feed being processed.")
    base = root / "parquet" / source
    partitions = sorted(path.parent for path in base.glob("*/current.json"))
    if end:
        partitions = [path for path in partitions if date.fromisoformat(path.name) <= end]
    if not partitions:
        raise ValueError(f"No exported Parquet partitions for {source}")
    gtfs, registry, depots = GTFS(static), Registry(registry_path), Depots(depot_path)
    weather = weather_series(weather_path)
    release_id = uuid4().hex
    release = output / "releases" / release_id
    release.mkdir(parents=True)
    day_frames, event_frames, exposures, duty_frames, metadata, fetch_receipts = [], [], [], [], [], []
    history = defaultdict(list)
    for partition in partitions:
        day = date.fromisoformat(partition.name)
        LOG.info("Reconstructing %s %s", source, day)
        positions, polls = partition_paths(partition)
        days, events, traces, bins, duties, meta, receipts = analyze_day(
            source,
            day,
            positions,
            polls,
            gtfs,
            registry,
            depots,
            weather,
            history,
            rules,
        )
        day_frames.append(pd.DataFrame(days, columns=DAY_COLUMNS))
        event_frames.append(pd.DataFrame(events, columns=EVENT_COLUMNS))
        if bins:
            exposures.append(pd.concat(bins, ignore_index=True).reindex(columns=EXPOSURE_COLUMNS))
        duty_frames.append(pd.DataFrame(duties, columns=DUTY_COLUMNS))
        if traces:
            parquet(
                pd.concat(traces, ignore_index=True).reindex(columns=TRACE_COLUMNS),
                release / "event_traces" / f"{day}.parquet",
            )
        metadata.append(meta)
        fetch_receipts.append(receipts)
    day_table = pd.concat(day_frames, ignore_index=True)
    event_table = score(pd.concat(event_frames, ignore_index=True), model, labels)
    if labels is not None and (unknown := set(labels.index) - set(event_table.event_id)):
        LOG.warning("%d review labels do not match any candidate in this release", len(unknown))
    exposure = (
        pd.concat(exposures, ignore_index=True) if exposures else pd.DataFrame(columns=EXPOSURE_COLUMNS)
    )
    day_table, exposure = metrics(day_table, exposure, event_table, model is not None)
    for name, frame in (
        ("vehicle_days", day_table),
        ("events", event_table),
        ("exposure", exposure),
        ("duties", pd.concat(duty_frames, ignore_index=True)),
        ("fetch_manifest", pd.concat(fetch_receipts, ignore_index=True)),
    ):
        parquet(frame, release / f"{name}.parquet")
    manifest = {
        "release": release_id,
        "created_at": iso(datetime.now(DELHI).timestamp()),
        "feed": source,
        "synthetic": source == "demo",
        "rules": asdict(rules),
        "static_gtfs_source": static_source,
        "inputs_sha256": {
            "static_gtfs": _fingerprint(static),
            "registry": _fingerprint(registry_path),
            "depots": _fingerprint(depot_path),
            "weather": _fingerprint(weather_path),
        },
        "partitions": metadata,
        "classifier": model.metadata if model is not None else None,
        "reviews": int(event_table.review_label.ne("").sum()),
        "vehicle_days": len(day_table),
        "events": len(event_table),
    }
    write_json(release / "manifest.json", manifest)
    write_json(output / "current.json", {"release": release_id})
    return release


def event_traces(release: Path, event_ids, days=None):
    paths = (release / "event_traces").glob("*.parquet")
    parts = [
        pd.read_parquet(path, filters=[("event_id", "in", list(event_ids))])
        for path in paths
        if days is None or path.stem in days
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TRACE_COLUMNS)
