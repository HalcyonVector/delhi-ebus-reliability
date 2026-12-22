"""Build the static JSON bundle that the analysis site reads.

The bundle holds aggregates, model scores and outcomes only. Vehicle identifiers are
dropped, except registrations already named by the public incident sources.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .storage import DELHI

# Hero grid: the Delhi NCR extent that holds 99.8% of the October sample fixes.
LAT0, LAT1, LON0, LON1 = 28.40, 28.88, 76.84, 77.36
CELL = 0.0016

FEATURE_LABELS = {
    "stop_distance_m": "Distance to nearest stop",
    "terminal_distance_m": "Distance to route terminus",
    "route_error_m": "Distance off the matched route",
    "route_progress": "Progress along the route",
    "local_hour_sin": "Time of day (sine)",
    "local_hour_cos": "Time of day (cosine)",
    "recent_samples": "Fixes in the last 10 minutes",
    "recent_gap_s": "Longest recent gap between fixes",
    "recent_stationary_share": "Share of recent fixes stationary",
    "recent_moving_speed_mps": "Recent moving speed",
    "recent_radius_m": "Recent spread of positions",
    "recent_displacement_m": "Recent net displacement",
    "trailing_dwell_s": "Dwell up to the anchor",
    "prior_route_changes": "Route-code changes before the anchor",
    "prior_trip_changes": "Trip-code changes before the anchor",
    "previous_stationary_share": "Earlier stationary share",
    "previous_displacement_m": "Earlier net displacement",
    "previous_radius_m": "Earlier spread of positions",
}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _round(value, digits=4):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), digits)


def _ist(ts: float) -> str:
    return datetime.fromtimestamp(ts, DELHI).strftime("%H:%M:%S")


def hero_grid(positions: pd.DataFrame) -> dict:
    """Hourly fix counts on a regular grid, as flat [x, y, count, ...] arrays."""
    frame = positions[positions.lat.between(LAT0, LAT1) & positions.lon.between(LON0, LON1)].drop_duplicates(
        ["vehicle_id", "ts"]
    )
    width = int(np.ceil((LON1 - LON0) / CELL))
    height = int(np.ceil((LAT1 - LAT0) / CELL))
    x = ((frame.lon - LON0) / CELL).astype(int).clip(0, width - 1)
    y = ((LAT1 - frame.lat) / CELL).astype(int).clip(0, height - 1)
    hour = pd.to_datetime(frame.ts, unit="s", utc=True).dt.tz_convert(DELHI).dt.hour
    grid = pd.DataFrame({"h": hour.to_numpy(), "x": x.to_numpy(), "y": y.to_numpy()})
    counts = grid.groupby(["h", "x", "y"]).size().rename("n").reset_index()
    vehicles = frame.assign(h=hour).groupby("h").vehicle_id.nunique()
    hours = []
    for h in range(24):
        part = counts[counts.h == h]
        hours.append(
            {
                "hour": h,
                "fixes": int(part.n.sum()),
                "vehicles": int(vehicles.get(h, 0)),
                "cells": part[["x", "y", "n"]].to_numpy().ravel().tolist(),
            }
        )
    return {
        "width": width,
        "height": height,
        "bounds": [LAT0, LAT1, LON0, LON1],
        "cell_degrees": CELL,
        "fixes": len(frame),
        "vehicles": int(frame.vehicle_id.nunique()),
        "hours": hours,
    }


def telemetry(manifest: pd.DataFrame, day: str) -> dict:
    part = manifest[manifest.service_day.astype(str) == day].sort_values("poll_ts")
    start = int(part.poll_ts.iloc[0])
    series = part[["poll_ts", "vehicle_count"]].to_numpy()
    counts = part.vehicle_count.reset_index(drop=True)
    baseline = counts.shift(1).rolling(10, min_periods=5).median()
    low = (counts < 0.2 * baseline) & (baseline >= 50)
    drops = []
    for index in low[low & ~low.shift(1, fill_value=False)].index:
        end = index
        while end + 1 < len(counts) and counts[end + 1] < 0.5 * baseline[index]:
            end += 1
        ts = int(part.poll_ts.iloc[index])
        drops.append(
            {
                "ts": ts,
                "ist": _ist(ts),
                "from": int(counts[max(index - 3, 0) : index].max()),
                "to": int(counts[index : end + 1].min()),
                "minutes": round((end - index + 1) * 0.5, 1),
            }
        )
    return {
        "day": day,
        "start_ist": _ist(start),
        "start_ts": start,
        "step_seconds": 30,
        "offsets": [int(ts - start) for ts, _ in series],
        "vehicles": [int(n) for _, n in series],
        "drops": drops,
    }


def pr_curve(scores: np.ndarray, target: np.ndarray, points: int = 120) -> list:
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], target[order]
    tp = np.cumsum(t)
    fp = np.cumsum(1 - t)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(t.sum(), 1)
    keep = np.unique(np.linspace(0, len(s) - 1, min(points, len(s))).astype(int))
    return [[_round(recall[i]), _round(precision[i]), _round(s[i])] for i in keep]


def model_block(directory: Path, name: str, threshold: float) -> dict:
    evaluation = _json(directory / "external_evaluation.json")
    predictions = pd.read_csv(directory / "external_predictions.csv")
    variant = evaluation["variants"]["all_different_day"]
    scores = predictions.score.to_numpy(float)
    target = predictions.target.to_numpy(int)
    return {
        "name": name,
        "model_sha256": evaluation["model_sha256"],
        "threshold": _round(threshold, 6),
        "metrics": {
            k: _round(variant[k])
            for k in ["precision", "recall", "average_precision", "roc_auc", "brier_score", "prevalence"]
        },
        "design_weighted_ap": _round(variant["design_weighted"]["average_precision"]),
        "confusion": variant["confusion"],
        "unseen": {
            k: _round(evaluation["variants"]["different_day_and_unseen_vehicle"][k])
            for k in ["events", "positive", "precision", "recall", "average_precision"]
        },
        "curve": pr_curve(scores, target),
        "windows": [
            [_round(score, 5), int(t), outcome[:1]]
            for score, t, outcome in zip(scores, target, predictions.outcome)
        ],
    }


def incident_context(
    gtfs: Path, lat0: float, lon0: float, route_ids: list[str], radius: float = 1300.0
) -> dict:
    """Stops, route names and route geometry from the static GTFS around a point."""
    import zipfile

    def local(lat, lon):
        return (
            (lon - lon0) * np.pi * 6371000 * np.cos(np.radians(lat0)) / 180,
            (lat - lat0) * np.pi * 6371000 / 180,
        )

    with zipfile.ZipFile(gtfs) as archive:
        stops = pd.read_csv(archive.open("stops.txt"), dtype={"stop_id": str})
        routes = pd.read_csv(archive.open("routes.txt"), dtype=str)
        trips = pd.read_csv(archive.open("trips.txt"), dtype=str, usecols=["route_id", "shape_id"])
        shapes = pd.read_csv(archive.open("shapes.txt"), dtype={"shape_id": str})
    x, y = local(stops.stop_lat, stops.stop_lon)
    stops = stops.assign(x=x, y=y, d=np.hypot(x, y))
    near = stops[(stops.x.abs() < radius) & (stops.y.abs() < radius)].sort_values("d")
    named = near.drop_duplicates("stop_name").head(9)
    route_rows = routes[routes.route_id.isin(route_ids)]
    lines = []
    for route_id, shape_id in (
        trips[trips.route_id.isin(route_ids)].drop_duplicates("route_id").itertuples(index=False)
    ):
        shape = shapes[shapes.shape_id == shape_id].sort_values("shape_pt_sequence")
        sx, sy = local(shape.shape_pt_lat, shape.shape_pt_lon)
        keep = (np.abs(sx) < radius * 1.2) & (np.abs(sy) < radius * 1.2)
        lines.append(
            {"route_id": route_id, "points": [[round(a), round(b)] for a, b in zip(sx[keep], sy[keep])]}
        )
    return {
        "nearest_stop": named.iloc[0].stop_name if len(named) else None,
        "nearest_stop_m": _round(named.iloc[0].d, 0) if len(named) else None,
        "stops": [{"name": r.stop_name, "x": round(r.x), "y": round(r.y)} for r in named.itertuples()],
        "routes": [
            {"route_id": r.route_id, "name": r.route_short_name, "description": r.route_desc}
            for r in route_rows.itertuples()
        ],
        "lines": lines,
    }


def busiest_routes(positions: pd.DataFrame, gtfs: Path, count: int = 5) -> list:
    """Routes with the most sampled buses on the hero day, labelled at the median fix."""
    import zipfile

    if not gtfs.exists():
        return []
    with zipfile.ZipFile(gtfs) as archive:
        names = pd.read_csv(archive.open("routes.txt"), dtype=str).set_index("route_id")
    frame = positions.dropna(subset=["route_id"]).astype({"route_id": str})
    frame = frame[frame.lat.between(LAT0, LAT1) & frame.lon.between(LON0, LON1)]
    top = frame.groupby("route_id").vehicle_id.nunique().sort_values(ascending=False).head(count)
    rows = []
    for route_id, buses in top.items():
        part = frame[frame.route_id == route_id]
        name = names.route_short_name.get(route_id, route_id)
        rows.append(
            {
                "route_id": route_id,
                "name": name,
                "description": names.route_desc.get(route_id),
                "buses": int(buses),
                "lat": _round(part.lat.median(), 5),
                "lon": _round(part.lon.median(), 5),
            }
        )
    return rows


def build(
    root: Path, data: Path, destination: Path, hero_day: str = "2026-10-28", gtfs: Path | None = None
) -> Path:
    backfill = root / "october-backfill"
    gtfs = gtfs or data / "inputs" / "delhi-static.zip"
    release = _json(backfill / "current.json")["release"]
    rel = backfill / "releases" / release
    findings = _json(backfill / "analysis" / "findings.json")

    vehicle_days = pd.read_parquet(rel / "vehicle_days.parquet")
    eligible = vehicle_days[vehicle_days.eligible]
    events = pd.read_parquet(rel / "events.parquet")
    manifest = pd.read_parquet(rel / "fetch_manifest.parquet")

    positions = pd.concat(
        pd.read_parquet(p, columns=["vehicle_id", "ts", "lat", "lon", "route_id"])
        for p in sorted((data / "parquet" / "stack_archive_sample" / hero_day).glob("positions-*.parquet"))
    )

    days = (
        eligible.groupby("service_day")
        .agg(
            vehicles=("vehicle_id", "size"),
            median_km=("daily_km", "median"),
            q1_km=("daily_km", lambda s: s.quantile(0.25)),
            q3_km=("daily_km", lambda s: s.quantile(0.75)),
            median_hours=("service_hours", "median"),
            service_km=("service_km", "sum"),
            max_c=("daily_max_c", "median"),
            midday_depot_minutes=("midday_depot_minutes", "mean"),
        )
        .reset_index()
    )
    days["weekday"] = pd.to_datetime(days.service_day).dt.day_name()
    hot_days = int((days.max_c >= 40).sum())
    # Within-vehicle change: each bus-day against that bus's own October median.
    own = eligible.groupby("vehicle_id").daily_km.transform("median")
    within = (eligible.daily_km - own).groupby(eligible.service_day).median()

    pilot_reviewed = pd.read_csv(root / "october-pilot" / "review" / "reviewed.csv")
    audit = _json(backfill / "audit" / "audit.json")
    windows = pd.read_csv(backfill / "audit" / "reviewed_windows.csv")
    bands = (
        windows[windows.anchor_in_service.astype(bool)]
        .groupby(["time_stratum", "outcome"])
        .size()
        .unstack(fill_value=0)
    )

    pilot_eval = _json(root / "october-validation" / "followup-evaluation" / "external_evaluation.json")
    random_model = _json(backfill / "random-window-model" / "model.json")
    pilot_model = _json(root / "october-pilot" / "followup" / "model.json")
    predictor = random_model["predictor"]
    coefficients = sorted(
        (
            {"feature": FEATURE_LABELS.get(f, f), "weight": _round(w)}
            for f, w in zip(random_model["features"], predictor["weights"])
        ),
        key=lambda row: -abs(row["weight"]),
    )

    links = pd.read_csv(root / "public-incident-linkage" / "incident_links.csv")
    linkage = _json(root / "public-incident-linkage" / "incident_linkage.json")
    traces = pd.read_parquet(root / "public-incident-linkage" / "incident_traces.parquet")
    replay = pd.read_parquet(root / "public-incident-linkage" / "targeted_replay.parquet")
    site = links.set_index("incident_id").loc["dtp-2116023892078907638"]
    trace = traces[traces.incident_id == "dtp-2116023892078907638"].sort_values("ts")
    reported = pd.Timestamp(site.reported_at).timestamp()
    fired = replay.iloc[0]
    context = (
        incident_context(
            gtfs, fired.lat, fired.lon, sorted({str(fired.route_id), *trace.route_id.astype(str)})
        )
        if gtfs.exists()
        else None
    )

    toronto = _json(root / "toronto-gps-audit" / "metrics.json")
    benchmarks = []
    for key, label, outcome in [
        ("tsinghua-ev-battery", "EV battery faults", "Engineer-confirmed battery faults, vehicle level"),
        ("scania-aps", "Scania air pressure system", "Manufacturer-labelled APS failures"),
        ("scania-component-x", "Scania Component X repairs", "Workshop repair within 48 time units"),
    ]:
        metrics = _json(root / key / "metrics.json")["test"]
        benchmarks.append(
            {
                "key": key,
                "label": label,
                "outcome": outcome,
                "events": metrics["events"],
                "positive": metrics["positive"],
                "prevalence": _round(metrics["prevalence"]),
                "average_precision": _round(metrics["average_precision"]),
                "precision": _round(metrics["precision"]),
                "recall": _round(metrics["recall"]),
            }
        )

    bundle = {
        "generated_at": datetime.now(DELHI).isoformat(timespec="seconds"),
        "release": release,
        "synthetic": findings["synthetic"],
        "summary": {
            "vehicle_days": len(vehicle_days),
            "eligible_vehicle_days": len(eligible),
            "service_days": int(eligible.service_day.nunique()),
            "matched_service_km": _round(eligible.service_km.sum(), 1),
            "routes": int(eligible.dominant_route.nunique()),
            "candidate_events": len(events),
            "candidate_status": events.status.value_counts().to_dict(),
            "sample": "Deterministic 1-in-16 vehicle cohort of the public DTC archive",
        },
        "hero": {"day": hero_day, **hero_grid(positions), "routes": busiest_routes(positions, gtfs)},
        "telemetry": telemetry(manifest, "2026-10-15"),
        "pilot_review": {
            "day": "2026-10-15",
            "candidates": len(pilot_reviewed),
            "labels": pilot_reviewed.label.value_counts().to_dict(),
            "route_code_changes": 303,
            "continued_after_route_change": 206,
        },
        "audit": {
            "dates": audit["dates"],
            "population": audit["population_route_tagged_anchors"],
            "sampled": audit["reviewed_windows"],
            "service_supported": audit["gps_supported_service_windows"],
            "outcomes": audit["outcomes"],
            "weighted_shares": {k: _round(v) for k, v in audit["population_weighted_outcome_shares"].items()},
            "holds_near_terminus": 80,
            "holds_off_stop_and_terminus": 21,
            "insufficient_followup": audit["insufficient_followup_coverage"],
            "fleet_outage_overlap": audit["fleet_outage_overlap"],
            "bands": {band: row.to_dict() for band, row in bands.iterrows()},
        },
        "models": {
            "test_dates": _json(backfill / "random-window-model-test" / "external_evaluation.json")["dates"],
            "windows": 474,
            "positives": 61,
            "dwell_rule": {
                "precision": 0.5,
                "recall": _round(20 / 61),
                "average_precision": 0.2504,
                "flagged": 40,
            },
            "pilot": model_block(
                backfill / "candidate-model-audit", "Frozen October pilot model", pilot_model["threshold"]
            ),
            "random": model_block(
                backfill / "random-window-model-test", "Random-window model", random_model["threshold"]
            ),
            "gain_interval": [-0.015, 0.259],
            "bootstrap_resamples": 1500,
            "development_cv": {
                k: {m: _round(v[m]) for m in ["average_precision", "precision", "recall"]}
                for k, v in random_model["development_cv"].items()
            },
            "coefficients": coefficients,
            "pilot_history": [
                {
                    "label": "Pilot vehicle holdout, Oct 15",
                    "cases": 74,
                    "positive": 13,
                    "ap": 0.759,
                    "precision": 0.733,
                    "recall": 0.846,
                },
                {
                    "label": "Oct 16, all evaluable candidates",
                    "cases": pilot_eval["variants"]["all_different_day"]["events"],
                    "positive": pilot_eval["variants"]["all_different_day"]["positive"],
                    "ap": _round(pilot_eval["variants"]["all_different_day"]["average_precision"], 3),
                    "precision": _round(pilot_eval["variants"]["all_different_day"]["precision"], 3),
                    "recall": _round(pilot_eval["variants"]["all_different_day"]["recall"], 3),
                },
                {
                    "label": "Oct 16, unseen vehicles",
                    "cases": pilot_eval["variants"]["different_day_and_unseen_vehicle"]["events"],
                    "positive": pilot_eval["variants"]["different_day_and_unseen_vehicle"]["positive"],
                    "ap": _round(
                        pilot_eval["variants"]["different_day_and_unseen_vehicle"]["average_precision"], 3
                    ),
                    "precision": _round(
                        pilot_eval["variants"]["different_day_and_unseen_vehicle"]["precision"], 3
                    ),
                    "recall": _round(pilot_eval["variants"]["different_day_and_unseen_vehicle"]["recall"], 3),
                },
            ],
        },
        "incident": {
            "id": site.name,
            "vehicle": site.vehicle_id,
            "place": "opposite SDA Market, Outer Ring Road",
            "source": site.source_url,
            "reported_ist": _ist(reported),
            "reported_ts": int(reported),
            "fixes_in_window": int(site.fixes_in_search_window),
            "fixes_near_site": int(site.fixes_near_reported_site),
            "hold_seconds": int(site.near_site_dwell_seconds),
            "signal_fired_ist": _ist(fired.event_ts),
            "signal_fired_ts": int(fired.event_ts),
            "signal_lat": _round(fired.lat, 6),
            "signal_lon": _round(fired.lon, 6),
            "legacy_candidates": int(site.candidate_matches),
            "signal_route": str(fired.route_id),
            "context": context,
            "trace": [
                [int(ts - reported), _round(lat, 6), _round(lon, 6), _round(speed, 2)]
                for ts, lat, lon, speed in trace[["ts", "lat", "lon", "speed"]].itertuples(index=False)
            ],
        },
        "ledger": {
            "reports": linkage["reports"],
            "mechanical_positives": linkage["qualified_mechanical_positives"],
            "status": linkage["match_status"],
            "rows": [
                {
                    "source": row.source_kind,
                    "vehicle": row.vehicle_id if isinstance(row.vehicle_id, str) else None,
                    "reported": str(row.reported_at)[:16] if isinstance(row.reported_at, str) else None,
                    "status": row.status,
                    "url": row.source_url,
                }
                for row in links.itertuples()
            ],
        },
        "heat": {
            "threshold_c": 40,
            "days_at_threshold": hot_days,
            "days": [
                {
                    "day": r.service_day,
                    "weekday": r.weekday,
                    "vehicles": int(r.vehicles),
                    "median_km": _round(r.median_km, 1),
                    "q1_km": _round(r.q1_km, 1),
                    "q3_km": _round(r.q3_km, 1),
                    "median_hours": _round(r.median_hours, 2),
                    "max_c": _round(r.max_c, 1),
                    "within_vehicle_km": _round(within.get(r.service_day), 1),
                    "midday_depot_minutes": _round(r.midday_depot_minutes, 2),
                }
                for r in days.itertuples()
            ],
        },
        "gates": {
            "fuel": findings["fuel_gate"],
            "verified_positives": linkage["qualified_mechanical_positives"],
            "toronto": {
                "fault_records": toronto["equipment_fault_delay_candidates"],
                "vehicles": toronto["candidate_vehicles"],
                "faults_through": toronto["dispatch_through_local_date"],
                "gps_from": toronto["gps_first_success_utc"][:10],
                "linked": 0,
            },
        },
        "benchmarks": benchmarks,
    }
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "analysis.json"
    output.write_text(json.dumps(bundle, separators=(",", ":"), default=str), encoding="utf-8")
    return output
