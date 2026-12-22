"""Train a GPS model of TTC operator-recorded equipment disruptions."""

from bisect import bisect_left
from contextlib import ExitStack, closing
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .followup import _estimate, _interval, _metrics, _select_threshold
from .storage import TORONTO, Store, atomic_path, connect_readonly, service_day, write_json
from .ttc import HISTORY_SECONDS, read_dispatch

SEED = 42
MOVING_DISTANCE_M = 150
INCIDENT_CLEARANCE_SECONDS = 1800
FEATURES = (
    "fix_count",
    "last_fix_age_s",
    "longest_gap_s",
    "travel_m",
    "displacement_m",
    "median_speed_mps",
    "slow_segment_fraction",
    "trailing_dwell_s",
)


def _step_distances(points):
    lat = np.deg2rad(points[:, 1])
    lon = np.deg2rad(points[:, 2])
    haversine = np.sin(np.diff(lat) / 2) ** 2 + (
        np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2
    )
    return 12_742_000 * np.arcsin(np.sqrt(haversine.clip(0, 1)))


def _features(fixes, cutoff):
    points = np.asarray(fixes, dtype=float)
    if len(points) < 3:
        return None
    elapsed = np.diff(points[:, 0])
    gap = cutoff - points[-1, 0]
    if not 0 < gap <= 180 or elapsed.max() > 240 or elapsed.sum() < 120:
        return None
    distance = _step_distances(points)
    speed = distance / elapsed
    if speed.max() > 42:
        return None
    trailing_dwell = 0
    for step, duration in zip(distance[::-1], elapsed[::-1], strict=True):
        if step > 35:
            break
        trailing_dwell += duration
    return dict(
        zip(
            FEATURES,
            (
                len(points),
                gap,
                elapsed.max(),
                distance.sum(),
                _step_distances(points[[0, -1]])[0],
                np.median(speed),
                (speed < 1).mean(),
                trailing_dwell,
            ),
            strict=True,
        )
    )


def _trace(databases, vehicle, route, start, stop):
    fixes = {}
    for database in databases:
        for ts, lat, lon in database.execute(
            """SELECT ts,lat,lon FROM positions
               WHERE vehicle_id=? AND route_id=? AND ts>=? AND ts<?
                 AND timestamp_kind='vehicle' AND coalesce(trip_id,'')<>''""",
            (vehicle, route, start, stop),
        ):
            fixes[int(ts)] = (int(ts), lat, lon)
    return [fixes[ts] for ts in sorted(fixes)]


def _continued_service(fixes, cutoff):
    if len(fixes) < 3 or fixes[-1][0] - cutoff < 120 or fixes[0][0] - cutoff > 180:
        return False
    points = np.asarray(fixes, dtype=float)
    steps = _step_distances(points)
    return (steps / np.diff(points[:, 0])).max() <= 42 and steps.sum() >= MOVING_DISTANCE_M


def _digest(value):
    return sha256(value.encode()).digest()


def modeling_windows(delays: Path, gps: Path, links_path: Path):
    links = pd.read_parquet(links_path)
    # Keep one row from each cluster of repeated reports for a vehicle.
    prioritize = links.sort_values(["vehicle_id", "reported_at", "incident_id"])
    repeated = prioritize.groupby("vehicle_id").reported_at.diff().dt.total_seconds().le(1800)
    cases = prioritize.loc[~repeated & prioritize.status.eq("trace_matched")].sort_values(
        ["reported_at", "incident_id"]
    )
    dispatch, meta = read_dispatch(delays)
    occupied = {
        vehicle: sorted(int(t.timestamp()) for t in records.reported_at)
        for vehicle, records in dispatch.groupby("vehicle_id")
    }
    complete_until = datetime.combine(
        date.fromisoformat(meta["dispatch_through_local_date"]) + timedelta(days=1),
        time.min,
        tzinfo=TORONTO,
    ).timestamp()
    store = Store(gps, "ttc")
    result = []
    recent_control = {}
    with ExitStack() as stack:
        databases = {}
        for case in cases.itertuples(index=False):
            cutoff = int(case.reported_at.timestamp())
            if cutoff + INCIDENT_CLEARANCE_SECONDS >= complete_until:
                continue
            start, stop = cutoff - HISTORY_SECONDS, cutoff + HISTORY_SECONDS
            days = sorted({service_day(start, TORONTO), service_day(stop, TORONTO)})
            for day in days:
                path = store.spool(day)
                if day not in databases and path.is_file():
                    connection = stack.enter_context(closing(connect_readonly(path)))
                    connection.execute("BEGIN")
                    databases[day] = connection
            partitions = [databases[day] for day in days if day in databases]
            positive = _features(_trace(partitions, case.vehicle_id, case.route_id, start, cutoff), cutoff)
            if positive is None:
                continue
            data = {
                "case_id": str(case.incident_id),
                "service_day": service_day(cutoff, TORONTO).isoformat(),
                "cutoff_utc": cutoff,
                "route_id": case.route_id,
            }
            nearby = {
                vehicle
                for database in partitions
                for (vehicle,) in database.execute(
                    """SELECT DISTINCT vehicle_id FROM positions
                       WHERE route_id=? AND ts>=? AND ts<? AND timestamp_kind='vehicle'
                         AND coalesce(trip_id,'')<>''""",
                    (case.route_id, cutoff - 180, cutoff),
                )
            }
            controls = []
            for vehicle in sorted(
                nearby - {case.vehicle_id}, key=lambda v: _digest(f"{case.incident_id}:{v}")
            ):
                if cutoff - recent_control.get(vehicle, 0) < INCIDENT_CLEARANCE_SECONDS:
                    continue
                times = occupied.get(vehicle, [])
                index = bisect_left(times, cutoff - INCIDENT_CLEARANCE_SECONDS)
                if index < len(times) and times[index] <= cutoff + INCIDENT_CLEARANCE_SECONDS:
                    continue
                history = _trace(partitions, vehicle, case.route_id, start, cutoff)
                control = _features(history, cutoff)
                if control is None or not _continued_service(
                    _trace(partitions, vehicle, case.route_id, cutoff, stop), cutoff
                ):
                    continue
                recent_control[vehicle] = cutoff
                controls.append(dict(data, vehicle_group=vehicle, target=0, code=None, **control))
                if len(controls) == 4:
                    break
            if controls:
                result.append(dict(data, vehicle_group=case.vehicle_id, target=1, code=case.code, **positive))
                result.extend(controls)
    columns = (
        "case_id",
        "service_day",
        "cutoff_utc",
        "route_id",
        "vehicle_group",
        "target",
        "code",
        *FEATURES,
    )
    return pd.DataFrame.from_records(result, columns=columns), len(cases)


def _holdout(frame):
    days = sorted(frame.service_day.unique())
    if len(days) < 7:
        return frame.iloc[:0], frame.iloc[:0], None
    boundary = days[len(days) * 2 // 3]
    held_vehicle = frame.vehicle_group.map(lambda vehicle: _digest(f"TTC:{SEED}:{vehicle}")[0] < 86)
    earlier = frame.service_day.lt(boundary)
    return frame.loc[earlier & ~held_vehicle], frame.loc[~earlier & held_vehicle], boundary


def _counts(frame):
    return {
        "positives": int(frame.target.eq(1).sum()),
        "controls": int(frame.target.eq(0).sum()),
        "positive_vehicles": int(frame.loc[frame.target.eq(1), "vehicle_group"].nunique()),
        "vehicles": int(frame.vehicle_group.nunique()),
    }


def train_if_ready(delays: Path, gps: Path, links_path: Path, output: Path):
    frame, linked_cases = modeling_windows(delays, gps, links_path)
    development, test, boundary = _holdout(frame)
    dev_counts, test_counts = _counts(development), _counts(test)
    report = {
        "target": "TTC operator-recorded equipment fault with positive service delay",
        "evaluation_population": "Same-route case-control windows at the dispatch minute",
        "linked_independent_cases": linked_cases,
        "usable_windows": _counts(frame),
        "test_first_service_day": boundary,
        "development": dev_counts,
        "test_sample": test_counts,
        "status": "awaiting_evidence",
    }
    with atomic_path(output / "modeling_windows.parquet") as path:
        frame.to_parquet(path, index=False)
    if (
        dev_counts["positive_vehicles"] < 25
        or dev_counts["controls"] < 40
        or test_counts["positive_vehicles"] < 10
        or test_counts["controls"] < 20
    ):
        write_json(output / "training_status.json", report)
        return report

    train_y, test_y = development.target.to_numpy(dtype=int), test.target.to_numpy(dtype=int)
    features = list(FEATURES)
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = splitter.split(development, train_y, development.vehicle_group)
    oof = np.empty(len(development))
    for fit, assess in folds:
        if len(np.unique(train_y[fit])) < 2:
            write_json(output / "training_status.json", report)
            return report
        model = _estimate("logistic", SEED)
        model.fit(development.iloc[fit][features], train_y[fit])
        oof[assess] = model.predict_proba(development.iloc[assess][features])[:, 1]
    threshold = _select_threshold(train_y, oof)
    model = _estimate("logistic", SEED)
    model.fit(development[features], train_y)
    scores = model.predict_proba(test[features])[:, 1]
    stationary = test.trailing_dwell_s.ge(300).to_numpy(dtype=float)
    scaler, logistic = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    report.update(
        status="evaluated",
        features=features,
        threshold=threshold,
        threshold_selection="Maximum F1 on vehicle-grouped development predictions",
        test=_metrics(test_y, scores, threshold),
        test_vehicle_bootstrap_95pct=_interval(test, scores, threshold, SEED),
        test_baselines={
            "five_minute_dwell": _metrics(test_y, stationary, 0.5),
            "sample_prevalence_average_precision": float(test_y.mean()),
        },
        model={
            "kind": "logistic",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": logistic.coef_[0].tolist(),
            "intercept": float(logistic.intercept_[0]),
        },
    )
    with atomic_path(output / "heldout_predictions.parquet") as path:
        test[["case_id", "service_day", "vehicle_group", "target", "code"]].assign(
            score=scores,
            flagged=scores >= threshold,
        ).to_parquet(path, index=False)
    write_json(output / "model.json", report)
    write_json(output / "training_status.json", report)
    return report
