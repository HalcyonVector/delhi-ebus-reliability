from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

import numpy as np
import pandas as pd

from .gtfs import xy
from .reconstruct import FeedHealth, Rules
from .storage import day_start

FEATURES = [
    "stall_minutes",
    "progress",
    "stop_m",
    "terminal_m",
    "match_m",
    "run_minutes",
    "run_km",
    "gap_minutes",
    "feed_coverage_after",
    "returned_after_gap",
    "stationary_disappearance",
    "incomplete_run",
    "dropout_control",
    "terminal_control",
    "early_depot_return",
    "early_service_loss_minutes",
    "replacement_nearby",
    "depot_return_observed",
    "timestamp_estimated",
    "stop_polyline",
]


class RunStart(NamedTuple):
    ts: int
    vehicle: str
    pattern: str
    lat: float
    lon: float


def tracked_holds(trace, health, rules, source, day, vehicle):
    """Emit one review signal per long hold with a moving, route-matched approach."""
    seconds = trace.ts.to_numpy()
    points = xy(trace.lat, trace.lon)
    cumulative = np.r_[0.0, trace.observed_m.to_numpy().cumsum()]
    x, y = points.T
    service = trace.in_service.to_numpy()
    stop = trace.stop_m.to_numpy()
    terminal = trace.terminal_m.to_numpy()
    progress = trace.progress.to_numpy()
    events, windows = [], []
    start, emitted = 0, False
    limit = rules.tracked_hold_radius_m**2
    for i in range(1, len(trace)):
        if seconds[i] - seconds[i - 1] > rules.max_pair_seconds or (
            (x[i] - x[start]) ** 2 + (y[i] - y[start]) ** 2 > limit
        ):
            start, emitted = i, False
            continue
        span = seconds[i] - seconds[start]
        if emitted or span < rules.tracked_hold_off_stop_seconds or not service[i] or not service[start]:
            continue
        off_stop = np.isfinite(stop[i]) and stop[i] > rules.stop_radius_m
        threshold = rules.tracked_hold_off_stop_seconds if off_stop else rules.tracked_hold_near_stop_seconds
        if span < threshold or not 0.08 <= progress[i] <= 0.92 or terminal[i] <= rules.terminal_radius_m:
            continue
        approach = seconds.searchsorted(seconds[start] - 600)
        if cumulative[start] - cumulative[approach] < 200:
            continue
        if health.coverage(seconds[start], seconds[i]) < rules.fleet_coverage_min:
            continue
        row = trace.iloc[i]
        anchor = int(row.ts)
        event_id = sha256(
            f"{source}|{day}|{vehicle}|tracked-hold|{anchor}|{row.route_id}".encode()
        ).hexdigest()[:24]
        outcome_coverage = health.coverage(anchor + 30, anchor + rules.disappearance_seconds)
        events.append(
            {
                "event_id": event_id,
                "feed": source,
                "service_day": str(day),
                "vehicle_id": vehicle,
                "route_id": str(row.route_id),
                "pattern_id": row.pattern_id,
                "event_ts": anchor,
                "last_in_service_ts": anchor,
                "lat": float(row.lat),
                "lon": float(row.lon),
                "stall_minutes": span / 60,
                "progress": float(row.progress),
                "stop_m": float(row.stop_m),
                "terminal_m": float(row.terminal_m),
                "match_m": float(row.match_m),
                "run_minutes": float(anchor - seconds[approach]) / 60,
                "run_km": float(trace.service_m.iloc[approach : i + 1].sum()) / 1000,
                "gap_minutes": np.nan,
                "feed_coverage_after": outcome_coverage,
                "returned_after_gap": False,
                "stationary_disappearance": False,
                "incomplete_run": False,
                "dropout_control": False,
                "terminal_control": False,
                "early_depot_return": False,
                "early_service_loss_minutes": 0.0,
                "replacement_nearby": False,
                "depot_return_observed": False,
                "timestamp_estimated": bool(row.timestamp_kind != "vehicle"),
                "stop_polyline": bool(row.geometry == "stop_polyline"),
                "coverage_mode": health.mode,
                "quick_descriptor_continuation": False,
                "fleet_wide_gap": False,
                "tracked_stationary_hold": True,
                "observable": bool(outcome_coverage >= rules.fleet_coverage_min),
            }
        )
        bounds = seconds.searchsorted([anchor - 1200, anchor + 45 * 60])
        window = trace.iloc[bounds[0] : bounds[1]][
            [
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
        ]
        windows.append(window.assign(event_id=event_id))
        emitted = True
    return events, windows


def detect(trace, health: FeedHealth, rules: Rules, source, day, vehicle, normal_end):
    candidates = []
    windows = []
    starts = []
    service = trace.in_service.to_numpy()
    seconds = trace.ts.to_numpy()
    if not service.any():
        return candidates, windows, starts
    final_service = np.flatnonzero(service)[-1]
    confirmed_depot = trace.depot_id.to_numpy() != ""
    depot_after = np.flatnonzero(confirmed_depot & (np.arange(len(trace)) > final_service))
    final_depot = int(depot_after[0]) if len(depot_after) else None
    points = xy(trace.lat, trace.lon)
    for _, run in trace.groupby("run_id", sort=False):
        matched = run[run.in_service]
        if len(matched) < 4 or matched.service_m.sum() < 250:
            continue
        first, last = matched.iloc[0], matched.iloc[-1]
        starts.append(
            (first.route_id, RunStart(int(first.ts), vehicle, first.pattern_id, first.lat, first.lon))
        )
        i = int(last.name)
        next_index = i + 1 if i + 1 < len(trace) else None
        later = trace.iloc[next_index] if next_index is not None else None
        window_end = min(health.start + 86_400, last.ts + 3_600)
        gap = float(later.ts - last.ts) if later is not None else max(0, window_end - last.ts)
        midroute = 0.12 <= last.progress <= 0.85 and last.terminal_m > rules.terminal_radius_m
        near_terminal = last.terminal_m <= rules.terminal_radius_m
        same_run_resumes = (
            later is not None
            and bool(later.in_service)
            and later.pattern_id == last.pattern_id
            and later.trip_id == last.trip_id
            and later.start_time == last.start_time
            and later.progress >= last.progress - 0.05
        )
        stall_start = i
        while stall_start > matched.index[0]:
            previous = stall_start - 1
            if (
                not service[previous]
                or seconds[stall_start] - seconds[previous] > rules.max_pair_seconds
                or np.linalg.norm(points[previous] - points[i]) > 45
                or seconds[i] - seconds[previous] > 3600
            ):
                break
            stall_start = previous
        stall = int(last.ts - seconds[stall_start])
        off_stop = np.isfinite(last.stop_m) and last.stop_m > rules.stop_radius_m
        followup = health.coverage(last.ts + 30, last.ts + rules.disappearance_seconds)
        relative_end = int(last.ts) - day_start(day)
        loss = max(0, normal_end - relative_end) if normal_end is not None else 0
        is_final = i == final_service
        early = (
            is_final
            and final_depot is not None
            and loss >= rules.early_seconds
            and seconds[final_depot] - last.ts <= 45 * 60
            and health.coverage(last.ts, day_start(day) + normal_end) >= rules.fleet_coverage_min
        )
        stationary = (
            midroute and off_stop and stall >= rules.stall_seconds and gap >= rules.disappearance_seconds
        )
        incomplete = (
            midroute
            and not same_run_resumes
            and (
                gap >= rules.disappearance_seconds
                or (later is not None and later.in_service and later.trip_id != last.trip_id)
                or (is_final and final_depot is not None)
            )
        )
        dropout_control = midroute and gap >= 5 * 60 and same_run_resumes
        terminal_control = (
            near_terminal and gap >= rules.disappearance_seconds and stall >= rules.stall_seconds
        )
        if not any((stationary, incomplete, dropout_control, terminal_control, early)):
            continue
        cutoff = seconds.searchsorted(last.ts + 180, side="right")
        subsequent = trace.iloc[i + 1 : cutoff]
        moving = np.linalg.norm(points[i + 1 : cutoff] - points[i], axis=1) >= 300
        quick_continuation = (
            incomplete
            and not stationary
            and not early
            and later is not None
            and later.trip_id != last.trip_id
            and (subsequent.in_service.to_numpy() & moving).sum() >= 2
            and subsequent.elapsed.le(rules.max_pair_seconds).all()
            and (subsequent.step_m <= np.maximum(100, 32 * subsequent.elapsed)).all()
        )
        first_outage, last_outage = health.outages.searchsorted(
            [last.ts - 29, last.ts + min(gap, rules.disappearance_seconds)]
        )
        fleet_wide_gap = bool(gap >= 120 and last_outage > first_outage)
        event_ts = int(
            seconds[stall_start]
            if stationary
            else seconds[final_depot]
            if early and not incomplete
            else last.ts
        )
        identity = f"{source}|{day}|{vehicle}|{event_ts}|{last.route_id}"
        event_id = sha256(identity.encode()).hexdigest()[:24]
        event = {
            "event_id": event_id,
            "feed": source,
            "service_day": str(day),
            "vehicle_id": vehicle,
            "route_id": str(last.route_id),
            "pattern_id": last.pattern_id,
            "event_ts": event_ts,
            "last_in_service_ts": int(last.ts),
            "lat": float(last.lat),
            "lon": float(last.lon),
            "stall_minutes": stall / 60,
            "progress": float(last.progress),
            "stop_m": float(last.stop_m),
            "terminal_m": float(last.terminal_m),
            "match_m": float(last.match_m),
            "run_minutes": float(last.ts - first.ts) / 60,
            "run_km": float(run.service_m.sum() / 1000),
            "gap_minutes": min(gap / 60, 360),
            "feed_coverage_after": followup,
            "returned_after_gap": bool(same_run_resumes),
            "stationary_disappearance": bool(stationary),
            "incomplete_run": bool(incomplete),
            "dropout_control": bool(dropout_control),
            "terminal_control": bool(terminal_control),
            "early_depot_return": bool(early),
            "early_service_loss_minutes": loss / 60 if early else 0.0,
            "replacement_nearby": False,
            "depot_return_observed": bool(is_final and final_depot is not None),
            "timestamp_estimated": bool(last.timestamp_kind != "vehicle"),
            "stop_polyline": bool(last.geometry == "stop_polyline"),
            "coverage_mode": health.mode,
            "quick_descriptor_continuation": bool(quick_continuation),
            "fleet_wide_gap": fleet_wide_gap,
            "tracked_stationary_hold": False,
            "observable": bool(
                followup >= rules.fleet_coverage_min
                and not fleet_wide_gap
                and not (later is None and gap < rules.disappearance_seconds)
            ),
        }
        candidates.append(event)
        window = trace[trace.ts.between(event_ts - 20 * 60, max(event_ts + 45 * 60, last.ts + 20 * 60))][
            [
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
        ]
        windows.append(window.assign(event_id=event_id))
    return candidates, windows, starts


def mark_replacements(events, starts):
    by_route = defaultdict(list)
    for route, start in starts:
        by_route[route].append(start)
    for route, group in by_route.items():
        group.sort()
        by_route[route] = (np.asarray([start.ts for start in group]), group)
    for event in events:
        if not (event["stationary_disappearance"] or event["incomplete_run"] or event["early_depot_return"]):
            continue
        timestamp = event["last_in_service_ts"]
        times, group = by_route[event["route_id"]]
        left, right = times.searchsorted([timestamp + 60, timestamp + 20 * 60])
        possible = [
            start
            for start in group[left:right]
            if start.vehicle != event["vehicle_id"] and start.pattern == event["pattern_id"]
        ]
        if possible:
            points = xy([start.lat for start in possible], [start.lon for start in possible])
            distance = np.linalg.norm(points - xy([event["lat"]], [event["lon"]]), axis=1)
            event["replacement_nearby"] = bool((distance <= 1200).any())


def score(events, model=None, labels=None):
    events = events.copy()
    events["failure_probability"] = np.nan
    events["review_label"] = ""
    events["status"] = "candidate"
    if len(events) == 0:
        return events
    hold = events.get("tracked_stationary_hold", pd.Series(False, index=events.index))
    if model is not None:
        events["failure_probability"] = model.probabilities(events)
        following = events.get("quick_descriptor_continuation", pd.Series(False, index=events.index))
        positive = (events.failure_probability >= model.threshold) & events.observable & ~following & ~hold
        events.loc[positive, "status"] = "probable_failure"
        events.loc[~positive & events.observable, "status"] = "below_threshold"
        events.loc[following & events.observable, "status"] = "continued_after_descriptor_change"
        events.loc[hold, "failure_probability"] = np.nan
    events.loc[hold & events.observable, "status"] = "tracked_hold_review"
    events.loc[~events.observable, "status"] = "censored"
    if labels is not None:
        events["review_label"] = events.event_id.map(labels).fillna("")
        reviewed = events.review_label.ne("") & events.review_label.ne("uncertain")
        events.loc[reviewed, "status"] = "reviewed_" + events.loc[reviewed, "review_label"]
    return events
