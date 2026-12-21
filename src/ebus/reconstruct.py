from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .gtfs import GTFS, xy
from .storage import day_start


@dataclass(frozen=True)
class Rules:
    max_pair_seconds: int = 180
    on_route_m: int = 175
    stop_radius_m: int = 75
    terminal_radius_m: int = 175
    depot_min_seconds: int = 420
    stall_seconds: int = 300
    tracked_hold_radius_m: int = 60
    tracked_hold_off_stop_seconds: int = 600
    tracked_hold_near_stop_seconds: int = 900
    disappearance_seconds: int = 900
    early_seconds: int = 3600
    early_history_days: int = 5
    fleet_coverage_min: float = 0.8
    match_share_min: float = 0.6


def fleet_outage_bins(polls):
    if polls is None or polls.empty:
        return np.asarray([], dtype=np.int64)
    counts = polls.groupby("poll_ts").vehicle_count.max().sort_index()
    # Live receipts occur at irregular wall times. Normalize to the collector's 30-second cadence.
    counts = counts.groupby((counts.index // 30) * 30).max()
    bins = counts.reindex(np.arange(counts.index[0], counts.index[-1] + 1, 30), fill_value=0)
    reference = bins.where(bins > 0).rolling(61, min_periods=20, center=True).median()
    low = (bins < reference * 0.35).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[False, low, False]))
    for first, end in zip(edges[::2], edges[1::2]):
        if end - first < 4:
            low[first:end] = False
    return bins.index.to_numpy()[low]


class FeedHealth:
    def __init__(self, polls: pd.DataFrame, day: date, rules: Rules):
        self.start = day_start(day)
        self.bins = np.zeros(2880, dtype=bool)
        self.outages = fleet_outage_bins(polls)
        self.mode = "archive" if polls.status.eq("archive").any() else "poll"
        if len(polls):
            idx = (polls.poll_ts.to_numpy() - self.start) // 30
            valid = (idx >= 0) & (idx < len(self.bins))
            counts = np.zeros(len(self.bins), dtype=int)
            sizes = polls.vehicle_count.where(polls.status.isin(["ok", "archive"]), 0).to_numpy()
            np.maximum.at(counts, idx[valid], sizes[valid])
            activity = pd.Series(counts).where(counts > 0)
            typical = activity.rolling(60, min_periods=4, center=True).median()
            self.bins = (counts > 0) & (counts >= typical.fillna(1).to_numpy() * 0.5)
        self.service_coverage = self.coverage(self.start + 3 * 3600, self.start + 20 * 3600)
        self.eligible = self.service_coverage >= rules.fleet_coverage_min

    def coverage(self, start, end):
        left = int((start - self.start) // 30)
        right = int((end - self.start + 29) // 30)
        if right <= left:
            return 0.0
        return float(self.bins[max(0, left) : max(0, right)].sum() / (right - left))


def _strings(series):
    return series.fillna("").astype(str).to_numpy(dtype=object)


def ranges(breaks):
    starts = np.flatnonzero(breaks)
    return zip(starts, np.r_[starts[1:], len(breaks)])


def reconstruct_vehicle(frame, gtfs: GTFS, depots, rules: Rules):
    frame = frame.sort_values("ts").reset_index(drop=True)
    n = len(frame)
    seconds = frame.ts.to_numpy()
    elapsed = np.diff(seconds, prepend=seconds[0])
    points = xy(frame.lat, frame.lon)
    step = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1)]
    routes = np.asarray(
        [
            gtfs.route_id(trip, route)
            for trip, route in zip(_strings(frame.trip_id), _strings(frame.route_id))
        ],
        dtype=object,
    )
    trips = _strings(frame.trip_id)
    starts = _strings(frame.start_date)
    start_times = _strings(frame.start_time)
    direction = frame.direction.fillna(-1).astype(int).to_numpy()
    depot = depots.match(points)
    depot_break = np.r_[True, depot[1:] != depot[:-1]] | (elapsed > rules.max_pair_seconds) | (step > 300)
    for start, end in ranges(depot_break):
        if depot[start] and seconds[end - 1] - seconds[start] < rules.depot_min_seconds:
            depot[start:end] = ""

    run_break = (
        np.r_[
            True,
            (routes[1:] != routes[:-1])
            | (trips[1:] != trips[:-1])
            | (starts[1:] != starts[:-1])
            | (start_times[1:] != start_times[:-1])
            | (direction[1:] != direction[:-1])
            | (depot[1:] != depot[:-1]),
        ]
        | (elapsed > rules.max_pair_seconds)
        | (step > np.maximum(200, elapsed * 35))
    )
    match_m = np.full(n, np.nan)
    stop_m = np.full(n, np.nan)
    terminal_m = np.full(n, np.nan)
    along_m = np.full(n, np.nan)
    length_m = np.full(n, np.nan)
    pattern_id = np.full(n, "", dtype=object)
    geometry = np.full(n, "", dtype=object)
    for start, end in ranges(run_break):
        route = routes[start]
        if not route or depot[start]:
            continue
        direction_id = direction[start] if direction[start] >= 0 else None
        pattern = gtfs.choose(route, trips[start], direction_id, points[start:end])
        if pattern is None:
            continue
        section = slice(start, end)
        match_m[section], along_m[section], stop_m[section], terminal_m[section] = pattern.match(
            points[section]
        )
        length_m[section], pattern_id[section], geometry[section] = (
            pattern.length,
            pattern.key,
            pattern.source,
        )
        # The same trip descriptor may be reused on successive runs of the same shape.
        reset = (along_m[start + 1 : end] < 0.25 * pattern.length) & (
            along_m[start : end - 1] > 0.8 * pattern.length
        )
        run_break[start + 1 : end] |= reset

    service = (match_m <= rules.on_route_m) & (depot == "")
    progress_step = np.diff(along_m, prepend=np.nan)
    pair = ~run_break & service & np.r_[False, service[:-1]] & (elapsed > 0)
    # A shape overlap can produce a physically implausible jump in projected distance.
    plausible = (progress_step >= -120) & (progress_step <= np.maximum(150, elapsed * 28))
    distance = np.where(pair & plausible, np.where(step < 12, 0, np.maximum(progress_step, 0)), 0.0)
    delivered = np.where(pair & plausible, elapsed, 0)
    gps_pair = (elapsed > 0) & (elapsed <= rules.max_pair_seconds) & (step <= np.maximum(150, elapsed * 35))
    gps_m = np.where(gps_pair & (step >= 12), step, 0.0)
    progress = along_m / length_m

    departure = np.flatnonzero(np.r_[False, (depot[:-1] != "") & (depot[1:] == "")])
    duty_break = np.zeros(n, dtype=bool)
    duty_break[0] = True
    duty_break[departure] = True
    duty_id = duty_break.cumsum()
    duty_rows = []
    for duty_start, duty_end in ranges(duty_break):
        section = slice(duty_start, duty_end)
        if not service[section].any():
            continue
        visits = np.flatnonzero(depot[section] != "") + duty_start
        first_service = np.flatnonzero(service[section])[0] + duty_start
        closing = visits[visits > first_service]
        duty_rows.append(
            {
                "duty_id": int(duty_id[duty_start]),
                "start_ts": int(seconds[duty_start]),
                "end_ts": int(seconds[closing[0]] if len(closing) else seconds[duty_end - 1]),
                "depot_out": str(depot[duty_start - 1]) if duty_start and depot[duty_start - 1] else None,
                "depot_in": str(depot[closing[0]]) if len(closing) else None,
                "service_hours": float(delivered[section].sum() / 3600),
                "service_km": float(distance[section].sum() / 1000),
            }
        )

    trace = frame.assign(
        route_id=routes,
        depot_id=depot,
        elapsed=elapsed,
        step_m=step,
        match_m=match_m,
        stop_m=stop_m,
        terminal_m=terminal_m,
        progress=progress,
        pattern_id=pattern_id,
        geometry=geometry,
        in_service=service,
        service_m=distance,
        service_seconds=delivered,
        observed_m=gps_m,
        run_id=run_break.cumsum(),
        duty_id=duty_id,
    )
    return trace, duty_rows


def midday_visits(trace):
    depot = trace.depot_id.to_numpy()
    observed = trace.in_service.to_numpy()
    ts = trace.ts.to_numpy()
    day_start_ts = day_start(date.fromisoformat(trace.attrs["day"]))
    visits = 0
    seconds = 0
    for start, end in ranges(np.r_[True, (depot[1:] != depot[:-1]) | (np.diff(ts) > 180)]):
        duration = ts[end - 1] - ts[start]
        local_offset = ts[start] - day_start_ts
        if (
            depot[start]
            and 15 * 60 <= duration <= 180 * 60
            and 7 * 3600 <= local_offset < 13 * 3600
            and observed[:start].any()
            and observed[end:].any()
        ):
            visits += 1
            seconds += duration
    return visits, seconds / 60
