"""Extract verifiable trace evidence for review and follow-up prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

from .gtfs import xy
from .reconstruct import fleet_outage_bins
from .storage import DELHI, atomic_path

HORIZON = 15 * 60
RESUME_RADIUS = 300
HOLD_RADIUS = 80
MAX_GAP = 180
FEATURES = [
    "stop_distance_m",
    "terminal_distance_m",
    "route_error_m",
    "route_progress",
    "local_hour_sin",
    "local_hour_cos",
    "recent_samples",
    "recent_gap_s",
    "recent_stationary_share",
    "recent_moving_speed_mps",
    "recent_radius_m",
    "recent_displacement_m",
    "trailing_dwell_s",
    "prior_route_changes",
    "prior_trip_changes",
    "previous_stationary_share",
    "previous_displacement_m",
    "previous_radius_m",
]


def _changes(values):
    cleaned = np.asarray(values.fillna("").astype(str))
    return int(np.count_nonzero(cleaned[1:] != cleaned[:-1]))


def _window(points, timestamps, target):
    if len(timestamps) < 2:
        return np.nan, np.nan, 0.0, 0.0, 0.0
    elapsed = np.diff(timestamps)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    valid = (elapsed > 0) & (elapsed <= MAX_GAP) & (steps <= np.maximum(100, elapsed * 32))
    speeds = steps[valid] / elapsed[valid]
    return (
        float(np.mean(speeds < 0.7)) if len(speeds) else np.nan,
        float(np.median(speeds[speeds >= 0.7])) if np.any(speeds >= 0.7) else np.nan,
        float(np.max(np.linalg.norm(points - target, axis=1))),
        float(np.linalg.norm(points[-1] - points[0])),
        float(elapsed.max()),
    )


def summarize(events: pd.DataFrame, traces: pd.DataFrame, receipts=None) -> pd.DataFrame:
    """Only records at/before last_in_service_ts contribute to model predictors."""
    by_id = {key: group for key, group in traces.groupby("event_id", sort=False)}
    outages = fleet_outage_bins(receipts)
    rows = []
    for n, event in enumerate(events.itertuples(index=False), start=1):
        if event.event_id not in by_id:
            raise ValueError(f"No GPS observations for {event.event_id}")
        trace = by_id[event.event_id].sort_values("ts").drop_duplicates("ts")
        anchor = int(event.last_in_service_ts)
        time = trace.ts.to_numpy(dtype=np.int64)
        local = pd.Timestamp(anchor, unit="s", tz=DELHI)
        phase = (local.hour + local.minute / 60) * (2 * np.pi / 24)
        index = int(time.searchsorted(anchor))
        if index == len(time) or anchor != time[index]:
            raise ValueError(f"The anchor is missing from {event.event_id}")
        positions = xy(trace.lat, trace.lon)
        target = positions[index]
        radial = np.linalg.norm(positions - target, axis=1)
        steps = np.r_[0.0, np.linalg.norm(np.diff(positions, axis=0), axis=1)]
        elapsed = np.diff(time, prepend=time[0])
        service = trace.in_service.to_numpy(dtype=bool)
        continuous = (elapsed <= MAX_GAP) & (steps <= np.maximum(100, elapsed * 32))
        before = (time >= anchor - 300) & (time <= anchor)
        earlier = (time >= anchor - 900) & (time < anchor - 300)
        recent = _window(positions[before], time[before], target)
        previous = _window(positions[earlier], time[earlier], target)

        dwell_start = index
        while dwell_start > 0 and continuous[dwell_start] and radial[dwell_start - 1] <= 45:
            dwell_start -= 1

        future = np.flatnonzero((time > anchor) & (time <= anchor + HORIZON))
        covered_gaps = np.diff(np.r_[anchor, time[future], anchor + HORIZON])
        first = int(future[0]) if len(future) else None
        hold_end = index
        for i in future:
            if not continuous[i] or radial[i] > HOLD_RADIUS:
                break
            hold_end = i
        hold = int(time[hold_end] - anchor)

        # Require two separated moving-away fixes linked by physically possible hops.
        trusted = np.zeros(len(time), dtype=bool)
        trusted[1:-1] = continuous[1:-1] & continuous[2:]
        repeated_motion = np.zeros(len(time), dtype=bool)
        repeated_motion[:-1] = (radial[1:] >= RESUME_RADIUS) & (time[1:] <= anchor + HORIZON)
        motion = future[trusted[future] & repeated_motion[future] & (radial[future] >= RESUME_RADIUS)]
        matched_motion = motion[service[motion]]
        earliest = int(motion[0]) if len(motion) else None
        earliest_matched = int(matched_motion[0]) if len(matched_motion) else None
        continuity_to_motion = earliest is not None and bool(continuous[index + 1 : earliest + 1].all())
        timeline = np.flatnonzero((time > anchor + HORIZON) & service & trusted)
        later = int(timeline[0]) if len(timeline) else None
        actual_next = int(index + 1) if index + 1 < len(time) else None
        outage_start, outage_end = outages.searchsorted([anchor - 29, anchor + HORIZON])
        feed_outage = outage_end > outage_start
        near_terminal = np.isfinite(event.terminal_m) and event.terminal_m <= 175
        away_from_stop = np.isfinite(event.stop_m) and event.stop_m > 75
        if earliest is not None:
            outcome = "movement_observed"
        elif hold >= 600:
            outcome = "tracked_hold"
        elif first is None and event.observable:
            outcome = "no_fixes_15m"
        else:
            outcome = "ambiguous"

        rows.append(
            {
                "event_id": event.event_id,
                "review_row": n,
                "feed": event.feed,
                "service_day": event.service_day,
                "vehicle_id": event.vehicle_id,
                "route_id": event.route_id,
                "local_time": local.strftime("%H:%M:%S"),
                "anchor_ts": anchor,
                "stop_distance_m": event.stop_m,
                "terminal_distance_m": event.terminal_m,
                "route_error_m": event.match_m,
                "route_progress": event.progress,
                "local_hour_sin": float(np.sin(phase)),
                "local_hour_cos": float(np.cos(phase)),
                "recent_samples": int(before.sum()),
                "recent_gap_s": recent[4],
                "recent_stationary_share": recent[0],
                "recent_moving_speed_mps": recent[1],
                "recent_radius_m": recent[2],
                "recent_displacement_m": recent[3],
                "trailing_dwell_s": int(anchor - time[dwell_start]),
                "prior_route_changes": _changes(trace.loc[before | earlier, "route_id"]),
                "prior_trip_changes": _changes(trace.loc[before | earlier, "trip_id"]),
                "previous_stationary_share": previous[0],
                "previous_displacement_m": previous[3],
                "previous_radius_m": previous[2],
                "first_next_s": int(time[actual_next] - anchor) if actual_next is not None else np.nan,
                "first_next_distance_m": float(radial[actual_next]) if actual_next is not None else np.nan,
                "next_route_id": trace.route_id.iloc[actual_next] if actual_next is not None else "",
                "route_change_at_anchor": bool(
                    actual_next is not None and trace.route_id.iloc[actual_next] != trace.route_id.iloc[index]
                ),
                "trip_change_at_anchor": bool(
                    actual_next is not None and trace.trip_id.iloc[actual_next] != trace.trip_id.iloc[index]
                ),
                "future_samples_15m": len(future),
                "future_max_gap_s": int(covered_gaps.max()),
                "first_valid_motion_s": int(time[earliest] - anchor) if earliest is not None else np.nan,
                "first_matched_motion_s": int(time[earliest_matched] - anchor)
                if earliest_matched is not None
                else np.nan,
                "furthest_valid_m_15m": float(radial[future[trusted[future]]].max(initial=0.0)),
                "tracked_hold_s": hold,
                "later_route_id": trace.route_id.iloc[later] if later is not None else "",
                "later_service_s": int(time[later] - anchor) if later is not None else np.nan,
                "later_distance_m": float(radial[later]) if later is not None else np.nan,
                "future_depot": "|".join(
                    sorted(set(trace.depot_id.iloc[index + 1 :].dropna().astype(str)) - {""})
                ),
                "same_trip_after_gap": bool(
                    actual_next is not None
                    and time[actual_next] - anchor >= 300
                    and pd.notna(trace.trip_id.iloc[index])
                    and trace.trip_id.iloc[index] == trace.trip_id.iloc[actual_next]
                ),
                "returned_to_terminal_area": bool(
                    near_terminal and later is not None and radial[later] <= 300
                ),
                "movement_with_continuous_tracking": bool(continuity_to_motion),
                "forked_kinematics": bool(np.any(~continuous[future] & (elapsed[future] <= MAX_GAP))),
                "near_terminal": bool(near_terminal),
                "away_from_stop": bool(away_from_stop),
                "feed_observable": bool(event.observable),
                "feed_outage_overlap": bool(feed_outage),
                "outcome": outcome,
            }
        )
    return pd.DataFrame(rows)


def review_inputs(directory: Path):
    events = pd.read_csv(directory / "labels.csv", dtype={"route_id": str})
    traces = pd.read_csv(directory / "traces.csv", dtype={"route_id": str, "trip_id": str, "depot_id": str})
    return events, traces


def adjudicate(evidence, overrides: Path | None = None):
    """Label what the recorded trace establishes, with case-specific adjudication where available."""
    decisions = []
    for row in evidence.itertuples(index=False):
        matched = row.first_matched_motion_s
        gap = row.first_next_s
        if (
            row.feed_outage_overlap
            and row.outcome in {"no_fixes_15m", "movement_observed"}
            and (pd.isna(gap) or gap >= 120)
        ):
            label = "gps_dropout"
            note = "Missing fixes overlap a sustained fleet-wide fall in observed vehicle counts."
        elif row.near_terminal and row.returned_to_terminal_area:
            label = "layover"
            note = f"Vehicle was next matched within {row.later_distance_m:.0f} m of the terminal."
        elif row.same_trip_after_gap and (
            pd.notna(matched) or (row.later_route_id == row.route_id and row.later_distance_m >= 500)
        ):
            label = "gps_dropout"
            note = f"The published trip reappeared after {gap / 60:.1f} minutes with later route movement."
        elif row.movement_with_continuous_tracking and pd.notna(matched):
            label = "normal_service"
            cue = " across a route code change" if row.route_change_at_anchor else ""
            note = f"Matched movement of at least 300 m was observed in {matched / 60:.1f} minutes{cue}."
        elif row.outcome == "tracked_hold":
            label = "uncertain"
            note = f"Fixes stayed within 80 m for {row.tracked_hold_s / 60:.1f} minutes. Cause undetermined."
        elif row.outcome == "no_fixes_15m":
            label = "uncertain"
            note = "No fix for the next 15 minutes. The trace cannot establish physical service cessation."
        elif row.outcome == "movement_observed":
            label = "uncertain"
            note = f"Movement resumes at {row.first_valid_motion_s / 60:.1f} minutes with incomplete service evidence."
        else:
            label = "uncertain"
            note = "Some fixes are present. Neither continuous tracking with movement nor a sustained hold is established."
        decisions.append((row.event_id, label, note, "trace_evidence"))
    result = pd.DataFrame(decisions, columns=["event_id", "label", "notes", "review_basis"])
    if overrides is not None:
        manual = pd.read_csv(overrides, dtype=str, keep_default_na=False)
        if manual.event_id.duplicated().any() or not set(manual.event_id) <= set(result.event_id):
            raise ValueError("Overrides must reference unique events in the review queue")
        if not set(manual.label) <= set(result.label) | {"failure", "traffic", "withdrawal", "layover"}:
            raise ValueError("Unrecognized review label")
        result = result.set_index("event_id")
        edits = manual.set_index("event_id").assign(review_basis="case_adjudication")
        result.update(edits[["label", "notes", "review_basis"]])
        result = result.reset_index()
    return evidence.merge(result, on="event_id", validate="one_to_one")


def write_csv(frame: pd.DataFrame, output: Path):
    with atomic_path(output) as temporary:
        frame.to_csv(temporary, index=False)
