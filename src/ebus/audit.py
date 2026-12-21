"""Probability sample of service windows selected from pre-anchor GPS only."""

import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import blake2b
from heapq import heappush, heapreplace
from pathlib import Path

import numpy as np
import pandas as pd

from .enrichment import Depots
from .gtfs import GTFS
from .pipeline import _fingerprint, current_release, parquet, vehicles
from .reconstruct import FeedHealth, Rules, reconstruct_vehicle
from .review import HORIZON, adjudicate, summarize, write_csv
from .storage import day_start, write_json

SERVICE_GRID = ((6, 10), (10, 14), (14, 18), (18, 23))
ANCHOR_FRESHNESS = 90
TRACE_FIELDS = [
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


def _anchors(trace, grid):
    seconds = trace.ts.to_numpy()
    indices = seconds.searchsorted(grid, side="right") - 1
    for clock, index in zip(grid, indices):
        if index < 0 or clock - seconds[index] > ANCHOR_FRESHNESS or not trace.route_id.iat[index]:
            continue
        if index - seconds.searchsorted(seconds[index] - 300) < 3:
            continue
        yield int(clock), int(index)


def _sample_day(path, pos_path, poll_path, day, source, gtfs, depots, rules, per_day, seed):
    receipt = pd.read_parquet(poll_path)
    health = FeedHealth(receipt, day, rules)
    # Service-day origin is 03:00 local. Grid cells cover 06:00 through 22:45.
    start = day_start(day) - 3 * 3600
    clocks = {
        f"{lo:02}-{hi:02}": np.arange(start + 3600 * lo, start + 3600 * hi, 900) for lo, hi in SERVICE_GRID
    }
    budgets = {key: per_day // len(clocks) + int(i < per_day % len(clocks)) for i, key in enumerate(clocks)}
    population = Counter()
    reservoirs = defaultdict(list)
    for vehicle, frame in vehicles(pos_path):
        frame = frame.sort_values("ts").reset_index(drop=True)
        trace, _ = reconstruct_vehicle(frame, gtfs, depots, rules)
        seconds = trace.ts.to_numpy()
        for band, grid in clocks.items():
            budget = budgets[band]
            if not budget:
                continue
            heap = reservoirs[band]
            for clock, index in _anchors(trace, grid):
                population[band] += 1
                key = f"{source}|{day}|{vehicle}|{clock}"
                digest = blake2b(f"{seed}|{key}".encode(), digest_size=16).hexdigest()
                rank = -int(digest, 16)
                if len(heap) == budget and rank <= heap[0][0]:
                    continue
                row = trace.iloc[index]
                anchor = int(row.ts)
                bounds = seconds.searchsorted([anchor - 1200, anchor + 45 * 60])
                entry = (
                    rank,
                    key,
                    {
                        "event_id": f"audit-{digest}",
                        "feed": source,
                        "service_day": str(day),
                        "vehicle_id": vehicle,
                        "route_id": row.route_id,
                        "last_in_service_ts": anchor,
                        "grid_ts": clock,
                        "time_stratum": band,
                        "stop_m": row.stop_m,
                        "terminal_m": row.terminal_m,
                        "match_m": row.match_m,
                        "progress": row.progress,
                        "observable": health.coverage(anchor + 30, anchor + HORIZON)
                        >= rules.fleet_coverage_min,
                        "source_release": path.name,
                    },
                    trace.iloc[bounds[0] : bounds[1]][TRACE_FIELDS].copy(),
                    frame.iloc[bounds[0] : index + 1].copy(),
                )
                if len(heap) == budget:
                    heapreplace(heap, entry)
                else:
                    heappush(heap, entry)
    records, traces, strata = [], [], []
    for band in clocks:
        entries = sorted(reservoirs[band], key=lambda item: item[2]["grid_ts"])
        count = population[band]
        sampled = len(entries)
        strata.append(
            {"service_day": str(day), "time_stratum": band, "eligible_anchors": count, "sampled": sampled}
        )
        for _, _, event, trace, pre_anchor in entries:
            earlier_trace, _ = reconstruct_vehicle(pre_anchor, gtfs, depots, rules)
            observed = earlier_trace.iloc[-1]
            event.update(
                anchor_in_service=bool(observed.in_service),
                stop_m=observed.stop_m,
                terminal_m=observed.terminal_m,
                match_m=observed.match_m,
                progress=observed.progress,
            )
            event["population_weight"] = count / sampled
            records.append(event)
            traces.append(trace.assign(event_id=event["event_id"]))
    return records, traces, strata, receipt


def _candidate_overlap(evidence, candidates):
    reference = {}
    for key, group in candidates.groupby(["service_day", "vehicle_id"], sort=False):
        group = group.sort_values("last_in_service_ts")
        relevant = group.observable.astype(bool)
        if "quick_descriptor_continuation" in group:
            relevant &= ~group.quick_descriptor_continuation.astype(bool)
        tracked = group.get("tracked_stationary_hold", pd.Series(False, index=group.index)).astype(bool)
        reference[key] = (
            group.last_in_service_ts.to_numpy(),
            group.loc[relevant, "last_in_service_ts"].to_numpy(),
            group.loc[relevant & ~tracked, "last_in_service_ts"].to_numpy(),
        )
    any_hit, screened, legacy = [], [], []
    for row in evidence.itertuples():
        intervals = reference.get((row.service_day, row.vehicle_id), (np.empty(0),) * 3)
        coverage = [
            int(np.diff(x.searchsorted([row.anchor_ts, row.anchor_ts + HORIZON], side="left"))[0])
            for x in intervals
        ]
        any_hit.append(coverage[0])
        screened.append(coverage[1])
        legacy.append(coverage[2])
    return evidence.assign(
        candidates_in_window=any_hit,
        observable_candidates_in_window=screened,
        observable_legacy_candidates_in_window=legacy,
    )


def audit(
    root: Path,
    output: Path,
    destination: Path,
    static: Path,
    depots_path: Path | None,
    days: list[date],
    per_day: int,
    seed: int,
    overrides: Path | None = None,
):
    if per_day < len(SERVICE_GRID) or not days or len(set(days)) != len(days):
        raise ValueError("Choose unique days and at least one window per time stratum")
    release = current_release(output)
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    if _fingerprint(static) != manifest["inputs_sha256"]["static_gtfs"]:
        raise ValueError("The audit must use the release's static GTFS")
    if _fingerprint(depots_path) != manifest["inputs_sha256"]["depots"]:
        raise ValueError("The audit must use the release's depot configuration")
    source = manifest["feed"]
    partitions = {p["service_day"]: p for p in manifest["partitions"]}
    rules = Rules(**manifest["rules"])
    gtfs, depots = GTFS(static), Depots(depots_path)
    evidence, trace_sets, strata = [], [], []
    for day in sorted(days):
        frozen = partitions.get(str(day))
        if not frozen:
            raise ValueError(f"No release input partition for {day}")
        base = root / "parquet" / source / str(day)
        position_path, poll_path = base / frozen["position_file"], base / frozen["poll_file"]
        records, traces, counts, seen = _sample_day(
            release,
            position_path,
            poll_path,
            day,
            source,
            gtfs,
            depots,
            rules,
            per_day,
            seed,
        )
        if not records:
            raise ValueError(f"Found no eligible service anchors on {day}")
        trace = pd.concat(traces, ignore_index=True)
        evidence.append(
            summarize(pd.DataFrame(records), trace, seen).merge(
                pd.DataFrame(records)[
                    [
                        "event_id",
                        "grid_ts",
                        "time_stratum",
                        "population_weight",
                        "source_release",
                        "anchor_in_service",
                    ]
                ],
                on="event_id",
                validate="one_to_one",
            )
        )
        trace_sets.append(trace)
        strata.extend(counts)
    windows = pd.concat(evidence, ignore_index=True)
    windows["review_row"] = np.arange(1, len(windows) + 1)
    candidates = pd.read_parquet(release / "events.parquet")
    windows = _candidate_overlap(adjudicate(windows, overrides), candidates)
    service_windows = windows[windows.anchor_in_service]
    write_csv(windows, destination / "reviewed_windows.csv")
    parquet(pd.concat(trace_sets, ignore_index=True), destination / "window_traces.parquet")
    strata = pd.DataFrame(strata)
    write_csv(strata, destination / "sampling_frame.csv")
    report = {
        "feed": source,
        "release": release.name,
        "dates": [str(day) for day in sorted(days)],
        "seed": seed,
        "requested_per_day": per_day,
        "population_route_tagged_anchors": int(strata.eligible_anchors.sum()),
        "reviewed_windows": len(windows),
        "gps_supported_service_windows": len(service_windows),
        "outcomes": {str(k): int(v) for k, v in service_windows.outcome.value_counts().items()},
        "review_labels": {str(k): int(v) for k, v in windows.label.value_counts().items()},
        "population_weighted_outcome_shares": {
            str(k): float(v / service_windows.population_weight.sum())
            for k, v in service_windows.groupby("outcome").population_weight.sum().items()
        },
        "insufficient_followup_coverage": int((~windows.feed_observable).sum()),
        "fleet_outage_overlap": int(windows.feed_outage_overlap.sum()),
        "candidate_overlap": {
            kind: {
                "sampled": len(rows),
                "with_any_candidate": int(rows.candidates_in_window.gt(0).sum()),
                "with_observable_candidate_after_continuation_screen": int(
                    rows.observable_candidates_in_window.gt(0).sum()
                ),
                "with_observable_candidate_without_tracked_hold_signal": int(
                    rows.observable_legacy_candidates_in_window.gt(0).sum()
                ),
            }
            for kind, rows in service_windows.groupby("outcome")
        },
    }
    write_json(destination / "audit.json", report)
    return report
