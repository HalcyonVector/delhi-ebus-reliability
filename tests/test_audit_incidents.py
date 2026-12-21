import json
import sqlite3
from contextlib import closing
from datetime import date, datetime

import numpy as np
import pandas as pd

from ebus.audit import _anchors
from ebus.events import tracked_holds
from ebus.incidents import _archive_trace, assemble_verified_labels, link
from ebus.reconstruct import FeedHealth, Rules
from ebus.storage import day_start


def test_audit_anchor_uses_only_fresh_pre_grid_positions():
    trace = pd.DataFrame(
        {
            "ts": [100, 150, 200, 230, 280, 500],
            "route_id": ["42", "42", "42", "42", "", "42"],
        }
    )
    assert list(_anchors(trace, [225, 260, 300, 440, 600])) == [(260, 3)]
    changed = trace.copy()
    changed.loc[changed.ts.gt(260), "route_id"] = "42"
    assert list(_anchors(changed, [260])) == [(260, 3)]


def test_police_report_with_exact_bus_is_excluded_from_mechanical_training(tmp_path):
    date_string = "2026-10-30T09:56:00+05:30"
    ts = int(datetime.fromisoformat(date_string).timestamp())
    release = tmp_path / "releases" / "sample"
    release.mkdir(parents=True)
    (tmp_path / "current.json").write_text(json.dumps({"release": release.name}))
    pd.DataFrame(
        {
            "vehicle_id": ["DL1PD5595"],
            "event_id": ["candidate"],
            "last_in_service_ts": [ts - 100],
            "event_ts": [ts - 300],
            "lat": [28.5465],
            "lon": [77.1963],
            "observable": [True],
        }
    ).to_parquet(release / "events.parquet", index=False)
    path = tmp_path / "bus_movements_2026_10_30.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE vehicle_feed (vehicle_id, timestamp, lat, lng, speed, route_id, trip_id)"
        )
        connection.executemany(
            "INSERT INTO vehicle_feed VALUES (?, ?, ?, ?, ?, ?, ?)",
            [("DL1PD5595", str(ts + delta), 28.5465, 77.1963, 0, "a", "b") for delta in range(-600, 301, 60)],
        )
    reports = pd.DataFrame(
        {
            "incident_id": ["alert"],
            "source_kind": ["traffic_police_alert"],
            "cause_class": ["unspecified"],
            "vehicle_id": ["DL-1PD 5595"],
            "reported_at": [date_string],
            "start_at": ["2026-10-30T09:11:00+05:30"],
            "end_at": ["2026-10-30T10:11:00+05:30"],
            "lat": [28.5465],
            "lon": [77.1963],
            "radius_m": [350],
            "source_url": ["https://example.org/alert"],
            "location": ["SDA Market"],
        }
    )
    source = tmp_path / "reports.csv"
    reports.to_csv(source, index=False)
    assert link(source, tmp_path, tmp_path, tmp_path)["match_status"] == {"unique_candidate_match": 1}
    links = tmp_path / "incident_links.csv"
    assert pd.read_csv(links).near_site_dwell_seconds.iat[0] == 900
    assert assemble_verified_labels(links, None, tmp_path / "labels.csv")["verified_positive"] == 0
    reports["source_kind"] = "operator_workshop"
    reports["cause_class"] = "mechanical"
    reports.to_csv(source, index=False)
    assert link(source, tmp_path, tmp_path, tmp_path)["qualified_mechanical_positives"] == 1
    assert assemble_verified_labels(links, None, tmp_path / "labels.csv")["verified_positive"] == 1


def test_incident_occurrence_with_no_archive_is_retained_without_training_label(tmp_path):
    release = tmp_path / "releases" / "sample"
    release.mkdir(parents=True)
    (tmp_path / "current.json").write_text(json.dumps({"release": release.name}))
    pd.DataFrame(
        columns=["vehicle_id", "event_id", "last_in_service_ts", "event_ts", "lat", "lon", "observable"]
    ).to_parquet(release / "events.parquet", index=False)
    source = tmp_path / "reports.csv"
    pd.DataFrame(
        {
            "incident_id": ["operator-reply"],
            "source_kind": ["operator_public_statement"],
            "cause_class": ["mechanical"],
            "vehicle_id": ["DL1PD4897"],
            "occurred_at": ["2026-09-10T16:15:00+05:30"],
            "start_at": ["2026-09-10T16:00:00+05:30"],
            "end_at": ["2026-09-10T16:30:00+05:30"],
            "lat": [None],
            "lon": [None],
            "radius_m": [None],
            "source_url": ["https://example.org/reply"],
            "location": [""],
        }
    ).to_csv(source, index=False)
    report = link(source, tmp_path, tmp_path, tmp_path)
    assert report["match_status"] == {"no_archive_for_search_window": 1}
    assert report["qualified_mechanical_positives"] == 0
    row = pd.read_csv(tmp_path / "incident_links.csv").iloc[0]
    assert row.reference_kind == "occurrence"
    assert row.event_service_day == "2026-09-10"
    assert pd.isna(row.reported_at)


def test_tracked_hold_is_emitted_while_positions_are_still_arriving():
    day = date(2026, 10, 30)
    start = day_start(day) + 6 * 3600
    offset = np.arange(0, 2400, 30)
    motion = np.minimum(offset, 600)
    trace = pd.DataFrame(
        {
            "ts": start + offset,
            "lat": 28.6,
            "lon": 77.2 + motion * 0.000035,
            "speed": 10,
            "route_id": "test",
            "trip_id": "run",
            "pattern_id": "shape:test",
            "geometry": "shape",
            "depot_id": "",
            "in_service": True,
            "progress": 0.4,
            "observed_m": np.diff(motion, prepend=0) * 3.4,
            "service_m": np.diff(motion, prepend=0) * 3.4,
            "stop_m": 20,
            "terminal_m": 1000,
            "match_m": 5,
            "timestamp_kind": "vehicle",
        }
    )
    polls = pd.DataFrame({"status": "archive", "poll_ts": start + offset, "vehicle_count": 100})
    rules = Rules()
    hits, _ = tracked_holds(trace, FeedHealth(polls, day, rules), rules, "sample", day, "bus1")
    assert len(hits) == 1
    assert hits[0]["tracked_stationary_hold"] and not hits[0]["stationary_disappearance"]
    assert start + 1450 <= hits[0]["event_ts"] <= start + 1530
    assert hits[0]["event_ts"] < trace.ts.max()


def test_incident_archive_can_match_sparse_community_positions(tmp_path):
    stamp = int(datetime.fromisoformat("2026-12-12T09:34:00+05:30").timestamp())
    community = tmp_path / "community"
    community.mkdir()
    file = community / "2026-12-12.parquet"
    pd.DataFrame(
        {
            "vehicle_id": ["DL-1PD 5232", "DL-1PD 5232", "DL1PD5232", "DL1PD5233"],
            "timestamp": [stamp - 3600, stamp, stamp, stamp + 5],
            "position_latitude": [28.53] * 4,
            "position_longitude": [77.08] * 4,
            "position_speed": [0] * 4,
            "trip_route_id": ["42"] * 4,
            "trip_trip_id": ["run"] * 4,
        }
    ).to_parquet(file, index=False)
    trace, files = _archive_trace(tmp_path, "DL1PD5232", stamp - 30, stamp + 30, community)
    assert files == [file.name]
    assert trace.ts.tolist() == [stamp]
    assert trace.route_id.tolist() == ["42"]

    path = tmp_path / "bus_movements_2026_12_12.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE vehicle_feed (vehicle_id, timestamp, lat, lng, speed, route_id REAL, trip_id)"
        )
        connection.execute(
            "INSERT INTO vehicle_feed VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("DL1PD5232", stamp - 1, 28.53, 77.08, 0, 43, "primary-run"),
        )
    primary, files = _archive_trace(tmp_path, "DL1PD5232", stamp - 30, stamp + 30, community)
    assert files == [path.name]
    assert primary.ts.tolist() == [stamp - 1]
    assert primary.route_id.dtype == trace.route_id.dtype
    assert pd.concat([primary, trace]).route_id.tolist() == ["43", "42"]
