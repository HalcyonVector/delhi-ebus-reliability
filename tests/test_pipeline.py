import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from google.transit import gtfs_realtime_pb2 as rt

from ebus.analysis import gate, heat_and_midday, poisson
from ebus.api import create_app
from ebus.classifier import FailureModel, train
from ebus.collector import Feed, parse_snapshot, poll
from ebus.demo import demo
from ebus.enrichment import Registry
from ebus.events import FEATURES
from ebus.historical import _RangeReader, import_archive
from ebus.pipeline import current_release
from ebus.storage import Store, day_start, partition_paths, service_day


def feed_payload(ts):
    feed = rt.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = ts
    entity = feed.entity.add(id="entity")
    entity.vehicle.vehicle.id = "DL1PC1000"
    entity.vehicle.trip.route_id = "42"
    entity.vehicle.timestamp = ts
    entity.vehicle.position.latitude = 28.6
    entity.vehicle.position.longitude = 77.2
    return feed.SerializeToString()


def test_repeated_positions_preserve_first_fetch_and_error_receipts(tmp_path, monkeypatch):
    now = day_start(date(2026, 5, 4)) + 1800
    payload = feed_payload(now)
    times = iter([now, now + 30, now + 60])
    monkeypatch.setattr("ebus.collector.time", SimpleNamespace(time=lambda: next(times)))
    replies = iter([200, 200, 429])
    feed = Feed("otd", "https://example.invalid/vehicles", "secret", "key", "", "terms")

    def reply(request):
        assert request.url.params["key"] == "secret"
        return httpx.Response(next(replies), content=payload)

    store = Store(tmp_path, "otd")
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        for _ in range(3):
            poll(client, store, feed)
    position_path, poll_path = partition_paths(store.export(service_day(now)))
    positions = pd.read_parquet(position_path)
    receipts = pd.read_parquet(poll_path)
    assert positions.poll_ts.tolist() == [now]
    assert receipts.status.tolist() == ["ok", "ok", "error"]
    assert receipts.raw_sha256.iloc[0] == receipts.raw_sha256.iloc[1]
    assert not receipts.source_url.str.contains("secret").any()
    assert len(list((tmp_path / "raw").rglob("*.zst"))) == 1
    assert parse_snapshot(payload, now + 240)[0] == "stale"


def test_route_evidence_never_promotes_to_comparison_fuel():
    registry = Registry(Path("inputs/fleet_registry.csv"))
    observed = registry.match("chartr", "DL1PC1000", date(2026, 10, 15), ["D-001DOWN"] * 40)
    assert observed.fuel == "electric"
    assert observed.confidence < 0.8
    mixed = registry.match("chartr", "DL1PC1000", date(2026, 10, 15), ["D-001DOWN"] * 40 + ["499UP"])
    assert mixed.fuel == "unknown"


def test_demo_censors_unscored_rates_and_exposes_trace_and_aggregate_apis(tmp_path):
    dataset = demo(tmp_path, count=6, days=2)
    release = current_release(tmp_path / "results")
    events = pd.read_parquet(release / "events.parquet")
    assert events.stationary_disappearance.any()
    assert events.dropout_control.any()
    assert pd.read_parquet(release / "vehicle_days.parquet").failures.isna().all()
    public_events = pd.read_parquet(dataset / "events.parquet")
    assert set(public_events.vehicle_id).isdisjoint(events.vehicle_id)
    assert "lat" not in public_events
    exposed = pd.read_parquet(release / "exposure.parquet")
    days = pd.read_parquet(release / "vehicle_days.parquet")
    assert np.isclose(exposed.exposure_km.sum(), days.service_km.sum())
    assert np.isclose(exposed.service_hours.sum(), days.service_hours.sum())
    with TestClient(create_app(tmp_path, tmp_path / "results")) as client:
        assert client.get("/dataset").json()["synthetic"]
        assert client.get("/events?limit=1").json()["count"] == len(events)
        eid = events.event_id.iloc[0]
        assert client.get(f"/events/{eid}/trace").json()["trace"]
        assert client.get("/events/unknown/trace").status_code == 404
        assert client.get("/trends/depot").json()[0]["failures"] is None
        assert client.get("/heat/range").json()


def test_classifier_round_trip_and_vehicle_holdout(tmp_path):
    rng = np.random.default_rng(15)
    events = pd.DataFrame(rng.normal(size=(90, len(FEATURES))), columns=FEATURES)
    events["event_id"] = [f"id-{i}" for i in range(90)]
    events["vehicle_id"] = [f"bus-{i % 15}" for i in range(90)]
    events["feed"] = "demo"
    events["service_day"] = "2026-05-04"
    events["observable"] = True
    labels = events.event_id.to_frame().assign(
        label=np.where(events.stall_minutes > 0, "failure", "gps_dropout")
    )
    path = tmp_path / "labels.csv"
    labels.to_csv(path, index=False)
    report = train(events, path, tmp_path / "model", 0.6)
    held_out = events.event_id.isin(report["held_out_event_ids"])
    assert set(events.vehicle_id[held_out]).isdisjoint(events.vehicle_id[~held_out])
    assert report["held_out_events"] == held_out.sum()
    model = FailureModel(tmp_path / "model")
    assert np.isfinite(model.probabilities(events)).all()


def test_archive_range_reader_uses_verified_partial_requests():
    content = b"abcdefghij"

    def respond(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"Content-Length": "10", "ETag": '"version"'})
        assert request.headers["Range"] == "bytes=2-9"
        assert request.headers["If-Match"] == '"version"'
        return httpx.Response(206, content=content[2:], headers={"Content-Range": "bytes 2-9/10"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        stream = _RangeReader(client, "https://example.invalid/archive")
        assert stream.seek(2) == 2
        assert stream.read(3) == b"cde"
        assert stream.seek(-2, 2) == 8
        assert stream.read() == b"ij"


def test_archive_import_replays_idempotently_across_the_service_day_boundary(tmp_path):
    database = tmp_path / "source.db"
    day = date(2026, 10, 15)
    boundary = day_start(day)
    with sqlite3.connect(database) as source:
        source.execute(
            "CREATE TABLE vehicle_feed (vehicle_id TEXT, lat TEXT, lng TEXT, speed REAL, "
            "route_id REAL, trip_id TEXT, timestamp TEXT)"
        )
        source.executemany(
            "INSERT INTO vehicle_feed VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("DL1PC1000", "28.6", "77.2", 10, 42.0, "trip", str(ts))
                for ts in [boundary - 1, boundary, boundary, boundary + 3]
            ],
        )
    for _ in range(2):
        result = import_archive(tmp_path, database)
    assert result["service_days"] == ["2026-10-14", "2026-10-15"]
    positions, receipts = partition_paths(tmp_path / "parquet" / "stack_archive" / str(day))
    assert pd.read_parquet(positions).route_id.tolist() == ["42", "42"]
    assert pd.read_parquet(receipts).vehicle_count.tolist() == [1]


def test_count_and_heat_models_on_overlapping_vehicle_data():
    rng = np.random.default_rng(22)
    rows = []
    for index in range(24):
        for j in range(14):
            day = date(2026, 5, 4) + timedelta(days=j)
            celsius = 33 + j % 5 + (8 if 4 <= j <= 8 else 0)
            electric = bool(index % 2)
            rows.append(
                {
                    "vehicle_id": f"bus-{index}",
                    "service_day": str(day),
                    "fuel": "electric" if electric else "cng",
                    "fuel_confidence": 1.0,
                    "eligible": True,
                    "route_id": f"r{j % 2}",
                    "dominant_route": f"r{j % 2}",
                    "operator": "DTC",
                    "depot_id": "depot",
                    "vehicle_age_years": 3 + index % 5,
                    "hour_local": 12,
                    "temperature_c": celsius,
                    "daily_max_c": celsius,
                    "exposure_km": 50 + j * 1.5,
                    "failures": rng.poisson(1 + int(electric) * 0.30),
                    "daily_km": 100 - celsius * (0.8 if electric else 0.4) + rng.normal(),
                    "midday_depot_minutes": 16 + 1.5 * electric * celsius + rng.normal(),
                }
            )
    frame = pd.DataFrame(rows)
    assert gate(frame)["passes"]
    count = poisson(frame)
    assert count["models"]["route_time_temperature"]["status"] == "ok"
    heat = heat_and_midday(frame, 40)
    assert heat["observed_hot_spell"]
    assert heat["models"]["daily_km"]["status"] == "ok"
    json.dumps(heat, allow_nan=False)
