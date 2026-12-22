from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from google.transit import gtfs_realtime_pb2 as rt
from scipy.special import expit

from ebus.collector import parse_snapshot
from ebus.storage import TORONTO, Store
from ebus.ttc import audit
from ebus.ttc_model import FEATURES, modeling_windows, train_if_ready


def test_ttc_snapshot_keeps_positions_across_delhi_partition_boundary():
    receipt = int(datetime.fromisoformat("2026-12-21T21:30:10+00:00").timestamp())
    message = rt.FeedMessage()
    message.header.gtfs_realtime_version = "2.0"
    message.header.timestamp = receipt
    entity = message.entity.add(id="position")
    entity.vehicle.vehicle.id = "3422"
    entity.vehicle.timestamp = receipt - 20
    entity.vehicle.position.latitude = 43.69
    entity.vehicle.position.longitude = -79.40
    assert parse_snapshot(message.SerializeToString(), receipt, timezone=TORONTO)[0] == "ok"


def test_ttc_audit_requires_same_bus_route_and_pre_event_positions(tmp_path):
    delays = tmp_path / "delays.csv"
    pd.DataFrame(
        [
            ("1", "2026-12-21T00:00:00", "96 WILSON", "16:30", "EFP", "15", "3422"),
            ("2", "2026-12-21T00:00:00", "96 WILSON", "16:30", "EFP", "15", "3423"),
            ("3", "2026-11-01T00:00:00", "96 WILSON", "01:30", "EFP", "15", "3422"),
        ],
        columns=["_id", "Date", "Line", "Time", "Code", "Min Delay", "Vehicle"],
    ).to_csv(delays, index=False)
    anchor = int(datetime(2026, 12, 21, 16, 30, tzinfo=TORONTO).timestamp())
    store = Store(tmp_path / "gps", "ttc")
    for timestamp in (anchor - 180, anchor - 120, anchor - 60, anchor + 60):
        observations = [
            ("3422", timestamp, 43.7, -79.4, 0, "96", None, None, None, None, "vehicle", timestamp),
            ("3423", timestamp, 43.7, -79.4, 0, "97", None, None, None, None, "vehicle", timestamp),
        ]
        store.record((timestamp, "ok", 2, "ttc", "source", None, "terms", None, timestamp), observations)
    report = audit(delays, store.root, tmp_path / "report")
    assert report["match_status"] == {"trace_matched": 1, "no_same_bus_and_route_gps": 1}
    audited = pd.read_parquet(tmp_path / "report" / "ttc_fault_links.parquet")
    assert audited.pre_event_gps_fixes.tolist() == [3, 0]


def test_ttc_control_needs_continued_service_and_no_dispatch_incident(tmp_path):
    delays = tmp_path / "delays.csv"
    pd.DataFrame(
        [
            ("1", "2026-12-21T00:00:00", "96 WILSON", "16:30", "EFP", "15", "3422"),
            ("2", "2026-12-21T00:00:00", "96 WILSON", "16:40", "MFUS", "5", "3424"),
        ],
        columns=["_id", "Date", "Line", "Time", "Code", "Min Delay", "Vehicle"],
    ).to_csv(delays, index=False)
    anchor = int(datetime(2026, 12, 21, 16, 30, tzinfo=TORONTO).timestamp())
    store = Store(tmp_path / "gps", "ttc")
    for offset in (-180, -120, -60, 0, 60, 120, 180):
        ts = anchor + offset
        fixes = [
            (
                vehicle,
                ts,
                43.7 + (offset / 60) * speed,
                -79.4,
                0,
                "96",
                "in-service",
                None,
                None,
                None,
                "vehicle",
                ts,
            )
            for vehicle, speed in [("3422", 0), ("3423", 0.001), ("3424", 0.001), ("3425", 0)]
        ]
        store.record((ts, "ok", 4, "ttc", "source", None, "terms", None, ts), fixes)
    output = tmp_path / "report"
    audit(delays, store.root, output)
    frame, linked = modeling_windows(delays, store.root, output / "ttc_fault_links.parquet")
    assert linked == 1
    assert dict(zip(frame.vehicle_group, frame.target, strict=True)) == {"3422": 1, "3423": 0}
    assert frame.fix_count.tolist() == [3, 3]
    assert frame.last_fix_age_s.tolist() == [60, 60]


def test_ttc_training_gate_and_heldout_model_scores(tmp_path, monkeypatch):
    rows = []
    for index in range(720):
        target = index % 3 == 0
        day = date(2026, 12, 1) + timedelta(days=index // 60)
        rows.append(
            {
                "case_id": str(index),
                "service_day": day.isoformat(),
                "code": "EFP" if target else None,
                "vehicle_group": str(4000 + index),
                "target": int(target),
                **dict.fromkeys(FEATURES, 0.5 + bool(target)),
            }
        )
    data = pd.DataFrame(rows)
    monkeypatch.setattr("ebus.ttc_model.modeling_windows", lambda *_: (data.iloc[:5], 2))
    waiting = train_if_ready(tmp_path, tmp_path, tmp_path, tmp_path)
    assert waiting["status"] == "awaiting_evidence"
    assert not (tmp_path / "model.json").exists()
    monkeypatch.setattr("ebus.ttc_model.modeling_windows", lambda *_: (data, 240))
    evaluated = train_if_ready(tmp_path, tmp_path, tmp_path, tmp_path)
    assert evaluated["status"] == "evaluated"
    held = pd.read_parquet(tmp_path / "heldout_predictions.parquet")
    assert held.service_day.min() == evaluated["test_first_service_day"]
    assert evaluated["test"]["events"] == len(held)
    parameters = evaluated["model"]
    x = data.set_index("vehicle_group").loc[held.vehicle_group, list(FEATURES)].to_numpy()
    normalized = (x - parameters["mean"]) / parameters["scale"]
    np.testing.assert_allclose(
        held.score, expit(normalized @ parameters["weights"] + parameters["intercept"])
    )
