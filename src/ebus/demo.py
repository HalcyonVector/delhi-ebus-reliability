from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .analysis import analyze
from .classifier import FailureModel, read_labels, train
from .pipeline import run
from .reconstruct import Rules
from .release import export_dataset
from .storage import Store, day_start, insert_batch

LAT, LON = 28.65, 77.10


def _write_csv(path, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def make_inputs(root: Path, count: int):
    static = root / "static"
    static.mkdir(parents=True, exist_ok=True)
    tables = {
        "agency": (
            [("DTC", "Delhi Transport Corporation", "https://example.invalid", "Asia/Kolkata")],
            ["agency_id", "agency_name", "agency_url", "agency_timezone"],
        ),
        "routes": ([("r1", "DTC", "DEMO1", 3)], ["route_id", "agency_id", "route_short_name", "route_type"]),
        "trips": (
            [("r1", "daily", "out", 0, "east"), ("r1", "daily", "in", 1, "west")],
            ["route_id", "service_id", "trip_id", "direction_id", "shape_id"],
        ),
        "shapes": (
            [
                (name, LAT, LON + 0.08 * value, i)
                for name, p in [("east", [0, 1]), ("west", [1, 0])]
                for i, value in enumerate(p)
            ],
            ["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
        ),
        "stops": (
            [
                (f"s{i}", f"Synthetic stop {i}", LAT, LON + 0.08 * value)
                for i, value in enumerate([0, 0.25, 0.50, 0.75, 1])
            ],
            ["stop_id", "stop_name", "stop_lat", "stop_lon"],
        ),
        "stop_times": (
            [
                (trip, f"s{stop}", i)
                for trip, stops in [("out", range(5)), ("in", reversed(range(5)))]
                for i, stop in enumerate(stops)
            ],
            ["trip_id", "stop_id", "stop_sequence"],
        ),
    }
    for name, (rows, columns) in tables.items():
        _write_csv(static / f"{name}.txt", rows, columns)
    _write_csv(
        root / "fleet.csv",
        [
            (
                "vehicle_id",
                f"demo-{i:03}",
                "electric" if i % 2 else "cng",
                1,
                "synthetic fixture",
                "DTC",
                "DEMO_DEPOT",
                f"{2018 + i % 7}-01-01",
            )
            for i in range(count)
        ],
        [
            "selector_kind",
            "selector",
            "fuel",
            "confidence",
            "source",
            "operator",
            "depot_id",
            "in_service_since",
        ],
    )
    _write_csv(
        root / "depots.csv",
        [("DEMO_DEPOT", LAT - 0.006, LON, 110, "synthetic fixture")],
        ["depot_id", "lat", "lon", "radius_m", "source"],
    )
    return static


def generate(root: Path, count=24, days=12):
    if count < 2 or days < 1:
        raise ValueError("Demo needs at least two vehicles and one day.")
    static = make_inputs(root, count)
    store = Store(root, "demo")
    start = date(2026, 5, 4)
    incident = {}
    weather = []
    for day_index in range(days):
        day = start + timedelta(days=day_index)
        anchor = day_start(day)
        rows = []
        for i in range(count):
            vehicle = f"demo-{i:03}"
            phase = (i * 3 + day_index * 7) % 11
            shift = 30 * (i % 10)
            for j in range(15):
                ts = anchor + 3 * 3600 + shift - 600 + j * 30
                rows.append((vehicle, ts, LAT - 0.006, LON, 0.0, None, None, None, None, None, "vehicle", ts))
            for cycle in range(8):
                base = anchor + (3 + 2 * cycle) * 3600 + shift
                aborted = False
                for direction, trip in enumerate(["out", "in"]):
                    leg = base + direction * 1800
                    for j in range(51):
                        ts = leg + j * 30
                        frac = j / 50
                        if cycle == 3 and direction == 0:
                            if phase in [1, 2] and j >= 30:
                                if j < 44:
                                    frac = 0.60
                                else:
                                    incident[(str(day), vehicle)] = (leg + 43 * 30, "failure")
                                    aborted = True
                                    break
                            if phase in [3, 4] and 23 <= j < 38:
                                continue
                            if phase == 5 and j >= 32:
                                incident[(str(day), vehicle)] = (leg + 31 * 30, "withdrawal")
                                for k in range(30):
                                    at = ts + 300 + k * 30
                                    rows.append(
                                        (
                                            vehicle,
                                            at,
                                            LAT - 0.006,
                                            LON,
                                            0.0,
                                            None,
                                            None,
                                            None,
                                            None,
                                            None,
                                            "vehicle",
                                            at,
                                        )
                                    )
                                aborted = True
                                break
                        pos = frac if direction == 0 else 1 - frac
                        rows.append(
                            (
                                vehicle,
                                ts,
                                LAT,
                                LON + 0.08 * pos,
                                0.0 if frac == 0.60 else 5.2,
                                "r1",
                                trip,
                                direction,
                                day.strftime("%Y%m%d"),
                                str(leg),
                                "vehicle",
                                ts,
                            )
                        )
                    if aborted:
                        break
                if aborted:
                    break
                if cycle == 7:
                    for j in range(15):
                        ts = base + 3600 + j * 30
                        rows.append(
                            (vehicle, ts, LAT - 0.006, LON, 0.0, None, None, None, None, None, "vehicle", ts)
                        )
        size = Counter(row[-1] for row in rows)
        # The synthetic service feed remains online even when none of the test routes are active.
        polls = [
            (
                ts,
                "ok",
                max(size.get(ts, 0), count),
                "demo",
                "synthetic fixture",
                sha256(f"demo-{ts}".encode()).hexdigest(),
                "synthetic",
                None,
                ts,
            )
            for ts in range(anchor, anchor + 86_400, 30)
        ]
        with store.writer(day) as db:
            insert_batch(db, polls, rows, live=True)
        store.export(day)
        for hour in range(24):
            maximum = 42 + day_index % 3 if day_index % 7 in (2, 3, 4) else 33 + day_index % 4
            weather.append((anchor + hour * 3600, maximum - abs(12 - hour) * 0.5))
    _write_csv(root / "weather.csv", weather, ["hour_ts", "temperature_c"])
    return static, incident


def demo(root: Path, count=24, days=12):
    spool = root / "parquet" / "demo"
    if spool.exists() and len(list(spool.glob("*/current.json"))) > days:
        raise ValueError("Use a fresh demo directory when reducing the number of days.")
    static, incidents = generate(root, count, days)
    output = root / "results"

    def process(model=None, labels=None):
        return run(
            root,
            output,
            "demo",
            static,
            "synthetic fixture",
            root / "fleet.csv",
            root / "depots.csv",
            root / "weather.csv",
            Rules(),
            model=model,
            labels=labels,
        )

    release = process()
    events = pd.read_parquet(release / "events.parquet")
    rows = []
    for event in events.itertuples():
        case = incidents.get((event.service_day, event.vehicle_id))
        if case and abs(case[0] - event.last_in_service_ts) <= 90:
            label = case[1]
        elif event.dropout_control:
            label = "gps_dropout"
        elif event.terminal_control:
            label = "layover"
        else:
            label = "normal_service"
        rows.append((event.event_id, label, "synthetic fixture"))
    labels_file = root / "synthetic-labels.csv"
    _write_csv(labels_file, rows, ["event_id", "label", "notes"])
    if len(rows) >= 30 and count >= 10:
        model_dir = root / "model"
        train(events, labels_file, model_dir, 0.6)
        process(FailureModel(model_dir), read_labels(labels_file))
    analyze(output, root / "analysis")
    return export_dataset(output, root / "dataset")
