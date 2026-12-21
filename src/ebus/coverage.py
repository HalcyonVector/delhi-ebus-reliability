import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd

from .enrichment import Registry, registration
from .gtfs import GTFS
from .storage import Store, connect_readonly, iso, partition_paths, service_day


def latest(root: Path, feed: str, now: int, max_age=180):
    store = Store(root, feed)
    used = {}
    for day in {service_day(now - max_age), service_day(now)}:
        path = store.spool(day)
        if not path.exists():
            continue
        with closing(connect_readonly(path)) as connection:
            connection.row_factory = sqlite3.Row
            records = connection.execute(
                """SELECT vehicle_id,ts,lat,lon,speed,route_id,trip_id,timestamp_kind
                   FROM latest WHERE ts BETWEEN ? AND ?""",
                (now - max_age, now + 60),
            )
            for row in records:
                key = row["vehicle_id"]
                if key not in used or row["ts"] > used[key]["ts"]:
                    used[key] = dict(row)
    return sorted(used.values(), key=lambda row: row["vehicle_id"])


def coverage(
    root: Path,
    sources,
    day: date | None = None,
    static: Path | GTFS | None = None,
    registry: Path | None = None,
):
    gtfs = GTFS(static) if isinstance(static, Path) else static
    fleet = Registry(registry)
    now = int(time.time())
    day = day or service_day(now)
    reports, vehicles = {}, {}
    for source in sources:
        store = Store(root, source)
        spool = store.spool(day)
        partition = root / "parquet" / source / str(day)
        if source.startswith("stack_archive") and not (partition / "current.json").is_file():
            reports[source] = {"status": "archive import incomplete" if spool.exists() else "no observations"}
            continue
        if spool.exists():
            with closing(connect_readonly(spool)) as db:
                polls = pd.read_sql_query("SELECT * FROM polls ORDER BY poll_ts", db)
                if source.startswith("stack_archive"):
                    observations = pd.read_sql_query(
                        "SELECT vehicle_id, route_id, trip_id, max(ts) AS ts FROM positions GROUP BY vehicle_id",
                        db,
                    ).to_dict("records")
                else:
                    observations = pd.read_sql_query(
                        "SELECT vehicle_id,route_id,trip_id,ts FROM latest", db
                    ).to_dict("records")
        elif (partition / "current.json").is_file():
            position_path, poll_path = partition_paths(partition)
            polls = pd.read_parquet(poll_path)
            from .pipeline import vehicles as vehicle_rows

            observations = [
                group.iloc[-1][["vehicle_id", "route_id", "trip_id", "ts"]].to_dict()
                for _, group in vehicle_rows(position_path)
            ]
        else:
            reports[source] = {"status": "no observations"}
            continue
        identities = set()
        operators, fuels = Counter(), Counter()
        for row in observations:
            identities.add(registration(row["vehicle_id"]) or row["vehicle_id"])
            match = fleet.match(source, row["vehicle_id"], day, [])
            agency = "DTC" if source.startswith("stack_archive") else "unknown"
            if gtfs is not None and not source.startswith("stack_archive"):
                route = gtfs.routes.get(gtfs.route_id(row["trip_id"], row["route_id"]))
                agency = route.operator if route else "unknown"
            operators[match.operator or agency] += 1
            fuels[match.fuel if match.confidence >= 0.8 else "unknown"] += 1
        healthy = polls[polls.status.isin(["ok", "archive"])]
        vehicles[source] = identities
        reports[source] = {
            "status": str(polls.status.iat[-1]) if len(polls) else "no polls",
            "observed_vehicle_ids": len(identities),
            "operator_coverage_by_latest_route_or_registry": dict(operators),
            "fuel_coverage_by_direct_evidence": dict(fuels),
            "poll_status_counts": {
                status: int(count) for status, count in polls.status.value_counts().items()
            },
            "first_healthy_at": iso(healthy.poll_ts.min()) if len(healthy) else None,
            "last_healthy_at": iso(healthy.poll_ts.max()) if len(healthy) else None,
            "median_vehicles_per_healthy_poll": float(healthy.vehicle_count.median())
            if len(healthy)
            else None,
        }
    comparisons = []
    for index, (left, first) in enumerate(vehicles.items()):
        for right, second in list(vehicles.items())[index + 1 :]:
            comparisons.append(
                {
                    "feeds": [left, right],
                    "shared_ids": len(first & second),
                    "left_only": len(first - second),
                    "right_only": len(second - first),
                    "jaccard": len(first & second) / len(first | second) if first or second else None,
                }
            )
    return {"service_day": str(day), "feeds": reports, "id_overlap": comparisons}
