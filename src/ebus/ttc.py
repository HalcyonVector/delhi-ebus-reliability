"""Audit Toronto operator fault records against archived vehicle positions."""

import argparse
from contextlib import ExitStack, closing
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from .storage import TORONTO, Store, atomic_path, connect_readonly, service_day, write_json

SOURCE = "https://open.toronto.ca/dataset/ttc-bus-delay-data/"
FAULTS = {"EFDB": "disc brakes", "EFD": "doors", "EFP": "propulsion", "EFRA": "ramp"}
HISTORY_SECONDS = 600


def read_dispatch(path: Path) -> tuple[pd.DataFrame, dict]:
    rows = pd.read_csv(path, dtype=str)
    dates = pd.to_datetime(rows.Date, format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    vehicles = rows.Vehicle.str.strip()
    times = pd.to_datetime(
        dates.dt.strftime("%Y-%m-%d") + " " + rows.Time.str.strip(),
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    ).dt.tz_localize(TORONTO, ambiguous="NaT", nonexistent="NaT")
    valid = vehicles.str.fullmatch(r"[1-9]\d{2,5}", na=False) & times.notna()
    incidents = pd.DataFrame(
        {
            "incident_id": rows.loc[valid, "_id"],
            "vehicle_id": vehicles[valid],
            "route_id": rows.loc[valid, "Line"].str.extract(r"^\s*(\d{1,3})(?:\s|$)", expand=False),
            "code": rows.loc[valid, "Code"],
            "equipment": rows.loc[valid, "Code"].map(FAULTS),
            "reported_at": times[valid].dt.tz_convert(UTC),
            "delay_minutes": pd.to_numeric(rows.loc[valid, "Min Delay"], errors="coerce"),
        }
    )
    return incidents, {
        "dispatch_rows": len(rows),
        "dispatch_from_local_date": dates.min().date().isoformat(),
        "dispatch_through_local_date": dates.max().date().isoformat(),
    }


def read_faults(path: Path) -> tuple[pd.DataFrame, dict]:
    incidents, meta = read_dispatch(path)
    return incidents.loc[incidents.code.isin(FAULTS) & incidents.delay_minutes.gt(0)].copy(), meta


def audit(delays: Path, gps: Path, output: Path) -> dict:
    faults, report = read_faults(delays)
    store = Store(gps, "ttc")
    active = {}
    with ExitStack() as stack:
        for path in sorted(store.spool(date.today()).parent.glob("????-??-??.sqlite")):
            day = date.fromisoformat(path.stem)
            connection = stack.enter_context(closing(connect_readonly(path)))
            connection.execute("BEGIN")
            first, last = connection.execute(
                "SELECT min(poll_ts), max(poll_ts) FROM polls WHERE status='ok'"
            ).fetchone()
            if first is not None:
                active[day] = (connection, first, last)
        results = []
        for row in faults.itertuples(index=False):
            anchor = int(row.reported_at.timestamp())
            start = anchor - HISTORY_SECONDS
            days = {service_day(start, TORONTO), service_day(anchor, TORONTO)}
            partitions = (active[day] for day in sorted(days & active.keys()))
            connections = [db for db, first, last in partitions if first <= anchor and last >= start]
            if not connections:
                results.append(("no_overlapping_gps", 0, None))
                continue
            if pd.isna(row.route_id):
                results.append(("unmapped_dispatch_route", 0, None))
                continue
            movement = sorted(
                {
                    ts
                    for connection in connections
                    for (ts,) in connection.execute(
                        """SELECT ts FROM positions
                       WHERE vehicle_id=? AND ts>=? AND ts<? AND route_id=? AND timestamp_kind='vehicle'""",
                        (row.vehicle_id, start, anchor, row.route_id),
                    )
                }
            )
            if not movement:
                results.append(("no_same_bus_and_route_gps", 0, None))
                continue
            gap = anchor - movement[-1]
            sufficient = len(movement) >= 3 and movement[-1] - movement[0] >= 120 and gap <= 180
            results.append(
                ("trace_matched" if sufficient else "insufficient_same_bus_gps", len(movement), gap)
            )
    columns = ["status", "pre_event_gps_fixes", "seconds_since_last_fix"]
    audited = faults.join(pd.DataFrame(results, index=faults.index, columns=columns))
    report.update(
        {
            "dispatch_source": SOURCE,
            "equipment_fault_delay_candidates": len(audited),
            "candidate_vehicles": int(audited.vehicle_id.nunique()),
            "candidates_by_code": audited.code.value_counts().to_dict(),
            "gps_first_success_utc": datetime.fromtimestamp(
                min(first for _, first, _ in active.values()), UTC
            ).isoformat()
            if active
            else None,
            "gps_last_success_utc": datetime.fromtimestamp(
                max(last for _, _, last in active.values()), UTC
            ).isoformat()
            if active
            else None,
            "match_status": audited.status.value_counts().to_dict(),
        }
    )
    with atomic_path(output / "ttc_fault_links.parquet") as temporary:
        audited.to_parquet(temporary, index=False)
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/inputs/public-gps-breakdowns/toronto")
    parser.add_argument("--delays", type=Path, default=root / "delays.csv")
    parser.add_argument("--gps", type=Path, default=root / "gps")
    parser.add_argument("--output", type=Path, default=Path("artifacts/toronto-gps-audit"))
    args = parser.parse_args()
    report = audit(args.delays, args.gps, args.output)
    print(f"Audited {report['equipment_fault_delay_candidates']:,} candidates. {report['match_status']}")


if __name__ == "__main__":
    main()
