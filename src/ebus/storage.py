import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

DELHI = ZoneInfo("Asia/Kolkata")
TORONTO = ZoneInfo("America/Toronto")
POSITION = pa.schema(
    [
        ("vehicle_id", pa.string()),
        ("ts", pa.int64()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("speed", pa.float32()),
        ("route_id", pa.string()),
        ("trip_id", pa.string()),
        ("direction", pa.int8()),
        ("start_date", pa.string()),
        ("start_time", pa.string()),
        ("timestamp_kind", pa.string()),
        ("poll_ts", pa.int64()),
    ]
)
POLL = pa.schema(
    [
        ("poll_ts", pa.int64()),
        ("status", pa.string()),
        ("vehicle_count", pa.int64()),
        ("source", pa.string()),
        ("source_url", pa.string()),
        ("raw_sha256", pa.string()),
        ("license", pa.string()),
        ("message", pa.string()),
        ("feed_ts", pa.int64()),
    ]
)

DDL = """
CREATE TABLE IF NOT EXISTS polls (
    poll_ts INTEGER PRIMARY KEY, status TEXT, vehicle_count INTEGER, source TEXT,
    source_url TEXT, raw_sha256 TEXT, license TEXT, message TEXT, feed_ts INTEGER
);
CREATE TABLE IF NOT EXISTS positions (
    vehicle_id TEXT, ts INTEGER, lat REAL, lon REAL, speed REAL, route_id TEXT,
    trip_id TEXT, direction INTEGER, start_date TEXT, start_time TEXT,
    timestamp_kind TEXT, poll_ts INTEGER REFERENCES polls(poll_ts),
    PRIMARY KEY(vehicle_id, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS latest (
    vehicle_id TEXT PRIMARY KEY, ts INTEGER, lat REAL, lon REAL, speed REAL,
    route_id TEXT, trip_id TEXT, direction INTEGER, start_date TEXT, start_time TEXT,
    timestamp_kind TEXT, poll_ts INTEGER
) WITHOUT ROWID;
"""


def service_day(ts: float, timezone: ZoneInfo = DELHI) -> date:
    return (datetime.fromtimestamp(ts, timezone) - timedelta(hours=3)).date()


def day_start(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, 3, tzinfo=DELHI).timestamp())


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat()


@contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def connect_readonly(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


class Store:
    def __init__(self, root: Path, source: str):
        if not source or not source.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid feed name")
        self.root = root
        self.source = source
        self.timezone = TORONTO if source == "ttc" else DELHI

    def spool(self, day: date) -> Path:
        return self.root / "spool" / self.source / f"{day}.sqlite"

    def mark_dirty(self, day: date):
        marker = self.spool(day).with_suffix(".dirty")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()

    @contextmanager
    def writer(self, day: date):
        path = self.spool(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=30)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA cache_size=-65536")
            connection.executescript(DDL)
            if self.source == "ttc":
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS positions_route_time ON positions (route_id, ts)"
                )
            with connection:
                yield connection

    def record(self, poll: tuple, observations: list[tuple]):
        day = service_day(poll[0], self.timezone)
        self.mark_dirty(day)
        with self.writer(day) as db:
            if db.execute("SELECT 1 FROM polls WHERE poll_ts = ?", (poll[0],)).fetchone() is None:
                insert_batch(db, [poll], observations, live=True)

    def export(self, day: date) -> Path:
        spool = self.spool(day)
        base = self.root / "parquet" / self.source / str(day)
        generation = uuid4().hex
        with closing(connect_readonly(spool)) as db:
            db.execute("BEGIN")
            for table, schema in (("positions", POSITION), ("polls", POLL)):
                order = "vehicle_id,ts" if table == "positions" else "poll_ts"
                cursor = db.execute(f"SELECT * FROM {table} ORDER BY {order}")
                output = base / f"{table}-{generation}.parquet"
                with (
                    atomic_path(output) as temporary,
                    pq.ParquetWriter(temporary, schema, compression="zstd") as writer,
                ):
                    while rows := cursor.fetchmany(65_536):
                        arrays = [
                            pa.array(column, type=field.type) for column, field in zip(zip(*rows), schema)
                        ]
                        writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        write_json(base / "current.json", {"generation": generation})
        return base


def insert_batch(db, polls, positions, *, live=False):
    db.executemany("INSERT OR IGNORE INTO polls VALUES (?,?,?,?,?,?,?,?,?)", polls)
    db.executemany("INSERT OR IGNORE INTO positions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", positions)
    if live:
        db.executemany(
            """INSERT INTO latest VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(vehicle_id) DO UPDATE SET ts=excluded.ts,lat=excluded.lat,lon=excluded.lon,
            speed=excluded.speed,route_id=excluded.route_id,trip_id=excluded.trip_id,
            direction=excluded.direction,start_date=excluded.start_date,start_time=excluded.start_time,
            timestamp_kind=excluded.timestamp_kind,poll_ts=excluded.poll_ts
            WHERE excluded.ts > latest.ts""",
            positions,
        )


def partition_paths(base: Path) -> tuple[Path, Path]:
    generation = json.loads((base / "current.json").read_text(encoding="utf-8"))["generation"]
    return (base / f"positions-{generation}.parquet", base / f"polls-{generation}.parquet")
