import io
import logging
from collections import defaultdict
from contextlib import ExitStack, closing
from functools import cache, lru_cache
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import httpx

from .collector import valid_coords
from .storage import Store, connect_readonly, insert_batch, service_day

ARCHIVE_README = "https://pub-091bd9e794bb4877b10b29e6df80f065.r2.dev/2026-10/README.md"
ARCHIVE_URL = ARCHIVE_README.replace("README.md", "delhi-dtc-bus-gtfs-rt-2026-10.7z")
LOG = logging.getLogger(__name__)


class _RangeReader(io.RawIOBase):
    def __init__(self, client, url):
        self.client, self.url = client, url
        response = client.head(url)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.etag = response.headers.get("ETag")
        self.offset, self.cache_offset, self.cache = 0, -1, b""
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}[whence]
        self.offset = base + offset
        if self.offset < 0:
            raise ValueError("Seek before archive start")
        return self.offset

    def readinto(self, target):
        if self.offset >= self.size or len(target) == 0:
            return 0
        if not self.cache_offset <= self.offset < self.cache_offset + len(self.cache):
            end = min(self.offset + 8 * 1024**2, self.size) - 1
            self.transferred += end - self.offset + 1
            if self.transferred > 1536 * 1024**2:
                raise ValueError("Single-day archive download exceeded its 1.5 GiB transfer budget")
            headers = {"Range": f"bytes={self.offset}-{end}"}
            if self.etag:
                headers["If-Match"] = self.etag
            with self.client.stream("GET", self.url, headers=headers) as response:
                if response.status_code != 206:
                    raise ValueError(f"Expected a partial archive response, got HTTP {response.status_code}")
                if response.headers.get("Content-Range") != f"bytes {self.offset}-{end}/{self.size}":
                    raise ValueError("Archive Content-Range does not match the requested byte interval")
                self.cache = response.read()
            self.cache_offset = self.offset
        start = self.offset - self.cache_offset
        count = min(len(target), len(self.cache) - start)
        target[:count] = self.cache[start : start + count]
        self.offset += count
        return count


def fetch_archive_day(day, destination: Path) -> Path:
    try:
        import py7zr
    except ImportError as exc:
        raise ValueError(
            "Install the project archive extra to extract individual October 2026 days."
        ) from exc
    if day.year != 2026 or day.month != 10:
        raise ValueError("This public archive only contains October 2026")
    name = day.strftime("bus_movements_%Y_%m_%d.db")
    destination.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(timeout=45, transport=httpx.HTTPTransport(retries=2)) as client,
        TemporaryDirectory(dir=destination) as directory,
    ):
        with (
            io.BufferedReader(_RangeReader(client, ARCHIVE_URL)) as stream,
            py7zr.SevenZipFile(stream) as archive,
        ):
            if name not in archive.getnames():
                raise ValueError(f"The archive has no member named {name}")
            archive.extract(path=directory, targets=[name])
        result = destination / name
        (Path(directory) / name).replace(result)
    return result


def import_archive(root: Path, database: Path, sample_every: int = 1):
    """Import a single extracted Transport Stack vehicle_feed database in bounded batches."""
    with database.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if sample_every < 1:
        raise ValueError("Sampling stride must be positive")
    store = Store(root, "stack_archive" if sample_every == 1 else "stack_archive_sample")
    days, accepted = set(), 0
    sample_note = f"vehicle sample 1/{sample_every}" if sample_every > 1 else None
    date_cache = lru_cache(maxsize=100_000)(service_day)
    with closing(connect_readonly(database)) as source, ExitStack() as writer_stack:
        writers = {}
        query = "SELECT vehicle_id,lat,lng,speed,route_id,trip_id,timestamp FROM vehicle_feed"
        if sample_every > 1:

            @cache
            def selected(vehicle):
                return bool(vehicle) and crc32(vehicle.strip().encode("utf-8")) % sample_every == 0

            source.create_function("sample_vehicle", 1, selected, deterministic=True)
            query += " WHERE sample_vehicle(vehicle_id)"
        cursor = source.execute(query)
        while rows := cursor.fetchmany(50_000):
            batches = defaultdict(list)
            for vehicle, lat, lon, speed, route, trip, ts in rows:
                try:
                    lat, lon, ts = float(lat), float(lon), int(float(ts))
                    day = date_cache(ts)
                except (TypeError, ValueError, OverflowError, OSError):
                    continue
                if not vehicle or not vehicle.strip() or not valid_coords(lat, lon):
                    continue
                if route is not None and isfinite(route) and float(route).is_integer():
                    route = str(int(route))
                elif route is not None:
                    route = str(route)
                reported_speed = (
                    speed if isinstance(speed, (int, float)) and isfinite(speed) and speed >= 0 else None
                )
                batches[day].append(
                    (
                        vehicle.strip(),
                        ts,
                        lat,
                        lon,
                        reported_speed,
                        route,
                        trip or None,
                        None,
                        None,
                        None,
                        "vehicle",
                        (ts // 30) * 30,
                    )
                )
            for day, positions in batches.items():
                if day not in writers:
                    target = writer_stack.enter_context(store.writer(day))
                    for (previous_note,) in target.execute("SELECT DISTINCT message FROM polls"):
                        if previous_note != sample_note:
                            raise ValueError(
                                "Use a separate --data directory for a different sampling stride."
                            )
                    writers[day] = target
                target = writers[day]
                polls = [
                    (
                        ts,
                        "archive",
                        0,
                        store.source,
                        ARCHIVE_README,
                        digest,
                        "Transport Stack release terms",
                        sample_note,
                        None,
                    )
                    for ts in {row[-1] for row in positions}
                ]
                with target:
                    insert_batch(target, polls, positions)
                total = accepted + len(positions)
                if total // 1_000_000 > accepted // 1_000_000:
                    LOG.info("Read %s archive observations before deduplication", f"{total:,}")
                accepted = total
                days.add(day)
    for day in sorted(days):
        # Archive time bins approximate feed availability. Live polling receipts are unavailable.
        with store.writer(day) as db:
            db.execute("CREATE INDEX IF NOT EXISTS archive_poll ON positions(poll_ts,vehicle_id)")
            db.execute(
                """UPDATE polls SET vehicle_count = (
                    SELECT count(DISTINCT vehicle_id) FROM positions WHERE positions.poll_ts = polls.poll_ts
                )"""
            )
        store.export(day)
    return {
        "feed": store.source,
        "sampling_stride": sample_every,
        "accepted_before_deduplication": accepted,
        "service_days": [str(day) for day in sorted(days)],
    }
