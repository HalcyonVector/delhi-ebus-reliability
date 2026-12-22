import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import zstandard
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2 as gtfs_rt

from .storage import DELHI, Store, atomic_path, service_day

LOG = logging.getLogger(__name__)
OTD_TERMS = "https://otd.delhi.gov.in/static/assets/terms-and-conditions.pdf"
STACK_PORTAL = "https://delhi.transportstack.in/howtojoin"
FEEDS = {
    "otd": ("https://otd.delhi.gov.in/api/realtime/VehiclePositions.pb", "key", "", OTD_TERMS),
    "chartr": (
        (
            "https://dts-backend.transportstack.in/api/dataset/otd/get-file"
            "?agency=delhi-buses&category=realtime_gtfs&filename=VehiclePositions.pb"
        ),
        "",
        "x-api-key",
        STACK_PORTAL,
    ),
    "ttc": (
        "https://gtfsrt.ttc.ca/vehicles/position?format=binary",
        "",
        "",
        "https://open.toronto.ca/dataset/ttc-gtfs-realtime-gtfs-rt/",
    ),
}


@dataclass(frozen=True)
class Feed:
    name: str
    url: str
    key: str
    query: str
    header: str
    terms: str

    @classmethod
    def from_env(cls, name):
        url, query, header, terms = FEEDS[name]
        prefix = name.upper()
        feed = cls(
            name,
            os.getenv(f"{prefix}_VEHICLE_POSITIONS_URL", url),
            os.getenv(f"{prefix}_API_KEY", ""),
            os.getenv(f"{prefix}_AUTH_QUERY", query),
            os.getenv(f"{prefix}_AUTH_HEADER", header),
            os.getenv(f"{prefix}_TERMS", terms),
        )
        if query or header:
            if not feed.key:
                raise ValueError(f"Set {prefix}_API_KEY using your provider-issued credentials.")
            if bool(feed.query) == bool(feed.header):
                raise ValueError("Configure exactly one authentication method per feed.")
        elif feed.key or feed.query or feed.header:
            raise ValueError(f"The public {name} feed uses no API credentials.")
        parts = urlsplit(feed.url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("Feed endpoints must be HTTPS URLs without embedded credentials.")
        if (feed.key and feed.key in feed.url) or (feed.query and feed.query in httpx.URL(feed.url).params):
            raise ValueError("Keep the feed credential in its API_KEY environment variable.")
        return feed


def archive_payload(root: Path, source: str, payload: bytes) -> str:
    digest = sha256(payload).hexdigest()
    path = root / "raw" / source / digest[:2] / f"{digest}.zst"
    if not path.exists():
        with atomic_path(path) as temporary:
            temporary.write_bytes(zstandard.ZstdCompressor(level=3).compress(payload))
    return digest


def valid_coords(lat, lon):
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and abs(lat) <= 90
        and abs(lon) <= 180
        and (lat, lon) != (0, 0)
    )


def parse_snapshot(payload: bytes, poll_ts: int, max_age: int = 180, *, timezone=DELHI):
    message = gtfs_rt.FeedMessage.FromString(payload)
    if not message.IsInitialized() or message.header.incrementality != gtfs_rt.FeedHeader.FULL_DATASET:
        raise ValueError("Expected a complete GTFS-RT snapshot")
    feed_ts = message.header.timestamp or None
    if feed_ts and not poll_ts - max_age <= feed_ts <= poll_ts + 60:
        return "stale", feed_ts, []
    partition = service_day(poll_ts, timezone)
    observations = {}
    for entity in message.entity:
        if entity.is_deleted or not entity.HasField("vehicle"):
            continue
        report = entity.vehicle
        vehicle = (report.vehicle.id or report.vehicle.license_plate or report.vehicle.label).strip()
        position, trip = report.position, report.trip
        if (
            not vehicle
            or not report.HasField("position")
            or not valid_coords(position.latitude, position.longitude)
        ):
            continue
        ts = report.timestamp or feed_ts or poll_ts
        if not poll_ts - max_age <= ts <= poll_ts + 60 or service_day(ts, timezone) != partition:
            continue
        kind = "vehicle" if report.timestamp else "feed" if feed_ts else "receipt"
        speed = position.speed if position.HasField("speed") and 0 <= position.speed <= 60 else None
        if vehicle in observations and observations[vehicle][1] >= ts:
            continue
        observations[vehicle] = (
            vehicle,
            ts,
            position.latitude,
            position.longitude,
            speed,
            trip.route_id or None,
            trip.trip_id or None,
            trip.direction_id if trip.HasField("direction_id") and trip.direction_id <= 1 else None,
            trip.start_date or None,
            trip.start_time or None,
            kind,
            poll_ts,
        )
    return ("ok" if observations else "empty"), feed_ts, list(observations.values())


def retry_after(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def poll(client: httpx.Client, store: Store, feed: Feed, archive: bool = True):
    status, message, feed_ts, digest, observations = "error", None, None, None, []
    code, delay, payload = None, 0.0, None
    try:
        response = client.get(
            feed.url,
            params={**dict(httpx.URL(feed.url).params), feed.query: feed.key} if feed.query else None,
            headers={feed.header: feed.key} if feed.header else None,
        )
        code = response.status_code
        delay = retry_after(response.headers.get("Retry-After"))
        if response.is_success:
            payload = response.content
        else:
            message = f"HTTP {code}"
    except httpx.RequestError as exc:
        message = type(exc).__name__
    fetched = int(time.time())
    if payload is not None:
        try:
            status, feed_ts, observations = parse_snapshot(payload, fetched, timezone=store.timezone)
        except (DecodeError, ValueError, OverflowError, OSError):
            message = "Invalid or unsupported GTFS-RT snapshot"
        digest = archive_payload(store.root, feed.name, payload) if archive else sha256(payload).hexdigest()
    store.record(
        (fetched, status, len(observations), feed.name, feed.url, digest, feed.terms, message, feed_ts),
        observations,
    )
    LOG.info("%s %s vehicles=%d %s", feed.name, status, len(observations), message or "")
    return status, code, delay


def flush_closed(store: Store, active: date):
    for marker in sorted(store.spool(active).parent.glob("*.dirty")):
        day = date.fromisoformat(marker.stem)
        if day < active and store.spool(day).is_file():
            output = store.export(day)
            marker.unlink(missing_ok=True)
            LOG.info("Exported %s", output)


def collect(
    root: Path, name: str, seconds: int, once: bool, archive: bool, *, duration: int | None = None, stop=None
):
    # HTTPX INFO access logs include query strings. OTD authenticates in the query.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    feed = Feed.from_env(name)
    if seconds < 30:
        raise ValueError("Polling interval must be at least 30 seconds")
    if duration is not None and duration <= 0:
        raise ValueError("Capture duration must be positive")
    store = Store(root, name)
    contact = os.getenv("CONTACT_EMAIL", "").strip() if feed.key else ""
    agent = f"DelhiEBusReliability/0.1 (+mailto:{contact})" if contact else "DelhiEBusReliability/0.1"
    failures = 0
    export_day = None
    stop_at = time.monotonic() + duration if duration is not None else math.inf
    healthy = False
    with (
        httpx.Client(timeout=20, headers={"User-Agent": agent}, follow_redirects=False) as client,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="parquet-export") as executor,
    ):
        export = None
        while time.monotonic() < stop_at and (stop is None or not stop.is_set()):
            start = time.monotonic()
            status, code, delay = poll(client, store, feed, archive)
            if code in {401, 403, 404, 410} or (code is not None and 300 <= code < 400):
                raise ValueError(
                    f"{name} returned HTTP {code}. Check the endpoint and access in the provider portal."
                )
            active = service_day(time.time(), store.timezone)
            if once:
                flush_closed(store, active)
                store.export(active)
                return status == "ok"
            if export is not None and export.done():
                try:
                    export.result()
                except (OSError, ValueError) as exc:
                    LOG.error("Could not export a finished day: %s", exc)
                    export_day = None
                export = None
            if active != export_day and export is None:
                export = executor.submit(flush_closed, store, active)
                export_day = active
            failures = 0 if status == "ok" else min(failures + 1, 5)
            healthy |= status == "ok"
            elapsed = time.monotonic()
            pause = min(max(seconds * 2**failures - (elapsed - start), delay, 0), max(stop_at - elapsed, 0))
            if stop is None:
                time.sleep(pause)
            else:
                stop.wait(pause)
        active = service_day(time.time(), store.timezone)
        if store.spool(active).exists():
            if export is not None:
                export.result()
            store.export(active)
        return healthy
