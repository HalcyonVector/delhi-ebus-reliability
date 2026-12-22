"""Collect Toronto positions and evaluate after a matching TTC fault release."""

import argparse
import logging
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from threading import Event

import httpx

from .collector import collect
from .storage import atomic_path, write_json
from .ttc import audit, read_dispatch
from .ttc_model import train_if_ready

PACKAGE = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id=ttc-bus-delay-data"
LOG = logging.getLogger(__name__)


def _sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _refresh_delays(path: Path):
    with httpx.Client(
        timeout=45, follow_redirects=True, headers={"User-Agent": "DelhiEBusReliability/0.1"}
    ) as client:
        response = client.get(PACKAGE)
        response.raise_for_status()
        resources = [
            resource
            for resource in response.json()["result"]["resources"]
            if resource["format"].upper() == "CSV"
            and resource["name"].lower().startswith("ttc bus delay data")
        ]
        if not resources:
            raise ValueError("Toronto's catalogue does not list a bus delay CSV")
        resource = max(resources, key=lambda r: r.get("last_modified") or r.get("created") or "")
        url = httpx.URL(resource["url"])
        if url.scheme != "https" or url.host != "ckan0.cf.opendata.inter.prod-toronto.ca":
            raise ValueError("Toronto's bus delay CSV has moved outside its verified publisher")
        previous = read_dispatch(path)[1] if path.is_file() else None
        with atomic_path(path) as temporary:
            with client.stream("GET", url) as response, temporary.open("wb") as handle:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    handle.write(chunk)
            _, release = read_dispatch(temporary)
            if previous and release["dispatch_through_local_date"] < previous["dispatch_through_local_date"]:
                raise ValueError("Toronto's CSV is older than the local copy")
            checksum = _sha256(temporary)
            version = path.parent / "dispatch_releases" / f"{checksum}.csv"
            if not version.exists():
                with atomic_path(version) as destination:
                    shutil.copyfile(temporary, destination)
    return dict(release, url=str(url), sha256=checksum)


def check(root: Path, output: Path):
    release = _refresh_delays(root / "delays.csv")
    write_json(output / "latest_release.json", release)
    joined = audit(root / "delays.csv", root / "gps", output)
    report = train_if_ready(root / "delays.csv", root / "gps", output / "ttc_fault_links.parquet", output)
    state = {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "release": release,
        "latest_successful_gps_poll_utc": joined["gps_last_success_utc"],
        "match_status": joined["match_status"],
        "training": report,
    }
    write_json(output / "watch_status.json", state)
    LOG.info(
        "TTC release through %s. %s GPS links. Model status %s.",
        release["dispatch_through_local_date"],
        joined["match_status"].get("trace_matched", 0),
        report["status"],
    )
    return state


def _capture(root, interval, stop):
    while not stop.is_set():
        try:
            collect(root / "gps", "ttc", interval, False, True, stop=stop)
        except (OSError, ValueError, sqlite3.Error):
            LOG.exception("Toronto capture stopped unexpectedly. Retrying in five minutes.")
            stop.wait(300)


@contextmanager
def _lease(output):
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / "watch.lock.sqlite", timeout=0)) as lease:
        lease.execute("BEGIN IMMEDIATE")
        yield


def watch(root: Path, output: Path, interval: int, release_interval: int):
    if interval < 30 or release_interval <= 0:
        raise ValueError("Use a GPS interval of at least 30 seconds and a positive release interval")
    if (output / "model.json").is_file():
        LOG.info("A held-out TTC model is already available at %s.", output / "model.json")
        return
    # SQLite releases this exclusive writer lease if the process is terminated.
    with _lease(output):
        stop = Event()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="toronto-capture") as executor:
            capture = executor.submit(_capture, root, interval, stop)
            try:
                while True:
                    try:
                        state = check(root, output)
                        if state["training"]["status"] == "evaluated":
                            return
                        pause = release_interval
                    except (httpx.HTTPError, OSError, ValueError, sqlite3.Error, KeyError):
                        LOG.exception("TTC release check failed. GPS capture is continuing.")
                        pause = min(release_interval, 3600)
                    try:
                        capture.result(timeout=pause)
                    except TimeoutError:
                        continue
                    raise RuntimeError("The Toronto capture worker exited unexpectedly")
            finally:
                stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/inputs/public-gps-breakdowns/toronto"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/toronto-gps-audit"))
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--release-interval", type=int, default=86400)
    parser.add_argument("--once", action="store_true", help="Refresh and audit without starting a capture")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.once:
        with _lease(args.output):
            check(args.root, args.output)
    else:
        watch(args.root, args.output, args.interval, args.release_interval)


if __name__ == "__main__":
    main()
