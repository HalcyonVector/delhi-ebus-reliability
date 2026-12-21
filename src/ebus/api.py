import json
import time
from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pyarrow import ArrowNotImplementedError

from .analysis import summaries
from .coverage import coverage, latest
from .gtfs import GTFS
from .pipeline import current_release, event_traces
from .storage import iso

LiveFeed = Literal["otd", "chartr", "demo"]
CoverageFeed = Literal["otd", "chartr", "stack_archive", "stack_archive_sample", "demo"]


def records(frame: pd.DataFrame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def create_app(root: Path, output: Path, gtfs: Path | None = None, registry: Path | None = None):
    app = FastAPI(title="Delhi E-Bus Reliability API", version="0.1.0")

    @cache
    def static():
        return GTFS(gtfs) if gtfs else None

    def release():
        try:
            return current_release(output)
        except FileNotFoundError as exc:
            raise HTTPException(503, "No reconstructed dataset is available") from exc

    def filtered(name, start=None, end=None, depot=None, fuel=None):
        if start and end and start > end:
            raise HTTPException(422, "start must precede or equal end")
        filters = []
        if start:
            filters.append(("service_day", ">=", str(start)))
        if end:
            filters.append(("service_day", "<=", str(end)))
        if depot:
            filters.append(("depot_id", "==", depot))
        if fuel:
            filters.append(("fuel", "==", fuel))
        try:
            return pd.read_parquet(release() / f"{name}.parquet", filters=filters or None)
        except (TypeError, ValueError, ArrowNotImplementedError):
            frame = pd.read_parquet(release() / f"{name}.parquet")
            if frame.empty:
                return frame
            raise

    @app.get("/health")
    def health():
        pointer = output / "current.json"
        return {"status": "ok", "dataset_available": pointer.is_file(), "as_of": iso(time.time())}

    @app.get("/dataset")
    def dataset():
        return json.loads((release() / "manifest.json").read_text(encoding="utf-8"))

    @app.get("/coverage")
    def compare_feeds(day: date | None = None, feed: Annotated[list[CoverageFeed] | None, Query()] = None):
        return coverage(root, feed or ["otd", "chartr", "stack_archive"], day, static(), registry)

    @app.get("/fleet/latest")
    def fleet_latest(feed: LiveFeed = "chartr", max_age: int = Query(180, ge=30, le=900)):
        now = int(time.time())
        observations = latest(root, feed, now, max_age)
        return {
            "feed": feed,
            "as_of": iso(now),
            "freshness_seconds": max_age,
            "vehicle_count": len(observations),
            "vehicles": observations,
        }

    @app.get("/vehicle-days")
    def vehicle_days(
        start: date | None = None,
        end: date | None = None,
        depot: str | None = None,
        fuel: str | None = None,
        limit: int = Query(100, ge=1, le=2000),
        offset: int = Query(0, ge=0),
    ):
        frame = filtered("vehicle_days", start, end, depot, fuel)
        return {"count": len(frame), "items": records(frame.iloc[offset : offset + limit])}

    @app.get("/events")
    def events(
        start: date | None = None,
        end: date | None = None,
        depot: str | None = None,
        fuel: str | None = None,
        status: str | None = None,
        limit: int = Query(100, ge=1, le=2000),
        offset: int = Query(0, ge=0),
    ):
        frame = filtered("events", start, end, depot, fuel)
        if status:
            frame = frame[frame.status.eq(status)]
        return {"count": len(frame), "items": records(frame.iloc[offset : offset + limit])}

    @app.get("/events/{event_id}/trace")
    def trace(event_id: str):
        path = release()
        events = pd.read_parquet(path / "events.parquet")
        event = events[events.event_id.eq(event_id)]
        if event.empty:
            raise HTTPException(404, "Unknown event")
        observations = event_traces(path, [event_id], event.service_day.tolist())
        return {"event": records(event)[0], "trace": records(observations)}

    @app.get("/events/{event_id}/followup")
    def event_followup(event_id: str):
        directory = output / "followup_scores" / release().name
        if not (directory / "metadata.json").is_file():
            raise HTTPException(404, "No follow-up scores for this release")
        scores = pd.read_parquet(directory / "scores.parquet", filters=[("event_id", "==", event_id)])
        if scores.empty:
            raise HTTPException(404, "Unknown event")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return {"target": metadata["target"], "threshold": metadata["threshold"], **records(scores)[0]}

    @app.get("/trends/depot")
    def depot_trends(start: date | None = None, end: date | None = None, depot: str | None = None):
        frame = filtered("vehicle_days", start, end, depot)
        return records(summaries(frame, ["service_day", "depot_id"]))

    @app.get("/trends/route")
    def route_trends(start: date | None = None, end: date | None = None, route_id: str | None = None):
        frame = filtered("exposure", start, end)
        if route_id:
            frame = frame[frame.route_id.eq(route_id)]
        return records(summaries(frame, ["service_day", "route_id"]))

    @app.get("/heat/range")
    def heat_range(start: date | None = None, end: date | None = None, fuel: str | None = None):
        frame = filtered("vehicle_days", start, end, fuel=fuel)
        frame = frame[frame.eligible.astype(bool)].dropna(subset=["daily_max_c"]).copy()
        frame["fuel"] = frame.fuel.where(frame.fuel_confidence.ge(0.8), "unknown")
        frame["temperature_bin_c"] = (frame.daily_max_c // 2) * 2
        bins = frame.groupby(["fuel", "temperature_bin_c"], as_index=False).agg(
            vehicle_days=("vehicle_id", "size"),
            median_daily_km=("daily_km", "median"),
            median_service_km=("service_km", "median"),
            midday_depot_minutes=("midday_depot_minutes", "mean"),
        )
        return records(bins)

    return app
