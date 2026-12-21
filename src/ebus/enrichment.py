import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .collector import archive_payload
from .gtfs import csv_rows, route_key, xy
from .storage import DELHI, atomic_path, iso

WEATHER = "https://archive-api.open-meteo.com/v1/archive"
KOLKATA_OFFSET = 19_800
FUELS = {"electric", "cng", "other", "unknown"}


def registration(value):
    key = re.sub(r"[^A-Z0-9]", "", value.upper())
    return key if re.fullmatch(r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}", key) else None


def route_evidence_key(value):
    key = route_key(value)
    match = re.fullmatch(r"(D[0-9]+)(?:UP|DN|DOWN)(?:DEVI)?", key)
    return match[1] if match else key


@dataclass(frozen=True)
class Evidence:
    source: str = ""
    fuel: str = "unknown"
    confidence: float = 0
    operator: str = ""
    depot_id: str = ""
    in_service_since: date | None = None
    kind: str = "unknown"

    def age(self, day):
        if self.in_service_since and day >= self.in_service_since:
            return (day - self.in_service_since).days / 365.25
        return np.nan


class Registry:
    def __init__(self, path: Path | None):
        self.entries = defaultdict(list)
        if path is None:
            return
        for row in csv_rows(path):
            kind = row["selector_kind"]
            selector = row["selector"].strip()
            confidence = float(row["confidence"])
            if not 0 <= confidence <= 1 or row["fuel"] not in FUELS or not row["source"] or not selector:
                raise ValueError(f"Invalid fleet registry entry for {selector}")
            if kind == "registration":
                selector = registration(selector)
            elif kind == "route":
                selector = route_evidence_key(selector)
                if confidence > 0.75:
                    raise ValueError("Route-only fuel evidence cannot exceed 0.75 confidence")
            elif kind != "vehicle_id":
                raise ValueError(f"Unsupported fleet selector {kind}")
            if not selector:
                raise ValueError("Invalid registry selector")
            evidence = Evidence(
                row["source"],
                row["fuel"],
                confidence,
                row.get("operator", ""),
                row.get("depot_id", ""),
                date.fromisoformat(row["in_service_since"]) if row.get("in_service_since") else None,
                kind,
            )
            start = date.fromisoformat(row["valid_from"]) if row.get("valid_from") else date.min
            end = date.fromisoformat(row["valid_to"]) if row.get("valid_to") else date.max
            if end < start:
                raise ValueError(f"Invalid fleet registry dates for {selector}")
            self.entries[kind, selector].append((start, end, row.get("feed", ""), evidence))

    def match(self, source, vehicle, day, route_names):
        def eligible(kind, key):
            return [
                evidence
                for start, end, feed, evidence in self.entries.get((kind, key), ())
                if start <= day <= end and (not feed or feed == source)
            ]

        direct = eligible("vehicle_id", vehicle) + eligible("registration", registration(vehicle))
        known = {item.fuel for item in direct if item.fuel != "unknown"}
        if len(known) > 1:
            return Evidence(source=" | ".join(sorted({item.source for item in direct})), kind="conflict")
        if direct:
            return max(direct, key=lambda item: (item.fuel != "unknown", item.confidence))
        if len(route_names) >= 10:
            # A single route assignment is too weak, and mixed service cannot classify a bus.
            routes = {route_evidence_key(str(name)) for name in route_names}
            evidence = [eligible("route", key) for key in routes]
            if evidence and all(evidence):
                items = [item for matches in evidence for item in matches]
                if len({item.fuel for item in items}) == 1:
                    weakest = min(items, key=lambda item: item.confidence)
                    return Evidence(
                        " | ".join(sorted({item.source for item in items})),
                        weakest.fuel,
                        weakest.confidence,
                        weakest.operator if len({item.operator for item in items}) == 1 else "",
                        kind="route",
                    )
        return Evidence()


class Depots:
    def __init__(self, path: Path | None):
        rows = list(csv_rows(path)) if path else []
        self.ids = np.asarray([row["depot_id"] for row in rows], dtype=object)
        self.radii = np.asarray([float(row["radius_m"]) for row in rows])
        self.centers = xy([float(row["lat"]) for row in rows], [float(row["lon"]) for row in rows])
        if len(set(self.ids)) != len(self.ids) or any(not row["source"] for row in rows):
            raise ValueError("Depot IDs must be unique and each geofence needs a source")
        if not np.isfinite(self.centers).all() or not np.all((self.radii >= 25) & (self.radii <= 500)):
            raise ValueError("Invalid depot coordinates or radius")

    def match(self, points):
        output = np.full(len(points), "", dtype=object)
        if len(self.ids):
            distance = np.linalg.norm(points[:, None, :] - self.centers, axis=2)
            distance[distance > self.radii] = np.inf
            indices = distance.argmin(axis=1)
            inside = np.isfinite(distance.min(axis=1))
            output[inside] = self.ids[indices[inside]]
        return output


def fetch_weather(root: Path, start: date, end: date, output: Path, lat: float, lon: float):
    if end < start:
        raise ValueError("Weather end precedes start")
    response = httpx.get(
        WEATHER,
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m",
            "timezone": "Asia/Kolkata",
            "temperature_unit": "celsius",
            "start_date": str(start),
            "end_date": str(end),
            "models": "era5_land",
        },
        timeout=45,
    )
    response.raise_for_status()
    retrieved = datetime.now(DELHI)
    digest = archive_payload(root, "open_meteo", response.content)
    hourly = response.json()["hourly"]
    offsets = [int(datetime.fromisoformat(t).replace(tzinfo=DELHI).timestamp()) for t in hourly["time"]]
    frame = pd.DataFrame({"hour_ts": offsets, "temperature_c": hourly["temperature_2m"]})
    frame["source_url"] = str(response.request.url)
    frame["fetched_at"] = iso(retrieved.timestamp())
    frame["raw_sha256"] = digest
    frame["license"] = "CC BY 4.0"
    with atomic_path(output) as path:
        frame.to_csv(path, index=False)
    return frame["temperature_c"].notna().sum()


def observation_hours(timestamps):
    return ((timestamps + KOLKATA_OFFSET) // 3600) * 3600 - KOLKATA_OFFSET
