import csv
import io
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LON_M = 111_320 * np.cos(np.deg2rad(28.6))
LAT_M = 110_850


def xy(lat, lon):
    return np.column_stack((np.asarray(lon) * LON_M, np.asarray(lat) * LAT_M))


def route_key(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def operator_name(value: str) -> str:
    name = value.upper()
    dtc = bool(re.search(r"\bDTC\b|DELHI TRANSPORT CORPORATION", name))
    cluster = bool(re.search(r"\bDIMTS\b|CLUSTER", name))
    if dtc == cluster:
        return "unknown"
    return "DTC" if dtc else "DIMTS"


def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


@dataclass(frozen=True)
class Route:
    route_id: str
    name: str
    operator: str


class Pattern:
    def __init__(self, key, coords, stops, source, direction):
        coords = np.asarray(coords, dtype=float)
        starts, vectors = coords[:-1], np.diff(coords, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        keep = lengths > 0.1
        self.starts, self.vectors, self.lengths = starts[keep], vectors[keep], lengths[keep]
        if len(self.lengths) == 0:
            raise ValueError("Zero length GTFS pattern")
        self.cumulative = np.r_[0, self.lengths.cumsum()[:-1]]
        self.key, self.source, self.direction = key, source, direction
        self.length = self.lengths.sum()
        subdivisions = np.maximum(1, np.ceil(self.lengths / 70).astype(int))
        self.segments = np.repeat(np.arange(len(self.lengths)), subdivisions)
        fractions = np.concatenate([(np.arange(n) + 0.5) / n for n in subdivisions])
        centers = self.starts[self.segments] + fractions[:, None] * self.vectors[self.segments]
        self.index = cKDTree(centers)
        self.stops = cKDTree(stops) if len(stops) else None
        self.termini = cKDTree(stops[[0, -1]] if len(stops) else coords[[0, -1]])

    def project(self, points):
        _, hits = self.index.query(points, k=min(10, len(self.segments)))
        segments = self.segments[hits.reshape(len(points), -1)]
        delta = points[:, None, :] - self.starts[segments]
        vectors = self.vectors[segments]
        lengths = self.lengths[segments]
        fraction = np.clip((delta * vectors).sum(axis=2) / lengths**2, 0, 1)
        edges = np.linalg.norm(delta - fraction[:, :, None] * vectors, axis=2)
        rows = np.arange(len(points))
        nearest = edges.argmin(axis=1)
        progress = self.cumulative[segments] + fraction * lengths
        distance, along = edges[rows, nearest], progress[rows, nearest]
        # Prefer plausible continuation where a loop or overlap puts two segments nearby.
        ambiguous = ((edges <= distance[:, None] + 15) & (abs(progress - along[:, None]) > 125)).any(axis=1)
        for i in np.flatnonzero(ambiguous):
            if i == 0 or distance[i - 1] > 175:
                continue
            cost = edges[i] + 0.05 * abs(progress[i] - along[i - 1])
            best = cost.argmin()
            if edges[i, best] <= distance[i] + 15:
                distance[i], along[i] = edges[i, best], progress[i, best]
        return distance, along

    def match(self, points):
        distance, along = self.project(points)
        stop_distance = (
            self.stops.query(points)[0] if self.stops is not None else np.full(len(points), np.nan)
        )
        return distance, along, stop_distance, self.termini.query(points)[0]


class GTFS:
    def __init__(self, path: Path):
        with zipfile.ZipFile(path) if path.is_file() else _Directory(path) as feed:
            agencies = list(self._read(feed, "agency"))
            operators = {row.get("agency_id", ""): operator_name(row["agency_name"]) for row in agencies}
            default = agencies[0].get("agency_id", "") if len(agencies) == 1 else ""
            self.routes = {
                row["route_id"]: Route(
                    row["route_id"],
                    row.get("route_short_name") or row.get("route_long_name") or row["route_id"],
                    operators.get(row.get("agency_id") or default, "unknown"),
                )
                for row in self._read(feed, "routes", required=True)
            }
            stops = {
                row["stop_id"]: self._coords(row, "stop") for row in self._read(feed, "stops", required=True)
            }
            shapes, times = defaultdict(list), defaultdict(list)
            for row in self._read(feed, "shapes"):
                coords = self._coords(row, "shape_pt")
                if coords is not None:
                    shapes[row["shape_id"]].append((int(row["shape_pt_sequence"]), coords))
            for row in self._read(feed, "stop_times", required=True):
                if stops.get(row["stop_id"]) is not None:
                    times[row["trip_id"]].append((int(row["stop_sequence"]), row["stop_id"]))
            shape_coords = {
                key: np.asarray([coord for _, coord in sorted(rows)]) for key, rows in shapes.items()
            }
            self.trips = {}
            self.patterns = defaultdict(dict)
            patterns = {}
            for row in self._read(feed, "trips", required=True):
                route, trip = row["route_id"], row["trip_id"]
                direction = int(row["direction_id"]) if row.get("direction_id") in ("0", "1") else None
                ordered = tuple(stop for _, stop in sorted(times[trip]))
                shape = row.get("shape_id", "")
                key = (route, direction, shape, ordered)
                if key not in patterns:
                    stop_points = np.asarray([stops[stop] for stop in ordered])
                    coords = shape_coords.get(shape, stop_points)
                    if len(coords) >= 2 and np.linalg.norm(np.diff(coords, axis=0), axis=1).max() > 0.1:
                        patterns[key] = Pattern(
                            f"{route}:{trip}",
                            coords,
                            stop_points,
                            "shape" if shape in shape_coords else "stop_polyline",
                            direction,
                        )
                    else:
                        patterns[key] = None
                pattern = patterns[key]
                self.trips[trip] = (route, pattern)
                if pattern is not None:
                    self.patterns[route][pattern.key] = pattern
        aliases = defaultdict(set)
        for route, entry in self.routes.items():
            for value in (entry.name, route):
                aliases[route_key(value)].add(route)
        self.aliases = {alias: next(iter(values)) for alias, values in aliases.items() if len(values) == 1}

    @staticmethod
    def _coords(row, prefix):
        try:
            lat, lon = float(row[f"{prefix}_lat"]), float(row[f"{prefix}_lon"])
        except (TypeError, ValueError):
            return None
        if abs(lat) <= 90 and abs(lon) <= 180:
            return (lon * LON_M, lat * LAT_M)
        return None

    @staticmethod
    def _read(feed, name, required=False):
        matches = [member for member in feed.namelist() if member.rsplit("/", 1)[-1] == f"{name}.txt"]
        if not matches and required:
            raise ValueError(f"GTFS is missing {name}.txt")
        if len(matches) > 1:
            raise ValueError(f"GTFS has multiple {name}.txt files")
        if matches:
            with io.TextIOWrapper(feed.open(matches[0]), encoding="utf-8-sig", newline="") as stream:
                yield from csv.DictReader(stream)

    def route_id(self, trip, route):
        if trip in self.trips and (not route or route == self.trips[trip][0] or route not in self.routes):
            return self.trips[trip][0]
        if route in self.routes or not route:
            return route
        return self.aliases.get(route_key(route), route)

    def choose(self, route, trip, direction, points):
        known_route, exact = self.trips.get(trip, (None, None))
        if exact is not None and route == known_route and (direction is None or direction == exact.direction):
            return exact
        candidates = list(self.patterns[route].values())
        directed = [pattern for pattern in candidates if pattern.direction == direction]
        if direction is not None and directed:
            candidates = directed
        if len(candidates) <= 1:
            return next(iter(candidates), None)
        sample = points[np.linspace(0, len(points) - 1, min(20, len(points)), dtype=int)]

        def cost(pattern):
            distance, along = pattern.project(sample)
            good = distance < 175
            progress = np.diff(along[good])
            reverse = np.maximum(-progress - 50, 0).sum()
            return np.median(distance) + 120 * (1 - good.mean()) + 0.05 * reverse

        return min(candidates, key=cost)


class _Directory:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def namelist(self):
        return [item.name for item in self.path.glob("*.txt")]

    def open(self, name):
        return (self.path / name).open("rb")
