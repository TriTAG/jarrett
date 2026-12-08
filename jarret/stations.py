"""Station Catalog: GTFS station discovery, clustering, deduplication, and connecting-route lookup."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Sequence

import networkx as nx
import numpy as np

from .gtfs import get_parent_stations, get_route_stops, index_stop_routes

_STATION_DIR_RE = re.compile(
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$",
    re.IGNORECASE,
)


def normalize_station_name(name: str) -> str:
    """Strip trailing directional qualifiers (e.g. ' - Northbound') from a stop name."""
    cleaned = _STATION_DIR_RE.sub("", str(name).strip()).strip()
    return cleaned or str(name).strip()


def canonical_station_key(name: str) -> str:
    """Case-insensitive canonical key normalizing '&' and 'and' for station matching."""
    norm = normalize_station_name(name).lower()
    norm = re.sub(r"\s*&\s*", " and ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def group_station_stops(raw_stops, utm_proj, max_cluster_dist: float = 250.0) -> list[dict[str, object]]:
    """Group directional/platform GTFS stops into distinct physical stations."""
    if not raw_stops:
        return []

    projected = []
    for stop in raw_stops:
        x, y = utm_proj(stop["stop_lon"], stop["stop_lat"])
        projected.append(
            {
                **stop,
                "x": float(x),
                "y": float(y),
                "norm_name": normalize_station_name(stop["stop_name"]),
            }
        )

    g = nx.Graph()
    g.add_nodes_from(range(len(projected)))
    for i in range(len(projected)):
        si = projected[i]
        for j in range(i + 1, len(projected)):
            sj = projected[j]
            same_parent = (
                si["parent_station"] is not None
                and si["parent_station"] == sj["parent_station"]
            )
            same_name = si["norm_name"].lower() == sj["norm_name"].lower()
            if same_parent or (
                same_name
                and math.hypot(si["x"] - sj["x"], si["y"] - sj["y"]) <= max_cluster_dist
            ):
                g.add_edge(i, j)

    stations = []
    for comp in nx.connected_components(g):
        members = sorted((projected[idx] for idx in comp), key=lambda s: s["stop_id"])
        stations.append(
            {
                "name": members[0]["norm_name"],
                "stop_ids": [m["stop_id"] for m in members],
                "station_routes": sorted({r for m in members for r in m["routes"]}),
                "x": float(np.mean([m["x"] for m in members])),
                "y": float(np.mean([m["y"] for m in members])),
            }
        )
    stations.sort(key=lambda s: (s["name"].lower(), s["stop_ids"][0]))
    return stations


@dataclass(frozen=True)
class StationRecord:
    """A resolved physical transit station in planar UTM coordinates."""

    name: str
    stop_ids: list[str]
    station_routes: list[str]
    x: float
    y: float
    from_station_routes: bool = True


@dataclass(frozen=True)
class StationCatalog:
    """Resolved configured stations and canonical-name stop index for connecting-route lookup."""

    stations: tuple[StationRecord, ...]
    _stops_by_key: dict[str, tuple[tuple[float, float, tuple[str, ...]], ...]]

    @classmethod
    def from_schedule(
        cls,
        schedule,
        utm_proj,
        station_routes: Sequence[str] = (),
        extra_stations: Sequence[str] = (),
    ) -> StationCatalog:
        """Scan *schedule* once to resolve configured stations and index all stops by canonical name."""
        if not station_routes and not extra_stations:
            return cls(stations=(), _stops_by_key={})

        stop_routes = index_stop_routes(schedule, None)
        records: list[StationRecord] = []

        if station_routes:
            raw_stops = get_route_stops(schedule, station_routes, stop_routes=stop_routes)
            for st in group_station_stops(raw_stops, utm_proj):
                records.append(
                    StationRecord(
                        name=st["name"],
                        stop_ids=st["stop_ids"],
                        station_routes=st["station_routes"],
                        x=st["x"],
                        y=st["y"],
                        from_station_routes=True,
                    )
                )

        if extra_stations:
            existing_keys = {canonical_station_key(st.name) for st in records}
            for pst in get_parent_stations(schedule, extra_stations, stop_routes=stop_routes):
                x, y = utm_proj(pst["stop_lon"], pst["stop_lat"])
                key = canonical_station_key(pst["stop_name"])
                if key in existing_keys:
                    continue
                if any(
                    math.hypot(float(x) - st.x, float(y) - st.y) <= 150.0
                    for st in records
                ):
                    continue
                records.append(
                    StationRecord(
                        name=pst["stop_name"],
                        stop_ids=pst["child_stop_ids"],
                        station_routes=pst["routes"],
                        x=float(x),
                        y=float(y),
                        from_station_routes=False,
                    )
                )
                existing_keys.add(key)

        records.sort(
            key=lambda s: (s.name.lower(), s.stop_ids[0] if s.stop_ids else "")
        )

        by_key: dict[str, list[tuple[float, float, tuple[str, ...]]]] = {}
        for stop in get_route_stops(schedule, None, stop_routes=stop_routes):
            sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
            key = canonical_station_key(stop["stop_name"])
            by_key.setdefault(key, []).append(
                (float(sx), float(sy), tuple(stop["routes"]))
            )
        frozen_by_key = {k: tuple(v) for k, v in by_key.items()}
        return cls(stations=tuple(records), _stops_by_key=frozen_by_key)

    def connecting_routes_for(self, station: StationRecord, max_dist: float = 250.0) -> set[str]:
        """Return all GTFS routes serving same-name stops within *max_dist* metres of *station*."""
        key = canonical_station_key(station.name)
        found: set[str] = set()
        for sx, sy, srts in self._stops_by_key.get(key, ()):
            if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                found.update(srts)
        return found
