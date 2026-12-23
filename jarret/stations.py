"""Station Catalog: GTFS station discovery, clustering, deduplication, and connecting-route lookup."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence

import networkx as nx
import numpy as np

from .config import (
    DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN,
    DEFAULT_STATION_DIR_PATTERN,
    StationsConfig,
)
from .gtfs import (
    get_parent_stations,
    get_route_metadata,
    get_route_stops,
    index_stop_routes,
    resolve_route_ids,
)
from .route_groups import ResolvedRouteGroups

_STATION_DIR_RE = re.compile(DEFAULT_STATION_DIR_PATTERN, re.IGNORECASE)
_STATION_BUS_RE = re.compile(DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN, re.IGNORECASE)
_STATION_PREFIX_RE = re.compile(r"^\s*UP\s+Express\s+", re.IGNORECASE)
_RAIL_ONLY_SUFFIX_RE = re.compile(r"^\s*(?:[-–]\s*)?GO(?:/UP)?\s*$", re.IGNORECASE)
_PAREN_SEGMENT_RE = re.compile(r"\(([^()]+)\)")


def _compile_regex(
    pattern: str | re.Pattern[str] | None,
    default: re.Pattern[str],
) -> re.Pattern[str]:
    if pattern is None:
        return default
    if isinstance(pattern, re.Pattern):
        return pattern
    return re.compile(pattern, re.IGNORECASE)


def _compile_dir_regex(pattern: str | re.Pattern[str] | None) -> re.Pattern[str]:
    return _compile_regex(pattern, _STATION_DIR_RE)


def normalize_station_name(
    name: str,
    directional_suffix_pattern: str | re.Pattern[str] | None = None,
) -> str:
    """Strip trailing directional qualifiers (e.g. ' - Northbound') from a stop name."""
    regex = _compile_dir_regex(directional_suffix_pattern)
    cleaned = regex.sub("", str(name).strip()).strip()
    return cleaned or str(name).strip()


def _canonical_key(text: str) -> str:
    norm = re.sub(r"\s*&\s*", " and ", str(text).strip().lower())
    return re.sub(r"\s+", " ", norm).strip()


def canonical_station_key(
    name: str,
    directional_suffix_pattern: str | re.Pattern[str] | None = None,
) -> str:
    """Case-insensitive canonical key normalizing '&' and 'and' for station matching."""
    return _canonical_key(normalize_station_name(name, directional_suffix_pattern))


def _strip_connecting_qualifiers(
    text: str,
    dir_re: re.Pattern[str],
    bus_re: re.Pattern[str],
) -> tuple[str, bool]:
    """Strip directional, transit-brand prefix, and bus/terminal suffixes; report if a bus suffix matched."""
    cleaned = normalize_station_name(text, dir_re)
    cleaned = _STATION_PREFIX_RE.sub("", cleaned).strip()
    match = bus_re.search(cleaned)
    is_bus_suffix = False
    if match is not None:
        matched_text = match.group(0)
        is_bus_suffix = bool(matched_text.strip()) and not bool(
            _RAIL_ONLY_SUFFIX_RE.match(matched_text)
        )
        cleaned = (cleaned[: match.start()] + cleaned[match.end() :]).strip()
    return _canonical_key(cleaned), is_bus_suffix


def _connecting_keys_for_stop(
    name: str,
    dir_re: re.Pattern[str],
    bus_re: re.Pattern[str],
) -> list[tuple[str, bool]]:
    """Return ``(canonical_key, is_bus_suffix)`` entries for a stop name and any parenthesized station tag."""
    base = normalize_station_name(name, dir_re)
    entries: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()
    primary_key, is_bus = _strip_connecting_qualifiers(base, dir_re, bus_re)
    if primary_key:
        entry = (primary_key, is_bus)
        seen.add(entry)
        entries.append(entry)
    for inner in _PAREN_SEGMENT_RE.findall(base):
        inner_key, inner_is_bus = _strip_connecting_qualifiers(inner, dir_re, bus_re)
        if inner_key:
            entry = (inner_key, inner_is_bus)
            if entry not in seen:
                seen.add(entry)
                entries.append(entry)
    return entries


def group_station_stops(
    raw_stops,
    utm_proj,
    max_cluster_dist: float = 250.0,
    directional_suffix_pattern: str | re.Pattern[str] | None = None,
) -> list[dict[str, object]]:
    """Group directional/platform GTFS stops into distinct physical stations."""
    if not raw_stops:
        return []

    dir_re = _compile_dir_regex(directional_suffix_pattern)
    projected = []
    for stop in raw_stops:
        x, y = utm_proj(stop["stop_lon"], stop["stop_lat"])
        projected.append(
            {
                **stop,
                "x": float(x),
                "y": float(y),
                "norm_name": normalize_station_name(stop["stop_name"], dir_re),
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
    _dir_re: re.Pattern[str] = _STATION_DIR_RE
    _bus_re: re.Pattern[str] = _STATION_BUS_RE
    _connecting_stops_by_key: dict[
        str, tuple[tuple[float, float, tuple[str, ...], bool], ...]
    ] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls,
        schedule,
        utm_proj,
        stations: StationsConfig,
        *,
        route_groups: ResolvedRouteGroups | None = None,
    ) -> StationCatalog:
        """Build a StationCatalog directly from a ``StationsConfig``.

        ``stations.routes`` are strictly resolved as Route Group names against
        *route_groups* (or the built-in ``all`` group when *route_groups* is omitted).
        """
        resolved_ids: list[str] | None = None
        if stations.routes:
            groups = (
                ResolvedRouteGroups.from_metadata({}, get_route_metadata(schedule))
                if route_groups is None
                else route_groups
            )
            resolved_ids = sorted(groups.members(stations.routes))
        return cls.from_schedule(
            schedule,
            utm_proj,
            station_routes=(),
            extra_stations=stations.extra,
            directional_suffix_pattern=stations.directional_suffix_pattern,
            connecting_bus_suffix_pattern=stations.connecting_bus_suffix_pattern,
            resolved_route_ids=resolved_ids,
        )

    @classmethod
    def from_schedule(
        cls,
        schedule,
        utm_proj,
        station_routes: Sequence[str] = (),
        extra_stations: Sequence[str] = (),
        directional_suffix_pattern: str | re.Pattern[str] | None = None,
        connecting_bus_suffix_pattern: str | re.Pattern[str] | None = None,
        resolved_route_ids: Sequence[str] | None = None,
    ) -> StationCatalog:
        """Scan *schedule* once to resolve configured stations and index all stops by canonical name."""
        dir_re = _compile_dir_regex(directional_suffix_pattern)
        bus_re = _compile_regex(connecting_bus_suffix_pattern, _STATION_BUS_RE)
        if not station_routes and not resolved_route_ids and not extra_stations:
            return cls(
                stations=(),
                _stops_by_key={},
                _dir_re=dir_re,
                _bus_re=bus_re,
                _connecting_stops_by_key={},
            )

        stop_routes = index_stop_routes(schedule, None)
        records: list[StationRecord] = []

        target_route_ids = (
            list(resolved_route_ids)
            if resolved_route_ids is not None
            else (resolve_route_ids(schedule, station_routes) if station_routes else [])
        )
        if target_route_ids:
            raw_stops = get_route_stops(schedule, target_route_ids, stop_routes=stop_routes)
            for st in group_station_stops(raw_stops, utm_proj, directional_suffix_pattern=dir_re):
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
            existing_keys = {canonical_station_key(st.name, dir_re) for st in records}
            for pst in get_parent_stations(schedule, extra_stations, stop_routes=stop_routes):
                x, y = utm_proj(pst["stop_lon"], pst["stop_lat"])
                key = canonical_station_key(pst["stop_name"], dir_re)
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
        conn_by_key: dict[str, list[tuple[float, float, tuple[str, ...], bool]]] = {}
        for stop in get_route_stops(schedule, None, stop_routes=stop_routes):
            sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
            fx, fy = float(sx), float(sy)
            rts = tuple(stop["routes"])
            key = canonical_station_key(stop["stop_name"], dir_re)
            by_key.setdefault(key, []).append((fx, fy, rts))
            for c_key, is_bus in _connecting_keys_for_stop(
                stop["stop_name"], dir_re, bus_re
            ):
                conn_by_key.setdefault(c_key, []).append((fx, fy, rts, is_bus))
        frozen_by_key = {k: tuple(v) for k, v in by_key.items()}
        frozen_conn_by_key = {k: tuple(v) for k, v in conn_by_key.items()}
        return cls(
            stations=tuple(records),
            _stops_by_key=frozen_by_key,
            _dir_re=dir_re,
            _bus_re=bus_re,
            _connecting_stops_by_key=frozen_conn_by_key,
        )

    def connecting_routes_for(self, station: StationRecord, max_dist: float = 250.0) -> set[str]:
        """Return all GTFS routes serving matching station or bus-terminal stops within *max_dist* metres."""
        found: set[str] = set()
        key = canonical_station_key(station.name, self._dir_re)
        for sx, sy, srts in self._stops_by_key.get(key, ()):
            if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                found.update(srts)

        station_key, _ = _strip_connecting_qualifiers(
            station.name, self._dir_re, self._bus_re
        )
        if station_key and self._connecting_stops_by_key:
            for sx, sy, srts, _ in self._connecting_stops_by_key.get(station_key, ()):
                if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                    found.update(srts)

            # Match bus terminal stems that form a word-prefix of an extended station name
            # (e.g. 'Brampton Bus Terminal' -> 'Brampton' for 'Brampton Innovation District GO').
            words = station_key.split()
            for count in range(1, len(words)):
                prefix = " ".join(words[:count])
                if len(prefix) < 4:
                    continue
                for sx, sy, srts, is_bus in self._connecting_stops_by_key.get(prefix, ()):
                    if is_bus and math.hypot(sx - station.x, sy - station.y) <= max_dist:
                        found.update(srts)
        return found
