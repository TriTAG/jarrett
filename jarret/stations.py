"""Station Catalog: GTFS station discovery, clustering, deduplication, and connecting-route lookup."""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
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
    index_stop_route_order,
    index_stop_routes,
    resolve_route_ids,
)
from .route_groups import ResolvedRouteGroups
from .topology import canonical_edge, directed_orientation

_STATION_DIR_RE = re.compile(DEFAULT_STATION_DIR_PATTERN, re.IGNORECASE)
_STATION_BUS_RE = re.compile(DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN, re.IGNORECASE)
_STATION_PREFIX_RE = re.compile(r"^\s*UP\s+Express\s+", re.IGNORECASE)
_RAIL_ONLY_SUFFIX_RE = re.compile(r"^\s*(?:[-–]\s*)?GO(?:/UP)?\s*$", re.IGNORECASE)
_PAREN_SEGMENT_RE = re.compile(r"\(([^()]+)\)")
_STATION_WORD_RE = re.compile(r"\bstation\b", re.IGNORECASE)
# Fixed physical walking-transfer radius (metres) for connecting-route lookup and merge snapping.
CONNECTING_ROUTE_RADIUS_M = 250.0
# Sort sentinel placed after any valid GTFS stop_sequence.
_UNKNOWN_STOP_SEQUENCE = sys.maxsize
# Tie-break epsilon (metres) when snapping stations to nearest Road Topology edges.
_STATION_ANCHOR_TIE_EPS = 1e-9
# Minimum word-prefix length for matching bus terminal stems to extended station names.
_CONNECTING_PREFIX_MIN_LEN = 4
# Decimal rounding precision to stabilize float interchange weights during ranking.
_INTERCHANGE_WEIGHT_DECIMALS = 9
# Max extra distance beyond a station's nearest significant mapped coarse edge (as a fraction
# of marker_len_m) for a coarse edge to be eligible for Couplet Station Merge. Calibrated during
# GRT downtown ION couplet validation so stations near a coarse bend vertex still merge while
# distant shared junction stubs are rejected.
COUPLET_VERTEX_TOL_FACTOR = 0.25
# Minimum share of a fine edge's maximum coarse overlap_m required for a coarse target
# to set the min_dist anchor in _eligible_coarse_targets; prevents tiny incidental
# intersection stubs from dragging down min_dist and evicting the primary folded corridor.
COUPLET_SIGNIFICANT_OVERLAP_FRAC = 0.25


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
    """Return ``(canonical_key, is_bus_suffix)`` entries for a stop name and any parenthesized qualifier."""
    base = normalize_station_name(name, dir_re)
    entries: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()
    primary_key, is_bus = _strip_connecting_qualifiers(base, dir_re, bus_re)
    if primary_key:
        entry = (primary_key, is_bus)
        seen.add(entry)
        entries.append(entry)
    # A stop named for its station plus a street corner, e.g. 'Frederick Station (Frederick / King)'.
    # Only stops that say 'station' qualify; 'Main (Northbound)' would match unrelated places.
    outer = _PAREN_SEGMENT_RE.sub("", base).strip()
    if outer != base and _STATION_WORD_RE.search(outer):
        outer_key, outer_is_bus = _strip_connecting_qualifiers(outer, dir_re, bus_re)
        entry = (outer_key, outer_is_bus)
        if outer_key and entry not in seen:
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
    merged_names: tuple[str, ...] = ()
    stop_sequence_by_route: dict[str, int] = field(default_factory=dict)
    is_terminus: bool = False
    sort_key: float = 0.0
    is_hub: bool = False


def _aggregate_stop_order(
    stop_ids: Sequence[str],
    routes: Sequence[str],
    stop_route_seq: dict[tuple[str, str], int],
    terminus_stop_routes: set[tuple[str, str]],
) -> tuple[dict[str, int], bool]:
    """Aggregate GTFS ``stop_sequence_by_route`` and ``is_terminus`` for one station."""
    seq_by_route: dict[str, int] = {}
    is_term = False
    for r in routes:
        seqs = [stop_route_seq[(sid, r)] for sid in stop_ids if (sid, r) in stop_route_seq]
        if seqs:
            seq_by_route[r] = min(seqs)
        if not is_term and any((sid, r) in terminus_stop_routes for sid in stop_ids):
            is_term = True
    return seq_by_route, is_term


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
    _stop_route_directions: dict[tuple[str, str], frozenset[int]] = field(
        default_factory=dict
    )
    _stop_ids_by_key: dict[
        str, tuple[tuple[str, float, float, tuple[str, ...]], ...]
    ] = field(default_factory=dict)
    _connecting_stop_ids_by_key: dict[
        str, tuple[tuple[str, float, float, tuple[str, ...], bool], ...]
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
        stop_route_seq, terminus_stop_routes, stop_route_dirs = index_stop_route_order(
            schedule, None
        )
        records: list[StationRecord] = []

        target_route_ids = (
            list(resolved_route_ids)
            if resolved_route_ids is not None
            else (resolve_route_ids(schedule, station_routes) if station_routes else [])
        )
        if target_route_ids:
            raw_stops = get_route_stops(schedule, target_route_ids, stop_routes=stop_routes)
            for st in group_station_stops(raw_stops, utm_proj, directional_suffix_pattern=dir_re):
                seq_by_route, is_term = _aggregate_stop_order(
                    st["stop_ids"], st["station_routes"], stop_route_seq, terminus_stop_routes
                )
                records.append(
                    StationRecord(
                        name=st["name"],
                        stop_ids=st["stop_ids"],
                        station_routes=st["station_routes"],
                        x=st["x"],
                        y=st["y"],
                        from_station_routes=True,
                        stop_sequence_by_route=seq_by_route,
                        is_terminus=is_term,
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
                seq_by_route, is_term = _aggregate_stop_order(
                    pst["child_stop_ids"], pst["routes"], stop_route_seq, terminus_stop_routes
                )
                records.append(
                    StationRecord(
                        name=pst["stop_name"],
                        stop_ids=pst["child_stop_ids"],
                        station_routes=pst["routes"],
                        x=float(x),
                        y=float(y),
                        from_station_routes=False,
                        stop_sequence_by_route=seq_by_route,
                        is_terminus=is_term,
                    )
                )
                existing_keys.add(key)

        records.sort(
            key=lambda s: (s.name.lower(), s.stop_ids[0] if s.stop_ids else "")
        )

        by_key: dict[str, list[tuple[float, float, tuple[str, ...]]]] = {}
        conn_by_key: dict[str, list[tuple[float, float, tuple[str, ...], bool]]] = {}
        id_by_key: dict[str, list[tuple[str, float, float, tuple[str, ...]]]] = {}
        conn_id_by_key: dict[
            str, list[tuple[str, float, float, tuple[str, ...], bool]]
        ] = {}
        for stop in get_route_stops(schedule, None, stop_routes=stop_routes):
            sid = str(stop["stop_id"])
            sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
            fx, fy = float(sx), float(sy)
            rts = tuple(stop["routes"])
            key = canonical_station_key(stop["stop_name"], dir_re)
            by_key.setdefault(key, []).append((fx, fy, rts))
            id_by_key.setdefault(key, []).append((sid, fx, fy, rts))
            for c_key, is_bus in _connecting_keys_for_stop(
                stop["stop_name"], dir_re, bus_re
            ):
                conn_by_key.setdefault(c_key, []).append((fx, fy, rts, is_bus))
                conn_id_by_key.setdefault(c_key, []).append((sid, fx, fy, rts, is_bus))
        frozen_by_key = {k: tuple(v) for k, v in by_key.items()}
        frozen_conn_by_key = {k: tuple(v) for k, v in conn_by_key.items()}
        frozen_id_by_key = {k: tuple(v) for k, v in id_by_key.items()}
        frozen_conn_id_by_key = {k: tuple(v) for k, v in conn_id_by_key.items()}
        return cls(
            stations=tuple(records),
            _stops_by_key=frozen_by_key,
            _dir_re=dir_re,
            _bus_re=bus_re,
            _connecting_stops_by_key=frozen_conn_by_key,
            _stop_route_directions=stop_route_dirs,
            _stop_ids_by_key=frozen_id_by_key,
            _connecting_stop_ids_by_key=frozen_conn_id_by_key,
        )

    def stop_route_directions(self, station: StationRecord, route: str) -> frozenset[int]:
        """Return the union of GTFS ``direction_id`` values serving *station* on *route*."""
        dirs: set[int] = set()
        for sid in station.stop_ids:
            dirs.update(self._stop_route_directions.get((sid, route), ()))
        return frozenset(dirs)

    def filter_for_band(self, allowed_routes: Collection[str]) -> StationCatalog:
        """Return a catalog restricted to *allowed_routes* (no empty markers or hidden spans)."""
        allowed = frozenset(str(r) for r in allowed_routes)
        filtered_stops_by_key: dict[str, tuple[tuple[float, float, tuple[str, ...]], ...]] = {}
        for key, entries in self._stops_by_key.items():
            kept_entries = [
                (sx, sy, tuple(r for r in srts if r in allowed))
                for sx, sy, srts in entries
            ]
            non_empty = tuple(e for e in kept_entries if e[2])
            if non_empty:
                filtered_stops_by_key[key] = non_empty

        filtered_conn_by_key: dict[
            str, tuple[tuple[float, float, tuple[str, ...], bool], ...]
        ] = {}
        for key, entries in self._connecting_stops_by_key.items():
            kept_entries = [
                (sx, sy, tuple(r for r in srts if r in allowed), is_bus)
                for sx, sy, srts, is_bus in entries
            ]
            non_empty = tuple(e for e in kept_entries if e[2])
            if non_empty:
                filtered_conn_by_key[key] = non_empty

        filtered_dirs = {
            (sid, r): dirs
            for (sid, r), dirs in self._stop_route_directions.items()
            if r in allowed
        }

        filtered_stop_ids_by_key: dict[
            str, tuple[tuple[str, float, float, tuple[str, ...]], ...]
        ] = {}
        for key, entries in self._stop_ids_by_key.items():
            kept_entries = [
                (sid, sx, sy, tuple(r for r in srts if r in allowed))
                for sid, sx, sy, srts in entries
            ]
            non_empty = tuple(e for e in kept_entries if e[3])
            if non_empty:
                filtered_stop_ids_by_key[key] = non_empty

        filtered_conn_stop_ids_by_key: dict[
            str, tuple[tuple[str, float, float, tuple[str, ...], bool], ...]
        ] = {}
        for key, entries in self._connecting_stop_ids_by_key.items():
            kept_entries = [
                (sid, sx, sy, tuple(r for r in srts if r in allowed), is_bus)
                for sid, sx, sy, srts, is_bus in entries
            ]
            non_empty = tuple(e for e in kept_entries if e[3])
            if non_empty:
                filtered_conn_stop_ids_by_key[key] = non_empty

        base_filtered = StationCatalog(
            stations=(),
            _stops_by_key=filtered_stops_by_key,
            _dir_re=self._dir_re,
            _bus_re=self._bus_re,
            _connecting_stops_by_key=filtered_conn_by_key,
            _stop_route_directions=filtered_dirs,
            _stop_ids_by_key=filtered_stop_ids_by_key,
            _connecting_stop_ids_by_key=filtered_conn_stop_ids_by_key,
        )

        kept_stations: list[StationRecord] = []
        for st in self.stations:
            drawn = sorted(set(st.station_routes) & allowed)
            if drawn:
                kept_stations.append(
                    replace(
                        st,
                        station_routes=drawn,
                        stop_sequence_by_route={
                            r: seq
                            for r, seq in st.stop_sequence_by_route.items()
                            if r in allowed
                        },
                    )
                )
            elif not st.from_station_routes:
                conn = sorted(
                    base_filtered.connecting_routes_for(st, max_dist=CONNECTING_ROUTE_RADIUS_M)
                )
                if conn:
                    kept_stations.append(
                        replace(
                            st,
                            station_routes=conn,
                            stop_sequence_by_route={
                                r: seq
                                for r, seq in st.stop_sequence_by_route.items()
                                if r in allowed
                            },
                        )
                    )

        return replace(base_filtered, stations=tuple(kept_stations))

    def connecting_routes_for(
        self, station: StationRecord, max_dist: float = CONNECTING_ROUTE_RADIUS_M
    ) -> set[str]:
        """Return all GTFS routes serving matching station or bus-terminal stops within *max_dist* metres."""
        found: set[str] = set()
        candidate_names = station.merged_names if station.merged_names else (station.name,)
        for cand_name in candidate_names:
            key = canonical_station_key(cand_name, self._dir_re)
            for sx, sy, srts in self._stops_by_key.get(key, ()):
                if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                    found.update(srts)

            station_key, _ = _strip_connecting_qualifiers(
                cand_name, self._dir_re, self._bus_re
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
                    if len(prefix) < _CONNECTING_PREFIX_MIN_LEN:
                        continue
                    for sx, sy, srts, is_bus in self._connecting_stops_by_key.get(prefix, ()):
                        if is_bus and math.hypot(sx - station.x, sy - station.y) <= max_dist:
                            found.update(srts)
        return found

    def connecting_stop_ids_for(
        self, station: StationRecord, max_dist: float = CONNECTING_ROUTE_RADIUS_M
    ) -> set[str]:
        """Return all GTFS ``stop_id``s matched as part of *station* within *max_dist* metres.

        Uses the same canonical-name, bus-terminal suffix, and word-prefix matching rules as
        :meth:`connecting_routes_for`, plus the station's own ``stop_ids``.
        """
        found = {str(sid) for sid in station.stop_ids}
        if not self._stop_ids_by_key and not self._connecting_stop_ids_by_key:
            return found
        candidate_names = station.merged_names if station.merged_names else (station.name,)
        for cand_name in candidate_names:
            key = canonical_station_key(cand_name, self._dir_re)
            for sid, sx, sy, _ in self._stop_ids_by_key.get(key, ()):
                if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                    found.add(sid)

            station_key, _ = _strip_connecting_qualifiers(
                cand_name, self._dir_re, self._bus_re
            )
            if station_key and self._connecting_stop_ids_by_key:
                for sid, sx, sy, _, _ in self._connecting_stop_ids_by_key.get(
                    station_key, ()
                ):
                    if math.hypot(sx - station.x, sy - station.y) <= max_dist:
                        found.add(sid)

                words = station_key.split()
                for count in range(1, len(words)):
                    prefix = " ".join(words[:count])
                    if len(prefix) < _CONNECTING_PREFIX_MIN_LEN:
                        continue
                    for sid, sx, sy, _, is_bus in self._connecting_stop_ids_by_key.get(
                        prefix, ()
                    ):
                        if is_bus and math.hypot(sx - station.x, sy - station.y) <= max_dist:
                            found.add(sid)
        return found

    def interchange_routes_for(self, station: StationRecord) -> set[str]:
        """Return every route in this catalog that serves or connects at *station*.

        A merged ``A / B`` station is looked up through its constituents, each at its own
        position, because their averaged position can be out of range of every stop.
        """
        stop_ids = frozenset(station.stop_ids)
        constituents = [
            st for st in self.stations if not stop_ids.isdisjoint(st.stop_ids)
        ] or [station]
        found = set(station.station_routes)
        for st in constituents:
            found.update(st.station_routes)
            found |= self.connecting_routes_for(st)
        return found


def _canonical_edge_geoms(graph: nx.MultiDiGraph | None):
    """Extract canonical undirected edge geometries from a MultiDiGraph."""
    from shapely.geometry import LineString

    geoms: dict[tuple[int, int, int], LineString] = {}
    if graph is None:
        return geoms
    for u, v, k, data in graph.edges(keys=True, data=True):
        geom = data.get("geom")
        if geom is None:
            continue
        ce = canonical_edge(u, v, k)
        if ce not in geoms:
            if directed_orientation(u, v) == -1:
                geoms[ce] = LineString(list(reversed(geom.coords)))
            else:
                geoms[ce] = geom
    return geoms


def _build_fine_route_edge_dirs(
    fine_paths: Mapping[str, Sequence[tuple[int, int, int]]] | None,
    schedule,
) -> tuple[dict[str, set[tuple[int, int, int]]], dict[tuple[tuple[int, int, int], str], set[int]]]:
    """Map each route to canonical fine edges and traversal signs along those edges."""
    route_edges: dict[str, set[tuple[int, int, int]]] = {}
    edge_route_dirs: dict[tuple[tuple[int, int, int], str], set[int]] = {}
    if not fine_paths or schedule is None:
        return route_edges, edge_route_dirs
    trips = getattr(schedule, "trips", None)
    if trips is None or trips.empty or "shape_id" not in trips.columns:
        return route_edges, edge_route_dirs
    shape_to_routes: dict[str, set[str]] = {}
    for row in trips[["route_id", "shape_id"]].dropna().itertuples(index=False):
        shape_to_routes.setdefault(str(row.shape_id), set()).add(str(row.route_id))
    for sid, path in fine_paths.items():
        routes = shape_to_routes.get(str(sid))
        if not routes:
            continue
        for u, v, k in path:
            ce = canonical_edge(u, v, k)
            ori = directed_orientation(u, v)
            for r in routes:
                route_edges.setdefault(r, set()).add(ce)
                edge_route_dirs.setdefault((ce, r), set()).add(ori)
    return route_edges, edge_route_dirs


def _is_opposite_direction_pair(
    catalog: StationCatalog,
    st_a: StationRecord,
    st_b: StationRecord,
    fe_a: tuple[int, int, int],
    fe_b: tuple[int, int, int],
    ori_a: int,
    ori_b: int,
    shared_routes: set[str],
    edge_route_dirs: dict[tuple[tuple[int, int, int], str], set[int]],
) -> bool:
    """Return True if *st_a* and *st_b* serve opposite directions on a shared route."""
    for r in sorted(shared_routes):
        dirs_a = catalog.stop_route_directions(st_a, r)
        dirs_b = catalog.stop_route_directions(st_b, r)
        if dirs_a and dirs_b:
            if len(dirs_a) == 1 and len(dirs_b) == 1 and dirs_a != dirs_b:
                return True
            continue
        trav_a = edge_route_dirs.get((fe_a, r))
        trav_b = edge_route_dirs.get((fe_b, r))
        if trav_a and trav_b:
            proj_a = {s * ori_a for s in trav_a}
            proj_b = {s * ori_b for s in trav_b}
            if len(proj_a) == 1 and len(proj_b) == 1 and proj_a != proj_b:
                return True
            continue
        if ori_a * ori_b < 0:
            return True
    return False


def _gtfs_order_key(
    station: StationRecord,
    shared_routes: set[str],
    *,
    allow_unrelated_fallback: bool = True,
) -> tuple[int, str, str]:
    seq_vals = [
        station.stop_sequence_by_route[r]
        for r in shared_routes
        if r in station.stop_sequence_by_route
    ]
    if allow_unrelated_fallback and not seq_vals and station.stop_sequence_by_route:
        seq_vals = list(station.stop_sequence_by_route.values())
    seq = min(seq_vals) if seq_vals else _UNKNOWN_STOP_SEQUENCE
    return (seq, station.name.lower(), station.stop_ids[0] if station.stop_ids else "")


def _eligible_coarse_targets(pt, targets, coarse_geoms, marker_len_m: float):
    """Filter mapped coarse targets to edges near *pt*'s closest significant mapped coarse edge."""
    if not coarse_geoms:
        return {t.coarse_edge: t for t in targets}
    valid = [t for t in targets if t.coarse_edge in coarse_geoms]
    if not valid:
        return {}
    dist_by_ce = {
        t.coarse_edge: float(coarse_geoms[t.coarse_edge].distance(pt))
        for t in valid
    }
    max_overlap = max((float(t.overlap_m) for t in valid), default=0.0)
    if max_overlap > 0.0:
        min_anchor_overlap = COUPLET_SIGNIFICANT_OVERLAP_FRAC * max_overlap
        anchor_targets = [t for t in valid if float(t.overlap_m) >= min_anchor_overlap]
    else:
        anchor_targets = valid
    min_dist = min(dist_by_ce[t.coarse_edge] for t in anchor_targets)
    max_allowed = min_dist + COUPLET_VERTEX_TOL_FACTOR * float(marker_len_m)
    return {
        t.coarse_edge: t
        for t in valid
        if dist_by_ce[t.coarse_edge] <= max_allowed
    }


def merge_couplet_stations(
    catalog: StationCatalog,
    fine_graph: nx.MultiDiGraph | None,
    coarse_graph: nx.MultiDiGraph | None,
    provenance,
    marker_len_m: float,
    *,
    fine_paths: Mapping[str, Sequence[tuple[int, int, int]]] | None = None,
    schedule=None,
) -> StationCatalog:
    """Merge opposite-direction Couplet stations folded onto one coarse Corridor.

    Returns *catalog* unchanged when *provenance* is ``None`` or fewer than two
    stations exist.
    """
    from shapely.geometry import Point

    if provenance is None or len(catalog.stations) < 2 or fine_graph is None:
        return catalog

    fine_geoms = _canonical_edge_geoms(fine_graph)
    coarse_geoms = _canonical_edge_geoms(coarse_graph)
    prov_f2c = provenance.fine_to_coarse
    route_edges, edge_route_dirs = _build_fine_route_edge_dirs(fine_paths, schedule)
    snap_tol = max(CONNECTING_ROUTE_RADIUS_M, float(marker_len_m))

    station_fine_edges: list[tuple[int, int, int] | None] = []
    for st in catalog.stations:
        pt = Point(st.x, st.y)
        allowed_edges: set[tuple[int, int, int]] | None = None
        if route_edges:
            cand_from_routes: set[tuple[int, int, int]] = set()
            for r in st.station_routes:
                cand_from_routes.update(route_edges.get(r, ()))
            if cand_from_routes:
                allowed_edges = cand_from_routes
        best_fe: tuple[tuple[int, int, int], float] | None = None
        for fe in sorted(prov_f2c):
            if allowed_edges is not None and fe not in allowed_edges:
                continue
            geom = fine_geoms.get(fe)
            if geom is None:
                continue
            dist = float(geom.distance(pt))
            if dist <= snap_tol and (best_fe is None or dist < best_fe[1] - _STATION_ANCHOR_TIE_EPS):
                best_fe = (fe, dist)
        station_fine_edges.append(None if best_fe is None else best_fe[0])

    station_targets = [
        _eligible_coarse_targets(
            Point(st.x, st.y),
            prov_f2c.get(fe, ()),
            coarse_geoms,
            marker_len_m,
        )
        if fe is not None
        else {}
        for st, fe in zip(catalog.stations, station_fine_edges)
    ]

    merge_graph = nx.Graph()
    merge_graph.add_nodes_from(range(len(catalog.stations)))
    n_st = len(catalog.stations)
    for i in range(n_st):
        fe_i = station_fine_edges[i]
        if fe_i is None:
            continue
        st_i = catalog.stations[i]
        routes_i = set(st_i.station_routes)
        targets_i = station_targets[i]
        if not targets_i:
            continue
        pt_i = Point(st_i.x, st_i.y)
        for j in range(i + 1, n_st):
            fe_j = station_fine_edges[j]
            if fe_j is None or fe_j == fe_i:
                continue
            st_j = catalog.stations[j]
            shared_routes = routes_i & set(st_j.station_routes)
            if not shared_routes:
                continue
            targets_j = station_targets[j]
            common_coarse = set(targets_i) & set(targets_j)
            if not common_coarse:
                continue
            best_ce = max(
                sorted(common_coarse),
                key=lambda ce: min(targets_i[ce].overlap_m, targets_j[ce].overlap_m),
            )
            t_i = targets_i[best_ce]
            t_j = targets_j[best_ce]
            if not _is_opposite_direction_pair(
                catalog,
                st_i,
                st_j,
                fe_i,
                fe_j,
                t_i.orientation,
                t_j.orientation,
                shared_routes,
                edge_route_dirs,
            ):
                continue
            ce_geom = coarse_geoms.get(best_ce)
            if ce_geom is not None:
                dist_m = abs(float(ce_geom.project(pt_i)) - float(ce_geom.project(Point(st_j.x, st_j.y))))
            else:
                dist_m = math.hypot(st_i.x - st_j.x, st_i.y - st_j.y)
            if dist_m <= float(marker_len_m):
                merge_graph.add_edge(i, j)

    if merge_graph.number_of_edges() == 0:
        return catalog

    merged_records: list[StationRecord] = []
    for comp in nx.connected_components(merge_graph):
        if len(comp) == 1:
            merged_records.append(catalog.stations[next(iter(comp))])
            continue
        members = [catalog.stations[idx] for idx in comp]
        shared_comp = set.intersection(*(set(m.station_routes) for m in members))
        members.sort(
            key=lambda m: _gtfs_order_key(
                m, shared_comp, allow_unrelated_fallback=bool(shared_comp)
            )
        )
        parts: list[str] = []
        for m in members:
            for part in (m.merged_names if m.merged_names else (m.name,)):
                if part not in parts:
                    parts.append(part)
        merged_seq: dict[str, int] = {}
        for m in members:
            for r, seq in m.stop_sequence_by_route.items():
                if r not in merged_seq or seq < merged_seq[r]:
                    merged_seq[r] = seq
        merged_records.append(
            StationRecord(
                name=" / ".join(parts),
                stop_ids=sorted({sid for m in members for sid in m.stop_ids}),
                station_routes=sorted({r for m in members for r in m.station_routes}),
                x=float(np.mean([m.x for m in members])),
                y=float(np.mean([m.y for m in members])),
                from_station_routes=any(m.from_station_routes for m in members),
                merged_names=tuple(parts),
                stop_sequence_by_route=merged_seq,
                is_terminus=any(m.is_terminus for m in members),
            )
        )

    merged_records.sort(
        key=lambda s: (s.name.lower(), s.stop_ids[0] if s.stop_ids else "")
    )
    return replace(catalog, stations=tuple(merged_records))


def _station_matches_names(station: StationRecord, names: frozenset[str]) -> bool:
    if not names:
        return False
    if station.name.strip().lower() in names:
        return True
    return any(part.strip().lower() in names for part in station.merged_names)


def _route_weight(
    route: str,
    route_weights: Mapping[str, float],
    resolved_groups: ResolvedRouteGroups | None,
) -> float:
    if not route_weights:
        return 1.0
    matched: list[float] = []
    for group_name, weight in route_weights.items():
        if resolved_groups is not None:
            if resolved_groups.contains(group_name, route):
                matched.append(float(weight))
        elif group_name == "all" or group_name == route:
            matched.append(float(weight))
    return max(matched) if matched else 1.0


def _build_undirected_distance_graph(
    coarse_graph: nx.MultiDiGraph | None,
) -> tuple[nx.Graph, dict[tuple[int, int, int], object], dict[int, int]]:
    """Convert *coarse_graph* to a weighted undirected graph, edge geometries, and component IDs."""
    from shapely.geometry import LineString

    undir = nx.Graph()
    edge_geoms: dict[tuple[int, int, int], LineString] = {}
    if coarse_graph is None:
        return undir, edge_geoms, {}
    for u, v, k, data in coarse_graph.edges(keys=True, data=True):
        geom = data.get("geom")
        if geom is None:
            continue
        ce = canonical_edge(u, v, k)
        if ce not in edge_geoms:
            edge_geoms[ce] = (
                LineString(list(reversed(geom.coords)))
                if directed_orientation(u, v) == -1
                else geom
            )
        length = float(data.get("length", geom.length))
        if undir.has_edge(u, v):
            if length < undir[u][v]["weight"]:
                undir[u][v]["weight"] = length
        else:
            undir.add_edge(u, v, weight=length)
    comp_ids: dict[int, int] = {}
    for cid, comp in enumerate(nx.connected_components(undir)):
        for node in comp:
            comp_ids[node] = cid
    return undir, edge_geoms, comp_ids


def _anchor_station_on_graph(
    station: StationRecord,
    edge_geoms: dict[tuple[int, int, int], object],
    comp_ids: dict[int, int],
) -> tuple[tuple[int, int, int], int, int, float, float, int] | None:
    """Project *station* onto its nearest canonical edge in *edge_geoms*."""
    from shapely.geometry import Point

    if not edge_geoms:
        return None
    pt = Point(station.x, station.y)
    best: tuple[float, tuple[int, int, int], float, float] | None = None
    for ce in sorted(edge_geoms):
        geom = edge_geoms[ce]
        dist = float(geom.distance(pt))
        if best is None or dist < best[0] - _STATION_ANCHOR_TIE_EPS:
            s_u = float(geom.project(pt))
            s_v = max(0.0, float(geom.length) - s_u)
            best = (dist, ce, s_u, s_v)
    if best is None:
        return None
    _, ce, s_u, s_v = best
    u, v, _ = ce
    cid = comp_ids.get(u, -1)
    return (ce, u, v, s_u, s_v, cid)


def _rapid_line_ends(
    stations: Collection[StationRecord], routes: Collection[str] | None
) -> frozenset[str]:
    """Names of the stations at the two ends of each line that has its own stations.

    PROTOTYPE. The ends are the two farthest apart where trips start or finish, so a short
    first trip from the middle of the line does not count as an end.
    """
    ends: set[str] = set()
    lines = {r for st in stations if st.from_station_routes for r in st.station_routes}
    for r in sorted(lines if routes is None else lines & set(routes)):
        on = sorted(
            (st for st in stations if st.is_terminus and r in st.station_routes),
            key=lambda st: st.name,
        )
        if len(on) < 2:
            continue
        pairs = ((a, b) for i, a in enumerate(on) for b in on[i + 1 :])
        a, b = max(pairs, key=lambda q: math.hypot(q[0].x - q[1].x, q[0].y - q[1].y))
        ends |= {a.name, b.name}
    return frozenset(ends)


def thin_stations(
    catalog: StationCatalog,
    coarse_graph: nx.MultiDiGraph | None,
    min_spacing_m: float | None,
    *,
    priority_names: Collection[str] = (),
    circular_names: Collection[str] = (),
    route_weights: Mapping[str, float] | None = None,
    resolved_groups: ResolvedRouteGroups | None = None,
    allowed_routes: Collection[str] | None = None,
    prev_band_survivors: Collection[str] | None = None,
    manual_override: bool = False,
    interchange_catalog: StationCatalog | None = None,
    interchange_routes: Collection[str] | None = None,
) -> StationCatalog:
    """Apply opt-in along-route Station Thinning and assign deterministic ``sort_key`` and ``is_hub``.

    Runs nested outward when *prev_band_survivors* is given and *manual_override* is False:
    a station (or merged ``A / B`` station) qualifies only if its name or any constituent
    name in ``merged_names`` survived the finer band.

    Interchange weight counts the *allowed_routes* meeting at each station. Pass the
    unfiltered *interchange_catalog* to count its routes instead (only those in
    *interchange_routes*, when given), so a terminal keeps its importance in bands that
    hide most of its routes.
    """
    if not catalog.stations:
        return catalog

    candidates = list(catalog.stations)
    if prev_band_survivors is not None and not manual_override:
        prev_set = frozenset(str(n).strip().lower() for n in prev_band_survivors if str(n).strip())
        candidates = [st for st in candidates if _station_matches_names(st, prev_set)]

    if not candidates:
        return replace(catalog, stations=())

    hub_names = frozenset(
        str(n).strip().lower()
        # PROTOTYPE: SHAPEHUB=0 stops a shape setting from also protecting the station
        for n in (*priority_names, *(circular_names if os.environ.get('SHAPEHUB') != '0' else ()))
        if str(n).strip()
    )
    weights = route_weights if route_weights is not None else {}
    allowed = None if allowed_routes is None else frozenset(str(r) for r in allowed_routes)
    weight_catalog, counted = catalog, allowed
    if interchange_catalog is not None:
        weight_catalog = interchange_catalog
        counted = (
            None
            if interchange_routes is None
            else frozenset(str(r) for r in interchange_routes)
        )

    line_ends = (
        _rapid_line_ends(catalog.stations, allowed)
        if os.environ.get('LINEENDS') == '1'
        else frozenset()
    )
    scored: list[tuple[tuple[object, ...], StationRecord, frozenset[str], bool]] = []
    for st in candidates:
        is_hub = _station_matches_names(st, hub_names)
        drawn_station_routes = (
            frozenset(st.station_routes)
            if allowed is None
            else frozenset(r for r in st.station_routes if r in allowed)
        )
        meeting_routes = weight_catalog.interchange_routes_for(st)
        if counted is not None:
            meeting_routes &= counted
        interchange_weight = sum(
            _route_weight(r, weights, resolved_groups) for r in meeting_routes
        )
        seq_vals = [
            st.stop_sequence_by_route[r]
            for r in drawn_station_routes
            if r in st.stop_sequence_by_route
        ]
        if not seq_vals and st.stop_sequence_by_route:
            seq_vals = list(st.stop_sequence_by_route.values())
        seq_key = min(seq_vals) if seq_vals else _UNKNOWN_STOP_SEQUENCE
        rank_key = (
            0 if is_hub or st.name in line_ends else 1,
            -round(interchange_weight, _INTERCHANGE_WEIGHT_DECIMALS),
            0 if st.is_terminus else 1,
            seq_key,
            st.name.lower(),
            st.stop_ids[0] if st.stop_ids else "",
        )
        scored.append((rank_key, st, drawn_station_routes, is_hub))

    scored.sort(key=lambda item: item[0])
    if os.environ.get('SHOWTHIN'):
        print('THIN', min_spacing_m, sorted(line_ends), [(q[1].name[:20], q[0][0], -q[0][1], q[0][2]) for q in scored])

    if min_spacing_m is None or min_spacing_m <= 0.0:
        kept_records = [
            replace(st, sort_key=float(idx), is_hub=is_hub)
            for idx, (_, st, _, is_hub) in enumerate(scored)
        ]
        return replace(catalog, stations=tuple(kept_records))

    cutoff = float(min_spacing_m)
    undir, edge_geoms, comp_ids = _build_undirected_distance_graph(coarse_graph)
    node_dists_cache: dict[int, dict[int, float]] = {}

    def _dists_from(node: int) -> dict[int, float]:
        cached = node_dists_cache.get(node)
        if cached is None:
            cached = nx.single_source_dijkstra_path_length(undir, node, cutoff=cutoff)
            node_dists_cache[node] = cached
        return cached

    def _within_spacing(
        st_a: StationRecord,
        anc_a,
        st_b: StationRecord,
        anc_b,
    ) -> bool:
        if anc_a is None or anc_b is None or anc_a[5] != anc_b[5] or anc_a[5] == -1:
            return math.hypot(st_a.x - st_b.x, st_a.y - st_b.y) < cutoff
        ce_a, u_a, v_a, su_a, sv_a, _ = anc_a
        ce_b, u_b, v_b, su_b, sv_b, _ = anc_b
        if ce_a == ce_b:
            return abs(su_a - su_b) < cutoff
        best = math.inf
        for src, s_off in ((u_a, su_a), (v_a, sv_a)):
            if s_off >= cutoff:
                continue
            dmap = _dists_from(src)
            for dst, d_off in ((u_b, su_b), (v_b, sv_b)):
                if dst in dmap:
                    total = s_off + dmap[dst] + d_off
                    if total < best:
                        best = total
        return best < cutoff

    kept_entries: list[tuple[StationRecord, frozenset[str], bool, object]] = []
    for _, st, st_routes, is_hub in scored:
        anc = _anchor_station_on_graph(st, edge_geoms, comp_ids)
        if is_hub or st.name in line_ends:
            kept_entries.append((st, st_routes, is_hub, anc))
            continue
        too_close = False
        for k_st, k_routes, _, k_anc in kept_entries:
            if not (st_routes & k_routes):
                continue
            if _within_spacing(st, anc, k_st, k_anc):
                too_close = True
                break
        if not too_close:
            kept_entries.append((st, st_routes, is_hub, anc))

    kept_records = [
        replace(st, sort_key=float(idx), is_hub=is_hub)
        for idx, (st, _, is_hub, _) in enumerate(kept_entries)
    ]
    return replace(catalog, stations=tuple(kept_records))
