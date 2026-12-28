"""Schedule-based Service Level classification for routes and Corridors."""

from __future__ import annotations

import bisect
import math
import statistics
import warnings
from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring

from .config import (
    AUTO_HEADWAY,
    STOPPING_PATTERNS,
    ClassificationConfig,
    ClassificationOverrideConfig,
    ServiceLevelConfig,
    StoppingPatternsConfig,
    TimeWindow,
)
from .multiscale import BandTopology, ProvenanceMap, ProvenanceTarget
from .route_groups import _route_type_int
from .topology import CanonicalEdge, canonical_edge, directed_orientation
from .util import tangent_at_dist

# Unit conversions and timing tolerances.
_SECONDS_PER_HOUR = 3600.0
_SECONDS_PER_MINUTE = 60.0
_KM_PER_METRE = 1e-3
_TIME_EPS_S = 1e-6
_DIST_EPS_M = 1e-9
_CHORD_MIN_LEN_M = 1e-6
_MIDPOINT_FACTOR = 0.5
_MIN_COORDS = 2

# Minimum trip counts required inside a window before internal gaps are defined.
_MIN_TRIPS_PER_WINDOW = 2
_MIN_MIDDAY_TRIPS = 2

# Couplet / split-street pairing thresholds (issue #100/#104 spec).
_SPLIT_STREET_MAX_DIST_M = 1000.0
_SPLIT_STREET_OPPOSITE_DOT = -0.5

# A coarse Corridor is two-way for a route only if the lesser direction's overlap is at
# least this share of the greater one's, so junction spillovers don't count. Two-way
# fine streets count towards both, so they must be about half the length or more.
# Set from GRT (PR 151): spillovers reached 30%, true two-way Corridors over 50%.
_TWO_WAY_MIN_OVERLAP_SHARE = 0.5
# Longest one-way end of an otherwise two-way route that is its terminus, not a loop.
# Set from GRT (PR 151): the ends at University of Waterloo are 60 to 100 m.
_TERMINUS_TAIL_MAX_M = 200.0

# Minimum share of a stretch's length that must meet a higher level to upgrade it.
_DRIFT_MIN_LENGTH_SHARE = 0.10

# Percentage scale factor for human-readable report formatting.
_PERCENT_SCALE = 100.0
# Floating-point tolerance for share threshold comparisons (e.g. 0.3 + 0.2 vs 0.5).
_SHARE_EPS = 1e-9

# Canonical Stopping Pattern identifiers matching STOPPING_PATTERNS.
_CONVENTIONAL_PATTERN = "conventional"
_LIMITED_STOP_EXPRESS_PATTERN = "limited-stop-express"
_INTERCITY_PATTERN = "inter-city"
_STOPPING_PATTERN_SET = frozenset(STOPPING_PATTERNS)
_STOPPING_REPORT_ORDER: tuple[str, ...] = (
    _LIMITED_STOP_EXPRESS_PATTERN,
    _INTERCITY_PATTERN,
    _CONVENTIONAL_PATTERN,
)

# Maximum Euclidean distance (m) from a stop served by a trip within which a
# parallel route's nearby bay or platform still counts as served rather than passed.
_STOP_SERVED_RADIUS_M = 60.0

# Coarse Corridor splitting thresholds when carrying Service Levels to coarser Zoom Bands.
# Minimum distance (m) from either end of a coarse Corridor before inserting a split node.
_SPLIT_END_MARGIN_M = 1.0
# Minimum share of a multi-target fine edge's total overlap required on a coarse Corridor
# to trigger a split there, suppressing boundary spillovers from shifted coarse nodes.
_SPLIT_MIN_OVERLAP_SHARE = 0.2
# Minimum absolute overlap (m) on a coarse Corridor that always counts as a real
# presence (not a boundary spillover) even when it is below _SPLIT_MIN_OVERLAP_SHARE
# on a very long multi-target fine edge.
_SPLIT_MIN_OVERLAP_M = 100.0
# Distance tolerance (m) for merging nearby candidate split positions on the same Corridor.
_SPLIT_MERGE_TOL_M = 1.0
# Numerical epsilon (m) separating non-zero interval overlap when apportioning provenance.
_ZERO_OVERLAP_EPS = 1e-9

_INFINITE_DIST = float("inf")
_EMPTY_TRIP_SET: frozenset[str] = frozenset()

DirectionGroupKey = tuple[int | str | None, int]


@dataclass(frozen=True)
class ServiceLevelResult:
    """Resolved Service Levels and classifications across routes and finest Corridors."""

    resolved_levels: tuple[ServiceLevelConfig, ...]
    level_rank: dict[str, int]
    auto_level_name: str | None
    discovered_headway: float | None
    route_levels: dict[str, str]
    corridor_levels: dict[tuple[CanonicalEdge, str], str]
    route_level_lengths_m: dict[str, dict[str, float]]
    manual_routes: frozenset[str] = frozenset()
    corridor_orientations: dict[tuple[CanonicalEdge, str], frozenset[int]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class StoppingPatternResult:
    """Resolved Stopping Patterns across routes in the finest Road Topology."""

    route_patterns: dict[str, str]
    manual_routes: frozenset[str] = frozenset()


def resolve_stopping_pattern_overrides(
    overrides: Sequence[ClassificationOverrideConfig],
    static_groups,
) -> dict[str, str]:
    """Resolve ordered ``[[classification_overrides]]`` ``stopping_pattern`` entries.

    Later entries win per route.
    """
    manual_patterns: dict[str, str] = {}
    for override in overrides:
        if override.stopping_pattern is None:
            continue
        matched = static_groups.resolve_static(override.groups)
        for route_id in matched:
            manual_patterns[route_id] = override.stopping_pattern
    return manual_patterns


def resolve_classification_overrides(
    overrides: Sequence[ClassificationOverrideConfig],
    static_groups,
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """Resolve ordered ``[[classification_overrides]]`` against static Route Groups.

    Later entries win per route for ``service_level`` and per ``(route_id, level_name)``
    for ``max_headway``.
    """
    manual_route_levels: dict[str, str] = {}
    route_max_headways: dict[str, dict[str, float]] = {}
    for override in overrides:
        matched = static_groups.resolve_static(override.groups)
        if override.service_level is not None:
            for route_id in matched:
                manual_route_levels[route_id] = override.service_level
        if override.max_headway:
            for route_id in matched:
                hw_map = route_max_headways.setdefault(route_id, {})
                for level_name, minutes in override.max_headway.items():
                    hw_map[level_name] = float(minutes)
    return manual_route_levels, route_max_headways


@dataclass(frozen=True)
class _ConcreteTrip:
    trip_id: str
    route_id: str
    shape_id: str
    direction_id: int | str | None
    stop_ids: tuple[str, ...]
    stop_times_s: tuple[float, ...]


@dataclass(frozen=True)
class _ShapePathInfo:
    shape_id: str
    edges: tuple[tuple[CanonicalEdge, int, float], ...]
    edge_geoms: tuple[LineString, ...]
    edge_geoms_arr: np.ndarray
    cum_s: tuple[float, ...]
    mid_s: tuple[float, ...]


def _clean_id(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _normalize_direction_id(value: object) -> int | str | None:
    text = _clean_id(value)
    if text is None:
        return None
    try:
        numeric = float(text)
    except ValueError:
        return text
    if math.isfinite(numeric) and numeric.is_integer():
        return int(numeric)
    return text


def _parse_gtfs_time_s(value: object, cache: dict[str, float | None]) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isnan(float(value)):
            return None
        return float(value)
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in cache:
        return cache[text]
    parts = text.split(":")
    if len(parts) != 3:
        cache[text] = None
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        cache[text] = None
        return None
    result = hours * _SECONDS_PER_HOUR + minutes * _SECONDS_PER_MINUTE + seconds
    cache[text] = result
    return result


def _expand_trips(
    schedule,
    valid_shape_ids: set[str],
) -> list[_ConcreteTrip]:
    """Load scheduled trips for *valid_shape_ids* and expand ``frequencies.txt`` templates."""
    trips_df = getattr(schedule, "trips", None)
    stop_times_df = getattr(schedule, "stop_times", None)
    if (
        trips_df is None
        or trips_df.empty
        or stop_times_df is None
        or stop_times_df.empty
        or "shape_id" not in trips_df.columns
    ):
        return []

    has_dir = "direction_id" in trips_df.columns
    trip_meta: dict[str, tuple[str, str, int | str | None]] = {}
    trip_cols = ["trip_id", "route_id", "shape_id"] + (["direction_id"] if has_dir else [])
    for row in trips_df[trip_cols].itertuples(index=False, name=None):
        shape_id = _clean_id(row[2])
        if shape_id is None or shape_id not in valid_shape_ids:
            continue
        trip_id = _clean_id(row[0])
        route_id = _clean_id(row[1])
        if trip_id is None or route_id is None:
            continue
        direction_id = _normalize_direction_id(row[3]) if has_dir else None
        trip_meta[trip_id] = (route_id, shape_id, direction_id)

    if not trip_meta:
        return []

    st_cols = ["trip_id", "stop_id", "stop_sequence"]
    has_dep = "departure_time" in stop_times_df.columns
    has_arr = "arrival_time" in stop_times_df.columns
    if has_dep:
        st_cols.append("departure_time")
    if has_arr:
        st_cols.append("arrival_time")
    if not has_dep and not has_arr:
        return []

    relevant_st = stop_times_df[stop_times_df["trip_id"].astype(str).isin(trip_meta)]
    if relevant_st.empty:
        return []

    time_cache: dict[str, float | None] = {}
    raw_stops_by_trip: dict[str, list[tuple[float, str, float]]] = {}
    dep_idx = st_cols.index("departure_time") if has_dep else -1
    arr_idx = st_cols.index("arrival_time") if has_arr else -1

    for row in relevant_st[st_cols].itertuples(index=False, name=None):
        trip_id = _clean_id(row[0])
        stop_id = _clean_id(row[1])
        if trip_id is None or stop_id is None or trip_id not in trip_meta:
            continue
        raw_time = row[dep_idx] if has_dep else None
        t_sec = _parse_gtfs_time_s(raw_time, time_cache)
        if t_sec is None and has_arr:
            t_sec = _parse_gtfs_time_s(row[arr_idx], time_cache)
        if t_sec is None:
            continue
        seq_val = row[2]
        seq = float(seq_val) if seq_val is not None and not pd.isna(seq_val) else 0.0
        raw_stops_by_trip.setdefault(trip_id, []).append((seq, stop_id, t_sec))

    freq_rows_by_trip: dict[str, list[tuple[float, float, float]]] = {}
    freq_df = getattr(schedule, "frequencies", None)
    if freq_df is not None and not freq_df.empty:
        freq_cols = ["trip_id", "start_time", "end_time", "headway_secs"]
        if all(c in freq_df.columns for c in freq_cols):
            for row in freq_df[freq_cols].itertuples(index=False, name=None):
                trip_id = _clean_id(row[0])
                if trip_id is None or trip_id not in trip_meta:
                    continue
                start_s = _parse_gtfs_time_s(row[1], time_cache)
                end_s = _parse_gtfs_time_s(row[2], time_cache)
                hw_val = row[3]
                if start_s is None or end_s is None or hw_val is None or pd.isna(hw_val):
                    continue
                headway_s = float(hw_val)
                if headway_s <= 0 or start_s >= end_s:
                    continue
                freq_rows_by_trip.setdefault(trip_id, []).append(
                    (start_s, end_s, headway_s)
                )

    concrete: list[_ConcreteTrip] = []
    for trip_id, (route_id, shape_id, direction_id) in trip_meta.items():
        stops = raw_stops_by_trip.get(trip_id)
        if not stops:
            continue
        stops.sort(key=lambda item: item[0])
        stop_ids = tuple(item[1] for item in stops)
        times_s = tuple(item[2] for item in stops)
        freq_rows = freq_rows_by_trip.get(trip_id)
        if freq_rows is None:
            concrete.append(
                _ConcreteTrip(
                    trip_id=trip_id,
                    route_id=route_id,
                    shape_id=shape_id,
                    direction_id=direction_id,
                    stop_ids=stop_ids,
                    stop_times_s=times_s,
                )
            )
            continue
        base_t = times_s[0]
        rel_offsets = tuple(t - base_t for t in times_s)
        instance_idx = 0
        for start_s, end_s, headway_s in freq_rows:
            cur_t = start_s
            while cur_t < end_s - _TIME_EPS_S:
                concrete.append(
                    _ConcreteTrip(
                        trip_id=f"{trip_id}__freq_{instance_idx}",
                        route_id=route_id,
                        shape_id=shape_id,
                        direction_id=direction_id,
                        stop_ids=stop_ids,
                        stop_times_s=tuple(cur_t + off for off in rel_offsets),
                    )
                )
                instance_idx += 1
                cur_t += headway_s
    return concrete


def _build_stop_coords(schedule, utm) -> dict[str, Point]:
    stops_df = getattr(schedule, "stops", None)
    if stops_df is None or stops_df.empty:
        return {}
    stop_ids: list[str] = []
    lons: list[float] = []
    lats: list[float] = []
    for row in stops_df[["stop_id", "stop_lat", "stop_lon"]].itertuples(
        index=False, name=None
    ):
        stop_id = _clean_id(row[0])
        if stop_id is None or pd.isna(row[1]) or pd.isna(row[2]):
            continue
        stop_ids.append(stop_id)
        lats.append(float(row[1]))
        lons.append(float(row[2]))
    if not stop_ids:
        return {}
    try:
        xs, ys = utm(np.asarray(lons, dtype=float), np.asarray(lats, dtype=float))
    except TypeError:
        coords_xy = [utm(lon, lat) for lon, lat in zip(lons, lats)]
        xs = [c[0] for c in coords_xy]
        ys = [c[1] for c in coords_xy]
    pts = shapely.points(xs, ys)
    return dict(zip(stop_ids, pts))


def _build_shape_infos(
    fine_graph,
    fine_paths: Mapping[str, Sequence[tuple[int, int, int]]],
) -> tuple[
    dict[str, _ShapePathInfo],
    dict[CanonicalEdge, LineString],
    dict[CanonicalEdge, float],
]:
    shape_infos: dict[str, _ShapePathInfo] = {}
    canonical_geoms: dict[CanonicalEdge, LineString] = {}
    edge_lengths: dict[CanonicalEdge, float] = {}

    for shape_id, raw_path in fine_paths.items():
        if not raw_path:
            continue
        edges: list[tuple[CanonicalEdge, int, float]] = []
        geoms: list[LineString] = []
        cum_s: list[float] = [0.0]
        mid_s: list[float] = []
        running_s = 0.0
        for u, v, k in raw_path:
            data = fine_graph[u][v][k]
            geom: LineString = data["geom"]
            length = float(data.get("length", geom.length))
            ce = canonical_edge(u, v, k)
            ori = directed_orientation(u, v)
            if ce not in canonical_geoms:
                if ori == -1:
                    canonical_geoms[ce] = LineString(list(reversed(geom.coords)))
                else:
                    canonical_geoms[ce] = geom
                edge_lengths[ce] = length
            edges.append((ce, ori, length))
            geoms.append(geom)
            mid_s.append(running_s + _MIDPOINT_FACTOR * length)
            running_s += length
            cum_s.append(running_s)
        shape_infos[str(shape_id)] = _ShapePathInfo(
            shape_id=str(shape_id),
            edges=tuple(edges),
            edge_geoms=tuple(geoms),
            edge_geoms_arr=np.asarray(geoms, dtype=object),
            cum_s=tuple(cum_s),
            mid_s=tuple(mid_s),
        )
    return shape_infos, canonical_geoms, edge_lengths


def _project_stop_sequence(
    info: _ShapePathInfo,
    stop_ids: tuple[str, ...],
    stop_points: Mapping[str, Point],
    stop_edge_cache: dict[tuple[str, str], tuple[list[float], list[float]]],
    seq_cache: dict[tuple[str, tuple[str, ...]], tuple[float | None, ...]],
) -> tuple[float | None, ...]:
    """Monotonically project *stop_ids* onto *info*'s edge sequence via DP."""
    key = (info.shape_id, stop_ids)
    cached = seq_cache.get(key)
    if cached is not None:
        return cached

    n_edges = len(info.edge_geoms)
    valid_indices = [i for i, sid in enumerate(stop_ids) if sid in stop_points]
    result: list[float | None] = [None] * len(stop_ids)
    if not valid_indices or n_edges == 0:
        out = tuple(result)
        seq_cache[key] = out
        return out

    dists_rows: list[list[float]] = []
    local_s_rows: list[list[float]] = []
    for idx in valid_indices:
        sid = stop_ids[idx]
        pair_key = (info.shape_id, sid)
        entry = stop_edge_cache.get(pair_key)
        if entry is None:
            pt = stop_points[sid]
            d_row = shapely.distance(info.edge_geoms_arr, pt).tolist()
            s_row = shapely.line_locate_point(info.edge_geoms_arr, pt).tolist()
            entry = (d_row, s_row)
            stop_edge_cache[pair_key] = entry
        dists_rows.append(entry[0])
        local_s_rows.append(entry[1])

    n_valid = len(valid_indices)
    dp_prev = list(dists_rows[0])
    parents: list[list[int]] = [[-1] * n_edges]

    for row_idx in range(1, n_valid):
        cur_dists = dists_rows[row_idx]
        cur_local = local_s_rows[row_idx]
        prev_local = local_s_rows[row_idx - 1]
        dp_cur = [_INFINITE_DIST] * n_edges
        par_cur = [-1] * n_edges

        best_earlier_cost = _INFINITE_DIST
        best_earlier_edge = -1
        for edge_idx in range(n_edges):
            best_cost = best_earlier_cost
            best_prev = best_earlier_edge
            same_cost = dp_prev[edge_idx]
            if (
                math.isfinite(same_cost)
                and prev_local[edge_idx] <= cur_local[edge_idx] + _DIST_EPS_M
                and same_cost < best_cost
            ):
                best_cost = same_cost
                best_prev = edge_idx
            if math.isfinite(best_cost):
                dp_cur[edge_idx] = best_cost + cur_dists[edge_idx]
                par_cur[edge_idx] = best_prev
            if dp_prev[edge_idx] < best_earlier_cost:
                best_earlier_cost = dp_prev[edge_idx]
                best_earlier_edge = edge_idx

        # If GPS jitter prevented any strictly monotonic assignment, fall back to
        # nearest projection from the best reachable predecessor edge.
        if not any(math.isfinite(c) for c in dp_cur):
            best_prev_edge = min(range(n_edges), key=lambda e: dp_prev[e])
            best_prev_cost = dp_prev[best_prev_edge]
            for edge_idx in range(n_edges):
                dp_cur[edge_idx] = best_prev_cost + cur_dists[edge_idx]
                par_cur[edge_idx] = best_prev_edge

        dp_prev = dp_cur
        parents.append(par_cur)

    end_edge = min(range(n_edges), key=lambda e: dp_prev[e])
    chosen_edges = [0] * n_valid
    cur_edge = end_edge
    for row_idx in range(n_valid - 1, -1, -1):
        chosen_edges[row_idx] = cur_edge
        cur_edge = parents[row_idx][cur_edge]

    for row_idx, stop_pos in enumerate(valid_indices):
        edge_idx = chosen_edges[row_idx]
        result[stop_pos] = info.cum_s[edge_idx] + local_s_rows[row_idx][edge_idx]

    out = tuple(result)
    seq_cache[key] = out
    return out


def _interpolate_passing_time(
    mid_s: float,
    stop_dists: Sequence[float],
    stop_times_s: Sequence[float],
) -> float:
    if mid_s <= stop_dists[0]:
        return stop_times_s[0]
    if mid_s >= stop_dists[-1]:
        return stop_times_s[-1]
    pos = bisect.bisect_right(stop_dists, mid_s)
    hi = min(pos, len(stop_dists) - 1)
    lo = hi - 1
    d_lo = stop_dists[lo]
    d_hi = stop_dists[hi]
    span = d_hi - d_lo
    if span <= _DIST_EPS_M:
        return stop_times_s[lo]
    frac = (mid_s - d_lo) / span
    return stop_times_s[lo] + frac * (stop_times_s[hi] - stop_times_s[lo])


def _collect_corridor_observations(
    trips: Sequence[_ConcreteTrip],
    shape_infos: Mapping[str, _ShapePathInfo],
    stop_points: Mapping[str, Point],
    *,
    stop_edge_cache: dict[tuple[str, str], tuple[list[float], list[float]]] | None = None,
    seq_cache: dict[tuple[str, tuple[str, ...]], tuple[float | None, ...]] | None = None,
) -> tuple[
    dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, list[float]]],
    dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, set[str]]],
    dict[str, set[CanonicalEdge]],
]:
    if stop_edge_cache is None:
        stop_edge_cache = {}
    if seq_cache is None:
        seq_cache = {}

    group_times: dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, list[float]]] = {}
    group_trips: dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, set[str]]] = {}
    route_edges: dict[str, set[CanonicalEdge]] = {}

    for trip in trips:
        info = shape_infos.get(trip.shape_id)
        if info is None:
            continue
        proj_s = _project_stop_sequence(
            info, trip.stop_ids, stop_points, stop_edge_cache, seq_cache
        )
        timed_dists: list[float] = []
        timed_vals: list[float] = []
        for dist_val, time_val in zip(proj_s, trip.stop_times_s):
            if dist_val is not None:
                timed_dists.append(dist_val)
                timed_vals.append(time_val)
        if not timed_dists:
            continue

        # A trip counts once per (corridor, direction_group), at its first pass.
        seen_passes: set[tuple[CanonicalEdge, DirectionGroupKey]] = set()
        r_edges = route_edges.setdefault(trip.route_id, set())
        for edge_idx, (ce, ori, _length) in enumerate(info.edges):
            r_edges.add(ce)
            g_key: DirectionGroupKey = (trip.direction_id, ori)
            pass_key = (ce, g_key)
            if pass_key in seen_passes:
                continue
            seen_passes.add(pass_key)
            passing_t = _interpolate_passing_time(
                info.mid_s[edge_idx], timed_dists, timed_vals
            )
            rc_key = (trip.route_id, ce)
            group_times.setdefault(rc_key, {}).setdefault(g_key, []).append(passing_t)
            group_trips.setdefault(rc_key, {}).setdefault(g_key, set()).add(trip.trip_id)

    for groups in group_times.values():
        for times in groups.values():
            times.sort()

    return group_times, group_trips, route_edges


def _drop_stray_directions(
    group_times: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, list[float]]],
    group_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    stray_share: float,
) -> tuple[
    dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, list[float]]],
    dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, set[str]]],
]:
    """Drop direction groups too small to count as service in that direction on a Corridor.

    A few variant trips using the other direction's street would otherwise decide the
    level and stop the Corridor being paired as one side of a split street.
    """
    kept_times: dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, list[float]]] = {}
    kept_trips: dict[tuple[str, CanonicalEdge], dict[DirectionGroupKey, set[str]]] = {}
    for rc_key, groups in group_trips.items():
        largest = max(len(trip_ids) for trip_ids in groups.values())
        limit = stray_share * largest
        # The largest group always stays, even with a share of 1.
        kept = [
            key
            for key, trip_ids in groups.items()
            if len(trip_ids) == largest or len(trip_ids) > limit + _TIME_EPS_S
        ]
        kept_times[rc_key] = {key: group_times[rc_key][key] for key in kept}
        kept_trips[rc_key] = {key: groups[key] for key in kept}
    return kept_times, kept_trips


def _unit_travel_vector(geom: LineString, ori: int) -> np.ndarray:
    coords = geom.coords
    if len(coords) >= _MIN_COORDS:
        vec = np.array(
            [coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]],
            dtype=float,
        )
        norm = float(np.linalg.norm(vec))
        if norm > _CHORD_MIN_LEN_M:
            return (vec / norm) * float(ori)
    return tangent_at_dist(geom, _MIDPOINT_FACTOR * geom.length) * float(ori)


def _find_split_street_partners(
    route_id: str,
    edges: set[CanonicalEdge],
    group_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    canonical_geoms: Mapping[CanonicalEdge, LineString],
) -> dict[CanonicalEdge, CanonicalEdge]:
    """Pair single-direction Corridors with the nearest anti-parallel opposite-direction Corridor."""
    singles: list[tuple[CanonicalEdge, DirectionGroupKey, LineString, np.ndarray]] = []
    for ce in sorted(edges):
        groups = group_trips.get((route_id, ce))
        if groups is None or len(groups) != 1:
            continue
        g_key = next(iter(groups))
        geom = canonical_geoms[ce]
        vec = _unit_travel_vector(geom, g_key[1])
        singles.append((ce, g_key, geom, vec))

    partners: dict[CanonicalEdge, CanonicalEdge] = {}
    for ce1, (dir1, _ori1), geom1, vec1 in singles:
        best: tuple[float, CanonicalEdge] | None = None
        for ce2, (dir2, _ori2), geom2, vec2 in singles:
            if ce2 == ce1:
                continue
            if dir1 is not None and dir2 is not None and dir1 == dir2:
                continue
            if float(np.dot(vec1, vec2)) > _SPLIT_STREET_OPPOSITE_DOT:
                continue
            dist = float(geom1.distance(geom2))
            if dist > _SPLIT_STREET_MAX_DIST_M + _DIST_EPS_M:
                continue
            candidate = (dist, ce2)
            if best is None or candidate < best:
                best = candidate
        if best is not None:
            partners[ce1] = best[1]
    return partners


def _pool_split_street_trips(
    route_id: str,
    group_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    level_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    partners: Mapping[CanonicalEdge, CanonicalEdge],
) -> dict[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]]:
    """Add each split-street partner's trips to a Corridor, as if on the same street.

    Without this, the two sides of a one-way loop each look as if half the route's
    trips leave there, so the loop would be a stretch of its own.
    """
    pooled = dict(group_trips)
    for ce, partner in partners.items():
        ((_dir_id, own_ori),) = level_trips[(route_id, ce)]
        merged = dict(group_trips[(route_id, ce)])
        for (dir_id, _ori), trip_ids in level_trips[(route_id, partner)].items():
            key = (dir_id, -own_ori)
            merged[key] = merged.get(key, _EMPTY_TRIP_SET) | trip_ids
        pooled[(route_id, ce)] = merged
    return pooled


def _fill_terminus_tails(
    route_id: str,
    node_adj: Mapping[int, Sequence[CanonicalEdge]],
    edge_lengths: Mapping[CanonicalEdge, float],
    orientations: dict[tuple[CanonicalEdge, str], frozenset[int]],
) -> None:
    """Treat a short one-way dead end of a two-way route as two-way.

    A route often arrives at and leaves its terminus by slightly different ways.
    """

    def _one_way(ce: CanonicalEdge) -> bool:
        return len(orientations.get((ce, route_id), ())) == 1

    tails: list[CanonicalEdge] = []
    for node, incident in node_adj.items():
        if len(incident) != 1 or not _one_way(incident[0]):
            continue
        ce = incident[0]
        chain: list[CanonicalEdge] = []
        length = 0.0
        while True:
            chain.append(ce)
            length += edge_lengths[ce]
            if length > _TERMINUS_TAIL_MAX_M:
                break
            node = ce[1] if ce[0] == node else ce[0]
            onward = [other for other in node_adj[node] if other != ce]
            if any(len(orientations.get((other, route_id), ())) == 2 for other in onward):
                tails.extend(chain)
                break
            if len(onward) != 1:
                break
            ce = onward[0]
    for ce in tails:
        orientations[(ce, route_id)] = frozenset((-1, 1))


def _window_slice(sorted_times: Sequence[float], window: TimeWindow) -> Sequence[float]:
    lo = bisect.bisect_left(sorted_times, window.start_s)
    hi = bisect.bisect_left(sorted_times, window.end_s)
    return sorted_times[lo:hi]


def _group_passes_headway_window(
    sorted_times: Sequence[float],
    window: TimeWindow,
    headway_s: float,
    headway_allowance: float,
    max_gap_factor: float,
) -> bool:
    w_times = _window_slice(sorted_times, window)
    if len(w_times) < _MIN_TRIPS_PER_WINDOW:
        return False
    internal_gaps = [b - a for a, b in zip(w_times[:-1], w_times[1:])]
    start_wait = w_times[0] - window.start_s
    end_wait = window.end_s - w_times[-1]
    max_median = headway_s * (1.0 + headway_allowance) + _TIME_EPS_S
    max_gap = headway_s * max_gap_factor + _TIME_EPS_S
    if statistics.median(internal_gaps) > max_median:
        return False
    return max(start_wait, end_wait, *internal_gaps) <= max_gap


def _group_passes_all_day(
    sorted_times: Sequence[float],
    midday: TimeWindow,
    max_gap_s: float,
) -> bool:
    w_times = _window_slice(sorted_times, midday)
    if len(w_times) < _MIN_MIDDAY_TRIPS:
        return False
    internal_gaps = [b - a for a, b in zip(w_times[:-1], w_times[1:])]
    start_wait = w_times[0] - midday.start_s
    end_wait = midday.end_s - w_times[-1]
    return max(start_wait, end_wait, *internal_gaps) <= max_gap_s + _TIME_EPS_S


def _evaluate_corridor(
    groups_times: Sequence[Sequence[float]],
    levels: Sequence[ServiceLevelConfig],
    classification_cfg: ClassificationConfig,
) -> str:
    windows = classification_cfg.windows
    am = windows.am_peak
    mid = windows.midday
    pm = windows.pm_peak

    for lvl in levels:
        if lvl.kind == "headway":
            headway_s = float(lvl.max_headway) * _SECONDS_PER_MINUTE
            if all(
                _group_passes_headway_window(
                    times,
                    win,
                    headway_s,
                    classification_cfg.headway_allowance,
                    classification_cfg.max_gap_factor,
                )
                for times in groups_times
                for win in (am, mid, pm)
            ):
                return lvl.name
        elif lvl.kind == "all-day":
            max_gap_s = float(lvl.max_gap) * _SECONDS_PER_MINUTE
            if all(_group_passes_all_day(times, mid, max_gap_s) for times in groups_times):
                return lvl.name

    has_daytime = any(
        bisect.bisect_left(times, pm.end_s) > bisect.bisect_left(times, am.start_s)
        for times in groups_times
    )
    return "peak-only" if has_daytime else "infrequent"


def _aligned_direction_trips(
    trips_by_group: Mapping[DirectionGroupKey, set[str]],
    node_sign: int,
) -> dict[DirectionGroupKey, set[str]]:
    return {
        (dir_id, ori * node_sign): trip_ids
        for (dir_id, ori), trip_ids in trips_by_group.items()
    }


def _edges_share_stretch(
    trips1: Mapping[DirectionGroupKey, set[str]],
    sign1: int,
    trips2: Mapping[DirectionGroupKey, set[str]],
    sign2: int,
    level_change_share: float,
) -> bool:
    aligned1 = _aligned_direction_trips(trips1, sign1)
    aligned2 = _aligned_direction_trips(trips2, sign2)
    for key in aligned1.keys() | aligned2.keys():
        set1 = aligned1.get(key, _EMPTY_TRIP_SET)
        set2 = aligned2.get(key, _EMPTY_TRIP_SET)
        denom = max(len(set1), len(set2))
        if denom == 0:
            continue
        change = len(set1 ^ set2) / denom
        if change > level_change_share + _TIME_EPS_S:
            return False
    return True


def _build_node_adjacency(edges: set[CanonicalEdge]) -> dict[int, list[CanonicalEdge]]:
    adj: dict[int, list[CanonicalEdge]] = {}
    for ce in sorted(edges):
        adj.setdefault(ce[0], []).append(ce)
        if ce[1] != ce[0]:
            adj.setdefault(ce[1], []).append(ce)
    return adj


def _group_stretches(
    route_id: str,
    edges: set[CanonicalEdge],
    node_adj: Mapping[int, Sequence[CanonicalEdge]],
    group_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    level_change_share: float,
    pooled_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]]
    | None = None,
) -> list[list[CanonicalEdge]]:
    """Group a route's Corridors into stretches.

    Neighbours join if their own trips match, or if their *pooled_trips* do: pooling
    joins a loop to its trunk without detaching a one-way link across the loop.
    """
    trip_views = [group_trips] if pooled_trips is None else [group_trips, pooled_trips]
    parent = {ce: ce for ce in edges}

    def find(ce: CanonicalEdge) -> CanonicalEdge:
        while parent[ce] != ce:
            parent[ce] = parent[parent[ce]]
            ce = parent[ce]
        return ce

    def union(a: CanonicalEdge, b: CanonicalEdge) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for node, incident in node_adj.items():
        n_inc = len(incident)
        for i in range(n_inc):
            ce1 = incident[i]
            sign1 = 1 if ce1[1] == node else -1
            for j in range(i + 1, n_inc):
                ce2 = incident[j]
                sign2 = 1 if ce2[0] == node else -1
                if any(
                    _edges_share_stretch(
                        trips.get((route_id, ce1), {}),
                        sign1,
                        trips.get((route_id, ce2), {}),
                        sign2,
                        level_change_share,
                    )
                    for trips in trip_views
                ):
                    union(ce1, ce2)

    components: dict[CanonicalEdge, list[CanonicalEdge]] = {}
    for ce in sorted(edges):
        components.setdefault(find(ce), []).append(ce)
    return list(components.values())


def _apply_drift(
    stretch: Sequence[CanonicalEdge],
    raw_levels: Mapping[CanonicalEdge, str],
    edge_lengths: Mapping[CanonicalEdge, float],
    levels: Sequence[ServiceLevelConfig],
    level_rank: Mapping[str, int],
) -> str:
    total_len = sum(edge_lengths[ce] for ce in stretch)
    if total_len <= _DIST_EPS_M:
        return min((raw_levels[ce] for ce in stretch), key=lambda name: level_rank[name])
    threshold = _DRIFT_MIN_LENGTH_SHARE * total_len - _DIST_EPS_M
    for lvl in levels:
        target_rank = level_rank[lvl.name]
        cum_len = sum(
            edge_lengths[ce]
            for ce in stretch
            if level_rank[raw_levels[ce]] <= target_rank
        )
        if cum_len >= threshold:
            return lvl.name
    return levels[-1].name


def _absorb_short_pieces(
    edge_level: dict[CanonicalEdge, str],
    node_adj: Mapping[int, Sequence[CanonicalEdge]],
    edge_lengths: Mapping[CanonicalEdge, float],
    level_rank: Mapping[str, int],
    min_stretch_m: float,
) -> None:
    if min_stretch_m <= 0 or len(edge_level) <= 1:
        return

    threshold = min_stretch_m - _DIST_EPS_M
    while True:
        piece_of: dict[CanonicalEdge, int] = {}
        pieces: list[set[CanonicalEdge]] = []
        piece_level: list[str] = []
        piece_len: list[float] = []

        for start_ce in sorted(edge_level):
            if start_ce in piece_of:
                continue
            pid = len(pieces)
            lvl = edge_level[start_ce]
            comp: set[CanonicalEdge] = {start_ce}
            piece_of[start_ce] = pid
            queue = deque([start_ce])
            while queue:
                cur = queue.popleft()
                for node in (cur[0], cur[1]):
                    for nbr in node_adj.get(node, ()):
                        if nbr not in piece_of and edge_level[nbr] == lvl:
                            piece_of[nbr] = pid
                            comp.add(nbr)
                            queue.append(nbr)
            pieces.append(comp)
            piece_level.append(lvl)
            piece_len.append(sum(edge_lengths[ce] for ce in comp))

        if len(pieces) <= 1:
            break

        neighbors: list[set[int]] = [set() for _ in pieces]
        for incident in node_adj.values():
            pids = {piece_of[ce] for ce in incident}
            if len(pids) <= 1:
                continue
            for p1 in pids:
                neighbors[p1].update(pids - {p1})

        candidates = [
            pid
            for pid in range(len(pieces))
            if piece_len[pid] < threshold and neighbors[pid]
        ]
        if not candidates:
            break

        short_pid = min(candidates, key=lambda pid: (piece_len[pid], min(pieces[pid])))
        best_nbr = min(
            neighbors[short_pid],
            key=lambda qid: (
                -piece_len[qid],
                level_rank[piece_level[qid]],
                min(pieces[qid]),
            ),
        )
        new_level = piece_level[best_nbr]
        for ce in pieces[short_pid]:
            edge_level[ce] = new_level


def _run_classification_pass(
    route_edges: Mapping[str, set[CanonicalEdge]],
    group_times: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, list[float]]],
    group_trips: Mapping[tuple[str, CanonicalEdge], Mapping[DirectionGroupKey, set[str]]],
    split_partners: Mapping[str, Mapping[CanonicalEdge, CanonicalEdge]],
    node_adjs: Mapping[str, Mapping[int, Sequence[CanonicalEdge]]],
    stretches_by_route: Mapping[str, Sequence[Sequence[CanonicalEdge]]],
    edge_lengths: Mapping[CanonicalEdge, float],
    levels: Sequence[ServiceLevelConfig],
    level_rank: Mapping[str, int],
    classification_cfg: ClassificationConfig,
    manual_route_levels: Mapping[str, str] | None = None,
    route_max_headways: Mapping[str, Mapping[str, float]] | None = None,
    default_route_levels: Mapping[str, str] | None = None,
) -> tuple[
    dict[str, str],
    dict[tuple[CanonicalEdge, str], str],
    dict[str, dict[str, float]],
    frozenset[str],
]:
    route_levels: dict[str, str] = {}
    corridor_levels: dict[tuple[CanonicalEdge, str], str] = {}
    route_level_lengths_m: dict[str, dict[str, float]] = {}
    manual_routes: set[str] = set()
    manual_map = manual_route_levels if manual_route_levels is not None else {}
    default_map = default_route_levels if default_route_levels is not None else {}
    headway_map = route_max_headways if route_max_headways is not None else {}

    for route_id in sorted(route_edges):
        edges = route_edges[route_id]
        if not edges:
            continue
        if route_id in manual_map or route_id in default_map:
            is_manual = route_id in manual_map
            forced = manual_map[route_id] if is_manual else default_map[route_id]
            if forced not in level_rank:
                kind = "manual" if is_manual else "default"
                raise ValueError(
                    f"Unknown {kind} Service Level {forced!r} for route {route_id!r}"
                )
            for ce in edges:
                corridor_levels[(ce, route_id)] = forced
            route_levels[route_id] = forced
            route_level_lengths_m[route_id] = {
                forced: sum(edge_lengths[ce] for ce in edges)
            }
            if is_manual:
                manual_routes.add(route_id)
            continue

        route_levels_cfg = levels
        if route_id in headway_map:
            hw_overrides = headway_map[route_id]
            route_levels_cfg = tuple(
                replace(lvl, max_headway=float(hw_overrides[lvl.name]))
                if lvl.kind == "headway" and lvl.name in hw_overrides
                else lvl
                for lvl in levels
            )

        partners = split_partners[route_id]
        raw_levels: dict[CanonicalEdge, str] = {}
        for ce in sorted(edges):
            groups = list(group_times.get((route_id, ce), {}).values())
            partner = partners.get(ce)
            if partner is not None:
                groups.extend(group_times.get((route_id, partner), {}).values())
            raw_levels[ce] = _evaluate_corridor(
                groups, route_levels_cfg, classification_cfg
            )

        edge_level: dict[CanonicalEdge, str] = {}
        for stretch in stretches_by_route[route_id]:
            stretch_lvl = _apply_drift(
                stretch, raw_levels, edge_lengths, route_levels_cfg, level_rank
            )
            for ce in stretch:
                edge_level[ce] = stretch_lvl

        _absorb_short_pieces(
            edge_level,
            node_adjs[route_id],
            edge_lengths,
            level_rank,
            classification_cfg.min_stretch_m,
        )

        lengths_by_level: dict[str, float] = {}
        for ce, lvl in edge_level.items():
            corridor_levels[(ce, route_id)] = lvl
            lengths_by_level[lvl] = lengths_by_level.get(lvl, 0.0) + edge_lengths[ce]

        route_levels[route_id] = min(
            edge_level.values(), key=lambda name: level_rank[name]
        )
        route_level_lengths_m[route_id] = lengths_by_level

    return route_levels, corridor_levels, route_level_lengths_m, frozenset(manual_routes)


def _discovery_candidates(
    levels: Sequence[ServiceLevelConfig],
    auto_idx: int,
    discovery_headways: tuple[float, ...],
) -> list[float]:
    prev_h = next(
        (
            float(levels[i].max_headway)
            for i in range(auto_idx - 1, -1, -1)
            if levels[i].kind == "headway" and isinstance(levels[i].max_headway, (int, float))
        ),
        None,
    )
    next_h = next(
        (
            float(levels[i].max_headway)
            for i in range(auto_idx + 1, len(levels))
            if levels[i].kind == "headway" and isinstance(levels[i].max_headway, (int, float))
        ),
        None,
    )
    candidates = [
        float(h)
        for h in discovery_headways
        if (prev_h is None or h > prev_h) and (next_h is None or h < next_h)
    ]
    if not candidates:
        raise ValueError(
            f"No candidate in discovery_headways {list(discovery_headways)} fits for "
            f"auto Service Level {levels[auto_idx].name!r} between bounds ({prev_h}, {next_h})"
        )
    return candidates


def classify_service_levels(
    schedule,
    fine_graph,
    fine_paths: Mapping[str, Sequence[tuple[int, int, int]]],
    utm,
    classification_cfg: ClassificationConfig,
    service_levels: Sequence[ServiceLevelConfig],
    *,
    manual_route_levels: Mapping[str, str] | None = None,
    route_max_headways: Mapping[str, Mapping[str, float]] | None = None,
    default_route_levels: Mapping[str, str] | None = None,
    discovery_exclude_routes: Collection[str] | None = None,
    shared_cache: dict[str, object] | None = None,
) -> ServiceLevelResult:
    """Classify every route and finest Corridor according to *schedule* and *service_levels*."""
    levels_tuple = tuple(service_levels)
    level_rank = {lvl.name: idx for idx, lvl in enumerate(levels_tuple)}

    if shared_cache is not None and "shape_infos" in shared_cache:
        shape_infos = shared_cache["shape_infos"]
        canonical_geoms = shared_cache["canonical_geoms"]
        edge_lengths = shared_cache["edge_lengths"]
        stop_points = shared_cache["stop_points"]
        trips = shared_cache["trips"]
        stop_edge_cache = shared_cache["stop_edge_cache"]
        seq_cache = shared_cache["seq_cache"]
    else:
        shape_infos, canonical_geoms, edge_lengths = _build_shape_infos(
            fine_graph, fine_paths
        )
        stop_points = _build_stop_coords(schedule, utm)
        trips = _expand_trips(schedule, set(shape_infos))
        stop_edge_cache = {}
        seq_cache = {}
        if shared_cache is not None:
            shared_cache["shape_infos"] = shape_infos
            shared_cache["canonical_geoms"] = canonical_geoms
            shared_cache["edge_lengths"] = edge_lengths
            shared_cache["stop_points"] = stop_points
            shared_cache["trips"] = trips
            shared_cache["stop_edge_cache"] = stop_edge_cache
            shared_cache["seq_cache"] = seq_cache
    group_times, group_trips, route_edges = _collect_corridor_observations(
        trips,
        shape_infos,
        stop_points,
        stop_edge_cache=stop_edge_cache,
        seq_cache=seq_cache,
    )

    # Stretches still see every trip. Only the level test and pairing ignore strays.
    level_times, level_trips = _drop_stray_directions(
        group_times, group_trips, classification_cfg.level_change_share
    )
    corridor_orientations = {
        (ce, route_id): frozenset(ori for _dir_id, ori in groups)
        for (route_id, ce), groups in level_trips.items()
    }
    split_partners = {
        route_id: _find_split_street_partners(
            route_id, edges, level_trips, canonical_geoms
        )
        for route_id, edges in route_edges.items()
    }
    node_adjs = {
        route_id: _build_node_adjacency(edges) for route_id, edges in route_edges.items()
    }
    for route_id, adj in node_adjs.items():
        _fill_terminus_tails(route_id, adj, edge_lengths, corridor_orientations)
    stretches_by_route = {
        route_id: _group_stretches(
            route_id,
            edges,
            node_adjs[route_id],
            group_trips,
            classification_cfg.level_change_share,
            _pool_split_street_trips(
                route_id, group_trips, level_trips, split_partners[route_id]
            ),
        )
        for route_id, edges in route_edges.items()
    }

    auto_idx = next(
        (
            idx
            for idx, lvl in enumerate(levels_tuple)
            if lvl.kind == "headway" and lvl.max_headway == AUTO_HEADWAY
        ),
        None,
    )
    if auto_idx is None:
        (
            route_levels,
            corridor_levels,
            route_level_lengths_m,
            manual_routes,
        ) = _run_classification_pass(
            route_edges,
            level_times,
            group_trips,
            split_partners,
            node_adjs,
            stretches_by_route,
            edge_lengths,
            levels_tuple,
            level_rank,
            classification_cfg,
            manual_route_levels=manual_route_levels,
            route_max_headways=route_max_headways,
            default_route_levels=default_route_levels,
        )
        return ServiceLevelResult(
            resolved_levels=levels_tuple,
            level_rank=level_rank,
            auto_level_name=None,
            discovered_headway=None,
            route_levels=route_levels,
            corridor_levels=corridor_levels,
            route_level_lengths_m=route_level_lengths_m,
            manual_routes=manual_routes,
            corridor_orientations=corridor_orientations,
        )

    auto_name = levels_tuple[auto_idx].name
    auto_rank = level_rank[auto_name]
    all_day_rank = level_rank["all-day"]
    candidates = _discovery_candidates(
        levels_tuple, auto_idx, classification_cfg.discovery_headways
    )
    excluded_for_discovery = (
        frozenset(discovery_exclude_routes)
        if discovery_exclude_routes is not None
        else frozenset()
    )

    chosen_h = candidates[-1]
    chosen_levels = levels_tuple
    chosen_output: tuple[
        dict[str, str],
        dict[tuple[CanonicalEdge, str], str],
        dict[str, dict[str, float]],
        frozenset[str],
    ] | None = None
    matched = False

    for cand in candidates:
        trial_levels = tuple(
            replace(lvl, max_headway=cand) if idx == auto_idx else lvl
            for idx, lvl in enumerate(levels_tuple)
        )
        output = _run_classification_pass(
            route_edges,
            level_times,
            group_trips,
            split_partners,
            node_adjs,
            stretches_by_route,
            edge_lengths,
            trial_levels,
            level_rank,
            classification_cfg,
        )
        r_levels = output[0]
        n_meeting = sum(
            1
            for rid, name in r_levels.items()
            if rid not in excluded_for_discovery and level_rank[name] <= auto_rank
        )
        n_all_day = sum(
            1
            for rid, name in r_levels.items()
            if rid not in excluded_for_discovery and level_rank[name] <= all_day_rank
        )
        chosen_h = cand
        chosen_levels = trial_levels
        chosen_output = output
        if (
            n_all_day > 0
            and n_meeting / n_all_day >= classification_cfg.discovery_share - _TIME_EPS_S
        ):
            matched = True
            break

    if not matched:
        warnings.warn(
            f"No candidate headway in {candidates} reached discovery_share "
            f"({classification_cfg.discovery_share * _PERCENT_SCALE:.0f}%) for "
            f"Service Level {auto_name!r}; falling back to {chosen_h:g} min.",
            UserWarning,
            stacklevel=2,
        )

    assert chosen_output is not None
    if manual_route_levels or route_max_headways or default_route_levels:
        chosen_output = _run_classification_pass(
            route_edges,
            level_times,
            group_trips,
            split_partners,
            node_adjs,
            stretches_by_route,
            edge_lengths,
            chosen_levels,
            level_rank,
            classification_cfg,
            manual_route_levels=manual_route_levels,
            route_max_headways=route_max_headways,
            default_route_levels=default_route_levels,
        )
    route_levels, corridor_levels, route_level_lengths_m, manual_routes = chosen_output
    return ServiceLevelResult(
        resolved_levels=chosen_levels,
        level_rank=level_rank,
        auto_level_name=auto_name,
        discovered_headway=chosen_h,
        route_levels=route_levels,
        corridor_levels=corridor_levels,
        route_level_lengths_m=route_level_lengths_m,
        manual_routes=manual_routes,
        corridor_orientations=corridor_orientations,
    )


def _route_display_name(
    route_id: str,
    route_metadata: Mapping[str, Mapping[str, object]],
) -> str:
    meta = route_metadata.get(route_id)
    if meta:
        short = meta.get("route_short_name")
        if short is not None and str(short).strip():
            return str(short).strip()
    return route_id


def _route_sort_key(label: str) -> tuple[int, int, str]:
    number = label.split(" (", 1)[0]
    if number.isdigit():
        return (0, int(number), label)
    return (1, 0, label)


def _edge_index_for_dist(cum_s: Sequence[float], dist_s: float) -> int:
    idx = bisect.bisect_right(cum_s, dist_s) - 1
    max_idx = len(cum_s) - 2
    if idx < 0:
        return 0
    if idx > max_idx:
        return max_idx
    return idx


def _route_types_from_metadata(
    schedule,
    route_metadata: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, int | None]:
    if route_metadata is not None:
        return {str(rid): _route_type_int(info) for rid, info in route_metadata.items()}
    routes_df = getattr(schedule, "routes", None)
    if routes_df is None or routes_df.empty or "route_type" not in routes_df.columns:
        return {}
    result: dict[str, int | None] = {}
    for row in routes_df[["route_id", "route_type"]].itertuples(index=False, name=None):
        rid = _clean_id(row[0])
        if rid is not None:
            result[rid] = _route_type_int({"route_type": row[1]})
    return result


def detect_stopping_patterns(
    schedule,
    fine_graph,
    fine_paths: Mapping[str, Sequence[tuple[int, int, int]]],
    utm,
    stopping_patterns_cfg: StoppingPatternsConfig,
    *,
    route_metadata: Mapping[str, Mapping[str, object]] | None = None,
    manual_stopping_patterns: Mapping[str, str] | None = None,
    shared_cache: dict[str, object] | None = None,
) -> StoppingPatternResult:
    """Detect each route's Stopping Pattern on the finest Road Topology (Decision #24).

    Manual overrides always win. When ``stopping_patterns_cfg.detect`` is ``False``,
    only manually overridden routes are returned.
    """
    manual_map: dict[str, str] = {}
    if manual_stopping_patterns:
        for route_id, pattern in manual_stopping_patterns.items():
            if pattern not in _STOPPING_PATTERN_SET:
                raise ValueError(
                    f"Unknown manual Stopping Pattern {pattern!r} for route {route_id!r}"
                )
            manual_map[str(route_id)] = pattern

    if not stopping_patterns_cfg.detect:
        return StoppingPatternResult(
            route_patterns=manual_map,
            manual_routes=frozenset(manual_map),
        )

    if shared_cache is not None and "shape_infos" in shared_cache:
        shape_infos = shared_cache["shape_infos"]
        stop_points = shared_cache["stop_points"]
        trips = shared_cache["trips"]
        stop_edge_cache = shared_cache["stop_edge_cache"]
        seq_cache = shared_cache["seq_cache"]
    else:
        shape_infos, _, _ = _build_shape_infos(fine_graph, fine_paths)
        stop_points = _build_stop_coords(schedule, utm)
        trips = _expand_trips(schedule, set(shape_infos))
        stop_edge_cache = {}
        seq_cache = {}
    route_types = _route_types_from_metadata(schedule, route_metadata)

    # Group concrete trips by (route_id, shape_id, stop_ids) so stop projection and
    # passed-stop counts run once per unique stopping pattern, weighted by trip count.
    pattern_counts: Counter[tuple[str, str, tuple[str, ...]]] = Counter()
    for trip in trips:
        pattern_counts[(trip.route_id, trip.shape_id, trip.stop_ids)] += 1

    dir_edge_stops: dict[tuple[int, tuple[CanonicalEdge, int]], dict[str, set[str]]] = {}
    projected_patterns: list[
        tuple[str, _ShapePathInfo, int | None, list[tuple[str, float]], int]
    ] = []
    routes_seen: set[str] = set()

    for (route_id, shape_id, stop_ids), weight in pattern_counts.items():
        info = shape_infos.get(shape_id)
        if info is None or not info.edges:
            continue
        proj_s = _project_stop_sequence(
            info, stop_ids, stop_points, stop_edge_cache, seq_cache
        )
        valid = [
            (sid, s_val)
            for sid, s_val in zip(stop_ids, proj_s)
            if s_val is not None
        ]
        if not valid:
            continue
        routes_seen.add(route_id)
        mode = route_types.get(route_id)
        projected_patterns.append((route_id, info, mode, valid, weight))
        if mode is None:
            continue
        for sid, s_val in valid:
            eidx = _edge_index_for_dist(info.cum_s, s_val)
            ce, ori, _length = info.edges[eidx]
            dir_edge_stops.setdefault((mode, (ce, ori)), {}).setdefault(sid, set()).add(
                route_id
            )

    stop_pos_cache: dict[tuple[str, int, str], float] = {}
    # Per-route weighted accumulators:
    # [trip_weight, avg_spacing_sum, total_dist_sum, intercity_dist_sum, passed_sum, shared_total_sum]
    stats_by_route: dict[str, list[float]] = {}
    ic_gap_m = stopping_patterns_cfg.intercity_gap_m

    for route_id, info, mode, valid, weight in projected_patterns:
        if len(valid) < _MIN_COORDS:
            continue
        gaps = [
            max(0.0, valid[i][1] - valid[i - 1][1])
            for i in range(1, len(valid))
        ]
        trip_dist = sum(gaps)
        trip_avg_spacing = trip_dist / len(gaps)
        trip_ic_dist = sum(g for g in gaps if g > ic_gap_m)

        passed_stops: set[str] = set()
        served_shared: set[str] = set()
        if mode is not None:
            s_first = valid[0][1]
            s_last = valid[-1][1]
            served_in_trip = {sid for sid, _ in valid}
            served_xy = [
                (stop_points[sid].x, stop_points[sid].y)
                for sid in served_in_trip
                if sid in stop_points
            ]
            served_r_sq = _STOP_SERVED_RADIUS_M * _STOP_SERVED_RADIUS_M
            for eidx, (ce, ori, _length) in enumerate(info.edges):
                e0 = info.cum_s[eidx]
                e1 = info.cum_s[eidx + 1]
                if e1 <= s_first + _DIST_EPS_M or e0 >= s_last - _DIST_EPS_M:
                    continue
                smap = dir_edge_stops.get((mode, (ce, ori)))
                if not smap:
                    continue
                geom = info.edge_geoms[eidx]
                for sid, serving_routes in smap.items():
                    if not (serving_routes - {route_id}):
                        continue
                    cand_pt = stop_points[sid]
                    pos_key = (info.shape_id, eidx, sid)
                    s_pos = stop_pos_cache.get(pos_key)
                    if s_pos is None:
                        s_pos = e0 + float(geom.project(cand_pt))
                        stop_pos_cache[pos_key] = s_pos
                    if s_pos <= s_first + _DIST_EPS_M or s_pos >= s_last - _DIST_EPS_M:
                        continue
                    is_served = sid in served_in_trip
                    if not is_served:
                        cx = cand_pt.x
                        cy = cand_pt.y
                        for sx, sy in served_xy:
                            dx = cx - sx
                            dy = cy - sy
                            if dx * dx + dy * dy <= served_r_sq:
                                is_served = True
                                break
                    if is_served:
                        served_shared.add(sid)
                    else:
                        passed_stops.add(sid)

        acc = stats_by_route.get(route_id)
        if acc is None:
            acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            stats_by_route[route_id] = acc
        n_passed = len(passed_stops)
        acc[0] += weight
        acc[1] += weight * trip_avg_spacing
        acc[2] += weight * trip_dist
        acc[3] += weight * trip_ic_dist
        acc[4] += weight * n_passed
        acc[5] += weight * (n_passed + len(served_shared))

    route_patterns: dict[str, str] = {}
    all_routes = sorted(routes_seen | manual_map.keys())
    for route_id in all_routes:
        if route_id in manual_map:
            route_patterns[route_id] = manual_map[route_id]
            continue
        acc = stats_by_route.get(route_id)
        if acc is None or acc[0] <= 0:
            route_patterns[route_id] = _CONVENTIONAL_PATTERN
            continue
        trip_weight, avg_sp_sum, tot_dist_sum, ic_dist_sum, passed_sum, shared_sum = acc
        avg_spacing = avg_sp_sum / trip_weight
        avg_passed = passed_sum / trip_weight
        passed_share = passed_sum / shared_sum if shared_sum > 0 else 0.0
        ic_share = ic_dist_sum / tot_dist_sum if tot_dist_sum > _DIST_EPS_M else 0.0

        # Limited Stop Express is checked before Inter-city so express routes with
        # long highway stretches (e.g. GRT 302) stay Limited Stop Express.
        if (
            shared_sum > 0
            and avg_spacing >= stopping_patterns_cfg.min_spacing_m - _DIST_EPS_M
            and avg_passed >= stopping_patterns_cfg.min_passed_stops - _SHARE_EPS
            and passed_share >= stopping_patterns_cfg.min_passed_share - _SHARE_EPS
        ):
            route_patterns[route_id] = _LIMITED_STOP_EXPRESS_PATTERN
        elif (
            tot_dist_sum > _DIST_EPS_M
            and ic_share >= stopping_patterns_cfg.intercity_share - _SHARE_EPS
        ):
            route_patterns[route_id] = _INTERCITY_PATTERN
        else:
            route_patterns[route_id] = _CONVENTIONAL_PATTERN

    return StoppingPatternResult(
        route_patterns=route_patterns,
        manual_routes=frozenset(manual_map),
    )


def format_stopping_pattern_report(
    result: StoppingPatternResult,
    route_metadata: Mapping[str, Mapping[str, object]] | None = None,
) -> str:
    """Format a human-readable Stopping Pattern summary report."""
    meta = route_metadata if route_metadata is not None else {}
    by_pattern: dict[str, list[tuple[tuple[int, int, str], str]]] = {
        pattern: [] for pattern in _STOPPING_REPORT_ORDER
    }
    for route_id, pattern in result.route_patterns.items():
        base_label = _route_display_name(route_id, meta)
        display = (
            f"{base_label} (manual)" if route_id in result.manual_routes else base_label
        )
        by_pattern.setdefault(pattern, []).append((_route_sort_key(base_label), display))

    lines: list[str] = ["Stopping Patterns:"]
    for pattern in _STOPPING_REPORT_ORDER:
        entries = sorted(by_pattern.get(pattern, ()), key=lambda item: item[0])
        joined = ", ".join(display for _, display in entries) if entries else "(none)"
        lines.append(f"  {pattern} ({len(entries)}): {joined}")
    return "\n".join(lines)


def format_service_level_report(
    result: ServiceLevelResult,
    route_metadata: Mapping[str, Mapping[str, object]] | None = None,
    *,
    hidden_routes=None,
) -> str:
    """Format a human-readable Service Level summary report."""
    meta = route_metadata if route_metadata is not None else {}
    lines: list[str] = ["Service Levels:"]

    for lvl in result.resolved_levels:
        if lvl.kind == "headway":
            origin = "discovered" if lvl.name == result.auto_level_name else "configured"
            hw = float(lvl.max_headway)
            lines.append(f"  {lvl.name}: <= {hw:g} min ({origin})")
        elif lvl.kind == "all-day":
            gap = float(lvl.max_gap)
            lines.append(f"  {lvl.name}: max midday gap <= {gap:g} min")

    by_level: dict[str, list[tuple[tuple[int, int, str], str]]] = {
        lvl.name: [] for lvl in result.resolved_levels
    }
    for route_id, lvl_name in result.route_levels.items():
        base_label = _route_display_name(route_id, meta)
        display = (
            f"{base_label} (manual)" if route_id in result.manual_routes else base_label
        )
        by_level.setdefault(lvl_name, []).append((_route_sort_key(base_label), display))

    lines.append("")
    lines.append("Routes by overall Service Level:")
    for lvl in result.resolved_levels:
        entries = sorted(by_level.get(lvl.name, ()), key=lambda item: item[0])
        joined = ", ".join(display for _, display in entries) if entries else "(none)"
        lines.append(f"  {lvl.name} ({len(entries)}): {joined}")

    multi_level_rows: list[tuple[tuple[int, int, str], str]] = []
    for route_id, lengths in result.route_level_lengths_m.items():
        if len(lengths) <= 1:
            continue
        label = _route_display_name(route_id, meta)
        overall = result.route_levels[route_id]
        ordered = sorted(
            lengths.items(),
            key=lambda item: result.level_rank.get(item[0], len(result.level_rank)),
        )
        parts = ", ".join(
            f"{name} {metres * _KM_PER_METRE:.1f} km" for name, metres in ordered
        )
        multi_level_rows.append(
            (_route_sort_key(label), f"  Route {label} ({overall}): {parts}")
        )

    if multi_level_rows:
        multi_level_rows.sort(key=lambda item: item[0])
        lines.append("")
        lines.append("Routes changing Service Level along their length:")
        lines.extend(text for _, text in multi_level_rows)

    if hidden_routes is not None:
        if hidden_routes.has_hidden:
            lines.append("")
            lines.append("Hidden routes:")
            if hidden_routes.other_weekday:
                joined = ", ".join(hidden_routes.other_weekday)
                lines.append(
                    f"  daytime on another weekday only ({len(hidden_routes.other_weekday)}): {joined}"
                )
            if hidden_routes.late_night_only:
                joined = ", ".join(hidden_routes.late_night_only)
                lines.append(
                    f"  late-night-only ({len(hidden_routes.late_night_only)}): {joined}"
                )
            if hidden_routes.weekend_only:
                joined = ", ".join(hidden_routes.weekend_only)
                lines.append(
                    f"  weekend-only ({len(hidden_routes.weekend_only)}): {joined}"
                )
        if hidden_routes.restored_days:
            lines.append("")
            lines.append("Restored from another day:")
            for label in sorted(hidden_routes.restored_days, key=_route_sort_key):
                day = hidden_routes.restored_days[label]
                lines.append(f"  {label} ({day.strftime('%a')} {day.isoformat()})")

    return "\n".join(lines)


def _canonical_graph_geoms(graph: nx.MultiDiGraph) -> dict[CanonicalEdge, LineString]:
    """Return canonical ``(min, max, k)``-oriented geometries for every edge in *graph*."""
    geoms: dict[CanonicalEdge, LineString] = {}
    for u, v, k, data in graph.edges(keys=True, data=True):
        ce = canonical_edge(u, v, k)
        if ce in geoms:
            continue
        geom: LineString = data["geom"]
        if directed_orientation(u, v) == -1:
            geom = LineString(list(reversed(geom.coords)))
        geoms[ce] = geom
    return geoms


def _merge_split_positions(positions: Sequence[float], tol_m: float) -> list[float]:
    """Sort and merge candidate split arc-lengths lying within *tol_m* metres."""
    sorted_pos = sorted(positions)
    merged: list[float] = []
    cluster: list[float] = [sorted_pos[0]]
    for pos in sorted_pos[1:]:
        if pos - cluster[-1] <= tol_m:
            cluster.append(pos)
        else:
            merged.append(sum(cluster) / len(cluster))
            cluster = [pos]
    merged.append(sum(cluster) / len(cluster))
    return merged


def _significant_coarse_targets(
    prov: ProvenanceMap,
    fe: CanonicalEdge,
) -> set[CanonicalEdge]:
    """Return coarse targets where *fe* is not merely a boundary spillover."""
    targets = prov.coarse_targets(fe)
    if not targets:
        return set()
    by_ce: dict[CanonicalEdge, float] = {}
    for t in targets:
        by_ce[t.coarse_edge] = by_ce.get(t.coarse_edge, 0.0) + t.overlap_m
    if len(by_ce) <= 1:
        return set(by_ce)
    total_ov = sum(by_ce.values())
    if total_ov <= _ZERO_OVERLAP_EPS:
        return set(by_ce)
    min_ov = _SPLIT_MIN_OVERLAP_SHARE * total_ov
    return {
        ce for ce, ov in by_ce.items() if ov >= min_ov or ov >= _SPLIT_MIN_OVERLAP_M
    }


def _collect_split_positions(
    fine_graph: nx.MultiDiGraph,
    corridor_levels: Mapping[tuple[CanonicalEdge, str], str],
    prov: ProvenanceMap,
    coarse_geoms: Mapping[CanonicalEdge, LineString],
    allowed_set: set[str],
) -> dict[CanonicalEdge, list[float]]:
    """Find merged arc-length split positions on coarse Corridors where a route changes level."""
    by_route_node: dict[str, dict[int, list[tuple[CanonicalEdge, str]]]] = {}
    for (fe, route_id), lvl in corridor_levels.items():
        r_key = str(route_id)
        if r_key not in allowed_set:
            continue
        node_map = by_route_node.setdefault(r_key, {})
        node_map.setdefault(fe[0], []).append((fe, lvl))
        if fe[1] != fe[0]:
            node_map.setdefault(fe[1], []).append((fe, lvl))

    targets_cache: dict[CanonicalEdge, set[CanonicalEdge]] = {}

    def _targets(fe: CanonicalEdge) -> set[CanonicalEdge]:
        cached = targets_cache.get(fe)
        if cached is None:
            cached = _significant_coarse_targets(prov, fe)
            targets_cache[fe] = cached
        return cached

    raw_splits: dict[CanonicalEdge, list[float]] = {}
    for node_map in by_route_node.values():
        for node, incident in node_map.items():
            if len(incident) < 2 or node not in fine_graph.nodes:
                continue
            node_data = fine_graph.nodes[node]
            change_pt = Point(float(node_data["x"]), float(node_data["y"]))
            n_inc = len(incident)
            for i in range(n_inc):
                fe1, lvl1 = incident[i]
                targets1 = _targets(fe1)
                if not targets1:
                    continue
                for j in range(i + 1, n_inc):
                    fe2, lvl2 = incident[j]
                    if lvl1 == lvl2:
                        continue
                    targets2 = _targets(fe2)
                    for ce in targets1 & targets2:
                        # Splitting a self-loop into two pieces creates identical undirected edge keys.
                        if ce[0] == ce[1]:
                            continue
                        cg = coarse_geoms.get(ce)
                        if cg is None:
                            continue
                        s = float(cg.project(change_pt))
                        if _SPLIT_END_MARGIN_M < s < float(cg.length) - _SPLIT_END_MARGIN_M:
                            raw_splits.setdefault(ce, []).append(s)

    return {
        ce: _merge_split_positions(pos_list, _SPLIT_MERGE_TOL_M)
        for ce, pos_list in raw_splits.items()
    }


def _apportion_fine_edge_overlaps(
    fe_lo: float,
    fe_hi: float,
    bounds: Sequence[float],
    overlap_m: float,
) -> list[tuple[int, float]]:
    """Apportion *overlap_m* across piece intervals defined by *bounds*."""
    n_pieces = len(bounds) - 1
    overlaps = [
        max(0.0, min(fe_hi, bounds[j + 1]) - max(fe_lo, bounds[j]))
        for j in range(n_pieces)
    ]
    total_ov = sum(overlaps)
    if total_ov > _ZERO_OVERLAP_EPS:
        return [
            (j, overlap_m * (ov_j / total_ov))
            for j, ov_j in enumerate(overlaps)
            if ov_j > _ZERO_OVERLAP_EPS
        ]
    mid_s = _MIDPOINT_FACTOR * (fe_lo + fe_hi)
    chosen_j = n_pieces - 1
    for j in range(n_pieces):
        if mid_s <= bounds[j + 1]:
            chosen_j = j
            break
    return [(chosen_j, overlap_m)]


def _vote_dominant_levels(
    overlap_by_route_level: Mapping[str, Mapping[str, float]],
    level_rank: Mapping[str, int],
) -> dict[str, str]:
    """Pick each route's dominant Service Level by overlap, tie-breaking to higher rank."""
    return {
        route_id: min(
            lvl_overlaps,
            key=lambda name: (-lvl_overlaps[name], level_rank[name]),
        )
        for route_id, lvl_overlaps in overlap_by_route_level.items()
    }


def _prune_noop_splits(
    fine_geoms: Mapping[CanonicalEdge, LineString],
    prov: ProvenanceMap,
    split_positions: Mapping[CanonicalEdge, list[float]],
    coarse_geoms: Mapping[CanonicalEdge, LineString],
    allowed_by_fine_edge: Mapping[CanonicalEdge, Sequence[tuple[str, str]]],
    level_rank: Mapping[str, int],
) -> dict[CanonicalEdge, list[float]]:
    """Iteratively drop candidate split positions whose voted levels match on both sides."""
    pruned: dict[CanonicalEdge, list[float]] = {}
    for ce, splits in split_positions.items():
        cg = coarse_geoms[ce]
        cg_len = float(cg.length)
        fine_spans: list[tuple[CanonicalEdge, float, float, float]] = []
        for src in prov.fine_sources(ce):
            fg = fine_geoms.get(src.fine_edge)
            if fg is None or src.fine_edge not in allowed_by_fine_edge:
                continue
            proj_dists = [float(cg.project(Point(coord))) for coord in fg.coords]
            fine_spans.append(
                (src.fine_edge, min(proj_dists), max(proj_dists), src.overlap_m)
            )

        cur_splits = list(splits)
        while cur_splits:
            bounds = [0.0, *cur_splits, cg_len]
            n_pieces = len(bounds) - 1
            piece_overlaps: list[dict[str, dict[str, float]]] = [
                {} for _ in range(n_pieces)
            ]
            for fe, fe_lo, fe_hi, ov_m in fine_spans:
                route_lvls = allowed_by_fine_edge[fe]
                for piece_idx, piece_ov in _apportion_fine_edge_overlaps(
                    fe_lo, fe_hi, bounds, ov_m
                ):
                    bucket = piece_overlaps[piece_idx]
                    for route_id, lvl in route_lvls:
                        rmap = bucket.setdefault(route_id, {})
                        rmap[lvl] = rmap.get(lvl, 0.0) + piece_ov
            piece_levels = [
                _vote_dominant_levels(bucket, level_rank) for bucket in piece_overlaps
            ]
            keep = [
                s
                for idx, s in enumerate(cur_splits)
                if any(
                    piece_levels[idx][r] != piece_levels[idx + 1][r]
                    for r in piece_levels[idx].keys() & piece_levels[idx + 1].keys()
                )
            ]
            if len(keep) == len(cur_splits):
                break
            cur_splits = keep
        if cur_splits:
            pruned[ce] = cur_splits
    return pruned


def _split_band_topology(
    fine_geoms: Mapping[CanonicalEdge, LineString],
    band_bt: BandTopology,
    split_positions: Mapping[CanonicalEdge, list[float]],
    coarse_geoms: Mapping[CanonicalEdge, LineString],
) -> BandTopology:
    """Split coarse Corridors in a copy of *band_bt* and update paths and ``ProvenanceMap``."""
    prov = band_bt.provenance
    assert prov is not None

    new_graph = band_bt.graph.copy()
    new_paths = {sid: list(path) for sid, path in band_bt.paths.items()}
    next_node_id = (
        max((n for n in new_graph.nodes if isinstance(n, int)), default=0) + 1
    )

    edge_replacements: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    split_meta: dict[CanonicalEdge, tuple[list[int], list[float], LineString]] = {}

    for ce in sorted(split_positions):
        splits = split_positions[ce]
        cg = coarse_geoms[ce]
        u, v, k = ce
        split_nodes = [next_node_id + idx for idx in range(len(splits))]
        next_node_id += len(splits)
        for s_j, nid in zip(splits, split_nodes):
            pt = cg.interpolate(s_j)
            new_graph.add_node(nid, x=float(pt.x), y=float(pt.y), level_split=True)

        chain_nodes = [u, *split_nodes, v]
        bounds = [0.0, *splits, float(cg.length)]
        piece_geoms: list[LineString] = []
        valid_split = True
        for a, b in zip(bounds[:-1], bounds[1:]):
            piece = substring(cg, a, b)
            if not isinstance(piece, LineString) or len(piece.coords) < _MIN_COORDS:
                valid_split = False
                break
            piece_geoms.append(piece)
        if not valid_split:
            for nid in split_nodes:
                new_graph.remove_node(nid)
            continue

        n_pieces = len(piece_geoms)
        if new_graph.has_edge(u, v, key=k):
            attrs_uv = dict(new_graph[u][v][k])
            new_graph.remove_edge(u, v, key=k)
            for j, pg in enumerate(piece_geoms):
                new_graph.add_edge(
                    chain_nodes[j],
                    chain_nodes[j + 1],
                    key=0,
                    **{**attrs_uv, "geom": pg, "length": float(pg.length)},
                )
        if new_graph.has_edge(v, u, key=k):
            attrs_vu = dict(new_graph[v][u][k])
            new_graph.remove_edge(v, u, key=k)
            for j, pg in enumerate(piece_geoms):
                rev_pg = LineString(list(reversed(pg.coords)))
                new_graph.add_edge(
                    chain_nodes[j + 1],
                    chain_nodes[j],
                    key=0,
                    **{**attrs_vu, "geom": rev_pg, "length": float(rev_pg.length)},
                )

        edge_replacements[(u, v, k)] = [
            (chain_nodes[j], chain_nodes[j + 1], 0) for j in range(n_pieces)
        ]
        edge_replacements[(v, u, k)] = [
            (chain_nodes[j + 1], chain_nodes[j], 0) for j in range(n_pieces - 1, -1, -1)
        ]
        split_meta[ce] = (chain_nodes, bounds, cg)

    if not split_meta:
        return band_bt

    for sid, path in new_paths.items():
        updated: list[tuple[int, int, int]] = []
        changed = False
        for edge in path:
            repl = edge_replacements.get(edge)
            if repl is not None:
                updated.extend(repl)
                changed = True
            else:
                updated.append(edge)
        if changed:
            new_paths[sid] = updated

    new_fine_to_coarse: dict[CanonicalEdge, list[ProvenanceTarget]] = {}
    for fe, targets in prov.fine_to_coarse.items():
        new_targets: list[ProvenanceTarget] = []
        for target in targets:
            meta = split_meta.get(target.coarse_edge)
            if meta is None:
                new_targets.append(target)
                continue
            chain_nodes, bounds, cg = meta
            fg = fine_geoms.get(fe)
            if fg is None:
                new_targets.append(target)
                continue
            proj_dists = [float(cg.project(Point(coord))) for coord in fg.coords]
            for j, piece_ov in _apportion_fine_edge_overlaps(
                min(proj_dists), max(proj_dists), bounds, target.overlap_m
            ):
                n_a, n_b = chain_nodes[j], chain_nodes[j + 1]
                new_targets.append(
                    ProvenanceTarget(
                        coarse_edge=canonical_edge(n_a, n_b, 0),
                        orientation=directed_orientation(n_a, n_b) * target.orientation,
                        overlap_m=piece_ov,
                    )
                )
        if new_targets:
            new_fine_to_coarse[fe] = new_targets

    return BandTopology(
        band_name=band_bt.band_name,
        graph=new_graph,
        paths=new_paths,
        provenance=ProvenanceMap(new_fine_to_coarse),
    )


def carry_service_levels_to_band(
    fine_graph: nx.MultiDiGraph,
    result: ServiceLevelResult,
    band_bt: BandTopology,
    allowed_routes: Collection[str],
) -> tuple[BandTopology, dict[tuple[CanonicalEdge, str], str]]:
    """Carry finest-band Service Levels to *band_bt*, splitting Corridors where levels change.

    Returns ``(updated_band_topology, band_corridor_levels)`` without mutating *band_bt*.
    For the finest / unprojected band (``band_bt.provenance is None``), returns
    ``(band_bt, result.corridor_levels)`` unchanged.
    """
    if band_bt.provenance is None:
        return band_bt, result.corridor_levels

    allowed_set = {str(r) for r in allowed_routes}
    allowed_by_fine_edge: dict[CanonicalEdge, list[tuple[str, str]]] = {}
    for (fe, route_id), lvl in result.corridor_levels.items():
        r_key = str(route_id)
        if r_key in allowed_set:
            allowed_by_fine_edge.setdefault(fe, []).append((r_key, lvl))

    coarse_geoms = _canonical_graph_geoms(band_bt.graph)
    raw_splits = _collect_split_positions(
        fine_graph,
        result.corridor_levels,
        band_bt.provenance,
        coarse_geoms,
        allowed_set,
    )
    fine_geoms = _canonical_graph_geoms(fine_graph) if raw_splits else {}
    split_positions = (
        _prune_noop_splits(
            fine_geoms,
            band_bt.provenance,
            raw_splits,
            coarse_geoms,
            allowed_by_fine_edge,
            result.level_rank,
        )
        if raw_splits
        else {}
    )
    updated_bt = (
        _split_band_topology(fine_geoms, band_bt, split_positions, coarse_geoms)
        if split_positions
        else band_bt
    )
    new_prov = updated_bt.provenance
    assert new_prov is not None

    band_corridor_levels: dict[tuple[CanonicalEdge, str], str] = {}
    seen_ce: set[CanonicalEdge] = set()
    for u, v, k in updated_bt.graph.edges(keys=True):
        ce_band = canonical_edge(u, v, k)
        if ce_band in seen_ce:
            continue
        seen_ce.add(ce_band)
        overlap_by_route_level: dict[str, dict[str, float]] = {}
        for src in new_prov.fine_sources(ce_band):
            for route_id, lvl in allowed_by_fine_edge.get(src.fine_edge, ()):
                route_map = overlap_by_route_level.setdefault(route_id, {})
                route_map[lvl] = route_map.get(lvl, 0.0) + src.overlap_m
        for route_id, best_lvl in _vote_dominant_levels(
            overlap_by_route_level, result.level_rank
        ).items():
            band_corridor_levels[(ce_band, route_id)] = best_lvl

    return updated_bt, band_corridor_levels


def carry_one_way_corridors_to_band(
    result: ServiceLevelResult,
    band_bt: BandTopology,
    allowed_routes: Collection[str],
) -> frozenset[tuple[CanonicalEdge, str]]:
    """Return ``(canonical_edge, route_id)`` pairs that carry only one direction in *band_bt*.

    On the finest / unprojected band (``band_bt.provenance is None``), uses
    ``result.corridor_orientations`` directly (after stray-direction filtering).
    On coarser bands, projects each fine edge's orientation(s) through
    ``band_bt.provenance`` so folded Couplets merge back to two-way (full width)
    while unfolded one-way loops remain one-way (narrower).
    """
    allowed_set = {str(r) for r in allowed_routes}
    if band_bt.provenance is None:
        return frozenset(
            (ce, route_id)
            for (ce, route_id), oris in result.corridor_orientations.items()
            if str(route_id) in allowed_set and len(oris) == 1
        )

    orientations_by_fine_edge: dict[CanonicalEdge, list[tuple[str, frozenset[int]]]] = {}
    for (fe, route_id), oris in result.corridor_orientations.items():
        r_key = str(route_id)
        if r_key in allowed_set and oris:
            orientations_by_fine_edge.setdefault(fe, []).append((r_key, oris))

    one_way: set[tuple[CanonicalEdge, str]] = set()
    seen_ce: set[CanonicalEdge] = set()
    for u, v, k in band_bt.graph.edges(keys=True):
        ce_band = canonical_edge(u, v, k)
        if ce_band in seen_ce:
            continue
        seen_ce.add(ce_band)
        route_overlaps: dict[str, dict[int, float]] = {}
        for src in band_bt.provenance.fine_sources(ce_band):
            for route_id, oris in orientations_by_fine_edge.get(src.fine_edge, ()):
                overlaps = route_overlaps.setdefault(route_id, {})
                for ori in oris:
                    band_ori = ori * src.orientation
                    overlaps[band_ori] = overlaps.get(band_ori, 0.0) + src.overlap_m
        for route_id, overlaps in route_overlaps.items():
            lesser = min(overlaps.values()) if len(overlaps) > 1 else 0.0
            greater = max(overlaps.values())
            if len(overlaps) == 1 or lesser < _TWO_WAY_MIN_OVERLAP_SHARE * greater:
                one_way.add((ce_band, route_id))
    return frozenset(one_way)
