"""Stop Dots: compact stop markers placed on Limited Stop Express routes."""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from shapely.geometry import Point

from .config import LIMITED_STOP_EXPRESS_PATTERN
from .gtfs import get_route_stops, index_stop_route_order
from .stations import (
    CONNECTING_ROUTE_RADIUS_M,
    StationCatalog,
    normalize_station_name,
)
from .util import tangent_at_dist

# Maximum separation (metres) for merging opposite-direction stops sharing a route and normalized
# name into a single Stop Dot. Matches GTFS_CONNECTING_STOP_RADIUS_M / CONNECTING_ROUTE_RADIUS_M.
STOP_DOT_MERGE_RADIUS_M = CONNECTING_ROUTE_RADIUS_M
# Tighter maximum separation (metres) for pairing unmatched opposite-direction stops with
# different names on the same route (calibrated on GRT street band: merges all 20 genuine
# opposite-direction pairs at 22–148 m while leaving 159 m Courtland/Borden vs Ottawa/Courtland,
# 195 m Gateway Park/King vs King/Limerick, and 232 m Victoria/Rothsay vs Natchez separate).
STOP_DOT_OPPOSITE_DIR_MERGE_RADIUS_M = 150.0
# Maximum snap distance (metres) from a stop to its route's drawn geometry. Keeps legitimate
# spur/campus stops (e.g. GRT route 203 Conestoga College Cambridge Campus at 186 m) while
# dropping stops on un-drawn branches farther away than STOP_DOT_MERGE_RADIUS_M (250 m).
STOP_DOT_SNAP_DIST_M = STOP_DOT_MERGE_RADIUS_M
# Endpoint-matching tolerance (metres) for linking adjacent Route Stroke / Junction Curve pieces
# belonging to one route's continuous drawn line.
STOP_DOT_ENDPOINT_TOL_M = 1.0
# Minimum max(|dot(chord, tang_a)|, |dot(chord, tang_b)|) (~60 deg) between two snapped points
# so parallel Split Street / Couplet lines joined by a short cross-street do not merge while
# straight streets, curves, and 90-degree corners do.
STOP_DOT_SAME_LINE_CHORD_MIN_DOT = 0.5
# Below this separation (metres), two snapped points coincide on the same drawn line.
_CHORD_ZERO_EPS_M = 1e-3
# Strips trailing parenthetical qualifiers (e.g. '(East Side)', '(Temporary Stop)').
_TRAILING_PAREN_RE = re.compile(r"\s*\([^()]+\)\s*$")
# Direction-set size required to treat a stop as unambiguously single-direction on a route.
_SINGLE_DIRECTION_COUNT = 1
# Street-name token count for 'A / X' + 'A / Y' -> 'A / X - Y' merging.
_TWO_STREET_PARTS = 2


@dataclass(frozen=True)
class StopRecord:
    """A single GTFS stop projected to planar UTM with the routes serving it."""

    stop_id: str
    name: str
    x: float
    y: float
    routes: tuple[str, ...]
    directions_by_route: Mapping[str, frozenset[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class StopDot:
    """A planar Stop Dot centered on a Limited Stop Express route's drawn geometry."""

    point: Point
    route: str
    stop_name: str
    line_width: float
    stroke_color: str
    stroke_color_dark: str | None = None
    band: str = ""
    service_level: str | None = None
    stopping_pattern: str | None = None
    agency: str | None = None


def extract_stop_records(
    schedule,
    utm_proj,
    route_ids: Collection[str],
) -> list[StopRecord]:
    """Extract and UTM-project GTFS stops serving *route_ids*."""
    wanted = sorted({str(r) for r in route_ids})
    if not wanted or schedule is None:
        return []
    _, _, stop_route_dirs = index_stop_route_order(schedule, wanted)
    records: list[StopRecord] = []
    for stop in get_route_stops(schedule, wanted):
        sid = str(stop["stop_id"])
        routes = tuple(sorted(str(r) for r in stop["routes"]))
        sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
        dirs_by_route = {
            r: stop_route_dirs[(sid, r)]
            for r in routes
            if (sid, r) in stop_route_dirs and stop_route_dirs[(sid, r)]
        }
        records.append(
            StopRecord(
                stop_id=sid,
                name=str(stop["stop_name"]),
                x=float(sx),
                y=float(sy),
                routes=routes,
                directions_by_route=dirs_by_route,
            )
        )
    return records


def excluded_stop_ids_for_stations(
    drawn_stations: Sequence[object],
    station_catalog: StationCatalog | None,
    *,
    max_dist: float = STOP_DOT_MERGE_RADIUS_M,
) -> set[str]:
    """Return every GTFS ``stop_id`` counted as part of a drawn station marker in a band.

    Includes each drawn station's own ``stop_ids`` plus every stop matched by
    :meth:`StationCatalog.connecting_stop_ids_for` within *max_dist*, even if that stop lies
    outside the drawn Station Marker polygon. Stations absent from *drawn_stations* (for example,
    dropped by Station Thinning) do not exclude their stops.
    """
    excluded: set[str] = set()
    if not drawn_stations:
        return excluded

    records_by_stop_key: dict[frozenset[str], list[object]] = {}
    if station_catalog is not None:
        for rec in station_catalog.stations:
            key = frozenset(str(sid) for sid in rec.stop_ids)
            if key:
                records_by_stop_key.setdefault(key, []).append(rec)

    for marker in drawn_stations:
        marker_stop_ids = [str(sid) for sid in marker.stop_ids]
        excluded.update(marker_stop_ids)
        if station_catalog is None:
            continue
        marker_key = frozenset(marker_stop_ids)
        matched_records = records_by_stop_key.get(marker_key)
        if matched_records is None:
            matched_records = [
                rec
                for rec in station_catalog.stations
                if not marker_key.isdisjoint(str(sid) for sid in rec.stop_ids)
            ]
        for rec in matched_records:
            excluded.update(
                station_catalog.connecting_stop_ids_for(rec, max_dist=max_dist)
            )
    return excluded


@dataclass(frozen=True)
class _SnappedStop:
    """A StopRecord snapped onto its nearest drawn item for one route."""

    stop: StopRecord
    item_idx: int
    proj_s: float
    point: Point
    tangent: tuple[float, float]


def _build_route_line_graph(
    route_items: Sequence[object],
    endpoint_tol: float,
) -> tuple[list[tuple[int, int, float]], list[list[tuple[int, float]]]]:
    """Build an endpoint-adjacency graph over *route_items* using *endpoint_tol*."""
    endpoints: list[tuple[float, float]] = []
    item_ends: list[tuple[int, int, float]] = []
    tol = max(0.0, float(endpoint_tol))

    def _node_for(x: float, y: float) -> int:
        for nid, (nx, ny) in enumerate(endpoints):
            if math.hypot(x - nx, y - ny) <= tol:
                return nid
        nid = len(endpoints)
        endpoints.append((x, y))
        return nid

    for item in route_items:
        geom = item.geometry
        coords = geom.coords
        n_start = _node_for(float(coords[0][0]), float(coords[0][1]))
        n_end = _node_for(float(coords[-1][0]), float(coords[-1][1]))
        item_ends.append((n_start, n_end, float(geom.length)))

    adj: list[list[tuple[int, float]]] = [[] for _ in endpoints]
    for n_start, n_end, length in item_ends:
        if n_start != n_end:
            adj[n_start].append((n_end, length))
            adj[n_end].append((n_start, length))
    return item_ends, adj


def _within_along_line_distance(
    a: _SnappedStop,
    b: _SnappedStop,
    item_ends: Sequence[tuple[int, int, float]],
    adj: Sequence[Sequence[tuple[int, float]]],
    max_dist: float,
) -> bool:
    """Return True if *a* and *b* are connected along *adj* within *max_dist* metres."""
    if a.item_idx == b.item_idx:
        return abs(a.proj_s - b.proj_s) <= max_dist

    sa, ea, len_a = item_ends[a.item_idx]
    sb, eb, len_b = item_ends[b.item_idx]
    targets = {sb: b.proj_s, eb: max(0.0, len_b - b.proj_s)}
    if sb == eb:
        targets = {sb: min(b.proj_s, max(0.0, len_b - b.proj_s))}

    best: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    for node, d0 in ((sa, a.proj_s), (ea, max(0.0, len_a - a.proj_s))):
        if d0 > max_dist:
            continue
        if node in targets and d0 + targets[node] <= max_dist:
            return True
        if d0 < best.get(node, math.inf):
            best[node] = d0
            heapq.heappush(heap, (d0, node))

    while heap:
        d, u = heapq.heappop(heap)
        if d > best.get(u, math.inf) or d > max_dist:
            continue
        if u in targets and d + targets[u] <= max_dist:
            return True
        for v, w in adj[u]:
            nd = d + w
            if nd <= max_dist and nd < best.get(v, math.inf):
                best[v] = nd
                heapq.heappush(heap, (nd, v))
    return False


def _on_same_drawn_line(
    a: _SnappedStop,
    b: _SnappedStop,
    item_ends: Sequence[tuple[int, int, float]],
    adj: Sequence[Sequence[tuple[int, float]]],
    merge_radius_m: float,
) -> bool:
    """Return True when two snapped stops fall on the same drawn line within *merge_radius_m*."""
    if math.hypot(a.stop.x - b.stop.x, a.stop.y - b.stop.y) > merge_radius_m:
        return False
    if not _within_along_line_distance(a, b, item_ends, adj, merge_radius_m):
        return False
    dx = b.point.x - a.point.x
    dy = b.point.y - a.point.y
    chord_len = math.hypot(dx, dy)
    if chord_len <= _CHORD_ZERO_EPS_M:
        return True
    ux = dx / chord_len
    uy = dy / chord_len
    dot_a = abs(ux * a.tangent[0] + uy * a.tangent[1])
    dot_b = abs(ux * b.tangent[0] + uy * b.tangent[1])
    return max(dot_a, dot_b) >= STOP_DOT_SAME_LINE_CHORD_MIN_DOT


def _cluster_snapped_stops(
    snapped: Sequence[_SnappedStop],
    item_ends: Sequence[tuple[int, int, float]],
    adj: Sequence[Sequence[tuple[int, float]]],
    merge_radius_m: float,
) -> list[list[_SnappedStop]]:
    """Cluster snapped stops deterministically only when they share one drawn line."""
    ordered = sorted(snapped, key=lambda s: s.stop.stop_id)
    clusters: list[list[_SnappedStop]] = []
    centroids: list[tuple[float, float]] = []
    for cand in ordered:
        assigned_idx: int | None = None
        best_dist = math.inf
        for idx, cluster in enumerate(clusters):
            cx, cy = centroids[idx]
            dist = math.hypot(cand.stop.x - cx, cand.stop.y - cy)
            if dist <= merge_radius_m and dist < best_dist and all(
                _on_same_drawn_line(cand, member, item_ends, adj, merge_radius_m)
                for member in cluster
            ):
                best_dist = dist
                assigned_idx = idx
        if assigned_idx is None:
            clusters.append([cand])
            centroids.append((cand.stop.x, cand.stop.y))
        else:
            cluster = clusters[assigned_idx]
            cluster.append(cand)
            count = len(cluster)
            centroids[assigned_idx] = (
                sum(m.stop.x for m in cluster) / count,
                sum(m.stop.y for m in cluster) / count,
            )
    return clusters


def format_merged_stop_name(
    names_with_order: Sequence[tuple[int | None, str]],
) -> str:
    """Format a deterministic display name for merged Stop Dot names.

    Entries are sorted by ``(direction_id is None, direction_id, name.lower())`` and
    deduplicated case-insensitively. For two distinct names:
    - Trailing parenthetical qualifiers matching the same base name collapse to the base name.
    - Reversed ``A / B`` and ``B / A`` names collapse to the primary ``A / B`` form.
    - Two-part intersection names sharing exactly one street format as ``Shared / A - B``.
    - Otherwise falls back to ``" - ".join(unique_names)``.
    """
    ordered = sorted(
        ((order, name.strip()) for order, name in names_with_order if name and name.strip()),
        key=lambda pair: (0 if pair[0] is not None else 1, pair[0] if pair[0] is not None else 0, pair[1].lower()),
    )
    unique_names: list[str] = []
    seen: set[str] = set()
    for _, name in ordered:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            unique_names.append(name)

    if not unique_names:
        return ""
    if len(unique_names) == 1:
        return unique_names[0]

    if len(unique_names) == _TWO_STREET_PARTS:
        name_a, name_b = unique_names
        base_a = _TRAILING_PAREN_RE.sub("", name_a).strip()
        base_b = _TRAILING_PAREN_RE.sub("", name_b).strip()
        if base_a and base_a.lower() == base_b.lower():
            return min((base_a, base_b), key=len)

        parts_a = [p.strip() for p in name_a.split("/") if p.strip()]
        parts_b = [p.strip() for p in name_b.split("/") if p.strip()]
        if (
            len(parts_a) == len(parts_b)
            and len(parts_a) >= _TWO_STREET_PARTS
            and {p.lower() for p in parts_a} == {p.lower() for p in parts_b}
        ):
            return name_a
        if len(parts_a) == _TWO_STREET_PARTS and len(parts_b) == _TWO_STREET_PARTS:
            common = {p.lower() for p in parts_a} & {p.lower() for p in parts_b}
            if len(common) == 1:
                shared_key = next(iter(common))
                shared = next(p for p in parts_a if p.lower() == shared_key)
                other_a = next(p for p in parts_a if p.lower() != shared_key)
                other_b = next(p for p in parts_b if p.lower() != shared_key)
                return f"{shared} / {other_a} - {other_b}"

    return " - ".join(unique_names)


def _merge_unmatched_opposite_dir_clusters(
    route: str,
    clusters: list[tuple[str, list[_SnappedStop]]],
    item_ends: Sequence[tuple[int, int, float]],
    adj: Sequence[Sequence[tuple[int, float]]],
    opposite_dir_merge_radius_m: float,
) -> list[tuple[str, list[_SnappedStop]]]:
    """Pair unmatched single-direction Stage-1 clusters on *route* by mutual nearest neighbor."""
    eligible: list[tuple[int, int, _SnappedStop]] = []
    for idx, (_, members) in enumerate(clusters):
        if len(members) != 1:
            continue
        snapped = members[0]
        dirs = snapped.stop.directions_by_route.get(route, frozenset())
        if len(dirs) != _SINGLE_DIRECTION_COUNT:
            continue
        eligible.append((idx, next(iter(dirs)), snapped))

    if len(eligible) < _TWO_STREET_PARTS:
        return clusters

    best_partner: dict[int, int] = {}
    for pos_i, (idx_i, dir_i, snap_i) in enumerate(eligible):
        best_key: tuple[float, str] | None = None
        best_idx: int | None = None
        for pos_j, (idx_j, dir_j, snap_j) in enumerate(eligible):
            if pos_i == pos_j or dir_i == dir_j:
                continue
            raw_dist = math.hypot(
                snap_i.stop.x - snap_j.stop.x,
                snap_i.stop.y - snap_j.stop.y,
            )
            if raw_dist > opposite_dir_merge_radius_m:
                continue
            if not _on_same_drawn_line(snap_i, snap_j, item_ends, adj, opposite_dir_merge_radius_m):
                continue
            key = (raw_dist, snap_j.stop.stop_id)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx_j
        if best_idx is not None:
            best_partner[idx_i] = best_idx

    merged_out: list[tuple[str, list[_SnappedStop]]] = []
    consumed: set[int] = set()
    dir_by_idx = {idx: d for idx, d, _ in eligible}
    for idx_i in range(len(clusters)):
        if idx_i in consumed:
            continue
        partner_j = best_partner.get(idx_i)
        if (
            partner_j is not None
            and partner_j not in consumed
            and best_partner.get(partner_j) == idx_i
        ):
            name_i, members_i = clusters[idx_i]
            name_j, members_j = clusters[partner_j]
            merged_name = format_merged_stop_name(
                [
                    (dir_by_idx[idx_i], name_i),
                    (dir_by_idx[partner_j], name_j),
                ]
            )
            merged_out.append((merged_name, [*members_i, *members_j]))
            consumed.add(idx_i)
            consumed.add(partner_j)
        else:
            merged_out.append(clusters[idx_i])
            consumed.add(idx_i)
    return merged_out


def build_stop_dots(
    line_items: Sequence[object],
    drawn_stations: Sequence[object],
    station_catalog: StationCatalog | None,
    stops: Sequence[StopRecord],
    route_stopping_patterns: Mapping[str, str] | None,
    *,
    band_name: str = "",
    directional_suffix_pattern: str | re.Pattern[str] | None = None,
    merge_radius_m: float = STOP_DOT_MERGE_RADIUS_M,
    opposite_dir_merge_radius_m: float = STOP_DOT_OPPOSITE_DIR_MERGE_RADIUS_M,
    max_snap_dist: float | None = STOP_DOT_SNAP_DIST_M,
    endpoint_tol: float = STOP_DOT_ENDPOINT_TOL_M,
) -> list[StopDot]:
    """Build Stop Dots for drawn Limited Stop Express routes from *stops* and *line_items*.

    Each non-excluded stop is snapped first to its own route's nearest drawn geometry (taking
    that line's ``stroke_width``, ``stroke_color``, and ``stroke_color_dark`` at the snapped
    point). Opposite-direction stops serving the same route with the same
    :func:`normalize_station_name` merge into one Stop Dot only when they lie within
    *merge_radius_m* on the same continuous drawn line. Remaining unmatched single-direction
    stops with different names pair 1-to-1 by mutual nearest neighbor within
    *opposite_dir_merge_radius_m* on the same drawn line when their GTFS ``direction_id``s differ.
    """
    if not stops or not route_stopping_patterns or not line_items:
        return []

    items_by_route: dict[str, list[object]] = {}
    for item in line_items:
        route = str(item.route)
        if route_stopping_patterns.get(route) != LIMITED_STOP_EXPRESS_PATTERN:
            continue
        geom = item.geometry
        if geom is None or geom.is_empty:
            continue
        items_by_route.setdefault(route, []).append(item)
    if not items_by_route:
        return []

    route_graphs = {
        route: _build_route_line_graph(route_items, endpoint_tol)
        for route, route_items in items_by_route.items()
    }

    excluded_ids = excluded_stop_ids_for_stations(
        drawn_stations,
        station_catalog,
        max_dist=merge_radius_m,
    )

    stops_by_route_name: dict[tuple[str, str], tuple[str, list[StopRecord]]] = {}
    for stop in stops:
        if stop.stop_id in excluded_ids:
            continue
        norm_name = normalize_station_name(stop.name, directional_suffix_pattern)
        norm_key = norm_name.strip().lower()
        for route in stop.routes:
            if route not in items_by_route:
                continue
            bucket_key = (route, norm_key)
            if bucket_key not in stops_by_route_name:
                stops_by_route_name[bucket_key] = (norm_name, [stop])
            else:
                stops_by_route_name[bucket_key][1].append(stop)

    clusters_by_route: dict[str, list[tuple[str, list[_SnappedStop]]]] = {}
    for (route, _), (display_name, bucket_stops) in sorted(stops_by_route_name.items()):
        route_items = items_by_route[route]
        item_ends, adj = route_graphs[route]

        snapped_stops: list[_SnappedStop] = []
        for stop in bucket_stops:
            stop_pt = Point(stop.x, stop.y)
            best_idx = -1
            best_dist = math.inf
            for item_idx, item in enumerate(route_items):
                dist = float(item.geometry.distance(stop_pt))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = item_idx
            if best_idx < 0:
                continue
            if max_snap_dist is not None and best_dist > max_snap_dist:
                continue
            geom = route_items[best_idx].geometry
            proj_s = float(geom.project(stop_pt))
            snap_pt = geom.interpolate(proj_s)
            tang = tangent_at_dist(geom, proj_s)
            snapped_stops.append(
                _SnappedStop(
                    stop=stop,
                    item_idx=best_idx,
                    proj_s=proj_s,
                    point=Point(float(snap_pt.x), float(snap_pt.y)),
                    tangent=(float(tang[0]), float(tang[1])),
                )
            )

        if not snapped_stops:
            continue

        for cluster in _cluster_snapped_stops(snapped_stops, item_ends, adj, merge_radius_m):
            clusters_by_route.setdefault(route, []).append((display_name, cluster))

    dots: list[StopDot] = []
    for route in sorted(clusters_by_route):
        route_items = items_by_route[route]
        item_ends, adj = route_graphs[route]
        merged_clusters = _merge_unmatched_opposite_dir_clusters(
            route,
            clusters_by_route[route],
            item_ends,
            adj,
            opposite_dir_merge_radius_m,
        )
        for display_name, cluster in merged_clusters:
            cx = sum(m.stop.x for m in cluster) / len(cluster)
            cy = sum(m.stop.y for m in cluster) / len(cluster)
            query_pt = Point(cx, cy)

            cluster_item_indices = sorted({m.item_idx for m in cluster})
            best_item = None
            best_dist = math.inf
            for item_idx in cluster_item_indices:
                item = route_items[item_idx]
                dist = float(item.geometry.distance(query_pt))
                if dist < best_dist:
                    best_dist = dist
                    best_item = item
            if best_item is None:
                continue

            geom = best_item.geometry
            snapped = geom.interpolate(geom.project(query_pt))
            dots.append(
                StopDot(
                    point=Point(float(snapped.x), float(snapped.y)),
                    route=route,
                    stop_name=display_name,
                    line_width=float(best_item.stroke_width),
                    stroke_color=str(best_item.stroke_color),
                    stroke_color_dark=best_item.stroke_color_dark,
                    band=band_name,
                    service_level=best_item.service_level,
                    stopping_pattern=best_item.stopping_pattern,
                    agency=best_item.agency,
                )
            )

    dots.sort(
        key=lambda d: (
            d.route,
            d.stop_name.lower(),
            round(d.point.x, 1),
            round(d.point.y, 1),
        )
    )
    return dots
