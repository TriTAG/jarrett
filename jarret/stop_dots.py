"""Stop Dots: compact stop markers placed on Limited Stop Express routes."""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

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
# Maximum distance (metres) from the midpoint of two cross-route candidate dots to a drawn
# intersection or head-to-head handoff point for collapsing them into one crossing Stop Dot
# (GRT crossings and handoffs are 11.0–26.7 m from the midpoint).
STOP_DOT_CROSSING_MAX_DIST_M = 100.0
# Maximum edge-to-edge gap (Reference Zoom px) between two adjacent parallel routes' strokes for
# an adjacent-only mini-pill (covers default 1.0 px corridor spacing plus curve/offset tolerance;
# GRT 203/206 edge gap is 1.0 px / center-to-center 4.5 px = 7.8 m).
STOP_DOT_PARALLEL_MAX_GAP_PX = 2.5
# Center-to-center cap (metres) for adjacent parallel mini-pills when pixel_size is omitted.
STOP_DOT_PARALLEL_FALLBACK_MAX_DIST_M = 15.0
# Minimum |dot(tang_a, tang_b)| (~32 deg) for two routes to count as parallel at a shared stop.
STOP_DOT_PARALLEL_MIN_TANGENT_DOT = 0.85
# Maximum max(|dot(chord, tang_a)|, |dot(chord, tang_b)|) (~60 deg off tangent) so a mini-pill
# connector runs across a corridor rather than along it.
STOP_DOT_PARALLEL_MAX_CHORD_DOT = 0.5
# Rounding precision (decimals) for deterministic tie-breaking among equidistant intersections.
_INTERSECTION_TIE_DECIMALS = 3
# Factor for computing midpoints and combined stroke half-widths.
_HALF_FACTOR = 0.5
# Small bounding-box overlap epsilon (metres) when prefiltering line intersections.
_BOUNDS_OVERLAP_EPS_M = 1e-6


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
    routes: tuple[str, ...] = ()
    pill_line: LineString | None = None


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


@dataclass(frozen=True)
class _RouteStopCandidate:
    """A post-Stage-2 per-route Stop Dot candidate eligible for cross-route merging."""

    route: str
    stop_ids: frozenset[str]
    stop_name: str
    street_parts: frozenset[str]
    raw_x: float
    raw_y: float
    point: Point
    tangent: tuple[float, float]
    item: object
    item_idx: int


def _natural_route_key(route: str) -> tuple[int, int, str]:
    if route.isdigit():
        return (0, int(route), route)
    return (1, 0, route)


def _primary_candidate(members: Sequence[_RouteStopCandidate]) -> _RouteStopCandidate:
    return min(
        members,
        key=lambda m: (
            -float(getattr(m.item, "sort_key", 0.0)),
            -float(m.item.stroke_width),
            _natural_route_key(m.route),
        ),
    )


def _street_parts_for_name(name: str) -> frozenset[str]:
    base = _TRAILING_PAREN_RE.sub("", name).strip()
    parts = [p.strip().lower() for p in base.split("/") if p.strip()]
    if len(parts) >= _TWO_STREET_PARTS:
        return frozenset(parts)
    return frozenset()


def _bounds_overlap(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
    eps: float = _BOUNDS_OVERLAP_EPS_M,
) -> bool:
    return not (
        b1[2] + eps < b2[0]
        or b2[2] + eps < b1[0]
        or b1[3] + eps < b2[1]
        or b2[3] + eps < b1[1]
    )


def _logically_same_cross_route_stop(
    a: _RouteStopCandidate,
    b: _RouteStopCandidate,
    merge_radius_m: float,
) -> bool:
    if a.route == b.route:
        return False
    if a.stop_ids & b.stop_ids:
        return True
    raw_dist = math.hypot(a.raw_x - b.raw_x, a.raw_y - b.raw_y)
    if raw_dist > merge_radius_m:
        return False
    if len(a.street_parts) >= _TWO_STREET_PARTS and a.street_parts == b.street_parts:
        return True
    return a.stop_name.strip().lower() == b.stop_name.strip().lower()


def _extract_intersection_points(geom, ref_pt: Point) -> list[Point]:
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Point":
        return [geom]
    if gtype == "MultiPoint":
        return list(geom.geoms)
    if gtype in ("LineString", "LinearRing", "MultiLineString"):
        pt = nearest_points(geom, ref_pt)[0]
        return [pt]
    if hasattr(geom, "geoms"):
        pts: list[Point] = []
        for sub in geom.geoms:
            pts.extend(_extract_intersection_points(sub, ref_pt))
        return pts
    return []


def _nearest_route_intersection(
    route_a: str,
    route_b: str,
    ref_pt: Point,
    bounded_items_by_route: Mapping[str, Sequence[tuple[object, tuple[float, float, float, float]]]],
    max_dist: float,
) -> tuple[float, Point] | None:
    search_bounds = (
        ref_pt.x - max_dist,
        ref_pt.y - max_dist,
        ref_pt.x + max_dist,
        ref_pt.y + max_dist,
    )
    cand_a = [
        (geom, bnds)
        for geom, bnds in bounded_items_by_route.get(route_a, ())
        if _bounds_overlap(bnds, search_bounds)
    ]
    if not cand_a:
        return None
    cand_b = [
        (geom, bnds)
        for geom, bnds in bounded_items_by_route.get(route_b, ())
        if _bounds_overlap(bnds, search_bounds)
    ]
    if not cand_b:
        return None

    best_key: tuple[float, float, float] | None = None
    best_pt: Point | None = None
    for geom_a, bnds_a in cand_a:
        for geom_b, bnds_b in cand_b:
            if not _bounds_overlap(bnds_a, bnds_b):
                continue
            if not geom_a.intersects(geom_b):
                continue
            for pt in _extract_intersection_points(geom_a.intersection(geom_b), ref_pt):
                dist = math.hypot(pt.x - ref_pt.x, pt.y - ref_pt.y)
                if dist > max_dist:
                    continue
                key = (
                    dist,
                    round(float(pt.x), _INTERSECTION_TIE_DECIMALS),
                    round(float(pt.y), _INTERSECTION_TIE_DECIMALS),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_pt = Point(float(pt.x), float(pt.y))
    if best_pt is None or best_key is None:
        return None
    return (best_key[0], best_pt)


def _intervening_routes(
    seg: LineString,
    allowed_routes: Collection[str],
    all_bounded_items: Sequence[tuple[str, object, tuple[float, float, float, float]]],
) -> frozenset[str]:
    seg_bounds = seg.bounds
    return frozenset(
        route
        for route, geom, bnds in all_bounded_items
        if route not in allowed_routes
        and _bounds_overlap(seg_bounds, bnds)
        and geom.intersects(seg)
    )


def _dot_from_members(
    members: Sequence[_RouteStopCandidate],
    point: Point,
    *,
    band_name: str,
    pill_line: LineString | None = None,
) -> StopDot:
    primary = _primary_candidate(members)
    routes = tuple(sorted({m.route for m in members}, key=_natural_route_key))
    if len(members) == 1:
        stop_name = primary.stop_name
    else:
        stop_name = format_merged_stop_name(
            [(0 if m is primary else 1, m.stop_name) for m in members]
        )
    return StopDot(
        point=point,
        route=primary.route,
        stop_name=stop_name,
        line_width=float(primary.item.stroke_width),
        stroke_color=str(primary.item.stroke_color),
        stroke_color_dark=primary.item.stroke_color_dark,
        band=band_name,
        service_level=primary.item.service_level,
        stopping_pattern=primary.item.stopping_pattern,
        agency=primary.item.agency,
        routes=routes,
        pill_line=pill_line,
    )


def _crossing_dots(
    indices: Sequence[int],
    candidates: Sequence[_RouteStopCandidate],
    crossing_edges: Sequence[tuple[int, int, Point]],
    bounded_items_by_route: Mapping[str, Sequence[tuple[object, tuple[float, float, float, float]]]],
    *,
    band_name: str,
) -> list[StopDot]:
    """Place dots for one crossing group so that each dot sits on every route it lists.

    Routes that cross pairwise in different places have no shared point, so the crossing that
    lies on the most routes takes those, and the rest are placed again among themselves.
    """

    def _on_route(idx: int, pt: Point) -> bool:
        return any(
            geom.distance(pt) <= STOP_DOT_ENDPOINT_TOL_M
            for geom, _ in bounded_items_by_route[candidates[idx].route]
        )

    dots: list[StopDot] = []
    remaining = sorted(indices)
    while remaining:
        points = [pt for i, j, pt in crossing_edges if i in remaining and j in remaining]
        if not points:
            break
        cx = sum(candidates[i].point.x for i in remaining) / len(remaining)
        cy = sum(candidates[i].point.y for i in remaining) / len(remaining)
        chosen_pt = min(
            points,
            key=lambda p: (
                -sum(_on_route(i, p) for i in remaining),
                math.hypot(p.x - cx, p.y - cy),
                round(p.x, _INTERSECTION_TIE_DECIMALS),
                round(p.y, _INTERSECTION_TIE_DECIMALS),
            ),
        )
        served = [i for i in remaining if _on_route(i, chosen_pt)]
        members = [candidates[i] for i in served]
        dots.append(_dot_from_members(members, chosen_pt, band_name=band_name))
        remaining = [i for i in remaining if i not in served]
    dots.extend(
        _dot_from_members([candidates[i]], candidates[i].point, band_name=band_name)
        for i in remaining
    )
    return dots


def _merge_cross_route_candidates(
    candidates: Sequence[_RouteStopCandidate],
    bounded_items_by_route: Mapping[str, Sequence[tuple[object, tuple[float, float, float, float]]]],
    all_bounded_items: Sequence[tuple[str, object, tuple[float, float, float, float]]],
    *,
    band_name: str,
    merge_radius_m: float,
    crossing_max_dist_m: float,
    pixel_size: float | None,
) -> list[StopDot]:
    n = len(candidates)
    if n == 0:
        return []

    # Pairs that 3A finds side by side with other routes between them, and which routes those
    # are. They share a dot only if every route between them shares it too, even where their
    # lines cross further on.
    separated_pairs: dict[tuple[int, int], frozenset[str]] = {}

    def _make_union_find(indices: Sequence[int]):
        parent = {i: i for i in indices}
        comp_routes = {i: {candidates[i].route} for i in indices}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> bool:
            ra, rb = _find(a), _find(b)
            if ra == rb:
                return False
            if not comp_routes[ra].isdisjoint(comp_routes[rb]):
                return False
            joined = comp_routes[ra] | comp_routes[rb]
            if any(
                {_find(x), _find(y)} == {ra, rb} and not between <= joined
                for (x, y), between in separated_pairs.items()
            ):
                return False
            if ra < rb:
                parent[rb] = ra
                comp_routes[ra].update(comp_routes[rb])
            else:
                parent[ra] = rb
                comp_routes[rb].update(comp_routes[ra])
            return True

        return _find, _union

    dots: list[StopDot] = []
    remaining_indices: list[int] = []

    # Pass 3A: Adjacent-only parallel merges (mini-pill LineString spanning extreme strokes).
    # Run before crossing matching so a parallel stop on a straight corridor near a junction
    # (e.g. GRT 203/206 King / Limerick, 50 m from a lane-swap corner) stays a mini-pill on its
    # corridor rather than snapping onto the nearby crossing.
    all_indices = list(range(n))
    parallel_pairs: list[tuple[float, int, int]] = []
    for pos_a in range(len(all_indices)):
        idx_a = all_indices[pos_a]
        cand_a = candidates[idx_a]
        for pos_b in range(pos_a + 1, len(all_indices)):
            idx_b = all_indices[pos_b]
            cand_b = candidates[idx_b]
            if not _logically_same_cross_route_stop(cand_a, cand_b, merge_radius_m):
                continue
            tang_dot = abs(
                cand_a.tangent[0] * cand_b.tangent[0]
                + cand_a.tangent[1] * cand_b.tangent[1]
            )
            if tang_dot < STOP_DOT_PARALLEL_MIN_TANGENT_DOT:
                continue
            q = Point(
                (cand_a.raw_x + cand_b.raw_x) * _HALF_FACTOR,
                (cand_a.raw_y + cand_b.raw_y) * _HALF_FACTOR,
            )
            geom_a = cand_a.item.geometry
            geom_b = cand_b.item.geometry
            pa = geom_a.interpolate(geom_a.project(q))
            pb = geom_b.interpolate(geom_b.project(q))
            dx = float(pb.x - pa.x)
            dy = float(pb.y - pa.y)
            sep = math.hypot(dx, dy)
            if pixel_size is not None:
                max_adj_sep = (
                    (float(cand_a.item.stroke_width) + float(cand_b.item.stroke_width))
                    * _HALF_FACTOR
                    + STOP_DOT_PARALLEL_MAX_GAP_PX
                ) * float(pixel_size)
            else:
                max_adj_sep = STOP_DOT_PARALLEL_FALLBACK_MAX_DIST_M
            if sep > _CHORD_ZERO_EPS_M:
                ux, uy = dx / sep, dy / sep
                dot_a = abs(ux * cand_a.tangent[0] + uy * cand_a.tangent[1])
                dot_b = abs(ux * cand_b.tangent[0] + uy * cand_b.tangent[1])
                if max(dot_a, dot_b) > STOP_DOT_PARALLEL_MAX_CHORD_DOT:
                    continue
                seg = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
                # Checked at any separation, so that 3B also sees pairs too far apart for a pill.
                between = _intervening_routes(seg, {cand_a.route, cand_b.route}, all_bounded_items)
                if between:
                    separated_pairs[(idx_a, idx_b)] = between
                    continue
            if sep > max_adj_sep:
                continue
            parallel_pairs.append((sep, idx_a, idx_b))

    parallel_pairs.sort()
    find_p, union_p = _make_union_find(all_indices)
    for _, idx_a, idx_b in parallel_pairs:
        union_p(idx_a, idx_b)

    par_comps: dict[int, list[int]] = {}
    for idx in all_indices:
        par_comps.setdefault(find_p(idx), []).append(idx)

    for root in sorted(par_comps):
        idxs = par_comps[root]
        if len(idxs) == 1:
            remaining_indices.append(idxs[0])
            continue
        members = [candidates[i] for i in idxs]
        primary = _primary_candidate(members)
        q = Point(
            sum(m.raw_x for m in members) / len(members),
            sum(m.raw_y for m in members) / len(members),
        )
        snapped_pts = [
            Point(
                float(m.item.geometry.interpolate(m.item.geometry.project(q)).x),
                float(m.item.geometry.interpolate(m.item.geometry.project(q)).y),
            )
            for m in members
        ]
        nx, ny = -primary.tangent[1], primary.tangent[0]
        p_min = min(snapped_pts, key=lambda p: p.x * nx + p.y * ny)
        p_max = max(snapped_pts, key=lambda p: p.x * nx + p.y * ny)
        span_len = math.hypot(p_max.x - p_min.x, p_max.y - p_min.y)
        if span_len <= _CHORD_ZERO_EPS_M:
            dots.append(_dot_from_members(members, p_min, band_name=band_name, pill_line=None))
            continue
        pill = LineString([(p_min.x, p_min.y), (p_max.x, p_max.y)])
        route_set = {m.route for m in members}
        if _intervening_routes(pill, route_set, all_bounded_items):
            remaining_indices.extend(idxs)
            continue
        mid = Point(
            (p_min.x + p_max.x) * _HALF_FACTOR,
            (p_min.y + p_max.y) * _HALF_FACTOR,
        )
        dots.append(_dot_from_members(members, mid, band_name=band_name, pill_line=pill))

    # Pass 3B: Crossing / head-to-head handoff merges (single Point dot at intersection).
    crossing_edges: dict[tuple[int, int], Point] = {}
    best_per_route: dict[tuple[int, str], tuple[float, int, Point]] = {}
    for pos_i in range(len(remaining_indices)):
        i = remaining_indices[pos_i]
        cand_i = candidates[i]
        for pos_j in range(len(remaining_indices)):
            if pos_i == pos_j:
                continue
            j = remaining_indices[pos_j]
            cand_j = candidates[j]
            if not _logically_same_cross_route_stop(cand_i, cand_j, merge_radius_m):
                continue
            mid = Point(
                (cand_i.point.x + cand_j.point.x) * _HALF_FACTOR,
                (cand_i.point.y + cand_j.point.y) * _HALF_FACTOR,
            )
            hit = _nearest_route_intersection(
                cand_i.route,
                cand_j.route,
                mid,
                bounded_items_by_route,
                crossing_max_dist_m,
            )
            if hit is None:
                continue
            dist, pt = hit
            key = (i, cand_j.route)
            prev = best_per_route.get(key)
            if prev is None or (dist, cand_j.stop_name, j) < (
                prev[0],
                candidates[prev[1]].stop_name,
                prev[1],
            ):
                best_per_route[key] = (dist, j, pt)

    for (i, _), (_, j, pt) in sorted(best_per_route.items()):
        pair = (min(i, j), max(i, j))
        crossing_edges.setdefault(pair, pt)

    find_x, union_x = _make_union_find(remaining_indices)
    used_crossing_edges: list[tuple[int, int, Point]] = []
    for (i, j), pt in sorted(
        crossing_edges.items(),
        key=lambda kv: (
            math.hypot(
                kv[1].x - (candidates[kv[0][0]].point.x + candidates[kv[0][1]].point.x) * _HALF_FACTOR,
                kv[1].y - (candidates[kv[0][0]].point.y + candidates[kv[0][1]].point.y) * _HALF_FACTOR,
            ),
            kv[0][0],
            kv[0][1],
        ),
    ):
        if union_x(i, j):
            used_crossing_edges.append((i, j, pt))

    cross_comps: dict[int, list[int]] = {}
    for i in remaining_indices:
        cross_comps.setdefault(find_x(i), []).append(i)

    for root in sorted(cross_comps):
        idxs = cross_comps[root]
        if len(idxs) == 1:
            m = candidates[idxs[0]]
            dots.append(_dot_from_members([m], m.point, band_name=band_name, pill_line=None))
            continue
        dots.extend(
            _crossing_dots(
                idxs,
                candidates,
                used_crossing_edges,
                bounded_items_by_route,
                band_name=band_name,
            )
        )

    return dots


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
    crossing_max_dist_m: float = STOP_DOT_CROSSING_MAX_DIST_M,
    pixel_size: float | None = None,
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

    Cross-route shared stops or reversed-name transfer intersections collapse to one ``Point``
    Stop Dot at their drawn intersection/handoff point within *crossing_max_dist_m*; adjacent
    parallel express stops with zero intervening routes collapse to a mini-pill ``LineString``
    Stop Dot spanning the extreme strokes.
    """
    if not stops or not route_stopping_patterns or not line_items:
        return []

    items_by_route: dict[str, list[object]] = {}
    all_bounded_items: list[tuple[str, object, tuple[float, float, float, float]]] = []
    bounded_items_by_route: dict[str, list[tuple[object, tuple[float, float, float, float]]]] = {}
    for item in line_items:
        geom = item.geometry
        if geom is None or geom.is_empty:
            continue
        route = str(item.route)
        bnds = geom.bounds
        all_bounded_items.append((route, geom, bnds))
        if route_stopping_patterns.get(route) != LIMITED_STOP_EXPRESS_PATTERN:
            continue
        items_by_route.setdefault(route, []).append(item)
        bounded_items_by_route.setdefault(route, []).append((geom, bnds))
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

    candidates: list[_RouteStopCandidate] = []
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
            best_item_idx = -1
            best_dist = math.inf
            for item_idx in cluster_item_indices:
                item = route_items[item_idx]
                dist = float(item.geometry.distance(query_pt))
                if dist < best_dist:
                    best_dist = dist
                    best_item = item
                    best_item_idx = item_idx
            if best_item is None:
                continue

            geom = best_item.geometry
            proj_s = float(geom.project(query_pt))
            snapped = geom.interpolate(proj_s)
            tang = tangent_at_dist(geom, proj_s)
            candidates.append(
                _RouteStopCandidate(
                    route=route,
                    stop_ids=frozenset(m.stop.stop_id for m in cluster),
                    stop_name=display_name,
                    street_parts=_street_parts_for_name(display_name),
                    raw_x=cx,
                    raw_y=cy,
                    point=Point(float(snapped.x), float(snapped.y)),
                    tangent=(float(tang[0]), float(tang[1])),
                    item=best_item,
                    item_idx=best_item_idx,
                )
            )

    dots = _merge_cross_route_candidates(
        candidates,
        bounded_items_by_route,
        all_bounded_items,
        band_name=band_name,
        merge_radius_m=merge_radius_m,
        crossing_max_dist_m=crossing_max_dist_m,
        pixel_size=pixel_size,
    )

    dots.sort(
        key=lambda d: (
            d.route,
            d.routes,
            d.stop_name.lower(),
            round(d.point.x, 1),
            round(d.point.y, 1),
        )
    )
    return dots
