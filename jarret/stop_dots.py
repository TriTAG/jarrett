"""Stop Dots: compact stop markers placed on Limited Stop Express routes."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from shapely.geometry import Point

from .config import LIMITED_STOP_EXPRESS_PATTERN
from .gtfs import get_route_stops
from .stations import (
    CONNECTING_ROUTE_RADIUS_M,
    StationCatalog,
    normalize_station_name,
)

# Maximum separation (metres) for merging opposite-direction stops sharing a route and normalized
# name into a single Stop Dot. Matches GTFS_CONNECTING_STOP_RADIUS_M / CONNECTING_ROUTE_RADIUS_M.
STOP_DOT_MERGE_RADIUS_M = CONNECTING_ROUTE_RADIUS_M


@dataclass(frozen=True)
class StopRecord:
    """A single GTFS stop projected to planar UTM with the routes serving it."""

    stop_id: str
    name: str
    x: float
    y: float
    routes: tuple[str, ...]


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
    records: list[StopRecord] = []
    for stop in get_route_stops(schedule, wanted):
        sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
        records.append(
            StopRecord(
                stop_id=str(stop["stop_id"]),
                name=str(stop["stop_name"]),
                x=float(sx),
                y=float(sy),
                routes=tuple(sorted(str(r) for r in stop["routes"])),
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


def _cluster_stops_by_proximity(
    stops: Sequence[StopRecord],
    merge_radius_m: float,
) -> list[list[StopRecord]]:
    """Group stops deterministically so stops within *merge_radius_m* of a cluster centroid merge."""
    ordered = sorted(stops, key=lambda s: s.stop_id)
    clusters: list[list[StopRecord]] = []
    centroids: list[tuple[float, float]] = []
    for stop in ordered:
        assigned_idx: int | None = None
        best_dist = math.inf
        for idx, (cx, cy) in enumerate(centroids):
            dist = math.hypot(stop.x - cx, stop.y - cy)
            if dist <= merge_radius_m and dist < best_dist:
                best_dist = dist
                assigned_idx = idx
        if assigned_idx is None:
            clusters.append([stop])
            centroids.append((stop.x, stop.y))
        else:
            cluster = clusters[assigned_idx]
            cluster.append(stop)
            count = len(cluster)
            centroids[assigned_idx] = (
                sum(s.x for s in cluster) / count,
                sum(s.y for s in cluster) / count,
            )
    return clusters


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
    max_snap_dist: float | None = None,
) -> list[StopDot]:
    """Build Stop Dots for drawn Limited Stop Express routes from *stops* and *line_items*.

    Each non-excluded stop is matched to its own route's drawn geometry (taking that line's
    ``stroke_width``, ``stroke_color``, and ``stroke_color_dark`` at the snapped point). Stops
    serving the same route with the same :func:`normalize_station_name` within *merge_radius_m*
    share one Stop Dot.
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

    dots: list[StopDot] = []
    for (route, _), (display_name, bucket_stops) in sorted(stops_by_route_name.items()):
        route_items = items_by_route[route]
        for cluster in _cluster_stops_by_proximity(bucket_stops, merge_radius_m):
            cx = sum(s.x for s in cluster) / len(cluster)
            cy = sum(s.y for s in cluster) / len(cluster)
            query_pt = Point(cx, cy)

            best_item = None
            best_dist = math.inf
            for item in route_items:
                dist = float(item.geometry.distance(query_pt))
                if dist < best_dist:
                    best_dist = dist
                    best_item = item
            if best_item is None:
                continue
            if max_snap_dist is not None and best_dist > max_snap_dist:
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
