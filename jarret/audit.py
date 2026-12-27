"""Automated anomaly detection for generated transit map GeoJSON output."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, unary_union

from .corridors import pixel_size_for_zoom
from .util import utm_projector_for_lon

DEFAULT_REFERENCE_ZOOM = 14.0
REFERENCE_LAT = 43.45  # GRT calibration baseline
REFERENCE_PIXEL_SIZE_M = pixel_size_for_zoom(REFERENCE_LAT, DEFAULT_REFERENCE_ZOOM)
# Mirrors scene.MAX_STATION_REACH_M without pulling heavy layout imports into jarrett-audit.
MAX_UNSHIFTED_INTERLINE_DIST_M = 500.0

# Audit thresholds at the GRT z_ML=14 baseline (metres), scaled proportionally by px / REFERENCE_PIXEL_SIZE_M.
# Minimum vertex step and maximum circumradius considered when estimating junction arc radii.
AUDIT_MIN_STEP_M = 0.2
AUDIT_MIN_STEP_FLOOR_M = 0.05
AUDIT_MAX_ARC_RADIUS_M = 500.0
# Anomaly detection length/distance thresholds (see docs/design/multi-zoom-transit-map.md §5A).
AUDIT_LONG_JUNCTION_M = 150.0
AUDIT_Y_RADIUS_MIN_LARGE_M = 25.0
AUDIT_UNSHIFTED_INTERLINE_DIST_M = 120.0
AUDIT_CLUSTER_RADIUS_M = 150.0
AUDIT_MIN_SELF_INTERSECT_M = 5.0
AUDIT_MIN_ZERO_CHORD_PATH_M = 0.5
AUDIT_MIN_CHORD_M = 2.0
# Minimum path-to-chord ratio for a short junction to count as a zero-chord loop rather than
# a flush straight connector between collinear Corridor edges.
AUDIT_ZERO_CHORD_MIN_PATH_RATIO = 1.5
AUDIT_MIN_TORTUOUS_PATH_M = 20.0
AUDIT_MIN_SHARP_BEND_M = 5.0
# Endpoint matching and deduplication tolerances for detecting unshifted interline handoffs.
AUDIT_HANDOFF_MATCH_TOL_M = 1.5
AUDIT_HANDOFF_MATCH_FLOOR_M = 0.5
AUDIT_HANDOFF_DEDUP_TOL_M = 5.0
# Station-approach thresholds expressed in layout px / angles so checks scale across Zoom Bands.
# Matches default RouteStroke width when GeoJSON omits stroke-width.
AUDIT_DEFAULT_STROKE_WIDTH_PX = 3.0
# Factor converting full stroke width to half-width.
AUDIT_HALF_WIDTH_FACTOR = 0.5
# Minimum exterior segment length and boundary match tolerance (in layout px).
AUDIT_STATION_MIN_STUB_PX = 0.5
AUDIT_STATION_MIN_STUB_FLOOR_M = 0.5
AUDIT_STATION_BOUNDARY_TOL_PX = 0.5
AUDIT_STATION_BOUNDARY_TOL_FLOOR_M = 0.5
# Distance outside a Station Marker boundary over which outward tangent direction is measured.
AUDIT_STATION_DIR_WINDOW_PX = 4.0
# Minimum length/width ratio of a minimum rotated rectangle to treat a Station Marker as a pill.
AUDIT_PILL_ASPECT_RATIO = 1.3
# Minimum cosine between two exiting route tangents (~32 deg) to treat them as parallel approaches.
# Outward tangents on opposite sides of a marker point away from each other, so never qualify.
AUDIT_PARALLEL_APPROACH_MIN_DOT = 0.85
# Fraction of combined stroke half-widths below which parallel same-side routes at a Station
# Marker boundary are flagged crammed.
AUDIT_CRAMMED_HALF_WIDTH_FRAC = 0.85
# Fraction of combined stroke half-widths used when buffering approaches in the wider
# AUDIT_APPROACH_REACH_PX zone to detect routes piled on top of each other outside the marker.
AUDIT_MERGED_HALF_WIDTH_FRAC = 0.7
# How far outside a Station Marker (in layout px) an approach is checked for merged routes.
AUDIT_APPROACH_REACH_PX = 24.0
# Length, in combined stroke half-widths, two approaches may overlap before they count as merged.
# Routes that merely cross at more than ~28 deg overlap for less than this.
AUDIT_MERGED_APPROACH_HALF_WIDTHS = 3.0
# Angle off perpendicular (deg) above which a Route Stroke on a pill's flat edge is flagged skewed.
AUDIT_SKEWED_APPROACH_MAX_DEG = 45.0
# Minimum vector norm before trusting a computed direction.
_DIR_EPS = 1e-6
# Maximum path/chord ratio for a short taper slice to count as straight rather than a loop.
# Short straight seam slices emitted when a taper crosses onto a Route Stroke can fall below
# AUDIT_MIN_CHORD_M while remaining strictly straight (path / chord ≈ 1.0).
AUDIT_TAPER_STRAIGHT_RATIO = 1.1


@dataclass(frozen=True)
class FeatureAnomaly:
    """Single geometric anomaly detected in a rendered GeoJSON feature."""

    index: int
    is_junction: bool
    route: str | None
    chord_m: float
    path_m: float
    lon: float
    lat: float
    reasons: tuple[str, ...]

    @property
    def is_severe(self) -> bool:
        """Return True for twisted/crossing artifacts (excluding tiny zero-chord stubs)."""
        return any(
            r.startswith(
                (
                    "self_intersect",
                    "tortuous",
                    "sharp_bend",
                    "endpoint_reversal",
                    "asymmetric_y_radius",
                    "unshifted_station_interline",
                    "crammed_station_approach",
                )
            )
            for r in self.reasons
        )


def _min_segment_dot(pts: list[tuple[float, float]]) -> float:
    segs = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length > 1e-6:
            segs.append((dx / length, dy / length))
    min_dot = 1.0
    for (ux1, uy1), (ux2, uy2) in zip(segs[:-1], segs[1:]):
        min_dot = min(min_dot, ux1 * ux2 + uy1 * uy2)
    return min_dot


def _endpoint_unit_dir(pts: list[tuple[float, float]], from_end: bool = False) -> tuple[float, float] | None:
    """Return unit direction pointing inward from the start or end vertex of *pts*."""
    seq = list(reversed(pts)) if from_end else pts
    x0, y0 = seq[0]
    for x1, y1 in seq[1:]:
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length > 1e-6:
            return (dx / length, dy / length)
    return None


def _is_junction_feature(props: dict[str, Any]) -> bool:
    """Return True if *props* describes a junction/corner curve rather than a route segment."""
    if "junction" in props:
        return bool(props["junction"])
    if "angles" in props:
        return True
    return "route" not in props


def _is_taper_feature(props: dict[str, Any]) -> bool:
    """Return True if *props* marks a width-taper piece emitted at a Service Level change."""
    return props.get("taper") is True


def _max_endpoint_reversal_dot(
    pts: list[tuple[float, float]],
    route_endpoints: dict[tuple[float, float], list[tuple[float, float]]],
) -> float:
    """Return maximum dot between junction end tangents and connected route inward tangents.

    A smooth junction extends *away* from its route segments (dot near -1.0);
    a value > 0.3 indicates the junction doubles back over a route segment.
    """
    max_dot = -1.0
    for idx, from_end in ((0, False), (-1, True)):
        key = (round(pts[idx][0], 2), round(pts[idx][1], 2))
        j_vec = _endpoint_unit_dir(pts, from_end=from_end)
        if j_vec is None:
            continue
        for r_vec in route_endpoints.get(key, ()):
            dot = j_vec[0] * r_vec[0] + j_vec[1] * r_vec[1]
            if dot > max_dot:
                max_dot = dot
    return max_dot


def _estimate_arc_radius(
    pts: list[tuple[float, float]],
    *,
    scale: float = 1.0,
) -> float | None:
    """Return median Menger circumradius of uniform-step arc vertices, or None if straight."""
    if len(pts) < 4:
        return None
    min_step = max(AUDIT_MIN_STEP_FLOOR_M, AUDIT_MIN_STEP_M * scale)
    max_radius = AUDIT_MAX_ARC_RADIUS_M * scale
    radii: list[float] = []
    for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
        ab = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        bc = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if ab < min_step or bc < min_step:
            continue
        # Circular arc steps are uniform; skip the transition into a long straight tangent tail.
        if max(ab, bc) > 1.5 * min(ab, bc):
            continue
        ca = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if area2 > 1e-6:
            r = (ab * bc * ca) / (2.0 * area2)
            if r < max_radius:
                radii.append(r)
    if len(radii) < 2:
        return None
    radii.sort()
    return radii[len(radii) // 2]


def _resolve_pixel_size(
    geojson: dict[str, Any],
    sample_lat: float,
    pixel_size: float | None,
    reference_zoom: float | None,
) -> float:
    """Resolve effective metres/px from explicit arg, reference_zoom, GeoJSON metadata, or GRT z14."""
    if pixel_size is not None:
        return float(pixel_size)
    if reference_zoom is not None:
        return pixel_size_for_zoom(sample_lat, float(reference_zoom))
    meta = geojson.get("jarrett")
    if isinstance(meta, dict):
        meta_px = meta.get("pixel_size")
        if isinstance(meta_px, (int, float)) and not isinstance(meta_px, bool) and meta_px > 0:
            return float(meta_px)
    return REFERENCE_PIXEL_SIZE_M


def _first_lon_lat(geom: dict[str, Any]) -> tuple[float, float]:
    coords = geom.get("coordinates") or []
    if geom.get("type") == "Point" and len(coords) >= 2:
        return float(coords[0]), float(coords[1])
    if geom.get("type") == "LineString" and coords and len(coords[0]) >= 2:
        return float(coords[0][0]), float(coords[0][1])
    return 0.0, 0.0


def _audit_overlay_metadata(
    features: list[dict[str, Any]],
) -> tuple[list[FeatureAnomaly], dict[str, int]]:
    """Flag missing or blank required metadata on Route Shield and station label features."""
    meta_anomalies: list[FeatureAnomaly] = []
    meta_counts: dict[str, int] = {}
    for idx, feat in enumerate(features):
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        kind = props.get("kind")
        if kind == "shield":
            missing = [
                key
                for key in ("label", "color", "text_color")
                if not isinstance(props.get(key), str) or not props[key].strip()
            ]
            if missing:
                lon, lat = _first_lon_lat(geom)
                meta_anomalies.append(
                    FeatureAnomaly(
                        index=idx,
                        is_junction=False,
                        route=props.get("route"),
                        chord_m=0.0,
                        path_m=0.0,
                        lon=lon,
                        lat=lat,
                        reasons=(f"invalid_shield_metadata({','.join(missing)})",),
                    )
                )
                meta_counts["invalid_shield_metadata"] = (
                    meta_counts.get("invalid_shield_metadata", 0) + 1
                )
        elif kind == "station" and geom.get("type") == "Point":
            name = props.get("name")
            if not isinstance(name, str) or not name.strip():
                lon, lat = _first_lon_lat(geom)
                meta_anomalies.append(
                    FeatureAnomaly(
                        index=idx,
                        is_junction=False,
                        route=None,
                        chord_m=0.0,
                        path_m=0.0,
                        lon=lon,
                        lat=lat,
                        reasons=("invalid_label_metadata(name)",),
                    )
                )
                meta_counts["invalid_label_metadata"] = (
                    meta_counts.get("invalid_label_metadata", 0) + 1
                )
        elif _is_taper_feature(props) and "stroke_dark" in props:
            lon, lat = _first_lon_lat(geom)
            meta_anomalies.append(
                FeatureAnomaly(
                    index=idx,
                    is_junction=_is_junction_feature(props),
                    route=props.get("route"),
                    chord_m=0.0,
                    path_m=0.0,
                    lon=lon,
                    lat=lat,
                    reasons=("faded_taper",),
                )
            )
            meta_counts["faded_taper"] = meta_counts.get("faded_taper", 0) + 1
    return meta_anomalies, meta_counts


def _pill_frame(
    poly: Polygon,
) -> tuple[bool, float, float, tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return ``(is_pill, long_len, short_len, axis_u, normal_u, centroid)`` for *poly*."""
    mrr = poly.minimum_rotated_rectangle
    rc = list(mrr.exterior.coords)
    e0 = (rc[1][0] - rc[0][0], rc[1][1] - rc[0][1])
    e1 = (rc[2][0] - rc[1][0], rc[2][1] - rc[1][1])
    l0 = math.hypot(*e0)
    l1 = math.hypot(*e1)
    if l0 >= l1:
        long_len, short_len = l0, l1
        axis_u = (e0[0] / l0, e0[1] / l0) if l0 > _DIR_EPS else (1.0, 0.0)
    else:
        long_len, short_len = l1, l0
        axis_u = (e1[0] / l1, e1[1] / l1) if l1 > _DIR_EPS else (1.0, 0.0)
    is_pill = short_len > _DIR_EPS and long_len > AUDIT_PILL_ASPECT_RATIO * short_len
    normal_u = (-axis_u[1], axis_u[0])
    return is_pill, long_len, short_len, axis_u, normal_u, (poly.centroid.x, poly.centroid.y)


def _parse_interline_pair(props: dict[str, Any]) -> frozenset[str] | None:
    il_raw = props.get("interline")
    if isinstance(il_raw, str) and "<->" in il_raw:
        ra, rb = il_raw.split("<->", 1)
        return frozenset((ra, rb))
    return None


def _longest_part(geom) -> float:
    """Return the length of the longest continuous line in *geom*."""
    if geom.is_empty:
        return 0.0
    lines = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "LineString"]
    if not lines:
        return 0.0
    merged = linemerge(lines) if len(lines) > 1 else lines[0]
    return max(float(g.length) for g in getattr(merged, "geoms", [merged]))


def _merged_approach_pairs(
    poly: Polygon,
    markers,
    line_records: list[tuple[int, dict[str, Any], LineString, float, frozenset[str] | None]],
    px: float,
) -> tuple[list[tuple[str, str, float, float, int]], set[tuple[str, str]]]:
    """Return ``(merged, crossing)`` for the routes that reach *poly*.

    ``merged`` holds ``(route_a, route_b, merged_m, half_widths_m, idx)`` for routes running on
    top of each other; ``crossing`` holds the pairs that only cross close to the marker.

    Comparing whole approaches catches routes that enter a marker apart but run on top of each
    other just outside it, which comparing their entry points alone would miss.
    """
    zone = poly.buffer(AUDIT_APPROACH_REACH_PX * px)
    parts: dict[str, list[LineString]] = {}
    width_m: dict[str, float] = {}
    first_idx: dict[str, int] = {}
    reaches: set[str] = set()
    interlined: set[frozenset[str]] = set()
    for idx, props, ls, sw_m, il_pair in line_records:
        route = str(props.get("route") or "")
        if not route or not ls.intersects(zone):
            continue
        if il_pair is not None:
            interlined.add(il_pair)
        if ls.intersects(poly):
            reaches.add(route)
        parts.setdefault(route, []).append(ls)
        width_m[route] = min(sw_m, width_m.get(route, sw_m))
        first_idx.setdefault(route, idx)

    visible_zone = zone.difference(markers)
    approaches = {r: unary_union(parts[r]).intersection(visible_zone) for r in reaches}
    merged = []
    crossing = set()
    for ra, rb in combinations(sorted(reaches), 2):
        if frozenset((ra, rb)) in interlined:
            continue
        half_widths_m = AUDIT_HALF_WIDTH_FACTOR * (width_m[ra] + width_m[rb])
        near_b = approaches[rb].buffer(AUDIT_MERGED_HALF_WIDTH_FRAC * half_widths_m)
        merged_m = _longest_part(approaches[ra].intersection(near_b))
        if merged_m > AUDIT_MERGED_APPROACH_HALF_WIDTHS * half_widths_m:
            merged.append((ra, rb, merged_m, half_widths_m, first_idx[ra]))
        elif approaches[ra].crosses(approaches[rb]):
            crossing.add((ra, rb))
    return merged, crossing


def _audit_station_approaches(
    station_polys: list[tuple[str, Polygon, set[str]]],
    line_features: list[tuple[int, dict[str, Any]]],
    projected: list[list[tuple[float, float]] | None],
    px: float,
) -> tuple[dict[int, list[str]], dict[int, list[str]], dict[str, int]]:
    """Detect crammed parallel routes and skewed flat-edge approaches at Station Markers.

    Returns ``(crammed_by_idx, skewed_by_idx, approach_counts)``.
    """
    crammed_by_idx: dict[int, list[str]] = {}
    skewed_by_idx: dict[int, list[str]] = {}
    approach_counts = {"crammed_station_approach": 0, "skewed_station_approach": 0}
    if not station_polys:
        return crammed_by_idx, skewed_by_idx, approach_counts

    min_stub_m = max(AUDIT_STATION_MIN_STUB_FLOOR_M, AUDIT_STATION_MIN_STUB_PX * px)
    bdry_tol_m = max(AUDIT_STATION_BOUNDARY_TOL_FLOOR_M, AUDIT_STATION_BOUNDARY_TOL_PX * px)
    dir_window_m = AUDIT_STATION_DIR_WINDOW_PX * px

    line_records: list[tuple[int, dict[str, Any], LineString, float, frozenset[str] | None]] = []
    for (idx, feat), pts in zip(line_features, projected):
        if pts is None or len(pts) < 2:
            continue
        props = feat.get("properties") or {}
        sw_raw = props.get("stroke-width", AUDIT_DEFAULT_STROKE_WIDTH_PX)
        sw_px = (
            float(sw_raw)
            if isinstance(sw_raw, (int, float)) and not isinstance(sw_raw, bool) and sw_raw > 0
            else AUDIT_DEFAULT_STROKE_WIDTH_PX
        )
        line_records.append((idx, props, LineString(pts), sw_px * px, _parse_interline_pair(props)))

    markers = unary_union([poly for _, poly, _ in station_polys])
    for st_name, poly, _ in station_polys:
        is_pill, long_len, short_len, axis_u, normal_u, cen = _pill_frame(poly)
        half_straight = max(0.0, AUDIT_HALF_WIDTH_FACTOR * (long_len - short_len))
        entries: list[dict[str, Any]] = []
        for idx, props, ls, sw_m, il_pair in line_records:
            if not ls.intersects(poly):
                continue
            ext = ls.difference(poly)
            if ext.is_empty:
                continue
            parts = list(ext.geoms) if hasattr(ext, "geoms") else [ext]
            is_junc = _is_junction_feature(props)
            route = str(props.get("route") or "")
            for part in parts:
                if part.geom_type != "LineString" or part.length < min_stub_m:
                    continue
                for end_i in (0, -1):
                    pe = part.coords[end_i]
                    if poly.boundary.distance(Point(pe)) > bdry_tol_m:
                        continue
                    s_far = (
                        min(dir_window_m, part.length)
                        if end_i == 0
                        else max(0.0, part.length - dir_window_m)
                    )
                    pf = part.interpolate(s_far)
                    vx, vy = pf.x - pe[0], pf.y - pe[1]
                    vl = math.hypot(vx, vy)
                    if vl <= _DIR_EPS:
                        continue
                    vu = (vx / vl, vy / vl)
                    dx, dy = pe[0] - cen[0], pe[1] - cen[1]
                    along = dx * axis_u[0] + dy * axis_u[1]
                    perp_cos = min(1.0, abs(vu[0] * normal_u[0] + vu[1] * normal_u[1]))
                    off_perp_deg = math.degrees(math.acos(perp_cos))
                    entries.append(
                        {
                            "idx": idx,
                            "route": route,
                            "is_junc": is_junc,
                            "il_pair": il_pair,
                            "pt": pe,
                            "vu": vu,
                            "sw_m": sw_m,
                            "off_perp_deg": off_perp_deg,
                            "on_flat": is_pill and abs(along) <= half_straight,
                        }
                    )

        # Keep the worst (smallest ratio) overlapping parallel pair per (station, route pair).
        worst_by_pair: dict[tuple[str, str], tuple[float, int, str]] = {}
        for i, a in enumerate(entries):
            for b in entries[i + 1 :]:
                if not a["route"] or not b["route"] or a["route"] == b["route"]:
                    continue
                pair_set = frozenset((a["route"], b["route"]))
                if a["il_pair"] == pair_set or b["il_pair"] == pair_set:
                    continue
                if (
                    a["vu"][0] * b["vu"][0] + a["vu"][1] * b["vu"][1]
                    <= AUDIT_PARALLEL_APPROACH_MIN_DOT
                ):
                    continue
                dist_m = math.hypot(a["pt"][0] - b["pt"][0], a["pt"][1] - b["pt"][1])
                half_widths_m = AUDIT_HALF_WIDTH_FACTOR * (a["sw_m"] + b["sw_m"])
                if dist_m >= AUDIT_CRAMMED_HALF_WIDTH_FRAC * half_widths_m:
                    continue
                ratio = dist_m / half_widths_m if half_widths_m > _DIR_EPS else 0.0
                pair_key = tuple(sorted((a["route"], b["route"])))
                prev = worst_by_pair.get(pair_key)
                if prev is None or ratio < prev[0]:
                    msg = (
                        f"crammed_station_approach({a['route']},{b['route']} "
                        f"{dist_m:.1f}m/{half_widths_m:.1f}m at {st_name})"
                    )
                    worst_by_pair[pair_key] = (ratio, a["idx"], msg)
        merged, crossing = _merged_approach_pairs(poly, markers, line_records, px)
        # Two routes crossing at a junction beside the marker are close there, but not crammed.
        for pair_key in crossing:
            worst_by_pair.pop(pair_key, None)
        for ra, rb, merged_m, half_widths_m, idx in merged:
            # The entry-point finding, where there is one, already names this pair.
            worst_by_pair.setdefault(
                (ra, rb),
                (
                    0.0,
                    idx,
                    f"crammed_station_approach({ra},{rb} merged for {merged_m:.1f}m"
                    f"/{half_widths_m:.1f}m at {st_name})",
                ),
            )
        for _, flag_idx, msg in worst_by_pair.values():
            crammed_by_idx.setdefault(flag_idx, []).append(msg)
            approach_counts["crammed_station_approach"] += 1

        # Flag non-junction Route Strokes crossing a pill's flat edge far off perpendicular.
        seen_skewed: set[int] = set()
        for entry in entries:
            if (
                entry["on_flat"]
                and not entry["is_junc"]
                and entry["off_perp_deg"] > AUDIT_SKEWED_APPROACH_MAX_DEG
                and entry["idx"] not in seen_skewed
            ):
                seen_skewed.add(entry["idx"])
                skewed_by_idx.setdefault(entry["idx"], []).append(
                    f"skewed_station_approach({entry['off_perp_deg']:.0f}deg at {st_name})"
                )
                approach_counts["skewed_station_approach"] += 1

    return crammed_by_idx, skewed_by_idx, approach_counts


def audit_geojson_data(
    geojson: dict[str, Any],
    *,
    pixel_size: float | None = None,
    reference_zoom: float | None = None,
    tortuosity_threshold: float = 1.6,
    sharp_dot_threshold: float = -0.5,
    reversal_dot_threshold: float = 0.3,
    long_junction_m: float | None = None,
    y_radius_ratio_threshold: float = 2.5,
    y_radius_min_large_m: float | None = None,
    unshifted_interline_dist_m: float | None = None,
    cluster_radius_m: float | None = None,
) -> dict[str, Any]:
    """Analyze rendered GeoJSON features and return anomaly counts and spatial clusters."""
    features = geojson.get("features", [])
    line_features = [
        (idx, feat)
        for idx, feat in enumerate(features)
        if (feat.get("geometry") or {}).get("type") == "LineString"
        and (feat.get("properties") or {}).get("kind") not in ("shield", "stop_dot")
    ]
    taper_pieces = sum(
        1
        for _, feat in line_features
        if _is_taper_feature(feat.get("properties") or {})
    )
    meta_anomalies, meta_counts = _audit_overlay_metadata(features)
    if not line_features:
        px = _resolve_pixel_size(geojson, REFERENCE_LAT, pixel_size, reference_zoom)
        return {
            "total_features": len(features),
            "taper_pieces": taper_pieces,
            "pixel_size": round(px, 4),
            "scale": round(px / REFERENCE_PIXEL_SIZE_M, 4),
            "counts": meta_counts,
            "severe_count": 0,
            "anomalies": [asdict(a) for a in meta_anomalies],
            "clusters": [],
        }

    sample_lon, sample_lat = line_features[0][1]["geometry"]["coordinates"][0][:2]
    px = _resolve_pixel_size(geojson, sample_lat, pixel_size, reference_zoom)
    scale = px / REFERENCE_PIXEL_SIZE_M
    eff_long_junction_m = (
        AUDIT_LONG_JUNCTION_M * scale if long_junction_m is None else long_junction_m
    )
    eff_y_radius_min_large_m = (
        AUDIT_Y_RADIUS_MIN_LARGE_M * scale
        if y_radius_min_large_m is None
        else y_radius_min_large_m
    )
    eff_unshifted_interline_dist_m = (
        min(AUDIT_UNSHIFTED_INTERLINE_DIST_M * scale, MAX_UNSHIFTED_INTERLINE_DIST_M)
        if unshifted_interline_dist_m is None
        else unshifted_interline_dist_m
    )
    eff_cluster_radius_m = (
        AUDIT_CLUSTER_RADIUS_M * scale if cluster_radius_m is None else cluster_radius_m
    )
    min_self_intersect_m = AUDIT_MIN_SELF_INTERSECT_M * scale
    min_zero_chord_path_m = AUDIT_MIN_ZERO_CHORD_PATH_M * scale
    min_chord_m = AUDIT_MIN_CHORD_M * scale
    min_tortuous_path_m = AUDIT_MIN_TORTUOUS_PATH_M * scale
    min_sharp_bend_m = AUDIT_MIN_SHARP_BEND_M * scale
    handoff_match_tol_m = max(AUDIT_HANDOFF_MATCH_FLOOR_M, AUDIT_HANDOFF_MATCH_TOL_M * scale)
    handoff_dedup_tol_m = AUDIT_HANDOFF_DEDUP_TOL_M * scale

    utm = utm_projector_for_lon(sample_lon)

    projected: list[list[tuple[float, float]] | None] = []
    route_endpoints: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for _, feat in line_features:
        coords = feat["geometry"]["coordinates"]
        if any(math.isnan(c[0]) or math.isnan(c[1]) for c in coords):
            projected.append(None)
            continue
        pts = [utm(c[0], c[1]) for c in coords]
        projected.append(pts)
        props = feat.get("properties", {})
        if not _is_junction_feature(props) and "route" in props and len(pts) >= 2:
            for idx, from_end in ((0, False), (-1, True)):
                vec = _endpoint_unit_dir(pts, from_end=from_end)
                if vec is not None:
                    key = (round(pts[idx][0], 2), round(pts[idx][1], 2))
                    route_endpoints.setdefault(key, []).append(vec)

    anomalies: list[FeatureAnomaly] = []
    counts: dict[str, int] = {
        "self_intersect": 0,
        "tortuous": 0,
        "sharp_bend": 0,
        "endpoint_reversal": 0,
        "asymmetric_y_radius": 0,
        "unshifted_station_interline": 0,
        "crammed_station_approach": 0,
        "skewed_station_approach": 0,
        "zero_chord_loop": 0,
        "long_junction": 0,
    }

    # Index non-Bezier junction arcs by (route, rounded endpoint) to detect asymmetric Y-merges.
    y_endpoints: dict[tuple[str, float, float], list[tuple[int, float]]] = {}
    for (idx, feat), pts in zip(line_features, projected):
        if pts is None:
            continue
        props = feat.get("properties", {})
        if not _is_junction_feature(props) or props.get("angles") == "bezier":
            continue
        route = props.get("route")
        if not route:
            continue
        arc_r = _estimate_arc_radius(pts, scale=scale)
        if arc_r is None:
            continue
        for ep in (pts[0], pts[-1]):
            y_endpoints.setdefault((route, round(ep[0], 1), round(ep[1], 1)), []).append((idx, arc_r))

    asymmetric_y_by_idx: dict[int, tuple[float, float]] = {}
    for items in y_endpoints.values():
        if len(items) < 2:
            continue
        for (i1, r1), (i2, r2) in combinations(items, 2):
            hi_idx, hi_r, lo_r = (i1, r1, r2) if r1 >= r2 else (i2, r2, r1)
            if hi_r > eff_y_radius_min_large_m and (hi_r / lo_r) > y_radius_ratio_threshold:
                prev = asymmetric_y_by_idx.get(hi_idx)
                if prev is None or (hi_r / lo_r) > (prev[0] / prev[1]):
                    asymmetric_y_by_idx[hi_idx] = (hi_r, lo_r)

    # Detect interline handoffs left just outside a station served by one of the two routes.
    station_polys: list[tuple[str, Polygon, set[str]]] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        if not props.get("station") or geom.get("type") != "Polygon":
            continue
        ring = geom.get("coordinates", [[]])[0]
        if len(ring) < 3:
            continue
        poly = Polygon([utm(c[0], c[1]) for c in ring])
        st_routes = set(props.get("routes") or ()) | set(props.get("station_routes") or ())
        station_polys.append((str(props.get("name") or "station"), poly, st_routes))

    unshifted_interline_by_idx: dict[int, str] = {}
    if station_polys:
        # Index LineString endpoints by route, tracking any interline tag.
        by_route_eps: dict[str, list[tuple[int, tuple[float, float], tuple[str, str] | None]]] = {}
        interline_pairs: set[tuple[str, str]] = set()
        for (idx, feat), pts in zip(line_features, projected):
            if pts is None or len(pts) < 2:
                continue
            props = feat.get("properties") or {}
            route = props.get("route")
            if not route:
                continue
            il_raw = props.get("interline")
            il_pair: tuple[str, str] | None = None
            if isinstance(il_raw, str) and "<->" in il_raw:
                ra, rb = il_raw.split("<->", 1)
                il_pair = tuple(sorted((ra, rb)))
                interline_pairs.add(il_pair)
            by_route_eps.setdefault(route, []).append((idx, pts[0], il_pair))
            by_route_eps[route].append((idx, pts[-1], il_pair))

        seen_handoffs: list[tuple[tuple[str, str], float, float]] = []
        for r1, r2 in sorted(interline_pairs):
            pair_key = (r1, r2)
            eps1 = by_route_eps.get(r1, ())
            eps2 = by_route_eps.get(r2, ())
            for idx1, p1, il1 in eps1:
                for idx2, p2, il2 in eps2:
                    if il1 != pair_key and il2 != pair_key:
                        continue
                    if math.hypot(p1[0] - p2[0], p1[1] - p2[1]) > handoff_match_tol_m:
                        continue
                    if any(
                        pk == pair_key
                        and math.hypot(p1[0] - sx, p1[1] - sy) <= handoff_dedup_tol_m
                        for pk, sx, sy in seen_handoffs
                    ):
                        continue
                    pt = Point(p1)
                    if any(poly.distance(pt) <= 1e-6 for _, poly, _ in station_polys):
                        continue
                    candidates = [
                        (poly.distance(pt), st_name)
                        for st_name, poly, st_routes in station_polys
                        if r1 in st_routes or r2 in st_routes
                    ]
                    if not candidates:
                        continue
                    dist_m, st_name = min(candidates, key=lambda item: item[0])
                    if dist_m <= eff_unshifted_interline_dist_m:
                        seen_handoffs.append((pair_key, p1[0], p1[1]))
                        flag_idx = idx1 if il1 == pair_key else idx2
                        unshifted_interline_by_idx[flag_idx] = (
                            f"unshifted_station_interline({r1}<->{r2} {dist_m:.1f}m from {st_name})"
                        )

    crammed_by_idx, skewed_by_idx, approach_counts = _audit_station_approaches(
        station_polys, line_features, projected, px
    )
    counts["crammed_station_approach"] = approach_counts["crammed_station_approach"]
    counts["skewed_station_approach"] = approach_counts["skewed_station_approach"]

    for (idx, feat), pts in zip(line_features, projected):
        coords = feat["geometry"]["coordinates"]
        props = feat.get("properties", {})
        is_junc = _is_junction_feature(props)
        route = props.get("route")

        if pts is None:
            anomalies.append(
                FeatureAnomaly(
                    index=idx,
                    is_junction=is_junc,
                    route=route,
                    chord_m=0.0,
                    path_m=0.0,
                    lon=0.0,
                    lat=0.0,
                    reasons=("nan_coords",),
                )
            )
            counts["nan_coords"] = counts.get("nan_coords", 0) + 1
            continue

        ls = LineString(pts)
        path_m = float(ls.length)
        chord_m = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        min_dot = _min_segment_dot(pts)

        reasons: list[str] = []
        if not ls.is_simple and path_m > min_self_intersect_m:
            reasons.append("self_intersect")
            counts["self_intersect"] += 1
        if (
            is_junc
            and path_m > min_zero_chord_path_m
            and chord_m < min_chord_m
            and not (
                _is_taper_feature(props)
                and chord_m > 0.0
                and path_m <= chord_m * AUDIT_TAPER_STRAIGHT_RATIO
            )
            and path_m > chord_m * AUDIT_ZERO_CHORD_MIN_PATH_RATIO
        ):
            reasons.append("zero_chord_loop")
            counts["zero_chord_loop"] += 1
        if (
            is_junc
            and chord_m >= min_chord_m
            and path_m > min_tortuous_path_m
            and (path_m / chord_m) > tortuosity_threshold
        ):
            reasons.append(f"tortuous({path_m / chord_m:.1f}x)")
            counts["tortuous"] += 1
        if is_junc and path_m > min_sharp_bend_m and min_dot < sharp_dot_threshold:
            reasons.append(f"sharp_bend(dot={min_dot:.2f})")
            counts["sharp_bend"] += 1
        if is_junc and chord_m >= min_chord_m and len(pts) >= 2:
            rev_dot = _max_endpoint_reversal_dot(pts, route_endpoints)
            if rev_dot > reversal_dot_threshold:
                reasons.append(f"endpoint_reversal(dot={rev_dot:.2f})")
                counts["endpoint_reversal"] += 1
        if is_junc and idx in asymmetric_y_by_idx:
            hi_r, lo_r = asymmetric_y_by_idx[idx]
            reasons.append(f"asymmetric_y_radius({hi_r:.1f}m vs {lo_r:.1f}m)")
            counts["asymmetric_y_radius"] += 1
        if idx in unshifted_interline_by_idx:
            reasons.append(unshifted_interline_by_idx[idx])
            counts["unshifted_station_interline"] += 1
        if idx in crammed_by_idx:
            reasons.extend(crammed_by_idx[idx])
        if idx in skewed_by_idx:
            reasons.extend(skewed_by_idx[idx])
        if is_junc and path_m > eff_long_junction_m:
            reasons.append(f"long_junction({path_m:.0f}m)")
            counts["long_junction"] += 1

        if reasons:
            anomalies.append(
                FeatureAnomaly(
                    index=idx,
                    is_junction=is_junc,
                    route=route,
                    chord_m=round(chord_m, 1),
                    path_m=round(path_m, 1),
                    lon=float(coords[0][0]),
                    lat=float(coords[0][1]),
                    reasons=tuple(reasons),
                )
            )

    # Cluster severe anomalies spatially so users can inspect hotspot intersections first.
    clusters: list[dict[str, Any]] = []
    for item in anomalies:
        if not item.is_severe:
            continue
        ix, iy = utm(item.lon, item.lat)
        placed = False
        for cl in clusters:
            cx, cy = cl["_xy"]
            if math.hypot(ix - cx, iy - cy) <= eff_cluster_radius_m:
                cl["items"].append(item)
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "_xy": (ix, iy),
                    "lon": round(item.lon, 5),
                    "lat": round(item.lat, 5),
                    "items": [item],
                }
            )

    clusters.sort(key=lambda c: len(c["items"]), reverse=True)
    formatted_clusters = [
        {
            "count": len(c["items"]),
            "lon": c["lon"],
            "lat": c["lat"],
            "items": [asdict(it) for it in c["items"]],
        }
        for c in clusters
    ]

    anomalies.extend(meta_anomalies)
    for key, val in meta_counts.items():
        counts[key] = counts.get(key, 0) + val

    return {
        "total_features": len(features),
        "taper_pieces": taper_pieces,
        "pixel_size": round(px, 4),
        "scale": round(scale, 4),
        "counts": counts,
        "severe_count": sum(1 for a in anomalies if a.is_severe),
        "anomalies": [asdict(a) for a in anomalies],
        "clusters": formatted_clusters,
    }


def audit_geojson_file(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Load a GeoJSON file from *path* and run :func:`audit_geojson_data`."""
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    return audit_geojson_data(data, **kwargs)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for auditing a rendered GeoJSON transit map."""
    parser = argparse.ArgumentParser(
        description="Detect twisted junctions, self-intersections, and loops in rendered GeoJSON."
    )
    parser.add_argument("geojson", help="Path to rendered GeoJSON file.")
    parser.add_argument(
        "--reference-zoom",
        type=float,
        default=None,
        help=(
            f"MapLibre 512 px Reference Zoom for scaling drawing-distance thresholds "
            f"(defaults to GeoJSON jarrett.pixel_size metadata, or GRT street scale "
            f"z_ML={DEFAULT_REFERENCE_ZOOM:g})."
        ),
    )
    parser.add_argument("--top", type=int, default=15, help="Max severe clusters to print.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args(argv)

    report = audit_geojson_file(args.geojson, reference_zoom=args.reference_zoom)
    if args.as_json:
        print(json.dumps(report, indent=2))
        return

    taper_note = f" | Taper pieces: {report['taper_pieces']}" if report.get("taper_pieces") else ""
    print(
        f"Features: {report['total_features']}{taper_note} | "
        f"Scale: {report['scale']:.2f}x ({report['pixel_size']:.2f} m/px) | "
        f"Severe twisted features: {report['severe_count']}"
    )
    print(f"Counts: {report['counts']}")
    print(f"Severe hotspot clusters ({len(report['clusters'])} total, showing top {args.top}):")
    for idx, cl in enumerate(report["clusters"][: args.top], start=1):
        print(f"  {idx:2d}. count={cl['count']} @ ({cl['lat']:.5f}, {cl['lon']:.5f})")
        for it in cl["items"][:3]:
            print(f"      #{it['index']} chord={it['chord_m']}m path={it['path_m']}m {it['reasons']}")


if __name__ == "__main__":
    main()
