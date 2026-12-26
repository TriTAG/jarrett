"""Route Shield polyline construction and WCAG AA contrast selection."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shapely.geometry import LineString
from shapely.ops import substring, unary_union

if TYPE_CHECKING:
    from .config import RouteShieldStyle
    from .corridors import LayoutConfig
    from .scene import JunctionCurve, RouteStroke, StationMarker

_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_WCAG_LUMINANCE_THRESHOLD = 0.17912878
# Golden-ratio complement keeps adjacent Corridor slots well separated (~0.382 * spacing).
_PHASE_STEP = 0.3819660112501051
_MAX_PHASE_TRIM_FRACTION = 0.35
# Keep shield sort keys well above station label keys in ascending MapLibre symbol-sort-key order.
_SHIELD_SORT_KEY_BASE = 10000.0


@dataclass(frozen=True)
class RouteShield:
    """A maximal non-branching per-route polyline carrying Route Shield placement metadata."""

    route: str
    label: str
    geometry: LineString
    color: str
    text_color: str
    stroke_width: float
    sort_key: float
    band: str


def wcag_text_color(hex_color: str) -> str:
    """Return ``"#000000"`` or ``"#ffffff"`` guaranteeing >= 4.58:1 contrast on *hex_color*."""
    match = _HEX_COLOR_RE.match(hex_color.strip())
    if not match:
        raise ValueError(f"Expected a 6-digit hex color, got {hex_color!r}")
    raw = match.group(1)
    channels = [int(raw[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#000000" if luminance > _WCAG_LUMINANCE_THRESHOLD else "#ffffff"


def _resolve_route_label(
    route_id: str,
    route_metadata: Mapping[str, Mapping[str, object]],
    label_overrides: Mapping[str, str],
) -> tuple[str, str]:
    info = route_metadata.get(route_id, {})
    raw_short = info.get("route_short_name")
    short_name = str(raw_short).strip() if raw_short is not None else ""
    tie_break = short_name or route_id
    if route_id in label_overrides:
        return str(label_overrides[route_id]), tie_break
    if short_name and short_name in label_overrides:
        return str(label_overrides[short_name]), tie_break
    return tie_break, tie_break


def _extract_linestrings(geom) -> list[LineString]:
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom] if geom.length > 1e-6 else []
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for part in geom.geoms:
            out.extend(_extract_linestrings(part))
        return out
    return []


def _dedupe_coords(coords: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for pt in coords:
        x, y = float(pt[0]), float(pt[1])
        if not out or math.hypot(x - out[-1][0], y - out[-1][1]) > 1e-9:
            out.append((x, y))
    return out


def _cluster_endpoints(
    segments: Sequence[LineString],
    tol: float,
) -> list[tuple[int, int]]:
    """Snap segment endpoints within *tol* metres using spatial-hash union-find."""
    points: list[tuple[float, float]] = []
    for seg in segments:
        points.append((float(seg.coords[0][0]), float(seg.coords[0][1])))
        points.append((float(seg.coords[-1][0]), float(seg.coords[-1][1])))

    parent = list(range(len(points)))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    cell_size = max(tol, 1e-6)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(points):
        cx = int(math.floor(x / cell_size))
        cy = int(math.floor(y / cell_size))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in buckets.get((cx + dx, cy + dy), ()):
                    ox, oy = points[other]
                    if math.hypot(x - ox, y - oy) <= tol:
                        union(idx, other)
        buckets.setdefault((cx, cy), []).append(idx)

    node_id_by_root: dict[int, int] = {}
    edges: list[tuple[int, int]] = []
    for seg_idx in range(len(segments)):
        r0 = find(2 * seg_idx)
        r1 = find(2 * seg_idx + 1)
        u = node_id_by_root.setdefault(r0, len(node_id_by_root))
        v = node_id_by_root.setdefault(r1, len(node_id_by_root))
        edges.append((u, v))
    return edges


def _chain_route_segments(
    segments: Sequence[LineString],
    endpoint_tol: float,
) -> list[LineString]:
    """Chain continuing segments into maximal non-branching LineStrings."""
    valid = [seg for seg in segments if len(seg.coords) >= 2 and seg.length > 1e-6]
    if not valid:
        return []

    edges = _cluster_endpoints(valid, endpoint_tol)
    adj: dict[int, list[tuple[int, int, bool]]] = {}
    for edge_idx, (u, v) in enumerate(edges):
        adj.setdefault(u, []).append((edge_idx, v, False))
        adj.setdefault(v, []).append((edge_idx, u, True))

    visited: set[int] = set()
    chains: list[LineString] = []

    def walk(start_node: int, first_edge: int, first_next: int, first_rev: bool) -> None:
        visited.add(first_edge)
        raw_coords = list(valid[first_edge].coords)
        if first_rev:
            raw_coords.reverse()
        coords = _dedupe_coords(raw_coords)
        cur_node = first_next

        while len(adj[cur_node]) == 2:
            nxt = next((entry for entry in adj[cur_node] if entry[0] not in visited), None)
            if nxt is None:
                break
            edge_idx, nxt_node, rev = nxt
            visited.add(edge_idx)
            seg_coords = list(valid[edge_idx].coords)
            if rev:
                seg_coords.reverse()
            coords.extend(_dedupe_coords(seg_coords)[1:])
            cur_node = nxt_node

        deduped = _dedupe_coords(coords)
        if len(deduped) >= 2:
            ls = LineString(deduped)
            if ls.length > 1e-6:
                chains.append(ls)

    # Walk open maximal chains starting at degree != 2 vertices (ends and branches).
    for node in sorted(adj.keys()):
        if len(adj[node]) == 2:
            continue
        for edge_idx, nxt_node, rev in adj[node]:
            if edge_idx not in visited:
                walk(node, edge_idx, nxt_node, rev)

    # Walk remaining closed degree-2 cycles (and isolated self-loops).
    for edge_idx, (u, v) in enumerate(edges):
        if edge_idx not in visited:
            walk(u, edge_idx, v, False)

    return chains


def build_route_shields(
    strokes: Sequence[RouteStroke],
    junctions: Sequence[JunctionCurve],
    stations: Sequence[StationMarker],
    config: LayoutConfig,
    route_metadata: Mapping[str, Mapping[str, object]],
    allowed_routes: Collection[str] | None,
    shield_style: RouteShieldStyle,
    band_name: str,
) -> list[RouteShield]:
    """Build Route Shield polylines for one Zoom Band's laid-out Map Scene elements."""
    allowed = None if allowed_routes is None else {str(r) for r in allowed_routes}
    if allowed is not None and not allowed:
        return []

    segments_by_route: dict[str, list[LineString]] = {}
    slot_order: dict[str, int] = {}

    for stroke in strokes:
        route_id = str(stroke.route)
        if allowed is not None and route_id not in allowed:
            continue
        slot_order.setdefault(route_id, len(slot_order))
        segments_by_route.setdefault(route_id, []).append(stroke.geometry)

    for curve in junctions:
        # Stop shield chains at cross-route Interline handoffs.
        if curve.interline is not None and curve.interline[0] != curve.interline[1]:
            continue
        route_id = str(curve.route)
        if allowed is not None and route_id not in allowed:
            continue
        slot_order.setdefault(route_id, len(slot_order))
        segments_by_route.setdefault(route_id, []).append(curve.geometry)

    if not segments_by_route:
        return []

    endpoint_tol = max(0.5, 0.04 * config.standard_slot)
    clearance_m = max(0.0, float(shield_style.station_clearance_px)) * float(config.pixel_size)
    station_mask = None
    if stations:
        buffered = [
            st.polygon.buffer(clearance_m) if clearance_m > 0.0 else st.polygon
            for st in stations
        ]
        station_mask = unary_union(buffered)

    route_info: dict[str, tuple[str, str, str, str, float]] = {}
    for route_id in segments_by_route:
        label, tie_break = _resolve_route_label(
            route_id, route_metadata, shield_style.label_overrides
        )
        color = config.route_hex_color(route_id)
        text_color = wcag_text_color(color)
        stroke_width = float(config.whole_route_line_thickness(route_id))
        route_info[route_id] = (label, tie_break, color, text_color, stroke_width)

    ranked_routes = sorted(
        route_info.keys(),
        key=lambda rid: (-route_info[rid][4], route_info[rid][1], rid),
    )
    sort_keys = {
        rid: _SHIELD_SORT_KEY_BASE + float(rank)
        for rank, rid in enumerate(ranked_routes)
    }

    spacing_m = max(0.0, float(shield_style.spacing)) * float(config.pixel_size)
    shields: list[RouteShield] = []
    for route_id in ranked_routes:
        label, _, color, text_color, stroke_width = route_info[route_id]
        sort_key = sort_keys[route_id]
        chains = _chain_route_segments(segments_by_route[route_id], endpoint_tol)

        raw_trim = ((slot_order[route_id] * _PHASE_STEP) % 1.0) * spacing_m
        for chain in chains:
            clipped_geom = chain.difference(station_mask) if station_mask is not None else chain
            for part in _extract_linestrings(clipped_geom):
                trim = min(raw_trim, _MAX_PHASE_TRIM_FRACTION * part.length)
                if trim > 1e-6:
                    part = substring(part, trim, part.length)
                if part.length <= 1e-6 or len(part.coords) < 2:
                    continue
                shields.append(
                    RouteShield(
                        route=route_id,
                        label=label,
                        geometry=part,
                        color=color,
                        text_color=text_color,
                        stroke_width=stroke_width,
                        sort_key=sort_key,
                        band=band_name,
                    )
                )

    return shields
