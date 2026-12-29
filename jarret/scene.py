"""Planar (UTM) Map Scene representation, station placement, and GeoJSON export."""
import json
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np
import pyproj
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, nearest_points, substring
from shapely.strtree import STRtree

from .config import (
    ROUTE_ORDER_FREQUENT_FIRST,
    ROUTE_ORDER_LEAST_FREQUENT_FIRST,
    RouteShieldStyle,
    ServiceLevelConfig,
    StationLabelStyle,
    StationMarkerStyle,
    StationsConfig,
)
from .corridors import LayoutConfig
from .graph import continuing_routes_at_node
from .junctions import (
    TAPER_LENGTH_PX,
    TAPER_PIECE_COUNT,
    align_branch_points,
    build_junction_curves,
    is_hairpin,
    oriented_offset_curve,
    resolve_branch_crossings,
    round_corridor_corners,
    split_polyline_midpoint,
)
from .labels import StationLabel, build_station_labels
from .route_groups import match_route_pattern, route_identifiers
from .shields import RouteShield, build_route_shields
from .stations import StationCatalog, StationRecord, _gtfs_order_key
from .stop_dots import (
    STOP_DOT_ENDPOINT_TOL_M,
    STOP_DOT_SNAP_DIST_M,
    StopDot,
    StopRecord,
    build_stop_dots,
)
from .topology import CanonicalEdge, canonical_edge
from .util import cubic_bezier_points as _cubic_bezier_points
from .util import (
    fullEdge,
    getDirection,
)
from .util import tangent_at_dist as _tangent_at_dist

# Station Marker geometric tolerances expressed as multiples of the standard Route Slot
# (config.standard_slot = (standard_line_thickness + spacing) * pixel_size).
# Multipliers preserve legacy GRT z_ML=14 behaviour (S ≈ 13.87 m) across Zoom Bands.
# Factor for computing half-width from full stroke thickness.
_HALF_WIDTH_FACTOR = 0.5
# Fraction of pairwise required centerline spacing below which a straight dangling-tip snap
# searches the station pill boundary for a better-separated landing point.
STATION_SNAP_CLEARANCE_FRAC = 0.85
# Max gap (in standard Route Slots) across which a pill bridges a parallel GTFS-connected
# corridor along the pill normal without stretching the pill out to distant arms.
STATION_PARALLEL_BRIDGE_SLOTS = 2.5
# Floor (metres) for the parallel corridor bridge distance.
STATION_PARALLEL_BRIDGE_MIN_M = 75.0
# Minimum tangent cosine for two dangling tips to be snapped together as a parallel bundle.
STATION_SNAP_BUNDLE_MIN_DOT = 0.95
# Maximum transverse gap between adjacent parallel dangling tips (in standard Route Slots).
STATION_SNAP_BUNDLE_MAX_LATERAL_SLOTS = 2.0
# Maximum longitudinal stagger between adjacent parallel dangling tips (in standard Route Slots).
STATION_SNAP_BUNDLE_MAX_ALONG_SLOTS = 1.5
# Number of boundary points sampled when sliding a dangling tip or bundle around a station pill.
STATION_SNAP_BOUNDARY_SAMPLES = 32
# Minimum visible length outside a station pill (in Route Slots) for a neighbouring stroke
# fragment to act as a snap obstacle; filters out ~1e-9 m floating-point boundary slivers
# from tangent strokes ending on the opposite side of the pill.
STATION_SNAP_MIN_OBSTACLE_SLOTS = 0.05
# Maximum length (metres) a dangling-tip fallback chord may overlap the station pill before
# being rejected as cutting through the pill to a far-side boundary point.
STATION_SNAP_CHORD_INSIDE_TOL_M = 1e-2
# Dot product of two outward stroke tangents below which they face each other nearly head-on
# (within ~32 deg), so the curve joining them is a lane shift rather than a turn.
OPPOSED_APPROACH_MAX_DOT = -0.85
# Endpoint coincidence tolerance for matching touching strokes/junctions (~1 m at z14).
STATION_ENDPOINT_TOL_SLOTS = 0.08
# Minimum extension inside a station pill boundary when snapping dangling tips (~2 m at z14).
STATION_PENETRATION_FLOOR_SLOTS = 0.15
# Handoff/tip search tolerance and junction-anchor distance margin (~5 m at z14).
STATION_MATCH_TOL_SLOTS = 0.35
# Margin for two-sided hub gaps, ray hits, clipped remainders, and dangling-tip matching (~10 m at z14).
STATION_TIP_MATCH_TOL_SLOTS = 0.75
# Clip-back length and minimum dangling-tip ray extension margin (~20 m at z14).
STATION_RAY_MARGIN_FLOOR_SLOTS = 1.5
# Boundary ray overshoot when straightening colinear junction approaches (~30 m at z14).
STATION_APPROACH_RAY_MARGIN_SLOTS = 2.2
# Max gap for sliding stations onto hubs and sampling boundary snap candidates (~40 m at z14).
STATION_SLIDE_GAP_SLOTS = 3.0
# Overshoot trim radius and minimum transect search radius floor (~120 m at z14).
STATION_SEARCH_RADIUS_FLOOR_SLOTS = 8.5
# Station search reach in Route Slots and ground-metre floor for urban bands.
STATION_SEARCH_DIST_SLOTS = 6.5
STATION_SEARCH_DIST_FLOOR_M = 150.0
# Extra length allowed when turning a pill off its cross-section to reach one more connection.
STATION_TURN_EXTRA_SLOTS = 1.0
# Share of the cap radius within which a turned pill must pass each route, so none just grazes it.
STATION_TURN_REACH_FRAC = 0.5
# Spacing between the endpoints tried when turning a pill.
STATION_TURN_SAMPLE_SLOTS = 0.25
# Arc-length tolerance (metres) for treating a projected stop as sitting at a corridor's end.
CORRIDOR_END_EPS_M = 1e-3
# Least cosine between two corridors' headings (about 10 degrees) for a pill to sit at their join.
STATION_STRAIGHT_ON_MIN_COS = 0.985
# Reach from a corridor end to a Junction Curve that may anchor a junction-centered station.
STATION_JUNCTION_REACH_SLOTS = 2.0
# Extra distance from the stop allowed when moving a both-direction station off a one-way branch
# onto the trunk it splits from; larger moves would misplace stations that sit well past a split.
STATION_TRUNK_DETOUR_SLOTS = 1.0
# Legacy urban ground-metre floor for snapping a Station Catalog entry to its served stroke.
DEFAULT_STATION_SNAP_DIST_M = 500.0
# Fixed physical walking-transfer radius for GTFS connecting-stop lookup (never scaled with zoom).
GTFS_CONNECTING_STOP_RADIUS_M = 250.0
# Overlapping Station Markers sharing a station_route merge on any positive-area overlap,
# provided their stations are within walking distance: a zoomed-out or misplaced marker can
# cover one for a station many kilometres away. The King St and Charles St stations merged in
# the city Zoom Band are about 285 m apart.
STATION_MARKER_MERGE_MAX_STATION_DIST_M = 400.0

# Theme canvas colours used when fading Service Level strokes.
# #f4f4f1 is the light canvas background from issue #100 / the prototype; DARK_THEME_BG_COLOR is shared with overlay.py.
LIGHT_THEME_BG_COLOR = "#f4f4f1"
DARK_THEME_BG_COLOR = "#0f172a"
_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_HEX_BASE = 16
_HEX_CHANNEL_OFFSETS: tuple[int, int, int] = (0, 2, 4)
_HEX_CHANNEL_WIDTH = 2
_MAX_SRGB_BYTE = 255


def _parse_rgb_bytes(hex_color: str) -> tuple[int, int, int]:
    """Parse a 6-digit hex colour string into integer sRGB byte channels."""
    match = _HEX_COLOR_RE.match(hex_color.strip())
    if not match:
        raise ValueError(f"Expected a 6-digit hex color, got {hex_color!r}")
    raw = match.group(1)
    r, g, b = (
        int(raw[offset : offset + _HEX_CHANNEL_WIDTH], _HEX_BASE)
        for offset in _HEX_CHANNEL_OFFSETS
    )
    return (r, g, b)


def fade_hex_color(hex_color: str, bg_hex_color: str, fade: float) -> str:
    """Linearly blend *hex_color* toward *bg_hex_color* in sRGB by *fade* in ``[0, 1]``."""
    src_rgb = _parse_rgb_bytes(hex_color)
    bg_rgb = _parse_rgb_bytes(bg_hex_color)
    fade_val = float(fade)
    if fade_val < 0.0 or fade_val > 1.0:
        raise ValueError(f"fade must be in [0, 1], got {fade!r}")
    if fade_val == 0.0:
        return f"#{src_rgb[0]:02x}{src_rgb[1]:02x}{src_rgb[2]:02x}"
    inv_fade = 1.0 - fade_val
    blended = [
        max(0, min(_MAX_SRGB_BYTE, round(inv_fade * c + fade_val * bg)))
        for c, bg in zip(src_rgb, bg_rgb)
    ]
    return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"


def _transect_signed_distance(transect, geom, p0, n):
    """Return signed normal distance where *transect* intersects *geom*, or None."""
    if not transect.intersects(geom):
        return None
    inter = transect.intersection(geom)
    if inter.is_empty:
        return None
    if inter.geom_type == "Point":
        pts = (np.array([inter.x, inter.y]),)
    elif inter.geom_type == "MultiPoint":
        pts = tuple(np.array([p.x, p.y]) for p in inter.geoms)
    else:
        return None
    best_pt = min(pts, key=lambda q: abs(float(np.dot(q - p0, n))))
    return float(np.dot(best_pt - p0, n)), best_pt


def _is_dead_end_node(graph, node, routes):
    """Return True if none of *routes* continue through any junction incident to *node*."""
    return len(continuing_routes_at_node(graph, node, routes)) == 0


def _corridor_runs_straight_on(graph, node, routes, edge_centres, node_dirs):
    """Return True if all *routes* carry on in line, and nothing else joins, past *node*."""
    nbrs = [nb for nb in graph.nodes[node].get("order", ()) if fullEdge(nb) in edge_centres]
    return (
        len(nbrs) == 1
        and set(graph.edges[fullEdge(nbrs[0])]["sequence"]) == set(routes)
        and len(continuing_routes_at_node(graph, node, routes)) == len(set(routes))
        and float(np.dot(node_dirs[node], node_dirs[nbrs[0]])) <= -STATION_STRAIGHT_ON_MIN_COS
    )


def _is_one_way_edge(graph, fe, route):
    """Return True if every trip of *route* on corridor *fe* runs in the same direction."""
    signs = {sign for _, sign in graph.edges[fe].get("routes", {}).get(route, ())}
    return len(signs) == 1 and 0 not in signs


def _is_one_way_branch(graph, fe, two_way_routes):
    """Return True if *fe* carries only one direction of a route in *two_way_routes*."""
    return any(
        _is_one_way_edge(graph, fe, r)
        for r in two_way_routes & set(graph.edges[fe]["sequence"])
    )


def _nearest_split_trunk(graph, fe_branch, two_way_routes, edge_centres, cpt):
    """Return the nearest corridor to *cpt* that *fe_branch* splits from, or None.

    A trunk carries both directions of a route in *two_way_routes* that continues onto it from
    *fe_branch*.
    """
    best = None
    for node in fe_branch:
        for nb in graph.nodes[node].get("order", ()):
            fe_nb = fullEdge(nb)
            if (
                fe_nb == fe_branch
                or fe_nb not in edge_centres
                or (node, nb) not in graph.edges
            ):
                continue
            shared = two_way_routes & set(graph.edges[node, nb].get("routes", ()))
            if not any(
                _is_one_way_edge(graph, fe_branch, r)
                and not _is_one_way_edge(graph, fe_nb, r)
                for r in shared
            ):
                continue
            dist = float(edge_centres[fe_nb].distance(cpt))
            if best is None or dist < best[0]:
                best = (dist, fe_nb)
    return None if best is None else best[1]


def _split_point(graph, nodes, route, curves, overlap_tol):
    """Return ``(point, fe)`` where *route*'s two directions visibly part at one of *nodes*, or None.

    A split joins a corridor carrying both directions to one-way corridors. *curves* maps
    ``(node, node, route)`` to a drawn **Junction Curve**; curves within *overlap_tol* of each
    other still look like one line.
    """
    for node in nodes:
        fe = fullEdge(node)
        if route not in graph.edges[fe]["sequence"] or _is_one_way_edge(graph, fe, route):
            continue
        branches = []
        for nb in graph.nodes[node].get("order", ()):
            curve = curves.get((node, nb, route))
            if curve is not None and _is_one_way_edge(graph, fullEdge(nb), route):
                branches.append(curve)
        if len(branches) < 2:
            continue
        first, second = branches[:2]
        shared = first.intersection(second.buffer(overlap_tol))
        pieces = [p for p in getattr(shared, "geoms", (shared,)) if p.geom_type == "LineString"]
        start = Point(first.coords[0])
        piece = min(pieces, key=start.distance, default=None)
        if piece is None:
            return first.coords[0], fe
        return max(piece.coords, key=lambda pt: first.project(Point(pt))), fe
    return None


def _shared_split_points(graph, fe_anchor, two_way_routes, connecting, curves, cpt, overlap_tol):
    """Return ``{route: (point, fe)}`` where a station's and its connections' directions split together.

    Considers the junctions at either end of *fe_anchor* and returns the one nearest *cpt*, or an
    empty dict when no route in *connecting* splits at the same junction as the station's own.
    """
    best = None
    for node in fe_anchor:
        around = graph.nodes[node].get("order", ())
        own = {r: _split_point(graph, (node,), r, curves, overlap_tol) for r in two_way_routes}
        others = {r: _split_point(graph, around, r, curves, overlap_tol) for r in connecting}
        own = {r: val for r, val in own.items() if val is not None}
        others = {r: val for r, val in others.items() if val is not None}
        if not own or not others:
            continue
        dist = min(cpt.distance(Point(pt)) for pt, _ in own.values())
        if best is None or dist < best[0]:
            best = (dist, {**own, **others})
    return {} if best is None else best[1]


def _closer_junction_curve(junctions, sroutes, cpt, centre_geom, end_idx, slot_width):
    """Return the served **Junction Curve** at one corridor end passing nearest *cpt*, or None.

    The curve must pass closer to *cpt* than *centre_geom* does.
    """
    end_pt = Point(centre_geom.coords[0 if end_idx == 0 else -1])
    max_dist = float(centre_geom.distance(cpt)) - STATION_MATCH_TOL_SLOTS * slot_width
    best = None
    for item in junctions:
        if item.route not in sroutes:
            continue
        dist = float(item.geometry.distance(cpt))
        if (
            dist < max_dist
            and float(item.geometry.distance(end_pt))
            <= STATION_JUNCTION_REACH_SLOTS * slot_width
            and (best is None or dist < best[0])
        ):
            best = (dist, item.geometry)
    return None if best is None else best[1]


def _has_station_interline(graph, node, nb, sroutes) -> bool:
    """Return True if two different station routes hand off to each other between *node* and *nb*."""
    if (node, nb) not in graph.edges:
        return False
    return any(
        r1 != r2 and r1 in sroutes and r2 in sroutes
        for (_, r1), (_, r2) in graph.edges[node, nb].get("interlines", {})
    )


def _find_head_to_head_hub(
    graph,
    fe_anchor,
    centre_geom,
    proj_s,
    sroutes,
    edge_centres,
    max_dist=150.0,
    max_gap=40.0,
    cpt=None,
    max_two_sided_gap=None,
    slot_width: float | None = None,
):
    """Return ``(node, nb, fe_opp)`` if *fe_anchor* meets an opposing bundle at a terminal hub."""
    two_sided_tol = 10.0 if slot_width is None else STATION_TIP_MATCH_TOL_SLOTS * slot_width
    seq_a = graph.edges[fe_anchor]["sequence"]
    d_anchor_cpt = float(centre_geom.distance(cpt)) if cpt is not None else None
    best = None
    for idx, node in enumerate(fe_anchor):
        dist_to_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
        if dist_to_end > max_dist:
            continue
        nbrs = graph.nodes[node].get("order", ())
        for nb in nbrs:
            fe_opp = fullEdge(nb)
            if fe_opp == fe_anchor or fe_opp not in edge_centres:
                continue
            handoff = _has_station_interline(graph, node, nb, sroutes)
            # A third arm makes the node an ordinary intersection, unless the station's
            # own routes hand off to each other across it.
            if len(nbrs) != 1 and not handoff:
                continue
            seq_b = graph.edges[fe_opp]["sequence"]
            if not seq_b:
                continue
            term_a = set(seq_a) - continuing_routes_at_node(graph, node, seq_a)
            term_b = set(seq_b) - continuing_routes_at_node(graph, nb, seq_b)
            if not (
                handoff
                or (term_a & sroutes)
                or (term_b & sroutes)
                or (term_a and term_b)
            ):
                continue

            cg_opp = edge_centres[fe_opp]
            p_a = np.array(centre_geom.coords[0 if idx == 0 else -1], dtype=float)
            p_b = np.array(cg_opp.coords[0 if nb == fe_opp[0] else -1], dtype=float)
            gap = float(np.linalg.norm(p_b - p_a))
            eff_max_gap = max_gap
            if term_a and term_b and max_two_sided_gap is not None:
                # A colinear interline handoff between two of the station's own routes
                # belongs at the hub midpoint even when trim shifts it farther from the stop.
                if handoff:
                    eff_max_gap = max(eff_max_gap, max_two_sided_gap)
                elif cpt is not None:
                    mid_pt = Point(0.5 * (p_a + p_b))
                    if float(mid_pt.distance(cpt)) <= d_anchor_cpt + two_sided_tol:
                        eff_max_gap = max(eff_max_gap, max_two_sided_gap)
            if gap > eff_max_gap:
                continue
            t_a = _tangent_at_dist(centre_geom, 0.0 if idx == 0 else centre_geom.length)
            t_b = _tangent_at_dist(cg_opp, 0.0 if nb == fe_opp[0] else cg_opp.length)
            if abs(float(np.dot(t_a, t_b))) < 0.85:
                continue
            if best is None or dist_to_end < best[0]:
                best = (dist_to_end, node, nb, fe_opp)
    return None if best is None else best[1:]


@dataclass
class RouteStroke:
    """A single planar offset polyline for one transit route along a street corridor."""

    route: str
    geometry: LineString
    stroke_color: str
    stroke_width: float
    stroke_opacity: float = 1
    service_level: str | None = None
    route_service_level: str | None = None
    stopping_pattern: str | None = None
    agency: str | None = None
    stroke_color_dark: str | None = None
    sort_key: float = 0.0
    taper: bool = False


@dataclass
class JunctionCurve:
    """A planar connecting polyline bridging two corridor endpoints at a junction."""

    route: str
    geometry: LineString
    stroke_color: str
    stroke_width: float
    stroke_opacity: float = 1
    angles: str = ""
    interline: tuple[str, str] | None = None
    service_level: str | None = None
    route_service_level: str | None = None
    stopping_pattern: str | None = None
    agency: str | None = None
    stroke_color_dark: str | None = None
    sort_key: float = 0.0
    taper: bool = False


def _natural_route_label_key(label: str) -> tuple[int, int, str]:
    """Order numeric route labels before alphabetic ones in natural ascending order."""
    if label.isdigit():
        return (0, int(label), label)
    return (1, 0, label)


def assign_route_sort_keys(
    items: Sequence[RouteStroke | JunctionCurve],
    route_order: str | Sequence[str] = ROUTE_ORDER_FREQUENT_FIRST,
    *,
    route_metadata: Mapping[str, Mapping[str, object]] | None = None,
    route_service_levels: Mapping[str, str] | None = None,
    service_level_rank: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Assign a unique ascending MapLibre ``line-sort-key`` per route and apply it to *items*.

    Higher values draw on top in MapLibre ``line-sort-key``. Under ``"frequent_first"``,
    more frequent Service Levels (lower ``service_level_rank``) receive higher keys;
    ``"least_frequent_first"`` reverses that order; a custom sequence places listed routes
    on top in listed order (matching ``route_id``, ``route_short_name``, or a numeric
    range such as ``"200-299"``), followed by unlisted routes in ``"frequent_first"`` order.
    """
    max_width_by_route: dict[str, float] = {}
    for item in items:
        rid = str(item.route)
        prev = max_width_by_route.get(rid)
        width = float(item.stroke_width)
        if prev is None or width > prev:
            max_width_by_route[rid] = width

    routes = list(max_width_by_route.keys())
    if not routes:
        return {}

    meta = route_metadata if route_metadata is not None else {}
    unranked = len(service_level_rank) if service_level_rank else 0

    def _short_name(rid: str) -> str:
        info = meta.get(rid, {})
        raw = info.get("route_short_name")
        return str(raw).strip() if raw is not None else ""

    def _frequent_key(rid: str) -> tuple[int, float, tuple[int, int, str], str]:
        lvl = route_service_levels.get(rid) if route_service_levels else None
        lvl_rank = (
            service_level_rank.get(lvl, unranked)
            if service_level_rank and lvl is not None
            else unranked
        )
        short = _short_name(rid) or rid
        return (lvl_rank, -max_width_by_route[rid], _natural_route_label_key(short), rid)

    if isinstance(route_order, str):
        ordered_top_to_bottom = sorted(routes, key=_frequent_key)
        if route_order == ROUTE_ORDER_LEAST_FREQUENT_FIRST:
            ordered_top_to_bottom.reverse()
        elif route_order != ROUTE_ORDER_FREQUENT_FIRST:
            raise ValueError(
                f"Unsupported route_order {route_order!r}; expected "
                f"{ROUTE_ORDER_FREQUENT_FIRST!r}, {ROUTE_ORDER_LEAST_FREQUENT_FIRST!r}, "
                "or a sequence of route IDs/short names"
            )
    else:
        unlisted_rank = len(route_order)

        def _custom_key(rid: str) -> tuple[int, int, float, tuple[int, int, str], str]:
            idents = route_identifiers(rid, meta.get(rid, {}))
            c_rank = next(
                (
                    idx
                    for idx, entry in enumerate(route_order)
                    if any(match_route_pattern(ident, entry) for ident in idents)
                ),
                unlisted_rank,
            )
            freq_k = _frequent_key(rid)
            return (c_rank, *freq_k)

        ordered_top_to_bottom = sorted(routes, key=_custom_key)

    max_key = len(ordered_top_to_bottom) - 1
    sort_keys = {
        rid: float(max_key - idx) for idx, rid in enumerate(ordered_top_to_bottom)
    }
    for item in items:
        item.sort_key = sort_keys[str(item.route)]
    return sort_keys


# Endpoint-matching tolerance for joining Route Strokes and Junction Curves during tapering.
# Mirrors shields.py / junctions.py (0.04 * standard_slot) with a small floor so closely
# spaced parallel lanes never merge at fine zoom scales.
TAPER_ENDPOINT_TOL_SLOTS = 0.04
TAPER_ENDPOINT_TOL_MIN_M = 0.1
# Width comparison tolerance (px) below which adjacent segments count as equal width (no taper).
_WIDTH_TAPER_EPS_PX = 1e-6
# Minimum sliced sub-segment length (metres) to avoid emitting degenerate LineStrings.
_MIN_TAPER_SEG_M = 1e-6
# Minimum number of taper pieces when tapering is enabled.
_MIN_TAPER_PIECES = 1
# Multiplier on taper length used when walking ahead to detect an opposing taper on a short
# thin stretch so both tapers can be shortened symmetrically to fit.
_OPPOSING_TAPER_LOOKAHEAD_FACTOR = 2.0
# Minimum |cosine| between two strokes' directions (about 25 degrees) for one to count as running
# alongside a taper piece; strokes crossing at a steeper angle do not limit its width.
_TAPER_NEIGHBOUR_MIN_COS = 0.9
# Where along each taper piece the room beside it is measured (start, middle, end).
_TAPER_CLEARANCE_SAMPLES = (0.0, 0.5, 1.0)
# Arc distance (m) either side of a point used to measure a stroke's direction there.
_TAPER_TANGENT_STEP_M = 0.5
# Spacing, as a fraction of the taper length, of the points along a shifted fork branch.
_FORK_SAMPLE_FRACTION = 1.0 / 16.0
# How far down two branches, in taper lengths, to look for the point where they have parted.
_FORK_SEARCH_FACTOR = 10.0
# Share of the way each branch of a fork is biased towards the wide line's edge. At 1 the line
# keeps its full width until the branches part; at 0 both taper about their own centrelines.
_FORK_BIAS = 0.5
# Shortest length over which a fork branch returns to its own line, per metre of shift.
_FORK_RETURN_LENGTH_PER_SHIFT = 3.0
# Vertices of a shifted branch lying within this distance (px) of its line are dropped again, so
# that densifying it does not disturb shield placement or the arc radii the audit measures.
_FORK_SIMPLIFY_PX = 0.05
# A two-way fork: its two branches, and the three line ends of the route meeting there.
_FORK_BRANCH_COUNT = 2
_FORK_LINE_COUNT = 3
# Minimum dot product between two branches' opening directions for them to form a fork.
_FORK_MIN_TANGENT_DOT = 0.5


def _cluster_line_endpoints(
    line_items: Sequence[RouteStroke | JunctionCurve],
    tol: float,
) -> tuple[dict[int, tuple[int, int]], dict[int, list[tuple[int, int]]]]:
    """Group endpoints of *line_items* within *tol* metres using spatial-hash union-find.

    Returns ``(item_nodes, node_items)`` where ``item_nodes[idx] = (start_node, end_node)``
    and ``node_items[node]`` lists ``(item_idx, end_flag)`` (``0`` for start, ``1`` for end).
    """
    points: list[tuple[float, float]] = []
    meta: list[tuple[int, int]] = []
    for idx, item in enumerate(line_items):
        geom = item.geometry
        if len(geom.coords) < _MIN_POLYLINE_PTS or float(geom.length) <= _MIN_TAPER_SEG_M:
            continue
        points.append((float(geom.coords[0][0]), float(geom.coords[0][1])))
        meta.append((idx, 0))
        points.append((float(geom.coords[-1][0]), float(geom.coords[-1][1])))
        meta.append((idx, 1))

    parent = list(range(len(points)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    cell_size = max(tol, _MIN_TAPER_SEG_M)
    buckets: dict[tuple[int, int], list[int]] = {}
    for pt_idx, (x, y) in enumerate(points):
        cx = math.floor(x / cell_size)
        cy = math.floor(y / cell_size)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other_idx in buckets.get((cx + dx, cy + dy), ()):
                    ox, oy = points[other_idx]
                    if math.hypot(x - ox, y - oy) <= tol:
                        _union(pt_idx, other_idx)
        buckets.setdefault((cx, cy), []).append(pt_idx)

    item_nodes: dict[int, tuple[int, int]] = {}
    node_items: dict[int, list[tuple[int, int]]] = {}
    tmp_nodes: dict[int, dict[int, int]] = {}
    for pt_idx, (item_idx, end_flag) in enumerate(meta):
        root = _find(pt_idx)
        tmp_nodes.setdefault(item_idx, {})[end_flag] = root
        node_items.setdefault(root, []).append((item_idx, end_flag))
    for item_idx, ends in tmp_nodes.items():
        if 0 in ends and 1 in ends:
            item_nodes[item_idx] = (ends[0], ends[1])
    return item_nodes, node_items


def _items_share_taper_boundary(
    item_a: RouteStroke | JunctionCurve,
    item_b: RouteStroke | JunctionCurve,
) -> bool:
    """Return True if *item_a* and *item_b* connect for width tapering (same route or Interline)."""
    if item_a.route == item_b.route:
        return True
    return (
        isinstance(item_a, JunctionCurve)
        and isinstance(item_b, JunctionCurve)
        and item_a.interline is not None
        and item_a.interline == item_b.interline
        and item_a.interline[0] != item_a.interline[1]
    )


def _is_cross_route_interline_item(item: RouteStroke | JunctionCurve) -> bool:
    return (
        isinstance(item, JunctionCurve)
        and item.interline is not None
        and item.interline[0] != item.interline[1]
    )


def _unit_tangent(geom: LineString, s: float) -> tuple[float, float]:
    """Return the unit direction of *geom* at arc length *s*."""
    a = geom.interpolate(max(0.0, s - _TAPER_TANGENT_STEP_M))
    b = geom.interpolate(min(float(geom.length), s + _TAPER_TANGENT_STEP_M))
    norm = math.hypot(b.x - a.x, b.y - a.y) or 1.0
    return (b.x - a.x) / norm, (b.y - a.y) / norm


def _width_with_room(
    item: RouteStroke | JunctionCurve,
    loc0: float,
    loc1: float,
    width: float,
    line_items: Sequence[RouteStroke | JunctionCurve],
    tree: STRtree,
    max_width: float,
    pixel_size: float,
) -> float:
    """Limit a taper piece's *width* (px) to the room beside other routes running alongside.

    Route Slots are spaced for the untapered widths, so widening a piece can draw it over a
    neighbour. Both lines' widths are scaled by the same factor at most, which keeps two
    tapers running side by side apart as well.
    """
    own = float(item.stroke_width)
    if width <= own:
        return width
    geom = item.geometry
    for share in _TAPER_CLEARANCE_SAMPLES:
        s = loc0 + share * (loc1 - loc0)
        point = geom.interpolate(s)
        tx, ty = _unit_tangent(geom, s)
        reach = _HALF_WIDTH_FACTOR * (width + max_width) * pixel_size
        for idx in tree.query(point.buffer(reach)):
            other = line_items[idx]
            if other.route == item.route:
                continue
            other_s = float(other.geometry.project(point))
            # A nearest point at an end means the other stroke is not alongside here.
            if not _MIN_TAPER_SEG_M < other_s < float(other.geometry.length) - _MIN_TAPER_SEG_M:
                continue
            ox, oy = _unit_tangent(other.geometry, other_s)
            if abs(tx * ox + ty * oy) < _TAPER_NEIGHBOUR_MIN_COS:
                continue
            gap_px = float(point.distance(other.geometry)) / pixel_size
            room = gap_px / (_HALF_WIDTH_FACTOR * (own + float(other.stroke_width)))
            width = min(width, own * max(1.0, room))
    return width


@dataclass
class _TaperWalk:
    """Planned taper starting from one wide-to-thin boundary along a same-route chain."""

    w_wide: float
    w_target: float
    desired_len: float
    eff_len: float
    entries: list[tuple[int, bool, float, float]]


@dataclass
class _ForkShift:
    """Sideways shift of one fork branch along part of one line item.

    Offsets are planar vectors sampled along the whole branch, so the items of a branch move
    together even where one meets the next at a corner.
    """

    forward: bool
    start_s: float
    profile_s: np.ndarray
    profile_offsets: np.ndarray


def _branch_chain(
    idx: int,
    end_flag: int,
    limit: float,
    line_items: Sequence[RouteStroke | JunctionCurve],
    item_nodes: Mapping[int, tuple[int, int]],
    node_items: Mapping[int, list[tuple[int, int]]],
) -> list[tuple[int, bool, float, float]]:
    """Follow one branch away from a fork while its route and width carry on unambiguously."""
    start = line_items[idx]
    forward = end_flag == 0
    visited = {idx}
    entries: list[tuple[int, bool, float, float]] = []
    s = 0.0
    while True:
        length = float(line_items[idx].geometry.length)
        entries.append((idx, forward, s, s + length))
        s += length
        if s >= limit:
            return entries
        onward = [
            (nxt, nxt_end)
            for nxt, nxt_end in node_items[item_nodes[idx][1 if forward else 0]]
            if nxt not in visited and line_items[nxt].route == start.route
        ]
        if len(onward) != 1:
            return entries
        idx, nxt_end = onward[0]
        if abs(float(line_items[idx].stroke_width) - float(start.stroke_width)) > (
            _WIDTH_TAPER_EPS_PX
        ):
            return entries
        forward = nxt_end == 0
        visited.add(idx)


def _chain_points(
    chain: Sequence[tuple[int, bool, float, float]],
    distances: np.ndarray,
    line_items: Sequence[RouteStroke | JunctionCurve],
) -> np.ndarray:
    """Return the points at *distances* along a branch chain, one row each."""
    ends = np.array([s1 for _, _, _, s1 in chain])
    owner = np.minimum(np.searchsorted(ends, distances), len(chain) - 1)
    points = np.empty((len(distances), 2))
    for pos, (idx, forward, s0, s1) in enumerate(chain):
        here = owner == pos
        if not here.any():
            continue
        local = distances[here] - s0 if forward else s1 - distances[here]
        found = shapely.line_interpolate_point(
            line_items[idx].geometry, np.maximum(local, 0.0)
        )
        points[here] = shapely.get_coordinates(found)
    return points


def _fork_shifts(
    seeds: Sequence[tuple[int, int, float]],
    walks: Sequence[_TaperWalk],
    line_items: Sequence[RouteStroke | JunctionCurve],
    item_nodes: Mapping[int, tuple[int, int]],
    node_items: Mapping[int, list[tuple[int, int]]],
    target_len: float,
    pixel_size: float,
) -> dict[int, list[_ForkShift]]:
    """Bias the two tapers of a two-way fork outward so the wide line splits in two.

    Where one wide line forks into two thinner ones that leave the same way, tapering both
    about their own centrelines draws a pinched waist before they part. Each branch is instead
    shifted ``_FORK_BIAS`` of the way towards the wide line's edge, giving the shift back,
    gradually, as the branches separate.
    """
    forks: dict[int, list[int]] = {}
    for seed_idx, (idx, end_flag, _) in enumerate(seeds):
        forks.setdefault(item_nodes[idx][end_flag], []).append(seed_idx)

    shifts: dict[int, list[_ForkShift]] = {}
    step = target_len * _FORK_SAMPLE_FRACTION
    for node, members in forks.items():
        if len(members) != _FORK_BRANCH_COUNT:
            continue
        branches = {seeds[m][0] for m in members}
        route = line_items[seeds[members[0]][0]].route
        if any(line_items[idx].route != route for idx in branches):
            continue
        meeting = [i for i, _ in node_items[node] if line_items[i].route == route]
        if len(branches) != _FORK_BRANCH_COUNT or len(meeting) != _FORK_LINE_COUNT:
            continue
        chains = [
            _branch_chain(
                seeds[m][0],
                seeds[m][1],
                _FORK_SEARCH_FACTOR * target_len,
                line_items,
                item_nodes,
                node_items,
            )
            for m in members
        ]
        reach = min(chain[-1][3] for chain in chains)
        opening_span = np.array([0.0, min(step, reach)])
        openings = [
            np.diff(_chain_points(chain, opening_span, line_items), axis=0)[0]
            for chain in chains
        ]
        norms = [math.hypot(*v) for v in openings]
        if min(norms) <= _MIN_TAPER_SEG_M:
            continue
        if float(np.dot(*openings)) < _FORK_MIN_TANGENT_DOT * norms[0] * norms[1]:
            continue

        fork_walks = [walks[m] for m in members]
        full = [_HALF_WIDTH_FACTOR * (w.w_wide - w.w_target) * pixel_size for w in fork_walks]
        samples = np.arange(0.0, reach, step)
        points = [_chain_points(chain, samples, line_items) for chain in chains]
        gaps = np.hypot(*(points[0] - points[1]).T)
        parted = np.nonzero(_HALF_WIDTH_FACTOR * gaps >= max(full))[0]
        if not len(parted):
            continue
        apart = int(parted[0])
        across = points[1][apart] - points[0][apart]
        # Positive when the second branch heads off to the left of the first.
        turn = float(openings[0][0] * across[1] - openings[0][1] * across[0])
        if turn == 0.0:
            continue
        sides = (-1.0, 1.0) if turn > 0.0 else (1.0, -1.0)

        # A branch whose sibling turns away sharply eases back instead of jogging.
        per_sample = step / _FORK_RETURN_LENGTH_PER_SHIFT
        ramp = math.ceil(_FORK_BIAS * max(full) / per_sample)
        end = min(apart + ramp, len(samples) - 1)
        profile_s = samples[: end + 1]
        for walk, chain, path, side, most in zip(fork_walks, chains, points, sides, full):
            grow = np.clip(profile_s / max(walk.eff_len, _MIN_TAPER_SEG_M), 0.0, 1.0)
            shift = _FORK_BIAS * np.clip(
                most * grow - _HALF_WIDTH_FACTOR * gaps[: end + 1], 0.0, None
            )
            shift[apart:] = 0.0
            for k in range(1, end + 1):
                shift[k] = max(shift[k], shift[k - 1] - per_sample)
            # Where a branch ends early, start easing back sooner rather than snapping.
            shift = np.minimum(shift, per_sample * np.arange(end, -1, -1))
            line = path[: end + 1 + 1]
            ahead = line[np.minimum(np.arange(end + 1) + 1, len(line) - 1)]
            behind = line[np.maximum(np.arange(end + 1) - 1, 0)]
            tangent = ahead - behind
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1), _MIN_TAPER_SEG_M)[:, None]
            left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            offsets = left * (side * shift)[:, None]
            for idx, forward, s0, _ in chain:
                if s0 >= profile_s[-1]:
                    break
                shifts.setdefault(idx, []).append(_ForkShift(forward, s0, profile_s, offsets))
    return shifts


def _shift_piece(
    piece: LineString,
    offset: float,
    item_geom: LineString,
    shifts: Sequence[_ForkShift],
    tolerance: float,
) -> LineString:
    """Move *piece*, which starts *offset* metres along *item_geom*, by its fork shifts."""
    if not shifts:
        return piece
    step = min(float(s.profile_s[1] - s.profile_s[0]) for s in shifts)
    length = float(item_geom.length)
    coords = shapely.get_coordinates(piece.segmentize(step))
    travelled = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(coords, axis=0).T))))
    u = offset + travelled
    moved = coords.copy()
    for shift in shifts:
        along = shift.start_s + (u if shift.forward else length - u)
        for axis in (0, 1):
            moved[:, axis] += np.interp(
                along, shift.profile_s, shift.profile_offsets[:, axis], left=0.0, right=0.0
            )
    if np.array_equal(moved, coords):
        return piece
    return LineString(moved).simplify(tolerance)


def apply_width_tapers(
    line_items: Sequence[RouteStroke | JunctionCurve],
    config: LayoutConfig,
    *,
    taper_length_px: float = TAPER_LENGTH_PX,
    taper_piece_count: int = TAPER_PIECE_COUNT,
) -> list[RouteStroke | JunctionCurve]:
    """Split the thinner side of each width change into shrinking solid taper pieces.

    Where a route's drawn width drops (straight Corridor, curve, split, or cross-route Interline
    midpoint), the wider side keeps its full width right up to the change and the thinner side
    tapers over ``taper_length_px * config.pixel_size`` metres in ``taper_piece_count`` pieces
    marked ``taper=True`` so dashes and fades begin where the taper ends. Short thin stretches
    that cannot hold tapers at both ends shorten both proportionally to fit. Equal-width level
    changes produce no taper. Where a line forks into two thinner branches, both are biased
    outward so it reads as splitting in two (see ``_fork_shifts``).
    """
    if not line_items or taper_length_px <= 0.0 or taper_piece_count < _MIN_TAPER_PIECES:
        return list(line_items)
    target_len = float(taper_length_px) * float(config.pixel_size)
    if target_len <= _MIN_TAPER_SEG_M:
        return list(line_items)
    n_pieces = int(taper_piece_count)
    endpoint_tol = max(
        TAPER_ENDPOINT_TOL_MIN_M,
        TAPER_ENDPOINT_TOL_SLOTS * float(config.standard_slot),
    )

    item_nodes, node_items = _cluster_line_endpoints(line_items, endpoint_tol)
    if not item_nodes:
        return list(line_items)

    # Identify every wide-to-thin start boundary (at most one per (item_idx, end_flag)).
    seeds: list[tuple[int, int, float]] = []
    for node, connected in node_items.items():
        if len(connected) < _MIN_POLYLINE_PTS:
            continue
        for idx_thin, end_flag in connected:
            item_thin = line_items[idx_thin]
            w_wide = item_thin.stroke_width
            for idx_other, _ in connected:
                if idx_other == idx_thin:
                    continue
                item_other = line_items[idx_other]
                if _items_share_taper_boundary(item_thin, item_other):
                    if item_other.stroke_width > w_wide:
                        w_wide = item_other.stroke_width
            if w_wide > item_thin.stroke_width + _WIDTH_TAPER_EPS_PX:
                seeds.append((idx_thin, end_flag, w_wide))

    if not seeds:
        return list(line_items)

    # Index seed endpoints so opposing tapers starting from a node stop before entering each other.
    seed_endpoints = {(idx_start, end_start) for idx_start, end_start, _ in seeds}

    # Walk each seed forward along same-route, same-width segments (stopping at branches or
    # width changes), looking ahead far enough to detect an opposing taper on a short stretch.
    lookahead_len = _OPPOSING_TAPER_LOOKAHEAD_FACTOR * target_len
    walks: list[_TaperWalk] = []
    for idx_start, end_start, w_wide in seeds:
        start_item = line_items[idx_start]
        w_target = float(start_item.stroke_width)
        route = start_item.route
        cur_idx = idx_start
        forward = end_start == 0
        visited = {cur_idx}
        entries: list[tuple[int, bool, float, float]] = []
        cum_s = 0.0
        while True:
            cur_item = line_items[cur_idx]
            seg_len = float(cur_item.geometry.length)
            entries.append((cur_idx, forward, cum_s, cum_s + seg_len))
            cum_s += seg_len
            if cum_s >= lookahead_len:
                break
            exit_node = item_nodes[cur_idx][1 if forward else 0]
            cont_same: list[tuple[int, int]] = []
            hit_other_width = False
            for nxt_idx, nxt_end in node_items.get(exit_node, ()):
                if nxt_idx in visited:
                    continue
                nxt_item = line_items[nxt_idx]
                if nxt_item.route != route:
                    if _is_cross_route_interline_item(cur_item) and _items_share_taper_boundary(
                        cur_item, nxt_item
                    ):
                        hit_other_width = True
                    continue
                if abs(float(nxt_item.stroke_width) - w_target) <= _WIDTH_TAPER_EPS_PX:
                    cont_same.append((nxt_idx, nxt_end))
                else:
                    hit_other_width = True
            if hit_other_width:
                break
            if len(cont_same) == 1:
                next_pair = cont_same[0]
            elif isinstance(cur_item, JunctionCurve):
                # At a wye split or merge, a thin-to-thin sibling Junction Curve shares the
                # endpoint; continue onto the sole Route Stroke unless an opposing taper starts
                # from this node (same-direction merging tapers merge cleanly on the stem).
                cont_strokes = [
                    pair for pair in cont_same if isinstance(line_items[pair[0]], RouteStroke)
                ]
                has_opposing_taper = any(
                    (pair[0], pair[1]) in seed_endpoints for pair in cont_same
                )
                if len(cont_strokes) == 1 and not has_opposing_taper:
                    next_pair = cont_strokes[0]
                else:
                    break
            else:
                break
            cur_idx, nxt_end = next_pair
            forward = nxt_end == 0
            visited.add(cur_idx)
        eff_len = min(target_len, cum_s)
        walks.append(
            _TaperWalk(
                w_wide=float(w_wide),
                w_target=w_target,
                desired_len=eff_len,
                eff_len=eff_len,
                entries=entries,
            )
        )

    # Shorten opposing tapers that meet on the same thin stretch so they never overlap.
    walk_entry_by_item: dict[int, list[tuple[int, bool, float]]] = {}
    for w_idx, walk in enumerate(walks):
        for item_idx, forward, s0, _ in walk.entries:
            walk_entry_by_item.setdefault(item_idx, []).append((w_idx, forward, s0))

    paired_min_span: dict[tuple[int, int], float] = {}
    for item_idx, users in walk_entry_by_item.items():
        if len(users) < _MIN_POLYLINE_PTS:
            continue
        item_len = float(line_items[item_idx].geometry.length)
        for pos_a, (wa, fwd_a, s0_a) in enumerate(users):
            for wb, fwd_b, s0_b in users[pos_a + 1 :]:
                if wa == wb or fwd_a == fwd_b:
                    continue
                span_len = s0_a + item_len + s0_b
                pair_key = (wa, wb) if wa < wb else (wb, wa)
                prev = paired_min_span.get(pair_key)
                if prev is None or span_len < prev:
                    paired_min_span[pair_key] = span_len

    for (wa, wb), span_len in sorted(paired_min_span.items()):
        walk_a, walk_b = walks[wa], walks[wb]
        combined = walk_a.eff_len + walk_b.eff_len
        if combined > span_len and combined > _MIN_TAPER_SEG_M:
            scale = max(0.0, span_len / combined)
            walk_a.eff_len *= scale
            walk_b.eff_len *= scale

    shifts = _fork_shifts(
        seeds, walks, line_items, item_nodes, node_items, target_len, float(config.pixel_size)
    )

    simplify_len = _FORK_SIMPLIFY_PX * float(config.pixel_size)

    # Collect taper slices in each item's own arc-length coordinate frame.
    item_slices: dict[int, list[tuple[float, float, float]]] = {}
    tree = STRtree([item.geometry for item in line_items])
    max_width = max(float(item.stroke_width) for item in line_items)
    for walk in walks:
        if walk.eff_len <= _MIN_TAPER_SEG_M:
            continue
        piece_step = walk.eff_len / float(n_pieces)
        for k in range(n_pieces):
            p_start = piece_step * float(k)
            p_end = piece_step * float(k + 1)
            frac = float(k + 1) / float(n_pieces + 1)
            w_piece = walk.w_wide + (walk.w_target - walk.w_wide) * frac
            for item_idx, forward, s0, s1 in walk.entries:
                if s0 >= walk.eff_len - _MIN_TAPER_SEG_M:
                    break
                ov0 = max(p_start, s0)
                ov1 = min(p_end, s1)
                if ov1 - ov0 <= _MIN_TAPER_SEG_M:
                    continue
                seg_len = s1 - s0
                if forward:
                    loc0 = ov0 - s0
                    loc1 = ov1 - s0
                else:
                    loc0 = seg_len - (ov1 - s0)
                    loc1 = seg_len - (ov0 - s0)
                width = _width_with_room(
                    line_items[item_idx],
                    loc0,
                    loc1,
                    w_piece,
                    line_items,
                    tree,
                    max_width,
                    config.pixel_size,
                )
                item_slices.setdefault(item_idx, []).append((loc0, loc1, width))

    if not item_slices:
        return list(line_items)

    # Rebuild the final list, preserving untapered remainders with taper=False.
    out: list[RouteStroke | JunctionCurve] = []
    for item_idx, item in enumerate(line_items):
        slices = item_slices.get(item_idx, [])
        item_shifts = shifts.get(item_idx, [])
        geom = item.geometry
        if not slices:
            if item_shifts:
                item = replace(item, geometry=_shift_piece(geom, 0.0, geom, item_shifts, simplify_len))
            out.append(item)
            continue
        item_len = float(geom.length)
        # Merge potentially overlapping slices (e.g. same-direction merging tapers on a stem)
        # via a breakpoint sweep, keeping the wider width where two slices overlap.
        raw_breaks = [0.0, item_len]
        clamped_slices: list[tuple[float, float, float]] = []
        for loc0, loc1, w_piece in slices:
            c0 = max(0.0, min(item_len, loc0))
            c1 = max(c0, min(item_len, loc1))
            if c1 - c0 > _MIN_TAPER_SEG_M:
                clamped_slices.append((c0, c1, w_piece))
                raw_breaks.append(c0)
                raw_breaks.append(c1)
        raw_breaks.sort()
        breaks: list[float] = []
        for bp in raw_breaks:
            if not breaks or bp - breaks[-1] > _MIN_TAPER_SEG_M:
                breaks.append(bp)

        parts: list[tuple[float, float, float, bool]] = []
        for a, b in zip(breaks, breaks[1:]):
            if b - a <= _MIN_TAPER_SEG_M:
                continue
            mid = _HALF_WIDTH_FACTOR * (a + b)
            covering_widths = [w for c0, c1, w in clamped_slices if c0 <= mid <= c1]
            if covering_widths:
                width = max(covering_widths)
                is_taper = True
            else:
                width = float(item.stroke_width)
                is_taper = False
            if (
                parts
                and parts[-1][3] == is_taper
                and abs(parts[-1][2] - width) <= _WIDTH_TAPER_EPS_PX
            ):
                prev_a, _, prev_w, prev_t = parts[-1]
                parts[-1] = (prev_a, b, prev_w, prev_t)
            else:
                parts.append((a, b, width, is_taper))

        emitted = False
        for a, b, width, is_taper in parts:
            sub_geom = substring(geom, a, b)
            if (
                not isinstance(sub_geom, LineString)
                or len(sub_geom.coords) < _MIN_POLYLINE_PTS
                or float(sub_geom.length) <= _MIN_TAPER_SEG_M
            ):
                continue
            out.append(
                replace(
                    item,
                    geometry=_shift_piece(sub_geom, a, geom, item_shifts, simplify_len),
                    stroke_width=float(width),
                    taper=is_taper,
                )
            )
            emitted = True
        if not emitted:
            out.append(item)

    return out


def apply_service_level_fades(
    items: Sequence[RouteStroke | JunctionCurve],
    service_levels: Sequence[ServiceLevelConfig] | None,
) -> None:
    """Fade each stroke/curve toward light and dark backgrounds when its Service Level fades.

    Taper pieces are kept solid and unfaded so fade begins where the taper ends.
    """
    level_fades = (
        {lvl.name: float(lvl.fade) for lvl in service_levels if lvl.fade > 0.0}
        if service_levels
        else {}
    )
    if not level_fades:
        for item in items:
            item.stroke_color_dark = None
        return
    for item in items:
        if item.taper:
            item.stroke_color_dark = None
            continue
        fade = (
            level_fades.get(item.service_level, 0.0)
            if item.service_level is not None
            else 0.0
        )
        if fade > 0.0:
            base_color = item.stroke_color
            item.stroke_color = fade_hex_color(base_color, LIGHT_THEME_BG_COLOR, fade)
            item.stroke_color_dark = fade_hex_color(
                base_color, DARK_THEME_BG_COLOR, fade
            )
        else:
            item.stroke_color_dark = None


@dataclass
class StationMarker:
    """A planar station pill or circular hub polygon spanning its served and connecting routes."""

    name: str
    polygon: Polygon
    stop_ids: list[str]
    station_routes: list[str]
    routes: list[str]
    stroke_color: str = "#1e293b"
    stroke_width: float = 2
    stroke_opacity: float = 1
    fill_color: str = "#ffffff"
    fill_opacity: float = 1
    marker_kind: str = "pill"
    corridor_angle_deg: float = 0.0
    pill_half_len_m: float = 0.0
    is_hub: bool = False
    sort_key: float = 0.0
    merged_names: tuple[str, ...] = ()


def _pipe_delimited(values) -> str:
    if not values:
        return ""
    return "|" + "|".join(str(v) for v in values) + "|"


@dataclass
class MapScene:
    """Planar (UTM) transit map scene before WGS84 projection and GeoJSON export."""

    strokes: list[RouteStroke]
    junctions: list[JunctionCurve]
    stations: list[StationMarker]
    utm: pyproj.Proj
    band_name: str | None = None
    reference_zoom: float | None = None
    pixel_size: float | None = None
    shields: list[RouteShield] = field(default_factory=list)
    labels: list[StationLabel] = field(default_factory=list)
    stop_dots: list[StopDot] = field(default_factory=list)
    shield_rotate: bool = True

    def to_geojson(self):
        """Project this planar scene to WGS84 and return a GeoJSON FeatureCollection dict."""
        features = []
        line_entries: list[tuple[float, int, dict[str, object]]] = []
        for stroke in self.strokes:
            coords = [list(self.utm(*c, inverse=True)) for c in stroke.geometry.coords]
            props = {
                "kind": "stroke",
                "stroke-width": stroke.stroke_width,
                "stroke": stroke.stroke_color,
                "stroke-opacity": stroke.stroke_opacity,
                "route": stroke.route,
                "sort_key": stroke.sort_key,
            }
            if stroke.service_level is not None:
                props["service_level"] = stroke.service_level
            if stroke.route_service_level is not None:
                props["route_service_level"] = stroke.route_service_level
            if stroke.stopping_pattern is not None:
                props["stopping_pattern"] = stroke.stopping_pattern
            if stroke.stroke_color_dark is not None:
                props["stroke_dark"] = stroke.stroke_color_dark
            if stroke.agency is not None:
                props["agency"] = stroke.agency
            if stroke.taper:
                props["taper"] = True
            line_entries.append(
                (
                    float(stroke.sort_key),
                    0,
                    {
                        "type": "Feature",
                        "properties": props,
                        "geometry": {"type": "LineString", "coordinates": coords},
                    },
                )
            )

        for curve in self.junctions:
            coords = [list(self.utm(*c, inverse=True)) for c in curve.geometry.coords]
            props = {
                "kind": "junction",
                "stroke-width": curve.stroke_width,
                "stroke": curve.stroke_color,
                "stroke-opacity": curve.stroke_opacity,
                "route": curve.route,
                "junction": True,
                "angles": curve.angles,
                "sort_key": curve.sort_key,
            }
            if curve.interline is not None:
                props["interline"] = f"{curve.interline[0]}<->{curve.interline[1]}"
            if curve.service_level is not None:
                props["service_level"] = curve.service_level
            if curve.route_service_level is not None:
                props["route_service_level"] = curve.route_service_level
            if curve.stopping_pattern is not None:
                props["stopping_pattern"] = curve.stopping_pattern
            if curve.stroke_color_dark is not None:
                props["stroke_dark"] = curve.stroke_color_dark
            if curve.agency is not None:
                props["agency"] = curve.agency
            if curve.taper:
                props["taper"] = True
            line_entries.append(
                (
                    float(curve.sort_key),
                    1,
                    {
                        "type": "Feature",
                        "properties": props,
                        "geometry": {"type": "LineString", "coordinates": coords},
                    },
                )
            )

        line_entries.sort(key=lambda entry: (entry[0], entry[1]))
        features.extend(entry[2] for entry in line_entries)

        for station in self.stations:
            ring_coords = [
                list(self.utm(*c, inverse=True)) for c in station.polygon.exterior.coords
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "station",
                        "station": True,
                        "name": station.name,
                        "stop_ids": station.stop_ids,
                        "station_routes": station.station_routes,
                        "routes": station.routes,
                        "stroke": station.stroke_color,
                        "stroke-width": station.stroke_width,
                        "stroke-opacity": station.stroke_opacity,
                        "fill": station.fill_color,
                        "fill-opacity": station.fill_opacity,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring_coords]},
                }
            )

        for shield in self.shields:
            coords = [list(self.utm(*c, inverse=True)) for c in shield.geometry.coords]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "shield",
                        "band": shield.band,
                        "route": shield.route,
                        "label": shield.label,
                        "color": shield.color,
                        "text_color": shield.text_color,
                        "stroke-width": shield.stroke_width,
                        "sort_key": shield.sort_key,
                    },
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )

        for dot in self.stop_dots:
            routes_list = [str(r) for r in (dot.routes or (dot.route,))]
            props: dict[str, object] = {
                "kind": "stop_dot",
                "band": dot.band or self.band_name,
                "route": dot.route,
                "routes_pipe": "|" + "|".join(routes_list) + "|",
                "routes_json": json.dumps(routes_list, separators=(",", ":")),
                "stop_name": dot.stop_name,
                "line_width": dot.line_width,
                "stroke": dot.stroke_color,
            }
            if dot.stroke_color_dark is not None:
                props["stroke_dark"] = dot.stroke_color_dark
            if dot.service_level is not None:
                props["service_level"] = dot.service_level
            if dot.stopping_pattern is not None:
                props["stopping_pattern"] = dot.stopping_pattern
            if dot.agency is not None:
                props["agency"] = dot.agency
            if dot.pill_line is not None:
                coords = [list(self.utm(*c, inverse=True)) for c in dot.pill_line.coords]
                geometry: dict[str, object] = {"type": "LineString", "coordinates": coords}
            else:
                lon, lat = self.utm(dot.point.x, dot.point.y, inverse=True)
                geometry = {"type": "Point", "coordinates": [lon, lat]}
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": geometry,
                }
            )

        for label in self.labels:
            lon, lat = self.utm(label.point.x, label.point.y, inverse=True)
            routes_list = list(label.routes)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "station",
                        "band": label.band,
                        "name": label.name,
                        "raw_name": label.raw_name,
                        "is_hub": label.is_hub,
                        "label_side": label.side,
                        "sort_key": label.sort_key,
                        "routes": routes_list,
                        "routes_pipe": _pipe_delimited(routes_list),
                        "routes_json": json.dumps(routes_list, separators=(",", ":")),
                    },
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                }
            )

        collection = {"type": "FeatureCollection", "features": features}
        if (
            self.band_name is not None
            or self.reference_zoom is not None
            or self.pixel_size is not None
        ):
            collection["jarrett"] = {
                "version": 1,
                "band": self.band_name,
                "reference_zoom": self.reference_zoom,
                "pixel_size": self.pixel_size,
                "shield_rotate": self.shield_rotate,
            }
        return collection


# Minimum vertices required for a polyline to have distinct start and end endpoints.
_MIN_POLYLINE_PTS = 2


def _line_pts(item):
    return [np.array(c, dtype=float) for c in item.geometry.coords]


def _handoff_route_stroke_width(
    line_items, route, handoff_pt, match_tol: float, config: LayoutConfig
) -> float:
    """Return the stroke width of *route*'s segment touching closest to *handoff_pt*."""
    best = None
    for item in line_items:
        if item.route != route:
            continue
        pts = _line_pts(item)
        if len(pts) < _MIN_POLYLINE_PTS:
            continue
        dist = min(
            float(np.linalg.norm(pts[0] - handoff_pt)),
            float(np.linalg.norm(pts[-1] - handoff_pt)),
        )
        if dist <= match_tol and (best is None or dist < best[0]):
            best = (dist, item.stroke_width)
    if best is None:
        return config.whole_route_line_thickness(route)
    return best[1]


def _walk_route_chain_to_poly(
    pts_by_idx,
    line_items,
    start_idx,
    start_end,
    poly,
    max_path_len=None,
    endpoint_tol: float = 1.0,
):
    """Walk degree-1 segments of one route from *(start_idx, start_end)* back toward *poly*."""
    to_remove = set()
    cur_idx = start_idx
    cur_tip_end = start_end
    reached_poly = False
    hit_info = None
    walked_len = 0.0

    while cur_idx is not None:
        pts = pts_by_idx[cur_idx]
        ls = line_items[cur_idx].geometry
        other_pt = pts[-1] if cur_tip_end == 0 else pts[0]
        tip_p = pts[0] if cur_tip_end == 0 else pts[-1]

        if poly.contains(Point(tip_p)):
            reached_poly = True
            break

        if ls.intersects(poly):
            reached_poly = True
            hit_info = (cur_idx, cur_tip_end)
            if poly.contains(Point(other_pt)):
                to_remove.add(cur_idx)
            break

        walked_len += float(ls.length)
        if max_path_len is not None and walked_len > max_path_len:
            return set(), None, False

        to_remove.add(cur_idx)

        nbrs = []
        for idx2, pts2 in pts_by_idx.items():
            if idx2 in to_remove:
                continue
            d0 = float(np.linalg.norm(pts2[0] - other_pt))
            d1 = float(np.linalg.norm(pts2[-1] - other_pt))
            if d0 <= endpoint_tol and d1 <= endpoint_tol:
                to_remove.add(idx2)
                continue
            if d0 <= endpoint_tol:
                nbrs.append((idx2, 0))
            elif d1 <= endpoint_tol:
                nbrs.append((idx2, -1))
        if len(nbrs) != 1:
            break
        cur_idx, cur_tip_end = nbrs[0]

    return to_remove, hit_info, reached_poly


def _trim_dead_end_tail_at_station(
    line_items,
    route,
    tip_pt,
    poly,
    *,
    endpoint_tol: float = 1.0,
    match_tol: float = 5.0,
):
    """Trim a route's dead-end tail past *poly* starting from dangling tip *tip_pt*."""
    r_indices = [
        idx for idx, item in enumerate(line_items) if item is not None and item.route == route
    ]
    if not r_indices:
        return set()

    pts_by_idx = {idx: _line_pts(line_items[idx]) for idx in r_indices}

    best_start = None
    for idx, pts in pts_by_idx.items():
        for end_i, p in ((0, pts[0]), (-1, pts[-1])):
            d = float(np.linalg.norm(p - tip_pt))
            if best_start is None or d < best_start[0]:
                best_start = (d, idx, end_i)
    if best_start is None or best_start[0] > match_tol:
        return set()

    to_remove, _, reached_poly = _walk_route_chain_to_poly(
        pts_by_idx,
        line_items,
        best_start[1],
        best_start[2],
        poly,
        endpoint_tol=endpoint_tol,
    )
    if not reached_poly or len(to_remove) >= len(r_indices):
        return set()
    return to_remove


def _shift_interline_handoff_to_station(
    line_items,
    r_near,
    r_far,
    handoff_pt,
    poly,
    r_line,
    config: LayoutConfig,
    *,
    start_item=None,
    other_station_polys=(),
    max_path_len: float | None = None,
    endpoint_tol: float = 1.0,
    match_tol: float = 5.0,
):
    """Shift an interline handoff ``r_near <-> r_far`` to meet right inside *poly*."""
    r_indices = [idx for idx, item in enumerate(line_items) if item.route == r_near]
    if not r_indices:
        return False

    pts_by_idx = {idx: _line_pts(line_items[idx]) for idx in r_indices}

    cur_idx = None
    cur_end = None
    if start_item is not None:
        for idx in r_indices:
            if line_items[idx] is start_item:
                pts = pts_by_idx[idx]
                d0 = float(np.linalg.norm(pts[0] - handoff_pt))
                d1 = float(np.linalg.norm(pts[-1] - handoff_pt))
                if min(d0, d1) <= match_tol:
                    cur_idx = idx
                    cur_end = 0 if d0 <= d1 else -1
                break

    if cur_idx is None:
        best_start = None
        for idx, pts in pts_by_idx.items():
            for end_i, p in ((0, pts[0]), (-1, pts[-1])):
                d = float(np.linalg.norm(p - handoff_pt))
                if best_start is None or d < best_start[0]:
                    best_start = (d, idx, end_i)
        if best_start is None or best_start[0] > match_tol:
            return False
        cur_idx = best_start[1]
        cur_end = best_start[2]

    chain = []
    visited = set()
    split_info = None
    walked_len = 0.0

    while cur_idx is not None:
        visited.add(cur_idx)
        pts = pts_by_idx[cur_idx]
        ls = line_items[cur_idx].geometry
        other_pt = pts[-1] if cur_end == 0 else pts[0]

        if ls.intersects(poly):
            split_info = (cur_idx, cur_end, pts, ls)
            break

        if other_station_polys and any(ls.intersects(op) for op in other_station_polys):
            return False

        walked_len += float(ls.length)
        if max_path_len is not None and walked_len > max_path_len:
            return False

        chain.append(cur_idx)
        nbrs = []
        for idx2, pts2 in pts_by_idx.items():
            if idx2 in visited:
                continue
            d0 = float(np.linalg.norm(pts2[0] - other_pt))
            d1 = float(np.linalg.norm(pts2[-1] - other_pt))
            if d0 <= endpoint_tol and d1 <= endpoint_tol:
                visited.add(idx2)
                chain.append(idx2)
                continue
            if d0 <= endpoint_tol:
                nbrs.append((idx2, 0))
            elif d1 <= endpoint_tol:
                nbrs.append((idx2, -1))
        if len(nbrs) != 1:
            break
        cur_idx, cur_end = nbrs[0]

    if split_info is None:
        return False

    sp_idx, sp_end, _, sp_ls = split_info
    far_color = config.route_hex_color(r_far)
    far_thick = _handoff_route_stroke_width(line_items, r_far, handoff_pt, match_tol, config)
    handoff_geom = Point(handoff_pt)
    far_ref = min(
        (item for item in line_items if item.route == r_far),
        key=lambda item: float(item.geometry.distance(handoff_geom)),
        default=None,
    )
    far_service_level = far_ref.service_level if far_ref is not None else None
    far_route_service_level = far_ref.route_service_level if far_ref is not None else None
    far_stopping_pattern = far_ref.stopping_pattern if far_ref is not None else None
    far_agency = far_ref.agency if far_ref is not None else None

    for idx in chain:
        item = line_items[idx]
        item.route = r_far
        item.stroke_color = far_color
        item.stroke_width = far_thick
        item.service_level = far_service_level
        item.route_service_level = far_route_service_level
        item.stopping_pattern = far_stopping_pattern
        item.agency = far_agency
    if r_line is not None and sp_ls.intersects(r_line):
        inter = sp_ls.intersection(r_line)
        if inter.geom_type == "Point":
            split_pt = inter
        elif inter.geom_type == "MultiPoint":
            split_pt = inter.geoms[0]
        else:
            split_pt = sp_ls.interpolate(sp_ls.project(poly.centroid))
    else:
        inter_poly = sp_ls.intersection(poly)
        if not inter_poly.is_empty:
            split_pt = sp_ls.interpolate(sp_ls.project(inter_poly.centroid))
        else:
            split_pt = sp_ls.interpolate(sp_ls.project(poly.centroid))

    s_split = float(sp_ls.project(split_pt))
    if 1e-3 < s_split < sp_ls.length - 1e-3:
        part_a = substring(sp_ls, 0.0, s_split)
        part_b = substring(sp_ls, s_split, sp_ls.length)
        far_geom, near_geom = (part_a, part_b) if sp_end == 0 else (part_b, part_a)
        sp_item = line_items[sp_idx]
        sp_item.geometry = near_geom
        far_item = replace(
            sp_item,
            route=r_far,
            geometry=far_geom,
            stroke_color=far_color,
            stroke_width=far_thick,
            service_level=far_service_level,
            route_service_level=far_route_service_level,
            stopping_pattern=far_stopping_pattern,
            agency=far_agency,
        )
        line_items.append(far_item)
    elif (sp_end == 0 and s_split >= sp_ls.length - 1e-3) or (
        sp_end == -1 and s_split <= 1e-3
    ):
        sp_item = line_items[sp_idx]
        sp_item.route = r_far
        sp_item.stroke_color = far_color
        sp_item.stroke_width = far_thick
        sp_item.service_level = far_service_level
        sp_item.route_service_level = far_route_service_level
        sp_item.stopping_pattern = far_stopping_pattern
        sp_item.agency = far_agency
    return True


def _corridor_angle_deg(t_vec) -> float:
    return math.degrees(math.atan2(float(t_vec[1]), float(t_vec[0]))) % 180.0


def _station_matches_name_set(station: StationRecord, names: set[str]) -> bool:
    if not names:
        return False
    if station.name.lower() in names:
        return True
    return any(part.lower() in names for part in station.merged_names)


# Physical upper cap on along-route station reach (snapping, rays, and interline shifting)
# so coarse Zoom Bands do not pull or trim distant termini across the region.
MAX_STATION_REACH_M = 500.0
# Along-route station reach floors (metres) and Route Slot multipliers (capped at MAX_STATION_REACH_M).
ALONG_ROUTE_SCALE_FLOOR_M = 150.0
ALONG_ROUTE_SCALE_SLOTS = 7.0
ALONG_ROUTE_CONN_FLOOR_M = 250.0
ALONG_ROUTE_CONN_SLOTS = 7.0
ALONG_ROUTE_CURVE_TIP_FLOOR_M = 80.0
ALONG_ROUTE_CURVE_TIP_SLOTS = 3.0
# Maximum distance (in base cap radii) from a station's GTFS point for a Junction Curve-only
# crossing to anchor an along-route station marker. Rejects distant folded/trimmed junction
# crossings (e.g. route 201 crossing route 301 141.5 m north of University Of Waterloo in city)
# while preserving crossings that lie within the marker's own cap radius.
ALONG_ROUTE_MAX_JUNC_CROSSING_CAPS = 1.0


def _build_along_route_station(
    graph,
    station: StationRecord,
    cpt,
    sroutes,
    base_cap_radius,
    station_catalog: StationCatalog,
    seg_geoms,
    line_items,
    config: LayoutConfig,
    *,
    drawn_routes: set[str] | None = None,
    is_hub: bool = False,
):
    """Build a station pill running along the station's route across perpendicular buses."""
    slot_w = config.standard_slot
    endpoint_tol = STATION_ENDPOINT_TOL_SLOTS * slot_w
    match_tol = STATION_MATCH_TOL_SLOTS * slot_w
    orig_geoms = [item.geometry for item in line_items]
    scale_dist = min(
        MAX_STATION_REACH_M, max(ALONG_ROUTE_SCALE_FLOOR_M, ALONG_ROUTE_SCALE_SLOTS * slot_w)
    )
    conn_dist = min(
        MAX_STATION_REACH_M, max(ALONG_ROUTE_CONN_FLOOR_M, ALONG_ROUTE_CONN_SLOTS * slot_w)
    )
    curve_tip_dist = min(
        MAX_STATION_REACH_M,
        max(ALONG_ROUTE_CURVE_TIP_FLOOR_M, ALONG_ROUTE_CURVE_TIP_SLOTS * slot_w),
    )

    r_parts = [
        item.geometry
        for item in line_items
        if item.route in sroutes and item.geometry.distance(cpt) <= scale_dist
    ]
    if not r_parts:
        return None, set()

    merged = linemerge(r_parts)
    if merged.geom_type == "MultiLineString":
        r_line = min(merged.geoms, key=lambda g: g.distance(cpt))
    else:
        r_line = merged

    gtfs_connecting = station_catalog.connecting_routes_for(
        station, max_dist=GTFS_CONNECTING_STOP_RADIUS_M
    )
    if drawn_routes is not None:
        gtfs_connecting &= drawn_routes
    connecting_bus = gtfs_connecting - sroutes

    s_cpt = float(r_line.project(cpt))
    max_junc_crossing_dist = ALONG_ROUTE_MAX_JUNC_CROSSING_CAPS * float(base_cap_radius)
    r_line_bounds = r_line.bounds

    # Prefer Route Stroke intersections over Junction Curve intersections, and reject
    # Junction Curve-only crossing points far from the GTFS stop (e.g. trimmed loops).
    stroke_crossings_by_route: dict[str, list[float]] = {}
    junc_crossings_by_route: dict[str, list[float]] = {}
    for item in line_items:
        r = item.route
        if r not in connecting_bus:
            continue
        ls = item.geometry
        if not _bounds_overlap(ls.bounds, r_line_bounds):
            continue
        if ls.distance(cpt) > scale_dist or not ls.intersects(r_line):
            continue
        inter = ls.intersection(r_line)
        if inter.geom_type == "Point":
            inter_pts = (inter,)
        elif inter.geom_type == "MultiPoint":
            inter_pts = tuple(inter.geoms)
        else:
            continue
        if isinstance(item, RouteStroke):
            bucket = stroke_crossings_by_route.setdefault(r, [])
            for p in inter_pts:
                bucket.append(float(r_line.project(p)))
        else:
            for p in inter_pts:
                if float(p.distance(cpt)) <= max_junc_crossing_dist:
                    junc_crossings_by_route.setdefault(r, []).append(
                        float(r_line.project(p))
                    )

    crossings_s = []
    hit_routes = set(sroutes)
    for r in sorted(connecting_bus):
        route_crossings = stroke_crossings_by_route.get(r) or junc_crossings_by_route.get(r)
        if route_crossings:
            crossings_s.extend(route_crossings)
            hit_routes.add(r)

    dangling_tips = []
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        fe = fullEdge(edge[0])
        seq = graph.edges[fe]["sequence"]
        for end_idx, node in enumerate(fe):
            cont = continuing_routes_at_node(graph, node, seq)
            for r in set(seq) - cont:
                if r not in connecting_bus:
                    continue
                g = seg_geoms.get((fe, r))
                if g is None:
                    continue
                tip = np.array(g.coords[0 if end_idx == 0 else -1], dtype=float)
                if float(np.linalg.norm(tip - np.array([cpt.x, cpt.y]))) <= conn_dist:
                    dangling_tips.append((r, fe, end_idx, tip, g))

    extended_routes = set()
    initial_hit_routes = set(hit_routes)
    curved_dangling = {}
    for r, fe, end_idx, tip, g in dangling_tips:
        if r in initial_hit_routes:
            continue
        coords = list(g.coords)
        if len(coords) < 2:
            continue
        p_prev = np.array(coords[1] if end_idx == 0 else coords[-2], dtype=float)
        d_vec = tip - p_prev
        d_len = float(np.linalg.norm(d_vec))
        if d_len < 1e-6:
            continue
        d_out = d_vec / d_len
        ray = LineString([tip, tip + scale_dist * d_out])
        pt_hit = None
        if ray.intersects(r_line):
            inter = ray.intersection(r_line)
            if inter.geom_type == "Point":
                pt_hit = np.array([inter.x, inter.y], dtype=float)
            elif inter.geom_type == "MultiPoint":
                pt_hit = min(
                    (np.array([p.x, p.y], dtype=float) for p in inter.geoms),
                    key=lambda q: float(np.linalg.norm(q - tip)),
                )
        if pt_hit is None:
            if r_line.distance(Point(tip)) <= curve_tip_dist:
                curved_dangling.setdefault(r, []).append((fe, end_idx, tip, d_out, g))
            continue

        crossings_s.append(float(r_line.project(Point(pt_hit))))
        hit_routes.add(r)
        extended_routes.add(r)

        for item in line_items:
            if not isinstance(item, RouteStroke) or item.route != r:
                continue
            fcoords = list(item.geometry.coords)
            p0_f = np.array(fcoords[0], dtype=float)
            p1_f = np.array(fcoords[-1], dtype=float)
            if float(np.linalg.norm(p0_f - tip)) <= endpoint_tol:
                item.geometry = LineString([(float(pt_hit[0]), float(pt_hit[1]))] + fcoords)
                break
            if float(np.linalg.norm(p1_f - tip)) <= endpoint_tol:
                item.geometry = LineString(fcoords + [(float(pt_hit[0]), float(pt_hit[1]))])
                break

    for r, tips_list in curved_dangling.items():
        if not crossings_s:
            continue
        s_min_cur, s_max_cur = min(crossings_s), max(crossings_s)
        mean_s = float(np.mean([r_line.project(Point(t[2])) for t in tips_list]))
        mean_tip = np.mean([t[2] for t in tips_list], axis=0)
        other_geoms = [
            item.geometry
            for item in line_items
            if item.route != r
            and item.route not in sroutes
            and item.geometry.distance(cpt) <= scale_dist
        ]

        matched_tips = []
        for fe, end_idx, tip, d_out, g in tips_list:
            for item in line_items:
                if not isinstance(item, RouteStroke) or item.route != r:
                    continue
                fpts = _line_pts(item)
                if float(np.linalg.norm(fpts[0] - tip)) <= endpoint_tol:
                    matched_tips.append((item, True, fpts, tip, d_out))
                    break
                if float(np.linalg.norm(fpts[-1] - tip)) <= endpoint_tol:
                    matched_tips.append((item, False, fpts, tip, d_out))
                    break

        best_choice = None
        for s_cand in (
            max(0.0, s_min_cur - config.standard_slot),
            min(r_line.length, s_max_cur + config.standard_slot),
        ):
            p_cand = np.array(r_line.interpolate(s_cand).coords[0], dtype=float)
            t_r = _tangent_at_dist(r_line, s_cand)
            t_in = np.array([-t_r[1], t_r[0]], dtype=float)
            if float(np.dot(t_in, p_cand - mean_tip)) < 0:
                t_in = -t_in

            updates = []
            n_cross = 0
            total_bez_len = 0.0
            for item, at_start, fpts, tip, d_out in matched_tips:
                ls_f = item.geometry
                along = float(np.dot(p_cand - tip, d_out))
                clip_back = max(0.0, STATION_RAY_MARGIN_FLOOR_SLOTS * slot_w - along)
                if (
                    clip_back > endpoint_tol
                    and ls_f.length > clip_back + STATION_TIP_MATCH_TOL_SLOTS * slot_w
                ):
                    if at_start:
                        ls_clipped = substring(ls_f, clip_back, ls_f.length)
                        base_pts = [np.array(c, dtype=float) for c in ls_clipped.coords]
                        p_curve_start = base_pts[0]
                        d_cur = base_pts[0] - base_pts[1]
                    else:
                        ls_clipped = substring(ls_f, 0.0, ls_f.length - clip_back)
                        base_pts = [np.array(c, dtype=float) for c in ls_clipped.coords]
                        p_curve_start = base_pts[-1]
                        d_cur = base_pts[-1] - base_pts[-2]
                    dn = float(np.linalg.norm(d_cur))
                    d_start = d_cur / dn if dn > 1e-6 else d_out
                else:
                    base_pts = fpts
                    p_curve_start = tip
                    d_start = d_out

                chord = float(np.linalg.norm(p_cand - p_curve_start))
                h = 0.45 * chord
                bez = _cubic_bezier_points(
                    p_curve_start,
                    p_curve_start + h * d_start,
                    p_cand - h * t_in,
                    p_cand,
                    steps=16,
                )
                bez_ls = LineString([(float(p[0]), float(p[1])) for p in bez])
                total_bez_len += bez_ls.length
                n_cross += sum(1 for og in other_geoms if bez_ls.intersects(og))
                if at_start:
                    new_pts = list(reversed(bez[1:])) + base_pts
                else:
                    new_pts = base_pts + bez[1:]
                updates.append((item, LineString([(float(p[0]), float(p[1])) for p in new_pts])))

            score = (n_cross, total_bez_len, abs(s_cand - mean_s))
            if best_choice is None or score < best_choice[0]:
                best_choice = (score, s_cand, updates)

        if best_choice is None:
            continue
        _, s_tgt, updates = best_choice
        crossings_s.append(s_tgt)
        hit_routes.add(r)
        extended_routes.add(r)
        for item, new_geom in updates:
            item.geometry = new_geom

    if not crossings_s:
        cpt_poly = r_line.interpolate(s_cpt).buffer(base_cap_radius, quad_segs=16)
        cpt_bounds = cpt_poly.bounds
        touched_bus = {
            item.route
            for item in line_items
            if item.route in connecting_bus
            and _bounds_overlap(item.geometry.bounds, cpt_bounds)
            and item.geometry.intersects(cpt_poly)
        }
        if not touched_bus:
            return None, set()
        crossings_s.append(s_cpt)
        hit_routes.update(touched_bus)

    s_min, s_max = min(crossings_s), max(crossings_s)
    if s_max - s_min < 1e-3:
        poly = r_line.interpolate(s_min).buffer(base_cap_radius, quad_segs=16)
        marker_kind = "circle"
        corridor_angle_deg = 0.0
        pill_half_len_m = float(base_cap_radius)
    else:
        spine = substring(r_line, s_min, s_max)
        poly = spine.buffer(base_cap_radius, cap_style=1, quad_segs=16)
        marker_kind = "pill"
        t_mid = _tangent_at_dist(r_line, 0.5 * (s_min + s_max))
        corridor_angle_deg = _corridor_angle_deg(t_mid)
        pill_half_len_m = 0.5 * float(spine.length) + float(base_cap_radius)

    poly_bounds = poly.bounds
    hit_routes.update(
        item.route
        for item in line_items
        if item.route in connecting_bus
        and _bounds_overlap(item.geometry.bounds, poly_bounds)
        and item.geometry.intersects(poly)
    )

    removed_indices = set()
    best_trim_by_route = {}
    for r, fe, end_idx, tip, g in dangling_tips:
        if r in hit_routes and r not in extended_routes and not poly.contains(Point(tip)):
            cand = _trim_dead_end_tail_at_station(
                line_items,
                r,
                tip,
                poly,
                endpoint_tol=endpoint_tol,
                match_tol=match_tol,
            )
            if cand:
                d_tip = float(poly.distance(Point(tip)))
                if r not in best_trim_by_route or d_tip < best_trim_by_route[r][0]:
                    best_trim_by_route[r] = (d_tip, cand)
    for _, cand in best_trim_by_route.values():
        removed_indices.update(cand)

    shifted_interlines = set()
    _shift_matching_interlines_for_poly(
        line_items,
        poly,
        r_line,
        connecting_bus,
        hit_routes,
        shifted_interlines,
        cpt,
        scale_dist,
        config,
    )

    filtered_hit = sorted(
        hit_routes if drawn_routes is None else (hit_routes & drawn_routes)
    )
    if not filtered_hit or not any(item.geometry.intersects(poly) for item in line_items):
        for item, orig_geom in zip(line_items, orig_geoms):
            item.geometry = orig_geom
        return None, set()

    marker = _make_station_marker(
        name=station.name,
        polygon=poly,
        stop_ids=station.stop_ids,
        station_routes=sorted(sroutes),
        routes=filtered_hit,
        style=config.station_marker,
        marker_kind=marker_kind,
        corridor_angle_deg=corridor_angle_deg,
        pill_half_len_m=pill_half_len_m,
        is_hub=is_hub or station.is_hub,
        sort_key=station.sort_key,
        merged_names=station.merged_names,
    )
    return marker, removed_indices


def _shift_matching_interlines_for_poly(
    line_items,
    poly,
    r_line,
    target_routes,
    hit_routes,
    shifted_global,
    dist_ref,
    max_dist: float,
    config: LayoutConfig,
    *,
    allow_any_partner_dist: float = 0.0,
    other_station_polys=(),
) -> set[str]:
    """Shift interline handoffs near *dist_ref* into *poly* for matching *target_routes*.

    When *allow_any_partner_dist* > 0, an interline where one route already hits *poly*
    and its partner is not yet at *poly* is also shifted if the handoff lies within
    *allow_any_partner_dist* of *dist_ref* (and does not cross another station).
    Returns the set of newly added partner route ids.
    """
    slot_w = config.standard_slot
    endpoint_tol = STATION_ENDPOINT_TOL_SLOTS * slot_w
    match_tol = STATION_MATCH_TOL_SLOTS * slot_w
    added_routes: set[str] = set()
    for item in list(line_items):
        if not isinstance(item, JunctionCurve) or item.interline is None:
            continue
        r1, r2 = item.interline
        il_key = tuple(sorted((r1, r2)))
        if il_key in shifted_global:
            continue
        if r1 in hit_routes and r2 not in hit_routes:
            r_near, r_far = r1, r2
        elif r2 in hit_routes and r1 not in hit_routes:
            r_near, r_far = r2, r1
        else:
            continue
        if r_far in target_routes:
            eff_max_dist = max_dist
        elif allow_any_partner_dist > 0.0:
            eff_max_dist = allow_any_partner_dist
        else:
            continue
        if item.route != r_near or item.geometry.distance(dist_ref) > eff_max_dist:
            continue
        f_pts = _line_pts(item)
        best_handoff = None
        for item2 in line_items:
            if (
                item2 is item
                or not isinstance(item2, JunctionCurve)
                or item2.interline != item.interline
                or item2.route != r_far
            ):
                continue
            f2_pts = _line_pts(item2)
            for p_a in (f_pts[0], f_pts[-1]):
                for p_b in (f2_pts[0], f2_pts[-1]):
                    d_ab = float(np.linalg.norm(p_a - p_b))
                    if d_ab <= endpoint_tol and (best_handoff is None or d_ab < best_handoff[0]):
                        best_handoff = (d_ab, p_a)
        handoff_pt = best_handoff[1] if best_handoff is not None else None
        if handoff_pt is not None and _shift_interline_handoff_to_station(
            line_items,
            r_near,
            r_far,
            handoff_pt,
            poly,
            r_line,
            config,
            start_item=item,
            other_station_polys=other_station_polys,
            max_path_len=1.5 * eff_max_dist,
            endpoint_tol=endpoint_tol,
            match_tol=match_tol,
        ):
            shifted_global.add(il_key)
            hit_routes.add(r_far)
            added_routes.add(r_far)
    return added_routes


def _shift_nearby_interlines_to_stations(
    line_items,
    stations,
    config: LayoutConfig,
    max_dist: float = 150.0,
    any_partner_dist: float = 120.0,
):
    """Shift nearby interline handoffs into a station pill when one route hits the pill."""
    if not line_items or not stations:
        return

    shifted_global = set()
    for st in stations:
        poly = st.polygon
        other_polys = tuple(st2.polygon for st2 in stations if st2 is not st)
        st_routes = set(st.routes) | set(st.station_routes)
        hit_routes = {
            item.route for item in line_items if item.geometry.intersects(poly)
        }
        added = _shift_matching_interlines_for_poly(
            line_items,
            poly,
            None,
            st_routes,
            hit_routes,
            shifted_global,
            poly,
            max_dist,
            config,
            allow_any_partner_dist=any_partner_dist,
            other_station_polys=other_polys,
        )
        if added:
            st.routes = sorted(set(st.routes) | added)


def _outward_tip_dir(pts, end_i):
    """Return unit tangent pointing outward from *pts* at *end_i* (0 or -1), or None."""
    seq = pts if end_i == 0 else list(reversed(pts))
    p_tip = seq[0]
    for p_prev in seq[1:]:
        d = p_tip - p_prev
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            return d / n
    return None


def _cap_pokes_out_far_side(pts, end_i, poly, half_width: float) -> bool:
    """True when a tip inside *poly* stops so near the side ahead that its round cap sticks out.

    Only the side the line is heading for counts. A tip that has just entered *poly* is also close
    to the boundary, but there the cap lies over the line itself.
    """
    d_out = _outward_tip_dir(pts, end_i)
    if d_out is None:
        return False
    p_tip = pts[end_i]
    return not poly.contains(LineString([p_tip, p_tip + half_width * d_out]))


def _clip_segment_at_poly(ls, poly, end_i):
    """Split *ls* at its intersection centroid with *poly*, returning ``(clipped, stub)``."""
    inter = ls.intersection(poly)
    if inter.is_empty:
        return None, None
    s_mid = float(ls.project(inter.centroid))
    if end_i == 0 and s_mid < ls.length - 1e-3:
        clipped = substring(ls, s_mid, ls.length)
        stub = substring(ls, 0.0, s_mid) if s_mid > 1e-3 else None
        return clipped, stub
    if end_i == -1 and s_mid > 1e-3:
        clipped = substring(ls, 0.0, s_mid)
        stub = substring(ls, s_mid, ls.length) if s_mid < ls.length - 1e-3 else None
        return clipped, stub
    return None, None


def _dangling_tip_other_hits(
    by_route,
    route,
    idx,
    p_tip,
    removed_indices=(),
    *,
    endpoint_tol: float = 1.0,
    midway_joins_attach: bool = False,
):
    """Return ``(is_dangling_in_route, other_hits)`` for segment endpoint *p_tip*.

    With *midway_joins_attach*, a tip also counts as attached where it meets another segment of
    *route* partway along, as a branch fillet does when it leaves its sibling junction curve.
    """
    px = float(p_tip[0])
    py = float(p_tip[1])
    tol_sq = endpoint_tol * endpoint_tol
    tip = None
    for idx2, pts2, ls2 in by_route.get(route, ()):
        if idx2 == idx or idx2 in removed_indices:
            continue
        p0 = pts2[0]
        dx0 = float(p0[0]) - px
        dy0 = float(p0[1]) - py
        if dx0 * dx0 + dy0 * dy0 <= tol_sq:
            return False, []
        p1 = pts2[-1]
        dx1 = float(p1[0]) - px
        dy1 = float(p1[1]) - py
        if dx1 * dx1 + dy1 * dy1 <= tol_sq:
            return False, []
        if midway_joins_attach:
            b0, b1, b2, b3 = ls2.bounds
            if (
                px >= b0 - endpoint_tol
                and px <= b2 + endpoint_tol
                and py >= b1 - endpoint_tol
                and py <= b3 + endpoint_tol
            ):
                if tip is None:
                    tip = Point(px, py)
                if ls2.distance(tip) <= endpoint_tol:
                    return False, []
    other_hits = []
    for r2, segs2 in by_route.items():
        if r2 == route:
            continue
        for idx2, pts2, _ in segs2:
            if idx2 in removed_indices:
                continue
            p0 = pts2[0]
            dx0 = float(p0[0]) - px
            dy0 = float(p0[1]) - py
            if dx0 * dx0 + dy0 * dy0 <= tol_sq:
                other_hits.append((r2, idx2))
                continue
            p1 = pts2[-1]
            dx1 = float(p1[0]) - px
            dy1 = float(p1[1]) - py
            if dx1 * dx1 + dy1 * dy1 <= tol_sq:
                other_hits.append((r2, idx2))
    return True, other_hits


def _adjacent_terminating_bus_lines(
    graph, edge_centres, seg_geoms, exclude_edges, adj_bus_routes, center_pt, max_dist
):
    """Return ``(route, geom)`` pairs for *adj_bus_routes* whose tip ends near *center_pt*."""
    if not adj_bus_routes:
        return []
    hits = []
    seen = set()
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        fe_adj = fullEdge(edge[0])
        if fe_adj in exclude_edges or fe_adj in seen:
            continue
        seen.add(fe_adj)
        seq_adj = graph.edges[fe_adj]["sequence"]
        cand_routes = set(seq_adj) & adj_bus_routes
        if not cand_routes:
            continue
        cg_adj = edge_centres.get(fe_adj)
        if cg_adj is None:
            continue
        for end_idx, node_adj in enumerate(fe_adj):
            term_routes = cand_routes - continuing_routes_at_node(
                graph, node_adj, seq_adj
            )
            if not term_routes:
                continue
            tip_pt = Point(cg_adj.coords[0 if end_idx == 0 else -1])
            if tip_pt.distance(center_pt) <= max_dist:
                for r in term_routes:
                    g_adj = seg_geoms.get((fe_adj, r))
                    if g_adj is not None:
                        hits.append((r, g_adj))
    return hits


def _straight_boundary_hit(p_out, d_in, poly, ray_len: float, max_reach: float):
    """Return where a straight ray from *p_out* along *d_in* first meets *poly*'s boundary."""
    inter = LineString([p_out, p_out + ray_len * d_in]).intersection(poly.boundary)
    if inter.geom_type == "Point" and not inter.is_empty:
        hit_pts = [np.array([inter.x, inter.y], dtype=float)]
    elif inter.geom_type == "MultiPoint":
        hit_pts = [np.array([p.x, p.y], dtype=float) for p in inter.geoms]
    else:
        return None
    p_hit = min(hit_pts, key=lambda q: float(np.linalg.norm(q - p_out)))
    return p_hit if float(np.linalg.norm(p_hit - p_out)) <= max_reach else None


def _stroke_pts_by_route(line_items) -> dict[str, list[list[np.ndarray]]]:
    """Group the points of every Route Stroke by route."""
    strokes_by_route: dict[str, list[list[np.ndarray]]] = {}
    for item in line_items:
        if isinstance(item, RouteStroke):
            pts = _line_pts(item)
            if len(pts) >= 2:
                strokes_by_route.setdefault(item.route, []).append(pts)
    return strokes_by_route


def _attached_stroke_dir(route_strokes, p_end, endpoint_tol: float):
    """Return the outward direction of the stroke tip nearest *p_end*, if one touches it."""
    d_in = None
    best_d = endpoint_tol
    for s_pts in route_strokes:
        for end_i, sp in ((0, s_pts[0]), (-1, s_pts[-1])):
            d_end = float(np.linalg.norm(sp - p_end))
            if d_end <= best_d:
                cand_dir = _outward_tip_dir(s_pts, end_i)
                if cand_dir is not None:
                    best_d = d_end
                    d_in = cand_dir
    return d_in


def _straighten_station_junction_approaches(
    line_items,
    stations: list[StationMarker],
    max_gap: float = 25.0,
    *,
    slot_width: float | None = None,
):
    """Enter station pills straight along the corridor tangent for colinear junction S-curves.

    Handles two cases where a junction S-curve spans a hub gap wider than the
    station pill:
    1. An interline half-curve with one endpoint inside *poly* and one outside.
    2. A full colinear junction S-curve (same-route or interline) whose two
       endpoints lie outside *poly* on opposite colinear corridor strokes and
       whose curve passes through *poly*.

    Extending straight along the attached corridor stroke tangent up to the
    pill boundary keeps visible approaches parallel and equidistant, hiding
    the lateral lane shift inside the opaque pill.
    """
    endpoint_tol = 1.0 if slot_width is None else STATION_ENDPOINT_TOL_SLOTS * slot_width
    ray_margin = 30.0 if slot_width is None else STATION_APPROACH_RAY_MARGIN_SLOTS * slot_width
    hit_margin = 10.0 if slot_width is None else STATION_TIP_MATCH_TOL_SLOTS * slot_width

    strokes_by_route = _stroke_pts_by_route(line_items)

    def _attached_dir(route: str, p_end: np.ndarray):
        return _attached_stroke_dir(strokes_by_route.get(route, ()), p_end, endpoint_tol)

    def _ray_hit_boundary(p_out: np.ndarray, d_in: np.ndarray, poly, d_poly: float):
        return _straight_boundary_hit(
            p_out, d_in, poly, d_poly + ray_margin, max_gap + hit_margin
        )

    def _approach_is_clear(item, p_out: np.ndarray, p_hit: np.ndarray, poly):
        approach_ls = LineString(
            [(float(p_out[0]), float(p_out[1])), (float(p_hit[0]), float(p_hit[1]))]
        )
        for other in line_items:
            if other is item or other.route == item.route:
                continue
            if other.geometry.distance(poly) > max_gap:
                continue
            og_vis = other.geometry.difference(poly)
            if not og_vis.is_empty and approach_ls.crosses(og_vis):
                return False
        return True

    for st in stations:
        poly = st.polygon
        for item in line_items:
            if not isinstance(item, JunctionCurve):
                continue
            if not item.geometry.intersects(poly):
                continue
            pts = _line_pts(item)
            if len(pts) < 2:
                continue
            in0 = poly.contains(Point(pts[0]))
            in1 = poly.contains(Point(pts[-1]))

            if in0 != in1:
                if item.interline is None:
                    continue
                if in1:
                    p_out, p_in = pts[0], pts[-1]
                    out_is_start = True
                else:
                    p_out, p_in = pts[-1], pts[0]
                    out_is_start = False

                d_poly = float(poly.distance(Point(p_out)))
                if d_poly <= 1e-3 or d_poly > max_gap:
                    continue
                d_in = _attached_dir(item.route, p_out)
                if d_in is None:
                    continue
                p_hit = _ray_hit_boundary(p_out, d_in, poly, d_poly)
                if p_hit is None or not _approach_is_clear(item, p_out, p_hit, poly):
                    continue
                new_coords = [p_out, p_hit, p_in] if out_is_start else [p_in, p_hit, p_out]
                item.geometry = LineString([(float(p[0]), float(p[1])) for p in new_coords])
            elif not in0 and not in1:
                p0, p1 = pts[0], pts[-1]
                d0 = float(poly.distance(Point(p0)))
                d1 = float(poly.distance(Point(p1)))
                if d0 <= 1e-3 or d1 <= 1e-3 or d0 > max_gap or d1 > max_gap:
                    continue
                dir0 = _attached_dir(item.route, p0)
                dir1 = _attached_dir(item.route, p1)
                if dir0 is None or dir1 is None:
                    continue
                # Only straighten colinear opposite-facing lane-shift S-curves, not turns.
                if float(np.dot(dir0, dir1)) > OPPOSED_APPROACH_MAX_DOT:
                    continue
                hit0 = _ray_hit_boundary(p0, dir0, poly, d0)
                hit1 = _ray_hit_boundary(p1, dir1, poly, d1)
                if hit0 is None or hit1 is None:
                    continue
                if not _approach_is_clear(item, p0, hit0, poly):
                    continue
                if not _approach_is_clear(item, p1, hit1, poly):
                    continue
                item.geometry = LineString(
                    [(float(p[0]), float(p[1])) for p in (p0, hit0, hit1, p1)]
                )


# Backwards-compatible alias for tests/callers importing the earlier name.
_straighten_station_interline_approaches = _straighten_station_junction_approaches


def _nearest_dangling_tip(by_route, route, poly, max_gap: float, endpoint_tol: float):
    """Return ``(dist, pos, idx, pts, end_i, tip)`` for *route*'s loose end nearest *poly*."""
    poly_minx, poly_miny, poly_maxx, poly_maxy = poly.bounds
    snap_minx = poly_minx - max_gap
    snap_miny = poly_miny - max_gap
    snap_maxx = poly_maxx + max_gap
    snap_maxy = poly_maxy + max_gap
    best = None
    for pos_i, (idx, pts, _) in enumerate(by_route.get(route, ())):
        for end_i, p_tip in ((0, pts[0]), (-1, pts[-1])):
            px = float(p_tip[0])
            py = float(p_tip[1])
            if (
                px < snap_minx
                or px > snap_maxx
                or py < snap_miny
                or py > snap_maxy
            ):
                continue
            tip_pt = Point(px, py)
            if poly.contains(tip_pt):
                continue
            d_poly = float(poly.distance(tip_pt))
            if not (0.0 < d_poly <= max_gap):
                continue
            if best is not None and d_poly >= best[0]:
                continue
            # A branch tip joining its route midway may still extend into the pill, so
            # only endpoint joins count as attached here.
            is_dangling, other_hits = _dangling_tip_other_hits(
                by_route, route, idx, p_tip, endpoint_tol=endpoint_tol
            )
            # Never pull an interline handoff endpoint into a station pill.
            if not is_dangling or other_hits:
                continue
            best = (d_poly, pos_i, idx, pts, end_i, p_tip)
    return best


def _pill_chord_midpoint(p, direction, poly):
    """Return the middle of the chord that the line through *p* along *direction* cuts in *poly*."""
    reach = poly.length + float(poly.distance(Point(p)))
    chord = LineString([p - reach * direction, p + reach * direction]).intersection(poly)
    if chord.geom_type != "LineString" or chord.is_empty:
        return None
    mid = chord.interpolate(_HALF_WIDTH_FACTOR, normalized=True)
    return np.array([mid.x, mid.y], dtype=float)


def _hide_blocking_lane_shifts(
    line_items,
    stations,
    gtfs_connecting_by_station,
    config: LayoutConfig,
    max_gap: float,
):
    """Move a through route's lane shift inside the pill where it blocks routes ending there.

    A route running through a station may change lanes in the gap before the pill. If other
    routes end across that gap, the shift cuts off their straight approaches and squeezes them
    all into what is left of the pill. Running the through route straight in and shifting it
    along the middle of the opaque pill lets every route keep its own lane.
    """
    slot_w = config.standard_slot
    endpoint_tol = STATION_ENDPOINT_TOL_SLOTS * slot_w
    max_reach = max_gap + STATION_TIP_MATCH_TOL_SLOTS * slot_w
    by_route = {}
    for idx, item in enumerate(line_items):
        pts = _line_pts(item)
        if len(pts) >= 2:
            by_route.setdefault(item.route, []).append((idx, pts, item.geometry))
    strokes_by_route = _stroke_pts_by_route(line_items)

    for st in stations:
        poly = st.polygon
        # Straight approaches wanted by the routes that stop short of this station.
        approaches = []
        for r in sorted(gtfs_connecting_by_station.get(st.name, set()) | set(st.station_routes)):
            if any(ls.intersects(poly) for _, _, ls in by_route.get(r, ())):
                continue
            tip = _nearest_dangling_tip(by_route, r, poly, max_gap, endpoint_tol)
            if tip is None:
                continue
            _, _, idx, pts, end_i, p_tip = tip
            d_out = _outward_tip_dir(pts, end_i)
            if d_out is None:
                continue
            p_hit = _straight_boundary_hit(p_tip, d_out, poly, max_reach, max_reach)
            if p_hit is not None:
                approaches.append((LineString([p_tip, p_hit]), line_items[idx].stroke_width))
        if not approaches:
            continue

        def _blocks(geom, width):
            visible = geom.difference(poly)
            return any(
                visible.distance(approach)
                < STATION_SNAP_CLEARANCE_FRAC
                * (_HALF_WIDTH_FACTOR * (width + other_width) + config.spacing)
                * config.pixel_size
                for approach, other_width in approaches
            )

        for item in line_items:
            if not isinstance(item, JunctionCurve) or item.interline is not None:
                continue
            if not item.geometry.intersects(poly):
                continue
            pts = _line_pts(item)
            if len(pts) < 2 or poly.contains(Point(pts[0])) == poly.contains(Point(pts[-1])):
                continue
            if not _blocks(item.geometry, item.stroke_width):
                continue
            starts_inside = poly.contains(Point(pts[0]))
            p_in, p_out = (pts[0], pts[-1]) if starts_inside else (pts[-1], pts[0])
            route_strokes = strokes_by_route.get(item.route, ())
            d_near = _attached_stroke_dir(route_strokes, p_out, endpoint_tol)
            d_far = _attached_stroke_dir(route_strokes, p_in, endpoint_tol)
            # Only a lane shift can hide inside the pill, not a turn.
            if (
                d_near is None
                or d_far is None
                or float(np.dot(d_near, d_far)) > OPPOSED_APPROACH_MAX_DOT
                or _straight_boundary_hit(p_out, d_near, poly, max_reach, max_reach) is None
            ):
                continue
            mid_near = _pill_chord_midpoint(p_out, d_near, poly)
            mid_far = _pill_chord_midpoint(p_in, d_far, poly)
            if mid_near is None or mid_far is None:
                continue
            new_pts = [p_out, mid_near, mid_far]
            # The far stroke usually reaches past the middle already; doubling back along it
            # would only draw it twice.
            if float(np.dot(mid_far - p_in, d_far)) > 0.0:
                new_pts.append(p_in)
            new_ls = LineString([(float(p[0]), float(p[1])) for p in new_pts])
            if _blocks(new_ls, item.stroke_width):
                continue
            item.geometry = new_ls if not starts_inside else LineString(new_ls.coords[::-1])


def _visible_obstacle_geom(geom, poly, min_length: float):
    """Return the exterior portion of *geom* outside *poly*, dropping slivers <= *min_length*."""
    diff = geom.difference(poly)
    if diff.is_empty:
        return None
    parts = list(diff.geoms) if hasattr(diff, "geoms") else [diff]
    kept = [p for p in parts if p.geom_type == "LineString" and p.length > min_length]
    if not kept:
        return None
    return kept[0] if len(kept) == 1 else MultiLineString(kept)


def _snap_station_dangling_tips(
    line_items,
    stations,
    gtfs_connecting_by_station,
    config: LayoutConfig,
    max_snap_gap: float,
):
    """Extend short-stopping GTFS-connected dangling bus tips cleanly into their station pill."""
    if not line_items or not stations:
        return

    slot_w = config.standard_slot
    endpoint_tol = STATION_ENDPOINT_TOL_SLOTS * slot_w
    penetration_floor = STATION_PENETRATION_FLOOR_SLOTS * slot_w
    hit_margin = STATION_TIP_MATCH_TOL_SLOTS * slot_w
    cand_margin = STATION_SLIDE_GAP_SLOTS * slot_w
    min_obstacle_len = STATION_SNAP_MIN_OBSTACLE_SLOTS * slot_w
    max_bundle_lat = STATION_SNAP_BUNDLE_MAX_LATERAL_SLOTS * slot_w
    max_bundle_along = STATION_SNAP_BUNDLE_MAX_ALONG_SLOTS * slot_w

    by_route = {}
    for idx, item in enumerate(line_items):
        pts = _line_pts(item)
        if len(pts) < 2:
            continue
        by_route.setdefault(item.route, []).append((idx, pts, item.geometry))

    for st in stations:
        poly = st.polygon
        wanted = gtfs_connecting_by_station.get(st.name, set()) | set(st.station_routes)
        if not wanted:
            continue
        cap_radius = (config.standard_line_thickness / 2.0 + config.spacing) * config.pixel_size
        cen = np.array([poly.centroid.x, poly.centroid.y], dtype=float)

        def _build_snap_ext(p_tip_local, d_out_local, p_edge_pt, straight_dir=None):
            if straight_dir is not None:
                penetration = max(penetration_floor, 0.25 * cap_radius)
                p_tgt = p_edge_pt + penetration * straight_dir
                if not poly.contains(Point(p_tgt)):
                    in_vec = cen - p_edge_pt
                    in_len = float(np.linalg.norm(in_vec))
                    p_tgt = (
                        p_edge_pt + (min(0.5 * in_len, penetration) / in_len) * in_vec
                        if in_len > 1e-6
                        else p_edge_pt
                    )
                chord = float(np.linalg.norm(p_tgt - p_tip_local))
                if chord <= 1e-3:
                    return None, 0.0
                return [p_tgt], chord

            in_vec = cen - p_edge_pt
            in_len = float(np.linalg.norm(in_vec))
            penetration = min(0.5 * in_len, max(penetration_floor, 0.25 * cap_radius))
            p_tgt = (
                p_edge_pt + (penetration / in_len) * in_vec
                if in_len > 1e-6
                else p_edge_pt
            )
            delta = p_tgt - p_tip_local
            chord = float(np.linalg.norm(delta))
            if chord <= 1e-3:
                return None, 0.0
            dir_to_tgt = delta / chord
            if d_out_local is not None and float(np.dot(d_out_local, dir_to_tgt)) < 0.995:
                h = 0.35 * chord
                end_dir = d_out_local if float(np.dot(d_out_local, dir_to_tgt)) > 0.3 else dir_to_tgt
                bez = _cubic_bezier_points(
                    p_tip_local,
                    p_tip_local + h * d_out_local,
                    p_tgt - h * end_dir,
                    p_tgt,
                    steps=12,
                )
                return bez[1:], chord
            return [p_tgt], chord

        tips = []
        for r in sorted(wanted):
            segs = by_route.get(r, ())
            if not segs or any(ls.intersects(poly) for _, _, ls in segs):
                continue
            best = _nearest_dangling_tip(by_route, r, poly, max_snap_gap, endpoint_tol)
            if best is None:
                continue
            _, pos_i, idx, pts, end_i, p_tip = best
            d_out = _outward_tip_dir(pts, end_i)
            tips.append((r, pos_i, idx, pts, end_i, p_tip, d_out))

        # Group side-by-side parallel dangling tips so they slide together instead of crowding.
        n_tips = len(tips)
        parent = list(range(n_tips))

        def _find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n_tips):
            d_i = tips[i][6]
            if d_i is None:
                continue
            p_i = tips[i][5]
            perp_i = np.array([-d_i[1], d_i[0]], dtype=float)
            for j in range(i + 1, n_tips):
                d_j = tips[j][6]
                if d_j is None or float(np.dot(d_i, d_j)) < STATION_SNAP_BUNDLE_MIN_DOT:
                    continue
                delta_ij = tips[j][5] - p_i
                along = abs(float(np.dot(delta_ij, d_i)))
                lat = abs(float(np.dot(delta_ij, perp_i)))
                if along <= max_bundle_along and lat <= max_bundle_lat:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri

        bundles_by_root = {}
        for i in range(n_tips):
            bundles_by_root.setdefault(_find(i), []).append(tips[i])

        for bundle in bundles_by_root.values():
            if len(bundle) >= 2:
                d_ref = bundle[0][6]
                perp_ref = np.array([-d_ref[1], d_ref[0]], dtype=float)
                p_ref = bundle[0][5]
                lat_offsets = [float(np.dot(t[5] - p_ref, perp_ref)) for t in bundle]
                bundle_routes = {t[0] for t in bundle}
                # Gather obstacles excluding the bundle itself.
                ext_candidates_obstacles = []
                for item in line_items:
                    if item.route in bundle_routes or item.geometry.distance(poly) > max_snap_gap:
                        continue
                    og_vis = _visible_obstacle_geom(item.geometry, poly, min_obstacle_len)
                    if og_vis is not None:
                        ext_candidates_obstacles.append((og_vis, item.stroke_width))

                def _score_bundle(ext_list):
                    n_cross = 0
                    deficits = []
                    total_len = 0.0
                    for (r_k, _, idx_k, _, _, p_tip_k, _), ext_k in zip(bundle, ext_list):
                        thick_k = line_items[idx_k].stroke_width
                        ls_k = LineString(
                            [(float(p[0]), float(p[1])) for p in [p_tip_k] + ext_k]
                        )
                        total_len += ls_k.length
                        vis_k = ls_k.difference(poly)
                        if vis_k.is_empty:
                            vis_k = ls_k
                        for og, og_w in ext_candidates_obstacles:
                            req = (
                                _HALF_WIDTH_FACTOR * (thick_k + og_w) + config.spacing
                            ) * config.pixel_size
                            if vis_k.crosses(og):
                                n_cross += 1
                            d_og = vis_k.distance(og)
                            deficits.append((d_og, req))
                    # Pairwise non-crossing check within the bundle itself.
                    vis_list = []
                    for (_, _, idx_k, _, _, p_tip_k, _), ext_k in zip(bundle, ext_list):
                        ls_k = LineString(
                            [(float(p[0]), float(p[1])) for p in [p_tip_k] + ext_k]
                        )
                        vk = ls_k.difference(poly)
                        vis_list.append(ls_k if vk.is_empty else vk)
                    for a_i in range(len(bundle)):
                        thick_a = line_items[bundle[a_i][2]].stroke_width
                        for b_i in range(a_i + 1, len(bundle)):
                            thick_b = line_items[bundle[b_i][2]].stroke_width
                            req = (
                                _HALF_WIDTH_FACTOR * (thick_a + thick_b) + config.spacing
                            ) * config.pixel_size
                            if vis_list[a_i].crosses(vis_list[b_i]):
                                n_cross += 1
                            deficits.append((vis_list[a_i].distance(vis_list[b_i]), req))
                    norm_defs = [max(0.0, 1.0 - d_v / req) for d_v, req in deficits]
                    needs = n_cross > 0 or any(
                        d_v < STATION_SNAP_CLEARANCE_FRAC * req for d_v, req in deficits
                    )
                    return (
                        needs,
                        (n_cross, max(norm_defs, default=0.0), sum(norm_defs), total_len),
                    )

                # Try straight rays first (bounded by max_snap_gap + hit_margin).
                init_exts = []
                for _, _, _, _, _, p_tip_k, d_out_k in bundle:
                    p_hit_k = _straight_boundary_hit(
                        p_tip_k, d_out_k, poly, max_snap_gap + hit_margin, max_snap_gap + hit_margin
                    )
                    if p_hit_k is not None:
                        ext_k, _ = _build_snap_ext(p_tip_k, d_out_k, p_hit_k, straight_dir=d_out_k)
                    else:
                        edge_g = nearest_points(poly.boundary, Point(p_tip_k))[0]
                        ext_k, _ = _build_snap_ext(
                            p_tip_k, d_out_k, np.array([edge_g.x, edge_g.y], dtype=float)
                        )
                    if ext_k is None:
                        init_exts = None
                        break
                    init_exts.append(ext_k)

                best_exts = None
                if init_exts is not None:
                    needs_bundle_search, init_score = _score_bundle(init_exts)
                    best_bundle = (init_score, init_exts)
                    if needs_bundle_search:
                        boundary = poly.boundary
                        b_len = boundary.length
                        if b_len > 1e-3:
                            for k_s in range(STATION_SNAP_BOUNDARY_SAMPLES):
                                s_anchor = (k_s / STATION_SNAP_BOUNDARY_SAMPLES) * b_len
                                b_pt = boundary.interpolate(s_anchor)
                                b_next = boundary.interpolate((s_anchor + 1.0) % b_len)
                                b_tan = np.array([b_next.x - b_pt.x, b_next.y - b_pt.y], dtype=float)
                                s_sign = (
                                    1.0
                                    if float(np.dot(b_tan, perp_ref)) >= 0.0
                                    else -1.0
                                )
                                # Slide each member along the boundary preserving true spacing.
                                cand_exts = []
                                valid = True
                                for (_, _, _, _, _, p_tip_k, d_out_k), lat_k in zip(
                                    bundle, lat_offsets
                                ):
                                    cand_pt = boundary.interpolate((s_anchor + s_sign * lat_k) % b_len)
                                    p_cand = np.array([cand_pt.x, cand_pt.y], dtype=float)
                                    if float(np.linalg.norm(p_cand - p_tip_k)) > max_snap_gap + cand_margin:
                                        valid = False
                                        break
                                    chord_ls = LineString(
                                        [
                                            (float(p_tip_k[0]), float(p_tip_k[1])),
                                            (float(p_cand[0]), float(p_cand[1])),
                                        ]
                                    )
                                    if chord_ls.intersection(poly).length > STATION_SNAP_CHORD_INSIDE_TOL_M:
                                        valid = False
                                        break
                                    ext_k, _ = _build_snap_ext(p_tip_k, d_out_k, p_cand)
                                    if ext_k is None or (
                                        d_out_k is not None
                                        and len(ext_k) >= 1
                                        and float(np.linalg.norm(ext_k[0] - p_tip_k)) > 1e-6
                                        and float(
                                            np.dot(
                                                (ext_k[0] - p_tip_k)
                                                / float(np.linalg.norm(ext_k[0] - p_tip_k)),
                                                d_out_k,
                                            )
                                        )
                                        < 0.0
                                    ):
                                        valid = False
                                        break
                                    cand_exts.append(ext_k)
                                if not valid:
                                    continue
                                _, cand_score = _score_bundle(cand_exts)
                                if cand_score < best_bundle[0]:
                                    best_bundle = (cand_score, cand_exts)
                    best_exts = best_bundle[1]

                if best_exts is not None:
                    for (r_k, pos_k, idx_k, pts_k, end_k, _, _), ext_k in zip(bundle, best_exts):
                        new_pts = list(reversed(ext_k)) + pts_k if end_k == 0 else pts_k + ext_k
                        new_ls = LineString([(float(p[0]), float(p[1])) for p in new_pts])
                        line_items[idx_k].geometry = new_ls
                        by_route[r_k][pos_k] = (idx_k, new_pts, new_ls)
                        st.routes = sorted(set(st.routes) | {r_k})
                continue

            r, pos_i, idx, pts, end_i, p_tip, d_out = bundle[0]
            segs = by_route[r]

            ext_pts = None
            if d_out is not None:
                p_hit = _straight_boundary_hit(
                    p_tip, d_out, poly, max_snap_gap + hit_margin, max_snap_gap + hit_margin
                )
                if p_hit is not None:
                    ext_pts, chord = _build_snap_ext(p_tip, d_out, p_hit, straight_dir=d_out)

            if ext_pts is None:
                edge_geom = nearest_points(poly.boundary, Point(p_tip))[0]
                p_edge = np.array([edge_geom.x, edge_geom.y], dtype=float)
                ext_pts, chord = _build_snap_ext(p_tip, d_out, p_edge)
            if ext_pts is None:
                continue

            item_thick = line_items[idx].stroke_width
            other_geoms = []
            for item in line_items:
                if item.route == r or item.geometry.distance(poly) > max_snap_gap:
                    continue
                og_vis = _visible_obstacle_geom(item.geometry, poly, min_obstacle_len)
                if og_vis is not None:
                    req_clear = (
                        _HALF_WIDTH_FACTOR * (item_thick + item.stroke_width)
                        + config.spacing
                    ) * config.pixel_size
                    other_geoms.append((og_vis, req_clear))
            ext_ls = LineString([(float(p[0]), float(p[1])) for p in [p_tip] + ext_pts])
            ext_vis = ext_ls.difference(poly)
            if ext_vis.is_empty:
                ext_vis = ext_ls
            n_cross = sum(1 for og, _ in other_geoms if ext_vis.crosses(og))
            # Score each shortfall as a share of the clearance that pair needs, so covering a
            # narrow route is as bad as covering a wide one.
            init_deficits = [
                max(0.0, 1.0 - ext_vis.distance(og) / req) for og, req in other_geoms
            ]
            needs_search = n_cross > 0 or any(
                ext_vis.distance(og) < STATION_SNAP_CLEARANCE_FRAC * req
                for og, req in other_geoms
            )
            if needs_search:
                best_cand = (
                    n_cross,
                    max(init_deficits, default=0.0),
                    sum(init_deficits),
                    ext_ls.length,
                    ext_pts,
                )
                boundary = poly.boundary
                b_len = boundary.length
                if b_len > 1e-3:
                    for k_s in range(STATION_SNAP_BOUNDARY_SAMPLES):
                        b_pt = boundary.interpolate(
                            (k_s / STATION_SNAP_BOUNDARY_SAMPLES) * b_len
                        )
                        p_cand = np.array([b_pt.x, b_pt.y], dtype=float)
                        if float(np.linalg.norm(p_cand - p_tip)) > max_snap_gap + cand_margin:
                            continue
                        chord_ls = LineString(
                            [(float(p_tip[0]), float(p_tip[1])), (float(p_cand[0]), float(p_cand[1]))]
                        )
                        if chord_ls.intersection(poly).length > STATION_SNAP_CHORD_INSIDE_TOL_M:
                            continue
                        cand_ext, _ = _build_snap_ext(p_tip, d_out, p_cand)
                        if cand_ext is None:
                            continue
                        cand_ls = LineString(
                            [(float(p[0]), float(p[1])) for p in [p_tip] + cand_ext]
                        )
                        if d_out is not None and len(cand_ext) >= 1:
                            first_vec = cand_ext[0] - p_tip
                            fn = float(np.linalg.norm(first_vec))
                            if fn > 1e-6 and float(np.dot(first_vec / fn, d_out)) < 0.0:
                                continue
                        cand_vis = cand_ls.difference(poly)
                        if cand_vis.is_empty:
                            cand_vis = cand_ls
                        cand_cross = sum(1 for og, _ in other_geoms if cand_vis.crosses(og))
                        cand_deficits = [
                            max(0.0, 1.0 - cand_vis.distance(og) / req)
                            for og, req in other_geoms
                        ]
                        cand_score = (
                            cand_cross,
                            max(cand_deficits, default=0.0),
                            sum(cand_deficits),
                            cand_ls.length,
                        )
                        if cand_score < best_cand[:4]:
                            best_cand = (*cand_score, cand_ext)
                ext_pts = best_cand[4]

            if end_i == 0:
                new_pts = list(reversed(ext_pts)) + pts
            else:
                new_pts = pts + ext_pts
            new_ls = LineString([(float(p[0]), float(p[1])) for p in new_pts])
            line_items[idx].geometry = new_ls
            segs[pos_i] = (idx, new_pts, new_ls)
            st.routes = sorted(set(st.routes) | {r})


def _clip_station_dangling_overshoots(
    line_items,
    stations,
    config: LayoutConfig,
    max_overshoot=120.0,
):
    """Clip short dead-end route tips past a station pill, or shift nearby interline handoffs into the pill."""
    if not line_items or not stations:
        return

    endpoint_tol = STATION_ENDPOINT_TOL_SLOTS * config.standard_slot
    by_route = {}
    for idx, item in enumerate(line_items):
        pts = _line_pts(item)
        if len(pts) < 2:
            continue
        by_route.setdefault(item.route, []).append((idx, pts, item.geometry))

    removed_indices = set()

    for st in stations:
        poly = st.polygon
        poly_minx, poly_miny, poly_maxx, poly_maxy = poly.bounds
        over_minx = poly_minx - max_overshoot
        over_miny = poly_miny - max_overshoot
        over_maxx = poly_maxx + max_overshoot
        over_maxy = poly_maxy + max_overshoot
        for r in list(st.routes):
            segs = by_route.get(r, [])
            pts_by_idx = {idx: pts for idx, pts, _ in segs if idx not in removed_indices}
            pos_by_idx = {idx: pos_i for pos_i, (idx, _, _) in enumerate(segs)}

            for pos_i, (idx, pts, ls) in enumerate(list(segs)):
                if idx in removed_indices:
                    continue
                half_width = _HALF_WIDTH_FACTOR * line_items[idx].stroke_width * config.pixel_size
                for end_i, p_tip in ((0, pts[0]), (-1, pts[-1])):
                    px = float(p_tip[0])
                    py = float(p_tip[1])
                    if (
                        px < over_minx
                        or px > over_maxx
                        or py < over_miny
                        or py > over_maxy
                    ):
                        continue
                    tip_pt = Point(px, py)
                    tip_inside = poly.contains(tip_pt)
                    if tip_inside and not _cap_pokes_out_far_side(
                        pts, end_i, poly, half_width
                    ):
                        continue
                    if not tip_inside and poly.distance(tip_pt) > max_overshoot:
                        continue
                    is_dangling, other_hits = _dangling_tip_other_hits(
                        by_route,
                        r,
                        idx,
                        p_tip,
                        removed_indices,
                        endpoint_tol=endpoint_tol,
                        midway_joins_attach=True,
                    )
                    if not is_dangling:
                        continue
                    # An interline handoff inside the pill is already where it belongs.
                    if tip_inside and other_hits:
                        continue

                    if ls.intersects(poly):
                        clipped, handoff_stub = _clip_segment_at_poly(ls, poly, end_i)
                        if clipped is None:
                            continue

                        if other_hits:
                            other_routes = {r2 for r2, _ in other_hits}
                            if len(other_routes) != 1 or handoff_stub is None:
                                continue
                            r_other = next(iter(other_routes))
                            other_item = next(
                                (
                                    line_items[other_idx]
                                    for r2, other_idx in other_hits
                                    if r2 == r_other
                                ),
                                None,
                            )
                            other_thick = (
                                other_item.stroke_width
                                if other_item is not None
                                else config.whole_route_line_thickness(r_other)
                            )
                            stub_pts = [
                                np.array(c, dtype=float) for c in handoff_stub.coords
                            ]
                            new_idx = len(line_items)
                            line_items.append(
                                RouteStroke(
                                    route=r_other,
                                    geometry=handoff_stub,
                                    stroke_color=config.route_hex_color(r_other),
                                    stroke_width=other_thick,
                                    stroke_opacity=1,
                                    service_level=(
                                        other_item.service_level
                                        if other_item is not None
                                        else None
                                    ),
                                    route_service_level=(
                                        other_item.route_service_level
                                        if other_item is not None
                                        else None
                                    ),
                                    stopping_pattern=(
                                        other_item.stopping_pattern
                                        if other_item is not None
                                        else None
                                    ),
                                    agency=(
                                        other_item.agency
                                        if other_item is not None
                                        else None
                                    ),
                                )
                            )
                            by_route.setdefault(r_other, []).append(
                                (new_idx, stub_pts, handoff_stub)
                            )
                            st.routes = sorted(set(st.routes) | {r_other})
                        elif handoff_stub is not None and any(
                            st2 is not st and handoff_stub.intersects(st2.polygon)
                            for st2 in stations
                        ):
                            continue

                        new_pts = [np.array(c, dtype=float) for c in clipped.coords]
                        line_items[idx].geometry = clipped
                        segs[pos_i] = (idx, new_pts, clipped)
                        pts_by_idx[idx] = new_pts
                        break

                    if other_hits:
                        continue

                    to_remove, hit_info, reached_poly = _walk_route_chain_to_poly(
                        pts_by_idx,
                        line_items,
                        idx,
                        end_i,
                        poly,
                        max_path_len=1.5 * max_overshoot,
                        endpoint_tol=endpoint_tol,
                    )
                    if not reached_poly or len(to_remove) >= len(pts_by_idx):
                        continue
                    if any(
                        st2 is not st and line_items[k].geometry.intersects(st2.polygon)
                        for k in to_remove
                        for st2 in stations
                    ):
                        continue

                    removed_indices.update(to_remove)
                    for k in to_remove:
                        pts_by_idx.pop(k, None)

                    if hit_info is not None and hit_info[0] not in to_remove:
                        h_idx, h_end = hit_info
                        h_ls = line_items[h_idx].geometry
                        clipped, _ = _clip_segment_at_poly(h_ls, poly, h_end)
                        if clipped is not None:
                            new_pts = [np.array(c, dtype=float) for c in clipped.coords]
                            line_items[h_idx].geometry = clipped
                            h_pos = pos_by_idx[h_idx]
                            segs[h_pos] = (h_idx, new_pts, clipped)
                            pts_by_idx[h_idx] = new_pts
                    break

    if removed_indices:
        for idx_rm in sorted(removed_indices, reverse=True):
            if idx_rm < len(line_items):
                del line_items[idx_rm]


def _straight_station_spine(
    p_start, p_end, far_pt, routes, line_items, cap_radius: float
) -> LineString:
    """Return a straight pill spine for a cross-section that also has to reach *far_pt*.

    A spine bent through all three points would not draw as a pill. Of the cross-section
    itself and the chords from either end to *far_pt*, take the one whose pill touches the
    most *routes*, then the shortest.
    """

    def _score(spine):
        touched = {
            item.route
            for item in line_items
            if item.route in routes and item.geometry.distance(spine) <= cap_radius
        }
        return len(touched), -spine.length

    chords = ((p_start, p_end), (p_start, far_pt), (p_end, far_pt))
    return max((LineString(chord) for chord in chords), key=_score)


def _turned_station_spine(
    poly, spine_len, sroutes, connected_routes, missing_routes, line_items, cap_radius, slot_width
) -> LineString | None:
    """Return a similar-length spine that also reaches a missing route, or None.

    Tries straight spines from a station route inside *poly* to a nearby route in
    *missing_routes*. Each must still touch every route in *connected_routes*.
    """
    max_len = spine_len + STATION_TURN_EXTRA_SLOTS * slot_width
    step = STATION_TURN_SAMPLE_SLOTS * slot_width
    reach = STATION_TURN_REACH_FRAC * cap_radius

    def _samples(area, routes):
        points = []
        for item in line_items:
            if item.route not in routes:
                continue
            part = item.geometry.intersection(area)
            for piece in getattr(part, "geoms", (part,)):
                if piece.geom_type != "LineString" or piece.is_empty:
                    continue
                count = max(1, math.ceil(piece.length / step))
                points += [
                    piece.interpolate(i / count, normalized=True) for i in range(count + 1)
                ]
        return points

    starts = _samples(poly, sroutes)
    ends = _samples(poly.buffer(max_len), missing_routes)
    wanted = set(connected_routes) | set(missing_routes)
    nearby = [
        item
        for item in line_items
        if item.route in wanted and item.geometry.distance(poly) <= max_len + cap_radius
    ]
    best = None
    for p_a in starts:
        for p_b in ends:
            if not STATION_TURN_SAMPLE_SLOTS * slot_width < p_a.distance(p_b) <= max_len:
                continue
            spine = LineString([p_a, p_b])
            touched = {it.route for it in nearby if it.geometry.distance(spine) <= reach}
            if not set(connected_routes) <= touched:
                continue
            score = (len(touched), -spine.length)
            if best is None or score > best[0]:
                best = (score, spine)
    return None if best is None else best[1]


def _bounds_overlap(
    bounds_a: tuple[float, float, float, float],
    bounds_b: tuple[float, float, float, float],
) -> bool:
    """Return True if two axis-aligned ``(minx, miny, maxx, maxy)`` bounds touch or overlap."""
    minx_a, miny_a, maxx_a, maxy_a = bounds_a
    minx_b, miny_b, maxx_b, maxy_b = bounds_b
    return not (maxx_a < minx_b or maxx_b < minx_a or maxy_a < miny_b or maxy_b < miny_a)


def _merge_overlapping_station_markers(
    station_markers: list[StationMarker],
    station_catalog: StationCatalog | None,
    gtfs_connecting_by_station: dict[str, set[str]],
    line_items: Sequence[RouteStroke | JunctionCurve],
) -> list[StationMarker]:
    """Merge rendered Station Markers that share a station route and overlap significantly.

    Catches unfolded parallel-corridor pairs (e.g. King St and Charles St in the ``city``
    Zoom Band) whose rendered pills bridge onto the same strokes after corridor layout even
    though ``merge_couplet_stations`` and ``thin_stations`` kept them separate.
    """
    n_markers = len(station_markers)
    if n_markers <= 1:
        return station_markers

    marker_bounds = [m.polygon.bounds for m in station_markers]
    areas = [float(m.polygon.area) for m in station_markers]
    route_sets = [set(m.station_routes) for m in station_markers]

    records_by_name = (
        {rec.name: rec for rec in station_catalog.stations}
        if station_catalog is not None
        else {}
    )
    records_by_stops = (
        {frozenset(rec.stop_ids): rec for rec in station_catalog.stations if rec.stop_ids}
        if station_catalog is not None
        else {}
    )
    def _record(marker: StationMarker) -> StationRecord | None:
        return records_by_name.get(marker.name) or records_by_stops.get(
            frozenset(marker.stop_ids)
        )

    records = [_record(m) for m in station_markers]

    parent = list(range(n_markers))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n_markers):
        area_a = areas[i]
        if area_a <= 0.0:
            continue
        bounds_a = marker_bounds[i]
        for j in range(i + 1, n_markers):
            if not (route_sets[i] & route_sets[j]):
                continue
            rec_a, rec_b = records[i], records[j]
            if rec_a is not None and rec_b is not None:
                station_dist = math.hypot(rec_a.x - rec_b.x, rec_a.y - rec_b.y)
                if station_dist > STATION_MARKER_MERGE_MAX_STATION_DIST_M:
                    continue
            if not _bounds_overlap(bounds_a, marker_bounds[j]):
                continue
            min_area = min(area_a, areas[j])
            if min_area <= 0.0:
                continue
            poly_a = station_markers[i].polygon
            poly_b = station_markers[j].polygon
            if not poly_a.intersects(poly_b):
                continue
            inter_area = float(poly_a.intersection(poly_b).area)
            if inter_area > 0.0:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n_markers):
        groups.setdefault(_find(idx), []).append(idx)

    if len(groups) == n_markers:
        return station_markers

    item_bounds = [item.geometry.bounds for item in line_items]

    def _member_order_key(marker: StationMarker, shared_routes: set[str]):
        rec = _record(marker)
        if rec is not None:
            return (
                0,
                _gtfs_order_key(
                    rec, shared_routes, allow_unrelated_fallback=bool(shared_routes)
                ),
                marker.sort_key,
            )
        return (
            1,
            (
                marker.sort_key,
                marker.name.lower(),
                marker.stop_ids[0] if marker.stop_ids else "",
            ),
            marker.sort_key,
        )

    merged_markers: list[StationMarker] = []
    for root in sorted(groups):
        idxs = groups[root]
        if len(idxs) == 1:
            merged_markers.append(station_markers[idxs[0]])
            continue
        members = [station_markers[idx] for idx in idxs]
        shared_comp = set.intersection(*(set(m.station_routes) for m in members))
        members.sort(key=lambda m: _member_order_key(m, shared_comp))

        parts: list[str] = []
        for m in members:
            for part in (m.merged_names if m.merged_names else (m.name,)):
                if part not in parts:
                    parts.append(part)
        merged_name = " / ".join(parts)
        merged_stop_ids = sorted({sid for m in members for sid in m.stop_ids})
        merged_station_routes = sorted({r for m in members for r in m.station_routes})
        merged_routes = sorted({r for m in members for r in m.routes})
        merged_route_set = set(merged_routes)

        # Keep a clean pill/circle polygon: pick the member whose polygon covers the most
        # merged routes, then prefer hubs, lower sort_key, larger area, and GTFS order.
        def _rep_score(entry: tuple[int, StationMarker]):
            order_idx, m = entry
            m_bounds = m.polygon.bounds
            covered = {
                item.route
                for item, ib in zip(line_items, item_bounds)
                if item.route in merged_route_set
                and _bounds_overlap(m_bounds, ib)
                and item.geometry.intersects(m.polygon)
            }
            return (
                -len(covered),
                not m.is_hub,
                m.sort_key,
                -float(m.polygon.area),
                order_idx,
            )

        rep = min(enumerate(members), key=_rep_score)[1]

        combined_gtfs: set[str] = set()
        for m in members:
            combined_gtfs.update(gtfs_connecting_by_station.get(m.name, ()))
        if combined_gtfs:
            gtfs_connecting_by_station[merged_name] = combined_gtfs

        merged_markers.append(
            StationMarker(
                name=merged_name,
                polygon=rep.polygon,
                stop_ids=merged_stop_ids,
                station_routes=merged_station_routes,
                routes=merged_routes,
                stroke_color=rep.stroke_color,
                stroke_width=rep.stroke_width,
                stroke_opacity=rep.stroke_opacity,
                fill_color=rep.fill_color,
                fill_opacity=rep.fill_opacity,
                marker_kind=rep.marker_kind,
                corridor_angle_deg=rep.corridor_angle_deg,
                pill_half_len_m=rep.pill_half_len_m,
                is_hub=any(m.is_hub for m in members),
                sort_key=min(m.sort_key for m in members),
                merged_names=tuple(parts),
            )
        )

    return merged_markers


def _make_station_marker(
    *,
    name,
    polygon,
    stop_ids,
    station_routes,
    routes,
    style: StationMarkerStyle,
    marker_kind: str = "pill",
    corridor_angle_deg: float = 0.0,
    pill_half_len_m: float = 0.0,
    is_hub: bool = False,
    sort_key: float = 0.0,
    merged_names: tuple[str, ...] = (),
) -> StationMarker:
    return StationMarker(
        name=name,
        polygon=polygon,
        stop_ids=stop_ids,
        station_routes=station_routes,
        routes=routes,
        stroke_color=style.stroke_color,
        stroke_width=style.stroke_width,
        stroke_opacity=style.stroke_opacity,
        fill_color=style.fill_color,
        fill_opacity=style.fill_opacity,
        marker_kind=marker_kind,
        corridor_angle_deg=corridor_angle_deg,
        pill_half_len_m=pill_half_len_m,
        is_hub=is_hub,
        sort_key=sort_key,
        merged_names=merged_names,
    )


def _hub_extent_line(info) -> LineString:
    """Return the line that a circular hub must reach to cover junction curve *info*.

    A hairpin counts as the chord across its ends: its curve bulges toward the hub's centre, which
    would shrink the circle and leave the turn uncovered.
    """
    if is_hairpin(info["dA"], info["dB"]):
        return LineString([info["ptA"], info["ptB"]])
    return info["ls"]


def _route_agency(
    route: str,
    route_metadata: Mapping[str, Mapping[str, object]] | None,
) -> str | None:
    if not route_metadata:
        return None
    meta = route_metadata.get(route)
    if not meta:
        return None
    raw = meta.get("agency")
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text else None


def _lookup_corridor_service_level(
    corridor_service_levels: Mapping[tuple[CanonicalEdge, str], str] | None,
    route_service_levels: Mapping[str, str] | None,
    ce: CanonicalEdge,
    route: str,
) -> str | None:
    if corridor_service_levels is None:
        return None
    level = corridor_service_levels.get((ce, route))
    if level is not None:
        return level
    return route_service_levels.get(route) if route_service_levels is not None else None


def _worse_service_level(
    lvl_a: str | None,
    lvl_b: str | None,
    service_level_rank: Mapping[str, int] | None,
) -> str | None:
    if lvl_a is None:
        return lvl_b
    if lvl_b is None or lvl_a == lvl_b:
        return lvl_a
    if service_level_rank is None:
        return lvl_a
    rank_a = service_level_rank.get(lvl_a, -1)
    rank_b = service_level_rank.get(lvl_b, -1)
    return lvl_a if rank_a >= rank_b else lvl_b


def build_scene(
    graph,
    config: LayoutConfig,
    utm,
    *,
    station_catalog: StationCatalog | None = None,
    stations: StationsConfig | None = None,
    max_snap_dist: float | None = None,
    route_metadata: Mapping[str, Mapping[str, object]] | None = None,
    shield_routes: Collection[str] | None = None,
    shield_style: RouteShieldStyle | None = None,
    label_style: StationLabelStyle | None = None,
    label_mode: str = "all",
    preferred_label_sides: Mapping[str, str] | None = None,
    band_name: str | None = None,
    corridor_service_levels: Mapping[tuple[CanonicalEdge, str], str] | None = None,
    route_service_levels: Mapping[str, str] | None = None,
    service_level_rank: Mapping[str, int] | None = None,
    route_stopping_patterns: Mapping[str, str] | None = None,
    service_levels: Sequence[ServiceLevelConfig] | None = None,
    route_order: str | Sequence[str] = ROUTE_ORDER_FREQUENT_FIRST,
    stop_dots_enabled: bool = False,
    stops: Sequence[StopRecord] | None = None,
) -> MapScene:
    """Build a planar (UTM) MapScene from a laid-out graph: strokes, junctions, and stations."""
    strokes: list[RouteStroke] = []
    item_edges: dict[int, set] = {}
    junctions: list[JunctionCurve] = []
    seg_geoms = {}
    edge_centres = {}
    node_points = {}
    node_dirs = {}

    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        A, B = fullEdge(edge[0])
        ek = A[1]
        ce = canonical_edge(ek[0], ek[1], ek[2])
        current_edge = graph.edges[edge]
        node_points[A] = {}
        node_points[B] = {}
        centre_geom = round_corridor_corners(
            current_edge["geom"].simplify(config.standard_slot / 2.0),
            current_edge["offsets"].values(),
            config,
        )
        edge_centres[fullEdge(A)] = centre_geom
        _, node_dirs[A] = getDirection(centre_geom, True)
        _, node_dirs[B] = getDirection(centre_geom, False)
        for route in current_edge["sequence"]:
            offset = current_edge["offsets"][route]
            geom = oriented_offset_curve(centre_geom, offset)
            node_points[A][route] = geom.coords[0]
            node_points[B][route] = geom.coords[-1]
            seg_geoms[(fullEdge(A), route)] = geom
            strokes.append(
                RouteStroke(
                    route=route,
                    geometry=geom,
                    stroke_color=config.route_hex_color(route),
                    stroke_width=config.corridor_route_line_thickness(fullEdge(A), route),
                    stroke_opacity=1,
                    service_level=_lookup_corridor_service_level(
                        corridor_service_levels, route_service_levels, ce, route
                    ),
                    route_service_level=(
                        route_service_levels.get(route)
                        if route_service_levels is not None
                        else None
                    ),
                    stopping_pattern=(
                        route_stopping_patterns.get(route)
                        if route_stopping_patterns is not None
                        else None
                    ),
                    agency=_route_agency(route, route_metadata),
                )
            )
            item_edges[id(strokes[-1])] = {fullEdge(A)}

    junc_curves = build_junction_curves(graph, node_points, node_dirs, config)
    resolve_branch_crossings(graph, junc_curves, seg_geoms, config)
    moved_lanes = align_branch_points(
        junc_curves,
        seg_geoms,
        config,
        [(s.x, s.y) for s in station_catalog.stations] if station_catalog else (),
    )
    for i, stroke in enumerate(strokes):
        (edge_key,) = item_edges[id(stroke)]
        lane = moved_lanes.get((edge_key, stroke.route))
        if lane is not None:
            strokes[i] = replace(stroke, geometry=lane)
            item_edges[id(strokes[i])] = item_edges.pop(id(stroke))

    # Same-route Junction Curves by (from node, to node, route), drawn in that direction.
    split_curves = {}
    for info in junc_curves.values():
        rA, rB = info["routeA"], info["routeB"]
        filler = "bezier" if info["used_fallback"] else ""
        valid_pts = [pt for pt in info["pts"] if pt[0] < 1e29]
        if len(valid_pts) < 2:
            continue
        if rA == rB:
            split_curves[info["A"], info["B"], rA] = LineString(valid_pts)
            split_curves[info["B"], info["A"], rA] = LineString(valid_pts[::-1])
        colorA = config.route_hex_color(rA)
        colorB = config.route_hex_color(rB)
        thickA = config.corridor_route_line_thickness(fullEdge(info["A"]), rA)
        thickB = config.corridor_route_line_thickness(fullEdge(info["B"]), rB)
        interline = (rA, rB) if info["is_interline"] else None
        joined_edges = {fullEdge(info["A"]), fullEdge(info["B"])}
        ek_a = info["A"][1]
        ek_b = info["B"][1]
        ce_a = canonical_edge(ek_a[0], ek_a[1], ek_a[2])
        ce_b = canonical_edge(ek_b[0], ek_b[1], ek_b[2])
        if not info["is_interline"] or rA == rB:
            lvl_a = _lookup_corridor_service_level(
                corridor_service_levels, route_service_levels, ce_a, rA
            )
            lvl_b = _lookup_corridor_service_level(
                corridor_service_levels, route_service_levels, ce_b, rA
            )
            junctions.append(
                JunctionCurve(
                    route=rA,
                    geometry=LineString(valid_pts),
                    stroke_color=colorA,
                    stroke_width=min(thickA, thickB),
                    stroke_opacity=1,
                    angles=filler,
                    interline=interline,
                    service_level=_worse_service_level(lvl_a, lvl_b, service_level_rank),
                    route_service_level=(
                        route_service_levels.get(rA)
                        if route_service_levels is not None
                        else None
                    ),
                    stopping_pattern=(
                        route_stopping_patterns.get(rA)
                        if route_stopping_patterns is not None
                        else None
                    ),
                    agency=_route_agency(rA, route_metadata),
                )
            )
            item_edges[id(junctions[-1])] = joined_edges
        else:
            ptsA, ptsB = split_polyline_midpoint(valid_pts)
            for half_pts, col, thick, route, ce_half in (
                (ptsA, colorA, thickA, rA, ce_a),
                (ptsB, colorB, thickB, rB, ce_b),
            ):
                if len(half_pts) < 2:
                    continue
                junctions.append(
                    JunctionCurve(
                        route=route,
                        geometry=LineString(half_pts),
                        stroke_color=col,
                        stroke_width=thick,
                        stroke_opacity=1,
                        angles=filler,
                        interline=interline,
                        service_level=_lookup_corridor_service_level(
                            corridor_service_levels, route_service_levels, ce_half, route
                        ),
                        route_service_level=(
                            route_service_levels.get(route)
                            if route_service_levels is not None
                            else None
                        ),
                        stopping_pattern=(
                            route_stopping_patterns.get(route)
                            if route_stopping_patterns is not None
                            else None
                        ),
                        agency=_route_agency(route, route_metadata),
                    )
                )
                item_edges[id(junctions[-1])] = joined_edges

    stations_cfg = stations or StationsConfig()
    circular_stations = {name.strip().lower() for name in stations_cfg.circular if name.strip()}
    along_route_stations = {name.strip().lower() for name in stations_cfg.along_route if name.strip()}

    marker_style = config.station_marker
    pixel_size = config.pixel_size
    spacing = config.spacing
    total_thickness = config.standard_slot
    line_items = list(strokes) + list(junctions)
    station_markers = []

    if station_catalog is not None and station_catalog.stations:
        max_adjacent_gap = 1.5 * total_thickness
        station_search_dist = max(
            STATION_SEARCH_DIST_FLOOR_M, STATION_SEARCH_DIST_SLOTS * total_thickness
        )
        effective_max_snap_dist = (
            float(max_snap_dist)
            if max_snap_dist is not None
            else max(DEFAULT_STATION_SNAP_DIST_M, station_search_dist)
        )
        parallel_bridge_dist = max(
            STATION_PARALLEL_BRIDGE_MIN_M,
            STATION_PARALLEL_BRIDGE_SLOTS * total_thickness,
        )
        gtfs_conn_dist = GTFS_CONNECTING_STOP_RADIUS_M
        overshoot_dist = STATION_SEARCH_RADIUS_FLOOR_SLOTS * total_thickness
        search_radius_floor = STATION_SEARCH_RADIUS_FLOOR_SLOTS * total_thickness
        tip_match_tol = STATION_TIP_MATCH_TOL_SLOTS * total_thickness
        slide_gap_max = STATION_SLIDE_GAP_SLOTS * total_thickness
        junc_snap_dist = max(100.0, 4.0 * total_thickness)
        spur_promo_dist = max(25.0, 1.5 * total_thickness)
        hub_gap_max = max(50.0, 3.5 * total_thickness)
        gtfs_connecting_by_station = {}
        drawn_routes = {
            r for fe in edge_centres for r in graph.edges[fe]["sequence"]
        } | {item.route for item in line_items}

        for station in station_catalog.stations:
            cpt = Point(station.x, station.y)
            sroutes = set(station.station_routes) & drawn_routes
            if not sroutes:
                continue
            gtfs_connecting = (
                station_catalog.connecting_routes_for(station, max_dist=gtfs_conn_dist)
                & drawn_routes
            )
            gtfs_connecting_by_station[station.name] = gtfs_connecting
            is_circular_station = _station_matches_name_set(station, circular_stations)
            is_hub_station = station.is_hub or is_circular_station

            best = None
            for fe, cgeom in edge_centres.items():
                ed = graph.edges[fe]
                matching = sroutes & set(ed["sequence"])
                if not matching:
                    continue
                for r in matching:
                    g = seg_geoms.get((fe, r))
                    if g is None:
                        continue
                    dist = g.distance(cpt)
                    if best is None or dist < best[0]:
                        best = (dist, fe, cgeom)
            if best is None or best[0] > effective_max_snap_dist:
                continue

            _, fe_anchor, centre_geom = best
            ed = graph.edges[fe_anchor]
            seq = ed["sequence"]
            if not seq:
                continue

            # Where a route's two directions split onto separate streets, a station serving
            # both belongs on the trunk before the split, not on one of the branches.
            two_way_routes = {
                r for r in sroutes if len(station_catalog.stop_route_directions(station, r)) > 1
            }
            if _is_one_way_branch(graph, fe_anchor, two_way_routes):
                fe_trunk = _nearest_split_trunk(
                    graph, fe_anchor, two_way_routes, edge_centres, cpt
                )
                if fe_trunk is not None and (
                    edge_centres[fe_trunk].distance(cpt)
                    <= centre_geom.distance(cpt) + STATION_TRUNK_DETOUR_SLOTS * total_thickness
                ):
                    fe_anchor = fe_trunk
                    centre_geom = edge_centres[fe_anchor]
                    ed = graph.edges[fe_anchor]
                    seq = ed["sequence"]
            anchor_on_branch = _is_one_way_branch(graph, fe_anchor, two_way_routes)
            # Corridors a trunk station must not reach across the split to touch.
            branch_edges = (
                set()
                if anchor_on_branch
                else {fe for fe in edge_centres if _is_one_way_branch(graph, fe, two_way_routes)}
            )

            proj_s = centre_geom.project(cpt)

            if len(seq) == 1:
                best_promo = None
                for idx, node in enumerate(fe_anchor):
                    d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                    if d_end > spur_promo_dist:
                        continue
                    # The stop sits in the junction itself; promoting would pull it away.
                    if (
                        d_end <= CORRIDOR_END_EPS_M
                        and _closer_junction_curve(
                            junctions, sroutes, cpt, centre_geom, idx, total_thickness
                        )
                        is not None
                    ):
                        best_promo = None
                        break
                    for nb in graph.nodes[node].get("order", ()):
                        fe_nb = fullEdge(nb)
                        if fe_nb == fe_anchor or fe_nb not in edge_centres:
                            continue
                        if fe_nb in branch_edges:
                            continue
                        # A long Junction Curve can join corridors that are far apart.
                        if edge_centres[fe_nb].distance(cpt) > station_search_dist:
                            continue
                        seq_nb = graph.edges[fe_nb]["sequence"]
                        if len(seq_nb) > len(seq) and (sroutes & set(seq_nb)):
                            cand = (len(seq_nb), -d_end, fe_nb, edge_centres[fe_nb])
                            if best_promo is None or cand[:2] > best_promo[:2]:
                                best_promo = cand
                if best_promo is not None:
                    fe_anchor = best_promo[2]
                    centre_geom = best_promo[3]
                    ed = graph.edges[fe_anchor]
                    seq = ed["sequence"]
                    proj_s = centre_geom.project(cpt)

            max_thick_anchor = max(
                config.corridor_route_line_thickness(fe_anchor, r) for r in seq
            )
            base_cap_radius = (max_thick_anchor / 2.0 + spacing) * pixel_size

            if _station_matches_name_set(station, along_route_stations):
                along_marker, removed = _build_along_route_station(
                    graph,
                    station,
                    cpt,
                    sroutes,
                    base_cap_radius,
                    station_catalog,
                    seg_geoms,
                    line_items,
                    config,
                    drawn_routes=drawn_routes,
                    is_hub=is_hub_station,
                )
                if along_marker is not None:
                    if removed:
                        for idx_rm in sorted(removed, reverse=True):
                            del line_items[idx_rm]
                    station_markers.append(along_marker)
                    continue

            if is_circular_station:
                best_junc = None
                for idx, node in enumerate(fe_anchor):
                    d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                    nbrs = [
                        nb
                        for nb in graph.nodes[node].get("order", ())
                        if fullEdge(nb) in edge_centres
                    ]
                    if d_end <= junc_snap_dist and len(nbrs) >= 2:
                        if best_junc is None or d_end < best_junc[0]:
                            best_junc = (d_end, idx, node, nbrs)

                if best_junc is not None:
                    _, j_idx, j_node, j_nbrs = best_junc
                    arm_edges = {fe_anchor}
                    arm_pts = [
                        np.array(
                            centre_geom.coords[0 if j_idx == 0 else -1], dtype=float
                        )
                    ]
                    arm_dirs = [node_dirs[j_node]]
                    all_arm_routes = set(seq)
                    junc_nodes = {j_node}
                    for nb in j_nbrs:
                        fe_nb = fullEdge(nb)
                        arm_edges.add(fe_nb)
                        junc_nodes.add(nb)
                        cg_nb = edge_centres[fe_nb]
                        arm_pts.append(
                            np.array(
                                cg_nb.coords[0 if nb == fe_nb[0] else -1],
                                dtype=float,
                            )
                        )
                        arm_dirs.append(node_dirs[nb])
                        all_arm_routes.update(graph.edges[fe_nb]["sequence"])
                    p_center = np.mean(arm_pts, axis=0)

                    # Intersect incident arm centerlines in least squares so an
                    # asymmetrically trimmed arm cannot drag the hub off-center.
                    if len(arm_pts) >= 3:
                        A_mat = np.zeros((2, 2), dtype=float)
                        b_vec = np.zeros(2, dtype=float)
                        for p_arm, d_arm in zip(arm_pts, arm_dirs):
                            n_arm = np.array([-d_arm[1], d_arm[0]], dtype=float)
                            A_mat += np.outer(n_arm, n_arm)
                            b_vec += float(np.dot(n_arm, p_arm)) * n_arm
                        if abs(float(np.linalg.det(A_mat))) > 1e-3:
                            p_lsq = np.linalg.solve(A_mat, b_vec)
                            max_arm_spread = max(
                                float(np.linalg.norm(p - p_center)) for p in arm_pts
                            )
                            if float(np.linalg.norm(p_lsq - p_center)) <= max(
                                max_arm_spread, base_cap_radius
                            ):
                                p_center = p_lsq

                    inc_lines = []
                    for fe_arm in arm_edges:
                        for r in graph.edges[fe_arm]["sequence"]:
                            g = seg_geoms.get((fe_arm, r))
                            if g is not None:
                                inc_lines.append((r, g))
                    if junc_curves:
                        for info in junc_curves.values():
                            if info["A"] in junc_nodes or info["B"] in junc_nodes:
                                ls = _hub_extent_line(info)
                                inc_lines.append((info["routeA"], ls))
                                if info["routeB"] != info["routeA"]:
                                    inc_lines.append((info["routeB"], ls))

                    center_pt = Point(p_center)
                    for r, g_adj in _adjacent_terminating_bus_lines(
                        graph,
                        edge_centres,
                        seg_geoms,
                        arm_edges,
                        gtfs_connecting - all_arm_routes,
                        center_pt,
                        station_search_dist,
                    ):
                        inc_lines.append((r, g_adj))
                        all_arm_routes.add(r)

                    route_min_dists = {}
                    for r, ls in inc_lines:
                        if r in all_arm_routes:
                            d = ls.distance(center_pt)
                            if r not in route_min_dists or d < route_min_dists[r]:
                                route_min_dists[r] = d

                    max_r_dist = max(route_min_dists.values(), default=0.0)
                    circle_radius = max(
                        base_cap_radius, max_r_dist + 0.5 * base_cap_radius
                    )
                    poly = center_pt.buffer(circle_radius, quad_segs=32)
                    connected_routes = sorted(
                        {r for r, ls in inc_lines if ls.intersects(poly)}
                        | {
                            item.route
                            for item in line_items
                            if item.route in gtfs_connecting
                            and item.geometry.intersects(poly)
                        }
                        | sroutes
                    )
                else:
                    p_center = np.array(
                        centre_geom.interpolate(proj_s).coords[0], dtype=float
                    )
                    centre_off = float(ed.get("centreline_offset", 0.0))
                    if centre_off != 0.0:
                        t_c = _tangent_at_dist(centre_geom, proj_s)
                        p_center = p_center + centre_off * np.array(
                            [-t_c[1], t_c[0]], dtype=float
                        )
                    center_pt = Point(p_center)
                    adj_lines = _adjacent_terminating_bus_lines(
                        graph,
                        edge_centres,
                        seg_geoms,
                        {fe_anchor},
                        gtfs_connecting - set(seq),
                        center_pt,
                        station_search_dist,
                    )
                    max_adj_dist = max(
                        (float(g_adj.distance(center_pt)) for _, g_adj in adj_lines),
                        default=0.0,
                    )

                    circle_radius = max(
                        base_cap_radius,
                        0.5 * ed["width"] + 0.5 * base_cap_radius,
                        max_adj_dist + 0.5 * base_cap_radius if max_adj_dist > 0 else 0.0,
                    )
                    poly = center_pt.buffer(circle_radius, quad_segs=32)
                    connected_routes = sorted(
                        set(seq)
                        | {
                            item.route
                            for item in line_items
                            if item.route in gtfs_connecting
                            and item.geometry.intersects(poly)
                        }
                        | sroutes
                    )

                filtered_routes = sorted(set(connected_routes) & drawn_routes)
                if filtered_routes:
                    station_markers.append(
                        _make_station_marker(
                            name=station.name,
                            polygon=poly,
                            stop_ids=station.stop_ids,
                            station_routes=sorted(sroutes),
                            routes=filtered_routes,
                            style=marker_style,
                            marker_kind="circle",
                            corridor_angle_deg=0.0,
                            pill_half_len_m=float(circle_radius),
                            is_hub=True,
                            sort_key=station.sort_key,
                            merged_names=station.merged_names,
                        )
                    )
                continue

            # Where the station's route and its connections all split at one junction, the pill
            # joins their split points.
            split_points = _shared_split_points(
                graph,
                fe_anchor,
                two_way_routes,
                gtfs_connecting - sroutes,
                split_curves,
                cpt,
                0.5 * config.standard_line_thickness * pixel_size,
            )
            if split_points:
                p_a, p_b = max(
                    combinations(sorted(pt for pt, _ in split_points.values()), 2),
                    key=lambda pq: math.dist(*pq),
                )
                spine = LineString([p_a, p_b])
                if spine.length > 0.0 and spine.distance(cpt) <= junc_snap_dist:
                    cap_radius = (
                        max(
                            config.corridor_route_line_thickness(fe_sp, r)
                            for r, (_, fe_sp) in split_points.items()
                        )
                        / 2.0
                        + spacing
                    ) * pixel_size
                    poly = spine.buffer(cap_radius, cap_style=1, quad_segs=32)
                    touching = {
                        item.route
                        for item in line_items
                        if item.route in gtfs_connecting and item.geometry.intersects(poly)
                    }
                    d_x, d_y = np.subtract(p_b, p_a)
                    station_markers.append(
                        _make_station_marker(
                            name=station.name,
                            polygon=poly,
                            stop_ids=station.stop_ids,
                            station_routes=sorted(sroutes),
                            routes=sorted(sroutes | set(split_points) | touching),
                            style=marker_style,
                            marker_kind="pill",
                            corridor_angle_deg=_corridor_angle_deg((-d_y, d_x)),
                            pill_half_len_m=0.5 * float(spine.length) + float(cap_radius),
                            is_hub=is_hub_station,
                            sort_key=station.sort_key,
                            merged_names=station.merged_names,
                        )
                    )
                    continue

            margin = min(base_cap_radius, centre_geom.length / 2.0)
            dead_a = _is_dead_end_node(graph, fe_anchor[0], seq)
            dead_b = _is_dead_end_node(graph, fe_anchor[1], seq)
            dead_snap_max = station_search_dist
            hub = _find_head_to_head_hub(
                graph,
                fe_anchor,
                centre_geom,
                proj_s,
                sroutes,
                edge_centres,
                max_dist=dead_snap_max,
                max_gap=hub_gap_max,
                cpt=cpt,
                max_two_sided_gap=max(hub_gap_max, 5.5 * total_thickness),
                slot_width=total_thickness,
            )

            anchored_on_junc = False
            connected = []
            anchor_edges = {fe_anchor}
            if hub is not None:
                hub_node, opp_node, fe_opp = hub
                anchor_edges.add(fe_opp)
                cg_opp = edge_centres[fe_opp]
                p_a = np.array(
                    centre_geom.coords[0 if hub_node == fe_anchor[0] else -1],
                    dtype=float,
                )
                p_b = np.array(
                    cg_opp.coords[0 if opp_node == fe_opp[0] else -1], dtype=float
                )
                p0 = 0.5 * (p_a + p_b)
                t = _tangent_at_dist(
                    centre_geom,
                    0.0 if hub_node == fe_anchor[0] else centre_geom.length,
                )
                n = np.array([-t[1], t[0]], dtype=float)
                for fe_cur, node_cur in ((fe_anchor, hub_node), (fe_opp, opp_node)):
                    is_start = node_cur == fe_cur[0]
                    for r in graph.edges[fe_cur]["sequence"]:
                        g = seg_geoms.get((fe_cur, r))
                        if g is None:
                            continue
                        pt = np.array(g.coords[0 if is_start else -1], dtype=float)
                        signed_d = float(np.dot(pt - p0, n))
                        thick_px = config.corridor_route_line_thickness(fe_cur, r)
                        hw = 0.5 * thick_px * pixel_size
                        connected.append((signed_d, hw, thick_px, r))
                search_radius = max(
                    search_radius_floor,
                    max(ed["width"], graph.edges[fe_opp]["width"])
                    + 6.0 * total_thickness,
                )
                transect = LineString([p0 - search_radius * n, p0 + search_radius * n])
            else:
                if dead_a and not dead_b and proj_s <= dead_snap_max:
                    s = 0.0
                elif dead_b and not dead_a and (centre_geom.length - proj_s) <= dead_snap_max:
                    s = centre_geom.length
                else:
                    # Keep the pill off a corridor's end unless the corridor carries straight on.
                    margin_a, margin_b = (
                        0.0
                        if _corridor_runs_straight_on(graph, end, seq, edge_centres, node_dirs)
                        else margin
                        for end in fe_anchor
                    )
                    s = max(margin_a, min(centre_geom.length - margin_b, proj_s))
                p0 = np.array(centre_geom.interpolate(s).coords[0], dtype=float)
                t = _tangent_at_dist(centre_geom, s)
                n = np.array([-t[1], t[0]], dtype=float)

                # If a single-route continuing edge ends just short of a junction-centered
                # station (e.g. Brampton), anchor p0 on the rail JunctionCurve at cpt.
                if (
                    len(seq) == 1
                    and not dead_a
                    and not dead_b
                    and (
                        proj_s <= CORRIDOR_END_EPS_M
                        or centre_geom.length - proj_s <= CORRIDOR_END_EPS_M
                    )
                ):
                    j_geom = _closer_junction_curve(
                        junctions,
                        sroutes,
                        cpt,
                        centre_geom,
                        0 if proj_s <= CORRIDOR_END_EPS_M else 1,
                        total_thickness,
                    )
                    if j_geom is not None:
                        s_j = float(j_geom.project(cpt))
                        p0 = np.array(j_geom.interpolate(s_j).coords[0], dtype=float)
                        t = _tangent_at_dist(j_geom, s_j)
                        n = np.array([-t[1], t[0]], dtype=float)
                        anchored_on_junc = True

                search_radius = max(search_radius_floor, ed["width"] + 6.0 * total_thickness)
                transect = LineString([p0 - search_radius * n, p0 + search_radius * n])

                for r in seq:
                    thick_px = config.corridor_route_line_thickness(fe_anchor, r)
                    hw = 0.5 * thick_px * pixel_size
                    expected_d = float(ed["offsets"][r])
                    g = seg_geoms.get((fe_anchor, r))
                    hit = (
                        _transect_signed_distance(transect, g, p0, n)
                        if g is not None
                        else None
                    )
                    if anchored_on_junc:
                        signed_d = 0.0
                    elif hit is not None and abs(hit[0] - expected_d) <= 2.0 * total_thickness:
                        signed_d = hit[0]
                    else:
                        signed_d = expected_d
                    connected.append((signed_d, hw, thick_px, r))

            candidates = []
            for (fe2, r2), g2 in seg_geoms.items():
                if fe2 in anchor_edges or fe2 in branch_edges:
                    continue
                hit = _transect_signed_distance(transect, g2, p0, n)
                if hit is None:
                    continue
                signed_d, ipt = hit
                s2 = g2.project(Point(ipt))
                t2 = _tangent_at_dist(g2, s2)
                if abs(float(np.dot(t, t2))) < 0.7:
                    continue
                thick2 = config.corridor_route_line_thickness(fe2, r2)
                hw2 = 0.5 * thick2 * pixel_size
                candidates.append((signed_d, hw2, thick2, r2))

            env_min = min(d - hw for d, hw, _, _ in connected)
            env_max = max(d + hw for d, hw, _, _ in connected)
            changed = True
            while changed and candidates:
                changed = False
                remaining = []
                for cand in candidates:
                    d, hw, _, _ = cand
                    if d + hw >= env_min and d - hw <= env_max:
                        gap = 0.0
                    elif d < env_min:
                        gap = env_min - (d + hw)
                    else:
                        gap = (d - hw) - env_max
                    if gap <= max_adjacent_gap:
                        connected.append(cand)
                        env_min = min(env_min, d - hw)
                        env_max = max(env_max, d + hw)
                        changed = True
                    else:
                        remaining.append(cand)
                candidates = remaining

            max_thick = max(item[2] for item in connected)
            cap_radius = (max_thick / 2.0 + spacing) * pixel_size
            d_min = min(item[0] for item in connected)
            d_max = max(item[0] for item in connected)
            p_start = p0 + d_min * n
            p_end = p0 + d_max * n
            connected_routes = sorted({item[3] for item in connected} | sroutes)

            if hub is not None:
                # Every arm of a terminal hub ends at the pill, including arms at an angle to
                # it. Do not stretch the pill to another point farther back along such a route.
                hub_spine = LineString([p_start, p_end])
                connected_routes = sorted(
                    set(connected_routes)
                    | {
                        item.route
                        for item in line_items
                        if item.route in gtfs_connecting
                        and item.geometry.distance(hub_spine) <= cap_radius
                    }
                )

            missing_bus = gtfs_connecting - set(connected_routes)
            spine_extra_pts = []
            if missing_bus:
                used_shared = False
                # A station anchored inside a junction reaches its connections from there.
                if not anchored_on_junc and set(connected_routes) <= sroutes:
                    best_shared = None
                    for fe_sh, cg_sh in edge_centres.items():
                        seq_sh = graph.edges[fe_sh]["sequence"]
                        sh_set = set(seq_sh)
                        if not (sh_set & sroutes) or not (missing_bus <= sh_set):
                            continue
                        if fe_sh in branch_edges:
                            continue
                        d_sh = cg_sh.distance(cpt)
                        if d_sh <= station_search_dist:
                            cand = (len(sh_set & missing_bus), -d_sh, fe_sh, cg_sh)
                            if best_shared is None or cand[:2] > best_shared[:2]:
                                best_shared = cand
                    if best_shared is not None:
                        used_shared = True
                        _, _, fe_sh, cg_sh = best_shared
                        ed_sh = graph.edges[fe_sh]
                        seq_sh = ed_sh["sequence"]
                        sh_margin = min(base_cap_radius, cg_sh.length / 2.0)
                        s_sh = max(
                            sh_margin,
                            min(cg_sh.length - sh_margin, cg_sh.project(cpt)),
                        )
                        p_sh = np.array(
                            cg_sh.interpolate(s_sh).coords[0], dtype=float
                        )
                        t_sh = _tangent_at_dist(cg_sh, s_sh)
                        n_sh = np.array([-t_sh[1], t_sh[0]], dtype=float)
                        offs_sh = [float(ed_sh["offsets"][r]) for r in seq_sh]
                        max_thick = max(
                            config.corridor_route_line_thickness(fe_sh, r) for r in seq_sh
                        )
                        cap_radius = (max_thick / 2.0 + spacing) * pixel_size
                        p_start = p_sh + min(offs_sh) * n_sh
                        p_end = p_sh + max(offs_sh) * n_sh
                        connected_routes = sorted(set(seq_sh) | sroutes)

                if not used_shared:
                    bridge_dist = (
                        station_search_dist
                        if set(connected_routes) <= sroutes
                        else parallel_bridge_dist
                    )
                    # 1. Bridge any parallel GTFS-connected bus corridors crossing the pill normal.
                    transect_wide = LineString(
                        [p0 + (d_min - bridge_dist) * n, p0 + (d_max + bridge_dist) * n]
                    )
                    transect_added = []
                    for item in line_items:
                        r_b = item.route
                        if r_b not in missing_bus or item_edges.get(id(item), set()) & branch_edges:
                            continue
                        g_b = item.geometry
                        hit = _transect_signed_distance(transect_wide, g_b, p0, n)
                        if hit is None:
                            continue
                        signed_d, ipt = hit
                        if signed_d < d_min:
                            gap_b = d_min - signed_d
                        elif signed_d > d_max:
                            gap_b = signed_d - d_max
                        else:
                            gap_b = 0.0
                        if gap_b > bridge_dist:
                            continue
                        s_b = g_b.project(Point(ipt))
                        t2 = _tangent_at_dist(g_b, s_b)
                        if abs(float(np.dot(t, t2))) < 0.75:
                            continue
                        thick_b = item.stroke_width
                        hw_b = 0.5 * thick_b * pixel_size
                        transect_added.append((signed_d, hw_b, thick_b, r_b, g_b))

                    if transect_added:
                        for signed_d, hw_b, thick_b, r_b, _ in transect_added:
                            connected.append((signed_d, hw_b, thick_b, r_b))
                        max_thick = max(item[2] for item in connected)
                        cap_radius = (max_thick / 2.0 + spacing) * pixel_size
                        d_min = min(item[0] for item in connected)
                        d_max = max(item[0] for item in connected)
                        p_start = p0 + d_min * n
                        p_end = p0 + d_max * n
                        connected_routes = sorted(
                            {item[3] for item in connected} | sroutes
                        )
                        missing_bus = gtfs_connecting - set(connected_routes)

                    # 2. Bridge remaining laterally offset parallel bus corridors beside the pill
                    # (not head-on short-stopping tips or behind/ahead segments along t).
                    if missing_bus:
                        dangling_endpoints_by_route = {}
                        for edge in graph.edges:
                            if graph.edges[edge]["junction"]:
                                continue
                            fe_d = fullEdge(edge[0])
                            seq_d = graph.edges[fe_d]["sequence"]
                            for end_idx, node_d in enumerate(fe_d):
                                cont_d = continuing_routes_at_node(graph, node_d, seq_d)
                                for r_d in (set(seq_d) - cont_d) & missing_bus:
                                    g_d = seg_geoms.get((fe_d, r_d))
                                    if g_d is None:
                                        continue
                                    pts_d = _line_pts(RouteStroke(r_d, g_d, "", 1.0))
                                    tip_d = pts_d[0 if end_idx == 0 else -1]
                                    d_out = _outward_tip_dir(pts_d, 0 if end_idx == 0 else -1)
                                    dangling_endpoints_by_route.setdefault(r_d, []).append(
                                        (tip_d, d_out)
                                    )

                        pill_geom = (
                            Point(p0)
                            if float(np.linalg.norm(p_end - p_start)) < 1e-3
                            else LineString([p_start, p_end])
                        )
                        bus_hits = {}
                        for item in line_items:
                            r_b = item.route
                            if (
                                r_b not in missing_bus
                                or item_edges.get(id(item), set()) & branch_edges
                            ):
                                continue
                            g_b = item.geometry
                            d_b = float(g_b.distance(pill_geom))
                            if d_b > bridge_dist:
                                continue
                            p_ref_pt, pt_b_pt = nearest_points(pill_geom, g_b)
                            s_b = float(g_b.project(pt_b_pt))
                            t2 = _tangent_at_dist(g_b, s_b)
                            if abs(float(np.dot(t, t2))) < 0.55:
                                continue
                            pt_b = np.array([pt_b_pt.x, pt_b_pt.y], dtype=float)
                            p_ref = np.array([p_ref_pt.x, p_ref_pt.y], dtype=float)
                            delta_b = pt_b - p_ref
                            along_t = abs(float(np.dot(delta_b, t)))
                            along_n = abs(float(np.dot(delta_b, n)))
                            n2 = np.array([-t2[1], t2[0]], dtype=float)
                            along_t2 = abs(float(np.dot(delta_b, t2)))
                            along_n2 = abs(float(np.dot(delta_b, n2)))
                            if along_n < along_t and along_n2 < along_t2:
                                continue
                            is_head_on_tip = False
                            for tip_d, d_out in dangling_endpoints_by_route.get(r_b, ()):
                                if (
                                    float(np.linalg.norm(tip_d - pt_b)) <= tip_match_tol
                                    and d_out is not None
                                ):
                                    to_st = p_ref - tip_d
                                    to_st_len = float(np.linalg.norm(to_st))
                                    if (
                                        to_st_len > 1e-6
                                        and along_t > along_n
                                        and float(np.dot(d_out, to_st / to_st_len)) > 0.2
                                    ):
                                        is_head_on_tip = True
                                        break
                            if is_head_on_tip:
                                continue
                            if r_b not in bus_hits or d_b < bus_hits[r_b][0]:
                                bus_hits[r_b] = (d_b, pt_b)

                        if bus_hits:
                            _, far_pt = max(
                                bus_hits.values(), key=lambda item: item[0]
                            )
                            if float(np.linalg.norm(p_end - p_start)) < 1e-3:
                                p_start = p0
                                p_end = far_pt
                            elif transect_added and len(connected) == 1 + len(transect_added):
                                cand_poly = LineString([p0, far_pt]).buffer(
                                    cap_radius, cap_style=1, quad_segs=32
                                )
                                if all(
                                    g_t.intersects(cand_poly)
                                    for _, _, _, _, g_t in transect_added
                                ):
                                    p_start = p0
                                    p_end = far_pt
                                else:
                                    spine_extra_pts = [far_pt]
                            else:
                                spine_extra_pts = [far_pt]
                            connected_routes = sorted(
                                set(connected_routes) | set(bus_hits)
                            )

            pill_tangent = t
            if spine_extra_pts:
                far_pt = spine_extra_pts[0]
                spine = _straight_station_spine(
                    p_start, p_end, far_pt, connected_routes, line_items, cap_radius
                )
                poly = spine.buffer(cap_radius, cap_style=1, quad_segs=32)
                marker_kind = "pill"
                pill_half_len_m = 0.5 * float(spine.length) + float(cap_radius)
            elif float(np.linalg.norm(p_end - p_start)) < 1e-3:
                poly = Point(p_start).buffer(cap_radius, quad_segs=32)
                marker_kind = "circle"
                pill_half_len_m = float(cap_radius)
            else:
                poly = LineString([p_start, p_end]).buffer(
                    cap_radius, cap_style=1, quad_segs=32
                )
                marker_kind = "pill"
                pill_half_len_m = 0.5 * float(np.linalg.norm(p_end - p_start)) + float(
                    cap_radius
                )

            connected_routes = sorted(
                set(connected_routes)
                | {
                    item.route
                    for item in line_items
                    if item.route in gtfs_connecting and item.geometry.intersects(poly)
                }
            )

            if (
                hub is None
                and not spine_extra_pts
                and (gtfs_connecting - set(connected_routes))
            ):
                best_slide = None
                for end_idx, s_end in ((0, 0.0), (1, centre_geom.length)):
                    node_end = fe_anchor[end_idx]
                    at_split = any(
                        fullEdge(nb) in branch_edges
                        for nb in graph.nodes[node_end].get("order", ())
                    )
                    if at_split:
                        # Stop one cap radius short so the marker stays clear of the branches.
                        s_end = margin if end_idx == 0 else centre_geom.length - margin
                    p_end_c = np.array(
                        centre_geom.interpolate(s_end).coords[0], dtype=float
                    )
                    t_end = _tangent_at_dist(centre_geom, s_end)
                    n_end = np.array([-t_end[1], t_end[0]], dtype=float)
                    slide_centers = [(0, p_end_c)]
                    for nb in () if at_split else graph.nodes[node_end].get("order", ()):
                        fe_nb = fullEdge(nb)
                        if fe_nb == fe_anchor or fe_nb not in edge_centres:
                            continue
                        cg_nb = edge_centres[fe_nb]
                        s_nb = 0.0 if nb == fe_nb[0] else cg_nb.length
                        t_nb = _tangent_at_dist(cg_nb, s_nb)
                        if abs(float(np.dot(t_end, t_nb))) < 0.85:
                            continue
                        p_nb = np.array(cg_nb.coords[0 if nb == fe_nb[0] else -1], dtype=float)
                        if float(np.linalg.norm(p_nb - p_end_c)) <= slide_gap_max:
                            slide_centers.append((1, 0.5 * (p_end_c + p_nb)))
                    for is_junc_mid, p_cand_c in slide_centers:
                        d_cpt = float(Point(p_cand_c).distance(cpt))
                        if d_cpt > station_search_dist:
                            continue
                        ps_end = p_cand_c + d_min * n_end
                        pe_end = p_cand_c + d_max * n_end
                        if float(np.linalg.norm(pe_end - ps_end)) < 1e-3:
                            cand_poly = Point(ps_end).buffer(cap_radius, quad_segs=32)
                        else:
                            cand_poly = LineString([ps_end, pe_end]).buffer(
                                cap_radius, cap_style=1, quad_segs=32
                            )
                        cand_routes = sorted(
                            set(seq)
                            | sroutes
                            | {
                                item.route
                                for item in line_items
                                if item.route in gtfs_connecting
                                and item.geometry.intersects(cand_poly)
                            }
                        )
                        if len(cand_routes) > len(connected_routes):
                            score = (len(cand_routes), is_junc_mid, -d_cpt)
                            if best_slide is None or score > best_slide[0]:
                                best_slide = (score, cand_poly, cand_routes, t_end)
                if best_slide is not None:
                    _, poly, connected_routes, pill_tangent = best_slide
                else:
                    reachable = [
                        item
                        for item in line_items
                        if not item_edges.get(id(item), set()) & branch_edges
                    ]
                    # Routes that end nearby are drawn up to the pill later, by
                    # _snap_station_dangling_tips; turning would pull the pill away from them.
                    missing_routes = gtfs_connecting - set(connected_routes)
                    ends_nearby = any(
                        poly.distance(Point(node_points[node][r])) <= overshoot_dist
                        for fe in edge_centres
                        for node in fe
                        for r in set(graph.edges[fe]["sequence"])
                        - continuing_routes_at_node(graph, node, graph.edges[fe]["sequence"])
                        if r in missing_routes
                    )
                    spine = None if ends_nearby else _turned_station_spine(
                        poly,
                        float(np.linalg.norm(p_end - p_start)),
                        sroutes,
                        connected_routes,
                        missing_routes,
                        reachable,
                        cap_radius,
                        total_thickness,
                    )
                    if spine is not None:
                        poly = spine.buffer(cap_radius, cap_style=1, quad_segs=32)
                        marker_kind = "pill"
                        pill_half_len_m = 0.5 * float(spine.length) + float(cap_radius)
                        d_x, d_y = np.subtract(spine.coords[1], spine.coords[0])
                        pill_tangent = np.array([-d_y, d_x]) / spine.length
                        connected_routes = sorted(
                            set(connected_routes)
                            | {
                                item.route
                                for item in reachable
                                if item.route in gtfs_connecting
                                and item.geometry.intersects(poly)
                            }
                        )

            filtered_routes = sorted(set(connected_routes) & drawn_routes)
            if filtered_routes:
                station_markers.append(
                    _make_station_marker(
                        name=station.name,
                        polygon=poly,
                        stop_ids=station.stop_ids,
                        station_routes=sorted(sroutes),
                        routes=filtered_routes,
                        style=marker_style,
                        marker_kind=marker_kind,
                        corridor_angle_deg=(
                            0.0 if marker_kind == "circle" else _corridor_angle_deg(pill_tangent)
                        ),
                        pill_half_len_m=pill_half_len_m,
                        is_hub=is_hub_station,
                        sort_key=station.sort_key,
                        merged_names=station.merged_names,
                    )
                )

        station_markers = _merge_overlapping_station_markers(
            station_markers,
            station_catalog,
            gtfs_connecting_by_station,
            line_items,
        )
        _shift_nearby_interlines_to_stations(
            line_items,
            station_markers,
            config,
            max_dist=min(station_search_dist, MAX_STATION_REACH_M),
            any_partner_dist=min(overshoot_dist, MAX_STATION_REACH_M),
        )
        _straighten_station_junction_approaches(
            line_items,
            station_markers,
            max_gap=min(overshoot_dist, MAX_STATION_REACH_M),
            slot_width=total_thickness,
        )
        _hide_blocking_lane_shifts(
            line_items,
            station_markers,
            gtfs_connecting_by_station,
            config,
            max_gap=min(overshoot_dist, MAX_STATION_REACH_M),
        )
        _clip_station_dangling_overshoots(
            line_items,
            station_markers,
            config,
            max_overshoot=min(overshoot_dist, MAX_STATION_REACH_M),
        )
        _snap_station_dangling_tips(
            line_items,
            station_markers,
            gtfs_connecting_by_station,
            config,
            max_snap_gap=min(overshoot_dist, MAX_STATION_REACH_M),
        )
        # Never emit empty markers that end up touching zero drawn strokes or junctions.
        station_markers = [
            st
            for st in station_markers
            if st.routes and any(item.geometry.intersects(st.polygon) for item in line_items)
        ]

    line_items = apply_width_tapers(line_items, config)
    apply_service_level_fades(line_items, service_levels)
    assign_route_sort_keys(
        line_items,
        route_order,
        route_metadata=route_metadata,
        route_service_levels=route_service_levels,
        service_level_rank=service_level_rank,
    )
    final_strokes = [item for item in line_items if isinstance(item, RouteStroke)]
    final_junctions = [item for item in line_items if isinstance(item, JunctionCurve)]
    stop_dot_snap_dist = (
        float(max_snap_dist) if max_snap_dist is not None else STOP_DOT_SNAP_DIST_M
    )
    stop_dots = (
        build_stop_dots(
            line_items,
            station_markers,
            station_catalog,
            stops,
            route_stopping_patterns,
            band_name=band_name or "",
            directional_suffix_pattern=stations_cfg.directional_suffix_pattern,
            merge_radius_m=GTFS_CONNECTING_STOP_RADIUS_M,
            pixel_size=pixel_size,
            max_snap_dist=stop_dot_snap_dist,
            endpoint_tol=max(
                STOP_DOT_ENDPOINT_TOL_M, TAPER_ENDPOINT_TOL_SLOTS * config.standard_slot
            ),
        )
        if stop_dots_enabled and stops
        else []
    )
    shields = (
        build_route_shields(
            final_strokes,
            final_junctions,
            station_markers,
            config,
            route_metadata if route_metadata is not None else {},
            shield_routes,
            shield_style,
            band_name or "",
        )
        if shield_style is not None
        else []
    )
    labels = (
        build_station_labels(
            station_markers,
            label_style,
            label_mode,
            pixel_size,
            band_name or "",
            final_strokes,
            preferred_label_sides,
        )
        if label_style is not None
        else []
    )
    return MapScene(
        strokes=final_strokes,
        junctions=final_junctions,
        stations=station_markers,
        utm=utm,
        band_name=band_name,
        shields=shields,
        labels=labels,
        stop_dots=stop_dots,
        shield_rotate=shield_style.rotate if shield_style is not None else True,
    )
