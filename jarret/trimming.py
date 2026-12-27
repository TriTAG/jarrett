"""Edge trimming and short-edge collapse: resolves trims, corner clearances, and slices corridor edges."""
import math
from itertools import combinations, product

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from .corridors import LayoutConfig, _corridor_max_reach
from .graph import (
    add_junction_pass,
    continuing_routes_at_node,
    interline_key,
    junction_route_pairs,
)
from .junctions import (
    TAPER_LENGTH_PX,
    _cross2d,
    are_non_crossing_at_node,
    build_junction_curves,
    build_junction_points,
    curves_strictly_cross,
    index_junction_curves,
    junction_curve_radius,
    oriented_offset_curve,
    shares_route_endpoint,
    target_curve_spacing,
)
from .util import firstNode, fullEdge, getDirection, intersection

# Trimming and collapse tolerances expressed in pixels or multiples of the standard Route Slot
# (config.standard_slot = (standard_line_thickness + spacing) * pixel_size).
# Multipliers preserve legacy GRT z_ML=14 behaviour (px ≈ 3.47 m/px, S ≈ 13.87 m).
# Factor for averaging two adjacent Route Slot widths (center-to-center spacing).
_HALF_FACTOR = 0.5
# Douglas-Peucker simplification tolerance applied when slicing trimmed edges (~1 m at z14).
TRIM_SIMPLIFY_PX = 0.3
TRIM_SIMPLIFY_MIN_M = 0.5
# Minimum overshoot or gap-improvement delta considered significant (~0.5 m at z14).
TRIM_FINE_TOL_SLOTS = 0.04
# Absolute floor on endpoint-coincidence tolerance during crossing checks.
TRIM_ENDPOINT_TOL_MIN_M = 0.5
# Minimum meaningful trim/extra-radius increment and forward tangent probe step (~1 m at z14).
TRIM_STEP_TOL_SLOTS = 0.08
# Minimum kept edge remnant and reversal check distance (~2 m at z14).
TRIM_MIN_KEEP_SLOTS = 0.15
# Safety margin left on an edge so iterative trims do not collapse it completely (~5 m at z14).
TRIM_REMNANT_MARGIN_SLOTS = 0.35
# Floor on branch trim clearance and minimum leg length kept when widening corners (~15 m at z14).
TRIM_BRANCH_CLEARANCE_SLOTS = 1.1
# Minimum leg length kept when balancing T-stub corner radii (~20 m at z14).
TRIM_T_STUB_KEEP_SLOTS = 1.5
# Cosine of the outward-direction angle below which a bend counts as obtuse (deflection <= ~45 deg;
# matches the existing obtuse-bend guard in calc_edge_trim and resolve_corner_overshoots).
TRIM_OBTUSE_BEND_COS_THRESHOLD = -0.7
# Maximum overshoot (in standard Route Slots) on an obtuse bend's under-trimmed arm that
# resolve_corner_overshoots may trim even when the opposite arm already has surplus setback
# past -config.min_radius. Recovers monotonic circular arcs on small overshoots while leaving
# large outer-lane mismatches (e.g. Duke St W) on their compact straight-trim fallback.
TRIM_OBTUSE_MAX_OVERSHOOT_SLOTS = 1.0
# Floor on max overshoot trim and T-stub extra radius (~50 m at z14).
TRIM_MAX_OVERSHOOT_SLOTS = 3.6
# Floor on max extra corner radius in resolve_pinched_corners (~120 m at z14).
TRIM_MAX_EXTRA_RADIUS_SLOTS = 8.5
# Longest branch stub that may be absorbed into its fork when it runs too close to a sibling branch
# (~60 m at z14). Matches PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS, above which a branch counts as a corridor.
TRIM_CROWDED_STUB_MAX_SLOTS = 4.3
# Fraction of an edge's length preserved when clamping trim at a terminating endpoint.
_MIN_KEEP_LENGTH_SHARE = 0.1
# Fraction of target spacing below which resolve_mid_curve_pinches triggers trimming on a
# fallback curve pinching a non-crossing sibling (covers moderate S-curve-vs-arc pinches such
# as 0.877x while skipping pairs that are already nearly at nominal separation).
TRIM_MID_CURVE_PINCH_TRIGGER_FRACTION = 0.92
# Target separation fraction that _mid_curve_pinch_extra_trim aims to reach before stopping.
TRIM_MID_CURVE_PINCH_GOAL_FRACTION = 0.98
# Rounds of lengthening S-curve chords; each round re-measures the curves after the last one.
TRIM_SCURVE_CHORD_PASSES = 3
# Fraction of the full bundle spacing below which a stub counts as crowding its sibling branch.
TRIM_CROWDED_STUB_CLEARANCE_FRACTION = 0.9
# Minimum setback on the thinner side of a straight degree-2 width-change joint, in
# multiples of config.standard_slot, so the offset shift renders as a short slope instead
# of an abrupt sideways step (until tapered strokes replace Junction Curves at splits).
STRAIGHT_WIDTH_STEP_SLOPE_SLOTS = 1.0
# Minimum longitudinal-to-lateral ratio for a straight degree-2 width-change slope so
# wide multi-route width drops never turn sharply or trigger audit sharp_bend.
STRAIGHT_WIDTH_STEP_SLOPE_RATIO = 1.5
# Maximum centreline lateral offset (in standard Route Slots) for a straight degree-2
# joint to be treated as an inline width-change step rather than a shifted-street S-curve.
STRAIGHT_WIDTH_STEP_CENTER_TOL_SLOTS = 0.05
# Tolerance (metres) for comparing Corridor widths and offset shifts at a width-change joint.
_CORRIDOR_WIDTH_EPS_M = 1e-6


def _is_level_split_node(graph, node) -> bool:
    """Return True if half-edge node *node* lies on a Service Level split joint."""
    return bool(graph.nodes[node].get("level_split", False))


def _can_collapse_edge(graph, edge) -> bool:
    """Return True when collapsing *edge* will not erase a terminating route or level-split joint."""
    if _is_level_split_node(graph, edge[0]) or _is_level_split_node(graph, edge[1]):
        return False
    routes = set(graph.edges[edge].get("routes", ()))
    if not routes:
        return True
    return all(routes <= continuing_routes_at_node(graph, n, routes) for n in edge)


def slice_edge_geom(geom, trim_start, trim_end, *, simplify_tol: float = 1.0):
    """Return *geom* trimmed by *trim_start* at its start and *trim_end* at its end."""
    xy = shapely.get_coordinates(geom)
    deltas = np.diff(xy, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    distances = np.empty(len(xy), dtype=float)
    distances[0] = 0.0
    np.cumsum(seg_lens, out=distances[1:])
    d = float(distances[-1]) - trim_end
    starti = int(np.searchsorted(distances, trim_start, side="left"))
    endi = int(np.searchsorted(distances, d, side="left"))
    xs = xy[:, 0]
    ys = xy[:, 1]
    start_x = float(np.interp(trim_start, distances, xs))
    start_y = float(np.interp(trim_start, distances, ys))
    end_x = float(np.interp(d, distances, xs))
    end_y = float(np.interp(d, distances, ys))
    mid = xy[starti:endi]
    n_mid = len(mid)
    out = np.empty((n_mid + 2, 2), dtype=float)
    out[0, 0] = start_x
    out[0, 1] = start_y
    if n_mid:
        out[1 : 1 + n_mid] = mid
    out[-1, 0] = end_x
    out[-1, 1] = end_y
    return LineString(out).simplify(simplify_tol)


def _trimmed_offset_snapshot(
    graph,
    config: LayoutConfig,
    *,
    collect_segs=False,
    only_edges=None,
    snap_cache=None,
):
    """Compute provisional trimmed offset endpoints/directions (and optionally segments)."""
    simplify_tol = max(TRIM_SIMPLIFY_MIN_M, TRIM_SIMPLIFY_PX * config.pixel_size)
    seg_geoms = {} if collect_segs else None
    node_points = {}
    node_dirs = {}
    edges_iter = only_edges if only_edges is not None else graph.edges
    for edge in edges_iter:
        if not graph.has_edge(*edge) or graph.edges[edge]["junction"]:
            continue
        A, B = fullEdge(edge[0])
        current_edge = graph.edges[edge]
        trimA = graph.nodes[A]["trim"]
        trimB = graph.nodes[B]["trim"]
        geom_orig = current_edge["geom"]
        if trimA + trimB >= geom_orig.length - 1e-3:
            continue
        fe = (A, B)
        ckey = (fe, trimA, trimB, id(geom_orig)) if snap_cache is not None else None
        cached = snap_cache.get(ckey) if ckey is not None else None
        if cached is not None and (not collect_segs or cached[4] is not None):
            dirA, dirB, ptsA, ptsB, edge_segs = cached
            node_dirs[A] = dirA
            node_dirs[B] = dirB
            node_points[A] = ptsA
            node_points[B] = ptsB
            if collect_segs:
                for route, g in edge_segs.items():
                    seg_geoms[(fe, route)] = g
            continue
        trimmed = slice_edge_geom(
            geom_orig, trimA, trimB, simplify_tol=simplify_tol
        )
        centre_geom = trimmed.simplify(config.standard_slot * _HALF_FACTOR)
        _, dirA = getDirection(centre_geom, True)
        _, dirB = getDirection(centre_geom, False)
        node_dirs[A] = dirA
        node_dirs[B] = dirB
        ptsA = {}
        ptsB = {}
        edge_segs = {} if collect_segs else None
        for route in current_edge["sequence"]:
            geom = oriented_offset_curve(centre_geom, current_edge["offsets"][route])
            ptsA[route] = geom.coords[0]
            ptsB[route] = geom.coords[-1]
            if collect_segs:
                seg_geoms[(fe, route)] = geom
                edge_segs[route] = geom
        node_points[A] = ptsA
        node_points[B] = ptsB
        if ckey is not None:
            snap_cache[ckey] = (dirA, dirB, ptsA, ptsB, edge_segs)
    return node_points, node_dirs, seg_geoms


def _pass_ends_by_visit(junc, route, trip_id, near):
    """Map each visit *trip_id* makes to *near*'s edge onto the far ``(end, visit)`` it crosses *junc* to."""
    ends = {}
    for crossing in junc.get("passes", {}).get(route, {}).get(trip_id, ()):
        near_visits = [visit for end, visit in crossing if end == near]
        far_ends = [(end, visit) for end, visit in crossing if end != near]
        if near_visits and far_ends:
            ends.setdefault(near_visits[0], []).append(far_ends[0])
    return ends


def _match_trips_through_edge(juncA, A, juncB, B, route):
    """Return the trips of *route* that cross *juncA*, edge *(A, B)* and *juncB* consecutively.

    The result maps trip ids to their merged ``((endA, visitA), (endB, visitB))`` passes. A trip
    running along the edge more than once only matches when a single visit uses both junctions.
    Trips joined by block links, or lacking recorded passes on either side, match by id alone.
    """
    common = {t[0] for t in juncA["routes"][route]} & {t[0] for t in juncB["routes"][route]}
    linked = {
        tid
        for junc in (juncA, juncB)
        for pair in junc.get("block_pairs", {}).get(route, ())
        for tid in pair
    }
    matched = {}
    for tid in common:
        endsA = _pass_ends_by_visit(juncA, route, tid, A)
        endsB = _pass_ends_by_visit(juncB, route, tid, B)
        merged = [
            (farA, farB)
            for visit in endsA.keys() & endsB.keys()
            for farA, farB in product(endsA[visit], endsB[visit])
        ]
        if merged or tid in linked or not endsA or not endsB:
            matched[tid] = merged
    return matched


def apply_edge_collapses(graph, to_kill):
    """Collapse short edges in *to_kill* that do not share endpoints in this pass."""
    touched = set()
    for edge in to_kill:
        A, B = edge
        if A not in graph or B not in graph or A in touched or B in touched:
            continue
        orderA = list(graph.nodes[A]["order"])
        orderB = list(graph.nodes[B]["order"])
        if any(o in touched for o in orderA) or any(o in touched for o in orderB):
            continue
        ab_routes = graph.edges[A, B]["routes"]
        for endA, endB in product(orderA, orderB):
            if endA == endB:
                continue
            juncA = graph.edges[A, endA]
            juncB = graph.edges[B, endB]
            routesA = juncA["routes"]
            routesB = juncB["routes"]
            bpA = juncA.get("block_pairs", {})
            bpB = juncB.get("block_pairs", {})
            routes = {}
            block_pairs = {}
            merged_passes = {}
            for r in set(routesA).intersection(routesB).intersection(ab_routes):
                common = _match_trips_through_edge(juncA, A, juncB, B, r)
                if common:
                    merged_passes[r] = common
                    merged_trips = set(common)
                    merged_bp = set()
                    for t1, t2 in bpA.get(r, set()) | bpB.get(r, set()):
                        if t1 in common or t2 in common:
                            merged_trips.add(t1)
                            merged_trips.add(t2)
                            merged_bp.add((t1, t2))
                    routes[r] = [(tid, 1) for tid in sorted(merged_trips)]
                    if merged_bp:
                        block_pairs[r] = merged_bp
                elif not routesA[r] or not routesB[r]:
                    routes[r] = []
            interlines = {}
            pairsA = [
                (r_end, r_ab)
                for r_end, r_ab, _ in junction_route_pairs(juncA, endA, A)
                if r_ab in ab_routes
            ]
            pairsB = [
                (r_ab, r_end)
                for r_ab, r_end, _ in junction_route_pairs(juncB, B, endB)
                if r_ab in ab_routes
            ]
            for r_endA, r_ab1 in pairsA:
                for r_ab2, r_endB in pairsB:
                    if r_ab1 == r_ab2 and r_endA != r_endB:
                        key = interline_key(endA, r_endA, endB, r_endB)
                        interlines[key] = interlines.get(key, 0) + 1
            if (endA, endB) not in graph.edges:
                graph.add_edge(
                    endA,
                    endB,
                    junction=True,
                    routes=routes,
                    interlines=interlines,
                    block_pairs=block_pairs,
                )
            else:
                if routes:
                    existing = graph.edges[endA, endB]["routes"]
                    for r, tlist in routes.items():
                        existing.setdefault(r, []).extend(tlist)
                if block_pairs:
                    existing_bp = graph.edges[endA, endB].setdefault("block_pairs", {})
                    for r, bps in block_pairs.items():
                        existing_bp.setdefault(r, set()).update(bps)
                if interlines:
                    existing_il = graph.edges[endA, endB].setdefault("interlines", {})
                    for k, cnt in interlines.items():
                        existing_il[k] = existing_il.get(k, 0) + cnt
            merged_junc = graph.edges[endA, endB]
            for r, trip_passes in merged_passes.items():
                for tid, crossings in trip_passes.items():
                    for (farA, visitA), (farB, visitB) in crossings:
                        add_junction_pass(merged_junc, r, tid, farA, visitA, farB, visitB)
        was_split = {n: _is_level_split_node(graph, n) for n in (*orderA, *orderB)}
        for endA in orderA:
            order = graph.nodes[endA]["order"]
            i = order.index(A)
            replacement = [n for n in orderB if n != endA and n not in order]
            graph.nodes[endA]["order"] = order[0:i] + replacement + order[i + 1 :]
        for endB in orderB:
            order = graph.nodes[endB]["order"]
            i = order.index(B)
            replacement = [n for n in orderA if n != endB and n not in order]
            graph.nodes[endB]["order"] = order[0:i] + replacement + order[i + 1 :]
        for end in {*orderA, *orderB}:
            if not was_split.get(end):
                continue
            new_order = graph.nodes[end]["order"]
            if len(new_order) != 1 or any(
                not was_split.get(n, _is_level_split_node(graph, n)) for n in new_order
            ):
                graph.nodes[end].pop("level_split", None)
        graph.remove_nodes_from(edge)
        touched.update([A, B, *orderA, *orderB])


def _pair_radii_for_junction(graph, node_a, node_b, junc_edge, sin_ab, raw_pairs, base_r):
    """Return per-pair concentric corner radii ``{(rA, rB): radius}``, falling back to *base_r*."""
    edge_a = graph.edges[fullEdge(node_a)]
    edge_b = graph.edges[fullEdge(node_b)]
    seq_a = list(edge_a.get("sequence") or ())
    seq_b = list(edge_b.get("sequence") or ())
    if not seq_a or not seq_b:
        return {pair: base_r for pair in raw_pairs}
    if firstNode(node_a) == firstNode(node_b):
        seq_b.reverse()
    right = sin_ab > 0
    if right and firstNode(node_a) or not right and not firstNode(node_a):
        seq_a.reverse()
        seq_b.reverse()
    ra_set = {rA for rA, _ in raw_pairs}
    rb_set = {rB for _, rB in raw_pairs}
    routes_a = [r for r in seq_a if r in ra_set]
    routes_b = [r for r in seq_b if r in rb_set]
    if not routes_a or not routes_b:
        return {pair: base_r for pair in raw_pairs}
    offsets_a = edge_a.get("offsets", {})
    offsets_b = edge_b.get("offsets", {})
    if routes_a[0] not in offsets_a or routes_b[0] not in offsets_b:
        return {pair: base_r for pair in raw_pairs}
    offset_a0 = offsets_a[routes_a[0]]
    offset_b0 = offsets_b[routes_b[0]]
    idx_a = {r: i for i, r in enumerate(routes_a)}
    idx_b = {r: i for i, r in enumerate(routes_b)}
    return {
        (rA, rB): (
            junction_curve_radius(
                edge_a, edge_b, offset_a0, offset_b0, idx_a, idx_b, raw_pairs, rA, rB, base_r
            )
            if rA in idx_a and rB in idx_b
            else base_r
        )
        for rA, rB in raw_pairs
    }


def calc_edge_trim(graph, A, current_edge, config: LayoutConfig):
    """Compute the required setback trim at corridor endpoint *A*."""
    T = np.array([[0, 1], [-1, 0]])
    trimA = 0
    endA, dA = getDirection(current_edge["geom"], firstNode(A))
    graph.nodes[A]["dir"] = dA
    for other in graph.nodes[A]["order"]:
        if (A, other) in graph.edges:
            junc_edge = graph.edges[A, other]
            other_edge = graph.edges[fullEdge(other)]
            raw_pairs = [
                (rA, rO)
                for rA, rO, _ in junction_route_pairs(junc_edge, A, other)
                if rA in current_edge["offsets"] and rO in other_edge["offsets"]
            ]
            if not raw_pairs:
                continue
            endO, dO = getDirection(other_edge["geom"], firstNode(other))
            cosAO = np.dot(dA, dO)
            sinAO = _cross2d(dA, dO)
            angle = np.arctan2(abs(sinAO), cosAO)
            junc_edge["angle"] = angle
            base_r = config.min_radius + junc_edge.get("extra_radius", 0.0)
            pair_radii = _pair_radii_for_junction(
                graph, A, other, junc_edge, sinAO, raw_pairs, base_r
            )
            for rA, rO in raw_pairs:
                offsetA = (
                    current_edge["offsets"][rA]
                    if firstNode(A)
                    else -current_edge["offsets"][rA]
                )
                pA = endA + offsetA * np.dot(dA, T)
                offsetO = (
                    other_edge["offsets"][rO]
                    if firstNode(other)
                    else -other_edge["offsets"][rO]
                )
                pO = endO + offsetO * np.dot(dO, T)
                use_straight_trim = np.sin(config.max_angle) > np.sin(angle)
                if not use_straight_trim:
                    tAO2 = abs(sinAO) / max(1 + cosAO, 1e-300)
                    radius = pair_radii[(rA, rO)]
                    setback = radius / tAO2
                    adjustment = _cross2d(pO - pA, dO) / sinAO
                    other_adjustment = _cross2d(pO - pA, dA) / sinAO
                    # For obtuse bends (deflection <= ~45 deg), an outer-lane offset
                    # mismatch can push the circular-arc corner past one endpoint and
                    # force an oversized trim + long straight tail on the other arm.
                    if cosAO < -0.7 and (
                        setback + adjustment < 0.0 or setback + other_adjustment < 0.0
                    ):
                        use_straight_trim = True
                if use_straight_trim:
                    lat_shift = abs(_cross2d(pO - pA, dA))
                    along = float(np.dot(pO - pA, dA))
                    center_lat = abs(_cross2d(endO - endA, dA))
                    is_deg2_inline = (
                        len(graph.nodes[A]["order"]) == 1
                        and len(graph.nodes[other]["order"]) == 1
                        and cosAO < 0.0
                        and center_lat
                        <= STRAIGHT_WIDTH_STEP_CENTER_TOL_SLOTS * config.standard_slot
                    )
                    wA = float(current_edge.get("width", 0.0))
                    wO = float(other_edge.get("width", 0.0))
                    is_width_step = (
                        is_deg2_inline
                        and lat_shift > _CORRIDOR_WIDTH_EPS_M
                        and (
                            abs(wA - wO) > _CORRIDOR_WIDTH_EPS_M
                            or _is_level_split_node(graph, A)
                            or _is_level_split_node(graph, other)
                        )
                    )
                    if is_width_step:
                        slope = max(
                            STRAIGHT_WIDTH_STEP_SLOPE_SLOTS * config.standard_slot,
                            STRAIGHT_WIDTH_STEP_SLOPE_RATIO * lat_shift,
                        )
                        if wA > wO + _CORRIDOR_WIDTH_EPS_M:
                            # Keep the thicker side right up to the joint.
                            trim = 0.0
                        elif wA < wO - _CORRIDOR_WIDTH_EPS_M:
                            # Set the thinner side back so the connecting curve slopes cleanly.
                            trim = max(0.0, slope + along)
                        else:
                            # Equal total width (e.g. offsetting level swaps): share the slope.
                            trim = max(0.0, _HALF_FACTOR * slope + _HALF_FACTOR * along)
                    else:
                        radius = config.min_radius + 0.5 * (
                            pair_radii[(rA, rO)] - config.min_radius
                        )
                        needed = (
                            np.sqrt(
                                max(
                                    0.0,
                                    radius ** 2.0
                                    - max(0.0, radius - lat_shift * 0.5) ** 2.0,
                                )
                            )
                            * 1.1
                        )
                        s_curve_need = min(
                            center_lat * 1.25, current_edge["geom"].length * 0.3
                        )
                        needed = max(needed, s_curve_need)
                        trim = max(0.0, needed + along * 0.5)
                else:
                    trim = max(0.0, setback + adjustment)
                trimA = max(trimA, trim)
    return trimA


def _is_short_s_curve_bridge(graph, A, B, current_edge, trimA, trimB, config: LayoutConfig):
    """Return True when *A-B* is a short straight pass-through bridge between two S-curve offset shifts."""
    geom = current_edge["geom"]
    remaining = geom.length - (trimA + trimB)
    ab_routes = set(current_edge["routes"])
    if not ab_routes:
        return False
    contA = continuing_routes_at_node(graph, A, ab_routes)
    contB = continuing_routes_at_node(graph, B, ab_routes)
    if not (ab_routes <= contA and ab_routes <= contB):
        return False

    endA, dA = getDirection(geom, firstNode(A))
    endB, dB = getDirection(geom, firstNode(B))
    sin_max = math.sin(config.max_angle)
    cos_max = math.cos(config.max_angle)
    # Bridge itself must be nearly straight (opposite endpoint directions).
    if float(np.dot(dA, dB)) > -cos_max:
        return False

    T = np.array([[0, 1], [-1, 0]])
    lat_shifts = []
    outer_dirs = []
    for node, endN, dN in ((A, endA, dA), (B, endB, dB)):
        active = []
        for other in graph.nodes[node].get("order", ()):
            if (node, other) not in graph.edges:
                continue
            junc_edge = graph.edges[node, other]
            other_edge = graph.edges[fullEdge(other)]
            raw_pairs = [
                (rA, rO)
                for rA, rO, _ in junction_route_pairs(junc_edge, node, other)
                if rA in current_edge["offsets"] and rO in other_edge["offsets"]
            ]
            if raw_pairs:
                active.append((other, other_edge, raw_pairs))
        if len(active) != 1:
            return False
        other, other_edge, raw_pairs = active[0]
        endO, dO = getDirection(other_edge["geom"], firstNode(other))
        sinAO = _cross2d(dN, dO)
        cosAO = float(np.dot(dN, dO))
        if cosAO >= 0.0 or abs(sinAO) >= sin_max:
            return False
        max_lat = 0.0
        for rA, rO in raw_pairs:
            offsetA = (
                current_edge["offsets"][rA]
                if firstNode(node)
                else -current_edge["offsets"][rA]
            )
            offsetO = (
                other_edge["offsets"][rO]
                if firstNode(other)
                else -other_edge["offsets"][rO]
            )
            pA = endN + offsetA * np.dot(dN, T)
            pO = endO + offsetO * np.dot(dO, T)
            max_lat = max(max_lat, abs(_cross2d(pO - pA, dN)))
        if max_lat <= config.spacing * config.pixel_size:
            return False
        lat_shifts.append(max_lat)
        outer_dirs.append(dO)

    # Outer arms must also be roughly collinear (no sharp net bend across the bridge).
    if float(np.dot(outer_dirs[0], outer_dirs[1])) > -0.7:
        return False
    return remaining <= lat_shifts[0] + lat_shifts[1]


def run_trim_collapses(graph, config: LayoutConfig):
    """Iteratively trim and collapse edges whose combined endpoint trims exceed length."""
    slot_w = config.standard_slot
    min_keep_cap = TRIM_MIN_KEEP_SLOTS * slot_w
    remnant_tol = TRIM_REMNANT_MARGIN_SLOTS * slot_w
    dirty_edges = None
    while True:
        to_kill = []
        for edge in graph.edges:
            current_edge = graph.edges[edge]
            if not current_edge["junction"]:
                if dirty_edges is not None and fullEdge(edge[0]) not in dirty_edges:
                    continue
                A, B = edge
                trimA = calc_edge_trim(graph, A, current_edge, config)
                trimB = calc_edge_trim(graph, B, current_edge, config)
                graph.nodes[A]["trim"] = trimA
                graph.nodes[B]["trim"] = trimB
                length = current_edge["geom"].length
                splitA = _is_level_split_node(graph, A)
                splitB = _is_level_split_node(graph, B)
                if trimA + trimB > length:
                    ab_routes = set(current_edge["routes"])
                    contA = continuing_routes_at_node(graph, A, ab_routes)
                    contB = continuing_routes_at_node(graph, B, ab_routes)
                    termA = ab_routes - contA
                    termB = ab_routes - contB
                    min_keep = min(min_keep_cap, _MIN_KEEP_LENGTH_SHARE * length)
                    if termB and (termB & contA) and not termA and trimA + min_keep < length:
                        graph.nodes[B]["trim"] = max(0.0, length - trimA - min_keep)
                        continue
                    if termA and (termA & contB) and not termB and trimB + min_keep < length:
                        graph.nodes[A]["trim"] = max(0.0, length - trimB - min_keep)
                        continue
                    to_kill.append(edge)
                elif length - (trimA + trimB) < remnant_tol:
                    if (splitA or splitB) and length - (trimA + trimB) >= min_keep_cap:
                        continue
                    ordA = graph.nodes[A].get("order", ())
                    ordB = graph.nodes[B].get("order", ())
                    if ordA and ordB and (len(ordA) == 1 or len(ordB) == 1):
                        ab_routes = set(current_edge["routes"])
                        contA = continuing_routes_at_node(graph, A, ab_routes)
                        contB = continuing_routes_at_node(graph, B, ab_routes)
                        if ab_routes <= contA and ab_routes <= contB:
                            to_kill.append(edge)
                elif _is_short_s_curve_bridge(graph, A, B, current_edge, trimA, trimB, config):
                    if splitA or splitB:
                        continue
                    to_kill.append(edge)
        if not to_kill:
            break
        # Only edges within 2 hops of a collapsed edge can have their trims or collapse
        # predicates affected by apply_edge_collapses.
        affected_nodes = set()
        for A, B in to_kill:
            affected_nodes.add(A)
            affected_nodes.add(B)
            for end in (A, B):
                for nb in graph.nodes[end].get("order", ()):
                    affected_nodes.add(nb)
                    fe_nb = fullEdge(nb)
                    opp = fe_nb[1] if nb == fe_nb[0] else fe_nb[0]
                    affected_nodes.add(opp)
                    for nb2 in graph.nodes[opp].get("order", ()):
                        affected_nodes.add(nb2)
        apply_edge_collapses(graph, to_kill)
        dirty_edges = {fullEdge(u) for u in affected_nodes if u in graph}


def _splits_without_crossing(graph, trunk, end_a, routes_a, end_b, routes_b):
    """Return True when *trunk*'s routes part for *end_a* and *end_b* without crossing each other."""
    trunk_routes = graph.edges[fullEdge(trunk)]["sequence"]
    pairs = [
        (r_a, r_b)
        for r_a, r_b in product(trunk_routes, repeat=2)
        if r_a in routes_a and r_b in routes_b
    ]
    return bool(pairs) and all(
        are_non_crossing_at_node(graph, trunk, r_a, end_a, r_b, end_b) for r_a, r_b in pairs
    )


def _is_crowded_branch_stub(graph, edge, config: LayoutConfig):
    """Return True when *edge* is a short branch that bends before clearing a sibling branch.

    The stub must lead from a fork to a plain bend. No trim within it can separate its routes from
    the sibling's, because the two bundles still overlap where the stub ends. Branches whose routes
    must cross each other at the fork are left alone, since they overlap wherever they are drawn.
    """
    stub = graph.edges[edge]
    if stub["geom"].length > TRIM_CROWDED_STUB_MAX_SLOTS * config.standard_slot:
        return False
    routes = set(stub["routes"])
    if not routes:
        return False
    for fork, bend in (edge, edge[::-1]):
        if len(graph.nodes[bend]["order"]) != 1:
            continue
        if not all(routes <= continuing_routes_at_node(graph, n, routes) for n in edge):
            continue
        _, fork_dir = getDirection(stub["geom"], firstNode(fork))
        bend_pt, _ = getDirection(stub["geom"], firstNode(bend))
        for sibling in graph.nodes[fork]["order"]:
            branch = graph.edges[fullEdge(sibling)]
            if not routes.isdisjoint(branch["routes"]):
                continue
            _, sibling_dir = getDirection(branch["geom"], firstNode(sibling))
            if float(np.dot(fork_dir, sibling_dir)) <= 0.0:
                continue
            if not any(
                _splits_without_crossing(graph, trunk, fork, routes, sibling, branch["routes"])
                for trunk in graph.nodes[fork]["order"]
            ):
                continue
            needed = _corridor_max_reach(stub) + _corridor_max_reach(branch)
            if Point(bend_pt).distance(branch["geom"]) < needed * TRIM_CROWDED_STUB_CLEARANCE_FRACTION:
                return True
    return False


def collapse_crowded_branch_stubs(graph, config: LayoutConfig):
    """Absorb crowded branch stubs so each fork curves straight onto the branch beyond the bend."""
    while True:
        to_kill = [
            edge
            for edge in graph.edges
            if not graph.edges[edge]["junction"]
            and not _is_level_split_node(graph, edge[0])
            and not _is_level_split_node(graph, edge[1])
            and _is_crowded_branch_stub(graph, edge, config)
        ]
        if not to_kill:
            break
        apply_edge_collapses(graph, to_kill)
        run_trim_collapses(graph, config)


def resolve_reversal_trims(graph, config: LayoutConfig):
    """Synchronize trims on surviving junctions whose endpoints still double back."""
    slot_w = config.standard_slot
    min_dist = TRIM_MIN_KEEP_SLOTS * slot_w
    rem_margin = TRIM_REMNANT_MARGIN_SLOTS * slot_w
    for _ in range(8):
        to_kill = []
        fixes = 0
        for edge in list(graph.edges):
            if edge not in graph.edges or not graph.edges[edge]["junction"]:
                continue
            if not graph.edges[edge]["routes"] and not graph.edges[edge].get("interlines"):
                continue
            A, B = edge
            eA, eB = fullEdge(A), fullEdge(B)
            gA, gB = graph.edges[eA]["geom"], graph.edges[eB]["geom"]
            otherA = eA[1] if A == eA[0] else eA[0]
            otherB = eB[1] if B == eB[0] else eB[0]
            tA = graph.nodes[A]["trim"]
            tB = graph.nodes[B]["trim"]
            remA = gA.length - graph.nodes[otherA]["trim"]
            remB = gB.length - graph.nodes[otherB]["trim"]
            posA = tA if firstNode(A) else max(0.0, gA.length - tA)
            posB = tB if firstNode(B) else max(0.0, gB.length - tB)
            pA = np.array(gA.interpolate(min(max(0.0, posA), gA.length)).coords[0])
            pB = np.array(gB.interpolate(min(max(0.0, posB), gB.length)).coords[0])
            _, dA = getDirection(gA, firstNode(A))
            _, dB = getDirection(gB, firstNode(B))
            diff = pB - pA
            dist = float(np.linalg.norm(diff))
            if dist < min_dist:
                continue
            projA = float(np.dot(diff, dA))
            projB = float(np.dot(-diff, dB))
            if projA / dist > 0.25:
                if tA + projA < remA - rem_margin:
                    graph.nodes[A]["trim"] = tA + projA
                    fixes += 1
                elif eA not in to_kill and _can_collapse_edge(graph, eA):
                    to_kill.append(eA)
            if projB / dist > 0.25:
                if tB + projB < remB - rem_margin:
                    graph.nodes[B]["trim"] = tB + projB
                    fixes += 1
                elif eB not in to_kill and _can_collapse_edge(graph, eB):
                    to_kill.append(eB)
        if to_kill:
            apply_edge_collapses(graph, to_kill)
            run_trim_collapses(graph, config)
        elif fixes == 0:
            break


def _required_corner_trim(graph, node, other, junc_edge, radius):
    """Return the trim required at *node* for a circular corner of *radius* to *other*."""
    T = np.array([[0, 1], [-1, 0]])
    ce = graph.edges[fullEdge(node)]
    oe = graph.edges[fullEdge(other)]
    endA, dA = getDirection(ce["geom"], firstNode(node))
    endO, dO = getDirection(oe["geom"], firstNode(other))
    cosAO = np.dot(dA, dO)
    sinAO = _cross2d(dA, dO)
    if abs(sinAO) < 1e-9:
        return 0.0
    tAO2 = abs(sinAO) / max(1.0 + cosAO, 1e-300)
    setback = radius / tAO2
    req = 0.0
    for rA, rO, _ in junction_route_pairs(graph.edges[junc_edge], node, other):
        if rA not in ce["offsets"] or rO not in oe["offsets"]:
            continue
        offA = ce["offsets"][rA] if firstNode(node) else -ce["offsets"][rA]
        offO = oe["offsets"][rO] if firstNode(other) else -oe["offsets"][rO]
        pA = endA + offA * np.dot(dA, T)
        pO = endO + offO * np.dot(dO, T)
        adjustment = _cross2d(pO - pA, dO) / sinAO
        req = max(req, max(0.0, setback + adjustment))
    return req


def _mid_curve_pinch_extra_trim(
    info_bez, o_bez, s_ls, other_ls, cur_dist, target_sep, guards, config
):
    """Return extra trim on *o_bez* to pull a mid-curve fallback pinch away from *other_ls*."""
    slot_w = config.standard_slot
    endpoint_tol = max(TRIM_ENDPOINT_TOL_MIN_M, TRIM_FINE_TOL_SLOTS * slot_w)
    min_step = TRIM_MIN_KEEP_SLOTS * slot_w
    unit_step = TRIM_STEP_TOL_SLOTS * slot_w
    fine_tol = TRIM_FINE_TOL_SLOTS * slot_w
    max_allowed = min(s_ls.length * 0.4, max(target_sep * 4.0, config.min_radius * 2.5))
    if max_allowed < min_step:
        return 0.0
    is_a = o_bez == info_bez["A"]
    if not is_a and o_bez != info_bez["B"]:
        return 0.0
    at_start = firstNode(o_bez)
    step = max(min_step, target_sep * 0.25)
    goal = target_sep * TRIM_MID_CURVE_PINCH_GOAL_FRACTION
    min_gain = max(unit_step, (target_sep - cur_dist) * 0.25)

    trials = []
    extra = step
    while extra <= max_allowed + 1e-6:
        ex = min(extra, max_allowed)
        pos = ex if at_start else max(0.0, s_ls.length - ex)
        pos_ahead = (
            min(s_ls.length, pos + unit_step) if at_start else max(0.0, pos - unit_step)
        )
        pt_new = np.array(s_ls.interpolate(pos).coords[0], dtype=float)
        p_ahead = np.array(s_ls.interpolate(pos_ahead).coords[0], dtype=float)
        vec = p_ahead - pt_new
        vlen = float(np.linalg.norm(vec))
        d_new = (vec / vlen) if vlen > 1e-6 else (info_bez["dA"] if is_a else info_bez["dB"])
        if is_a:
            ptA, dA, ptB, dB = pt_new, d_new, info_bez["ptB"], info_bez["dB"]
        else:
            ptA, dA, ptB, dB = info_bez["ptA"], info_bez["dA"], pt_new, d_new
        sin_ab = _cross2d(dA, dB)
        cos_ab = float(np.dot(dA, dB))
        angle = float(np.arctan2(abs(sin_ab), cos_ab))
        pts, fb = build_junction_points(
            ptA, dA, ptB, dB, info_bez["radius"], sin_ab > 0, angle, config.max_angle,
            slot_width=slot_w,
        )
        if pts is not None and fb:
            cand_ls = LineString(pts)
            if (
                cand_ls.is_simple
                and not curves_strictly_cross(cand_ls, other_ls, endpoint_tol=endpoint_tol)
                and not any(
                    curves_strictly_cross(cand_ls, g_ls, endpoint_tol=endpoint_tol)
                    or cand_ls.distance(g_ls) < min_keep
                    for g_ls, min_keep in guards
                )
            ):
                d = cand_ls.distance(other_ls)
                trials.append((ex, d))
                if d >= goal:
                    return ex
        if ex >= max_allowed - 1e-6:
            break
        extra += step

    if not trials:
        return 0.0
    best_d = max(d for _, d in trials)
    if best_d < cur_dist + min_gain:
        return 0.0
    for ex, d in trials:
        if d >= best_d - fine_tol:
            return ex
    return 0.0


def resolve_mid_curve_pinches(graph, config: LayoutConfig, *, snap_cache=None):
    """Trim the far arm of a fallback curve when its mid-span pinches a non-crossing sibling."""
    slot_w = config.standard_slot
    fine_tol = TRIM_FINE_TOL_SLOTS * slot_w
    rem_margin = TRIM_REMNANT_MARGIN_SLOTS * slot_w
    for _ in range(2):
        node_points, node_dirs, seg_geoms = _trimmed_offset_snapshot(
            graph, config, collect_segs=True, snap_cache=snap_cache
        )
        junc_curves = build_junction_curves(graph, node_points, node_dirs, config)
        by_node_route, by_node, by_junc = index_junction_curves(junc_curves)

        extra_trims = {}
        for node, inc in by_node.items():
            if len(inc) < 2:
                continue
            for (k1, r1, o1, ro1), (k2, r2, o2, ro2) in combinations(inc, 2):
                if r1 == r2 or o1 == o2:
                    continue
                if not (junc_curves[k1]["used_fallback"] or junc_curves[k2]["used_fallback"]):
                    continue
                if not are_non_crossing_at_node(graph, node, r1, o1, r2, o2):
                    continue
                target_sep = target_curve_spacing(graph, node, r1, r2, config)
                cur_dist = junc_curves[k1]["ls"].distance(junc_curves[k2]["ls"])
                if cur_dist >= target_sep * TRIM_MID_CURVE_PINCH_TRIGGER_FRACTION:
                    continue
                for (k_bez, r_bez, o_bez, ro_bez), (k_other, _, _, _) in (
                    ((k1, r1, o1, ro1), (k2, r2, o2, ro2)),
                    ((k2, r2, o2, ro2), (k1, r1, o1, ro1)),
                ):
                    info_bez = junc_curves[k_bez]
                    if not info_bez["used_fallback"]:
                        continue
                    if o_bez not in node_points or ro_bez not in node_points[o_bez]:
                        continue
                    # Do not pull back an arm where any route in this bundle splits into a sibling branch.
                    if any(
                        len(
                            by_node_route.get(
                                (
                                    o_bez,
                                    junc_curves[kb]["routeA"]
                                    if junc_curves[kb]["A"] == o_bez
                                    else junc_curves[kb]["routeB"],
                                ),
                                (),
                            )
                        )
                        > 1
                        for kb in by_junc.get(k_bez[0], ())
                    ):
                        continue
                    seg_key = (fullEdge(o_bez), ro_bez)
                    if seg_key not in seg_geoms:
                        continue
                    other_ls = junc_curves[k_other]["ls"]
                    guards = []
                    for end_node, end_route, opp_node in (
                        (node, r_bez, o_bez),
                        (o_bez, ro_bez, node),
                    ):
                        for k_g, r_g, o_g, _ in by_node.get(end_node, ()):
                            if k_g in (k_bez, k_other) or k_g[0] == k_bez[0]:
                                continue
                            if r_g == end_route or o_g == opp_node:
                                continue
                            if not are_non_crossing_at_node(
                                graph, end_node, end_route, opp_node, r_g, o_g
                            ):
                                continue
                            g_ls = junc_curves[k_g]["ls"]
                            g_sep = target_curve_spacing(graph, end_node, end_route, r_g, config)
                            min_keep = min(info_bez["ls"].distance(g_ls), g_sep * 0.9) - fine_tol
                            if min_keep > 0.0:
                                guards.append((g_ls, min_keep))
                    need = _mid_curve_pinch_extra_trim(
                        info_bez,
                        o_bez,
                        seg_geoms[seg_key],
                        other_ls,
                        cur_dist,
                        target_sep,
                        guards,
                        config,
                    )
                    if need > 0.0:
                        extra_trims[o_bez] = max(extra_trims.get(o_bez, 0.0), need)

        if not extra_trims:
            break
        applied = False
        for node, extra in extra_trims.items():
            fe = fullEdge(node)
            other = fe[1] if node == fe[0] else fe[0]
            g_len = graph.edges[fe]["geom"].length
            cur_trim = graph.nodes[node]["trim"]
            other_trim = graph.nodes[other]["trim"]
            if cur_trim + extra + other_trim < g_len - rem_margin:
                graph.nodes[node]["trim"] = cur_trim + extra
                applied = True
        if not applied:
            break


def resolve_scurve_chords(graph, config: LayoutConfig, *, snap_cache=None):
    """Trim both arms of a steep bi-arc S-curve so that its bundle turns more gently."""
    fine_tol = TRIM_FINE_TOL_SLOTS * config.standard_slot
    rem_margin = TRIM_REMNANT_MARGIN_SLOTS * config.standard_slot
    for _ in range(TRIM_SCURVE_CHORD_PASSES):
        node_points, node_dirs, _ = _trimmed_offset_snapshot(
            graph, config, collect_segs=True, snap_cache=snap_cache
        )
        junc_curves = build_junction_curves(graph, node_points, node_dirs, config)

        extra_trims = {}
        for info in junc_curves.values():
            if info["chord_shortfall"] <= fine_tol:
                continue
            for node in (info["A"], info["B"]):
                need = _HALF_FACTOR * info["chord_shortfall"]
                extra_trims[node] = max(extra_trims.get(node, 0.0), need)

        applied = False
        for node, extra in extra_trims.items():
            fe = fullEdge(node)
            other = fe[1] if node == fe[0] else fe[0]
            free = (
                graph.edges[fe]["geom"].length
                - graph.nodes[node]["trim"]
                - graph.nodes[other]["trim"]
                - rem_margin
            )
            if min(extra, free) > fine_tol:
                graph.nodes[node]["trim"] += min(extra, free)
                applied = True
        if not applied:
            break


def resolve_branch_clearances(graph, config: LayoutConfig, *, snap_cache=None):
    """Trim branch endpoints whose offset segment is crossed or pinched by a sibling junction."""
    slot_w = config.standard_slot
    endpoint_tol = max(TRIM_ENDPOINT_TOL_MIN_M, TRIM_FINE_TOL_SLOTS * slot_w)
    clearance_floor = TRIM_BRANCH_CLEARANCE_SLOTS * slot_w
    rem_margin = TRIM_REMNANT_MARGIN_SLOTS * slot_w
    for _ in range(2):
        node_points, node_dirs, seg_geoms = _trimmed_offset_snapshot(
            graph, config, collect_segs=True, snap_cache=snap_cache
        )
        junc_curves = build_junction_curves(graph, node_points, node_dirs, config)
        by_node_route, by_node, _ = index_junction_curves(junc_curves)

        extra_trims = {}
        for (_, _), inc in by_node_route.items():
            if len(inc) < 2:
                continue
            for (k1, o1, ro1), (k2, o2, ro2) in combinations(inc, 2):
                for (kj, _, _), (_, ok, rok) in (
                    ((k1, o1, ro1), (k2, o2, ro2)),
                    ((k2, o2, ro2), (k1, o1, ro1)),
                ):
                    c_ls = junc_curves[kj]["ls"]
                    seg_key = (fullEdge(ok), rok)
                    if seg_key not in seg_geoms:
                        continue
                    s_ls = seg_geoms[seg_key]
                    if not curves_strictly_cross(c_ls, s_ls, endpoint_tol=endpoint_tol):
                        continue
                    inter = c_ls.intersection(s_ls)
                    if inter.geom_type == "Point":
                        ipts = (inter,)
                    elif inter.geom_type == "MultiPoint":
                        ipts = tuple(inter.geoms)
                    elif inter.geom_type == "LineString":
                        ipts = (inter.interpolate(0.0), inter.interpolate(1.0, normalized=True))
                    else:
                        continue
                    max_s = 0.0
                    for p in ipts:
                        proj = s_ls.project(p)
                        dist_from_ok = proj if firstNode(ok) else (s_ls.length - proj)
                        if dist_from_ok < s_ls.length * 0.5:
                            max_s = max(max_s, dist_from_ok)
                    if max_s > 0.0:
                        need = max_s + max(config.min_radius * 1.5, clearance_floor)
                        extra_trims[ok] = max(extra_trims.get(ok, 0.0), need)

        for node, inc in by_node.items():
            if len(inc) < 2:
                continue
            for (k1, r1, o1, ro1), (k2, r2, o2, ro2) in combinations(inc, 2):
                if r1 == r2 or o1 == o2:
                    continue
                if not (junc_curves[k1]["used_fallback"] or junc_curves[k2]["used_fallback"]):
                    continue
                if not are_non_crossing_at_node(graph, node, r1, o1, r2, o2):
                    continue
                target_sep = target_curve_spacing(graph, node, r1, r2, config)
                if junc_curves[k1]["ls"].distance(junc_curves[k2]["ls"]) >= target_sep * 0.75:
                    continue
                for (k_bez, o_bez, ro_bez), (k_other, _, _) in (
                    ((k1, o1, ro1), (k2, o2, ro2)),
                    ((k2, o2, ro2), (k1, o1, ro1)),
                ):
                    if not junc_curves[k_bez]["used_fallback"]:
                        continue
                    if o_bez not in node_points or ro_bez not in node_points[o_bez]:
                        continue
                    other_ls = junc_curves[k_other]["ls"]
                    if Point(node_points[o_bez][ro_bez]).distance(other_ls) >= target_sep * 0.9:
                        continue
                    seg_key = (fullEdge(o_bez), ro_bez)
                    if seg_key not in seg_geoms:
                        continue
                    s_ls = seg_geoms[seg_key]
                    inter = s_ls.intersection(other_ls.buffer(target_sep))
                    if inter.is_empty:
                        continue
                    if inter.geom_type == "Point":
                        ipts = [inter]
                    elif inter.geom_type == "LineString":
                        ipts = [Point(inter.coords[0]), Point(inter.coords[-1])]
                    elif hasattr(inter, "geoms"):
                        ipts = []
                        for g in inter.geoms:
                            if g.geom_type == "Point":
                                ipts.append(g)
                            elif g.geom_type == "LineString":
                                ipts.extend([Point(g.coords[0]), Point(g.coords[-1])])
                    else:
                        continue
                    max_allowed = min(s_ls.length * 0.4, target_sep * 2.5)
                    max_s = 0.0
                    for p in ipts:
                        proj = s_ls.project(p)
                        dist_from_o = proj if firstNode(o_bez) else (s_ls.length - proj)
                        if dist_from_o < max_allowed:
                            max_s = max(max_s, dist_from_o)
                    if max_s > 0.0:
                        need = max_s + config.min_radius
                        extra_trims[o_bez] = max(extra_trims.get(o_bez, 0.0), need)

        if not extra_trims:
            break
        applied = False
        for node, extra in extra_trims.items():
            fe = fullEdge(node)
            other = fe[1] if node == fe[0] else fe[0]
            g_len = graph.edges[fe]["geom"].length
            cur_trim = graph.nodes[node]["trim"]
            other_trim = graph.nodes[other]["trim"]
            if cur_trim + extra + other_trim < g_len - rem_margin:
                graph.nodes[node]["trim"] = cur_trim + extra
                applied = True
        if not applied:
            break


def resolve_pinched_corners(graph, config: LayoutConfig, *, snap_cache=None):
    """Widen the smaller-bundle turning corner when opposite turns collide or pinch a middle route."""
    slot_w = config.standard_slot
    fine_tol = TRIM_FINE_TOL_SLOTS * slot_w
    step_tol = TRIM_STEP_TOL_SLOTS * slot_w
    keep_floor = TRIM_BRANCH_CLEARANCE_SLOTS * slot_w
    extra_r_floor = TRIM_MAX_EXTRA_RADIUS_SLOTS * slot_w

    def _curve_slot_width(info):
        w_a = config.corridor_route_total_thickness(fullEdge(info["A"]), info["routeA"])
        if info["routeA"] == info["routeB"]:
            return min(
                w_a,
                config.corridor_route_total_thickness(fullEdge(info["B"]), info["routeB"]),
            )
        return w_a

    def _widen_corner(candidates, k_a, k_b, cur_gap, deficit, node_dirs):
        local_edges = {
            fullEdge(n) for n in (k_a[0][0], k_a[0][1], k_b[0][0], k_b[0][1])
        }

        def _clamp_extra_r(u, v, junc_edge, cur_extra_r, desired_extra_r, tan_half):
            clamped = desired_extra_r
            for w, opp in ((u, v), (v, u)):
                fe = fullEdge(w)
                other_end = fe[1] if w == fe[0] else fe[0]
                g_len = graph.edges[fe]["geom"].length
                max_trim = g_len - graph.nodes[other_end]["trim"] - max(keep_floor, g_len * 0.25)
                req = _required_corner_trim(
                    graph, w, opp, junc_edge, config.min_radius + clamped
                )
                if req > max_trim:
                    excess = req - max_trim
                    clamped = min(
                        clamped, max(cur_extra_r, clamped - excess * tan_half)
                    )
            return clamped

        def _trial_improves_gap(u, v, junc_edge, trial_extra_r, old_trim_u, old_trim_v):
            req_u = _required_corner_trim(
                graph, u, v, junc_edge, config.min_radius + trial_extra_r
            )
            req_v = _required_corner_trim(
                graph, v, u, junc_edge, config.min_radius + trial_extra_r
            )
            graph.edges[junc_edge]["extra_radius"] = trial_extra_r
            graph.nodes[u]["trim"] = max(old_trim_u, req_u)
            graph.nodes[v]["trim"] = max(old_trim_v, req_v)
            lp, ld, _ = _trimmed_offset_snapshot(graph, config, only_edges=local_edges)
            trial_curves = build_junction_curves(graph, lp, ld, config)
            if k_a in trial_curves and k_b in trial_curves:
                ls_a, ls_b = trial_curves[k_a]["ls"], trial_curves[k_b]["ls"]
                new_gap = ls_a.distance(ls_b)
                # Accept if widening either strictly opens the gap or converts a non-crossing
                # anti-parallel graze/overlap into a clean transverse crossing.
                return (new_gap > cur_gap + fine_tol) or ls_a.crosses(ls_b)
            return False

        for k_widen in candidates:
            junc_edge = k_widen[0]
            u, v = junc_edge
            if u not in node_dirs or v not in node_dirs:
                continue
            d_u, d_v = node_dirs[u], node_dirs[v]
            angle = float(np.arctan2(abs(_cross2d(d_u, d_v)), np.dot(d_u, d_v)))
            if not (np.deg2rad(35.0) <= angle <= np.deg2rad(145.0)):
                continue
            apex_factor = 1.0 / math.sin(angle / 2.0) - 1.0
            if apex_factor < 0.1:
                continue
            had_extra_r = "extra_radius" in graph.edges[junc_edge]
            cur_extra_r = graph.edges[junc_edge].get("extra_radius", 0.0)
            delta_r = deficit / apex_factor
            max_extra_r = max(extra_r_floor, 4.0 * config.min_radius)
            tan_half = math.tan(angle / 2.0)
            target_extra_r = _clamp_extra_r(
                u, v, junc_edge, cur_extra_r, min(max_extra_r, cur_extra_r + delta_r), tan_half
            )
            if target_extra_r <= cur_extra_r + step_tol:
                continue

            old_trim_u = graph.nodes[u]["trim"]
            old_trim_v = graph.nodes[v]["trim"]
            improved = _trial_improves_gap(
                u, v, junc_edge, target_extra_r, old_trim_u, old_trim_v
            )
            if not improved:
                # Multi-pass parallel-leg overlaps may only open up at a larger feasible radius;
                # reject if even the maximum feasible widening on this corner cannot increase gap.
                max_feasible = _clamp_extra_r(
                    u, v, junc_edge, cur_extra_r, max_extra_r, tan_half
                )
                if max_feasible > target_extra_r + step_tol:
                    improved = _trial_improves_gap(
                        u, v, junc_edge, max_feasible, old_trim_u, old_trim_v
                    )
            if not improved:
                if had_extra_r:
                    graph.edges[junc_edge]["extra_radius"] = cur_extra_r
                else:
                    graph.edges[junc_edge].pop("extra_radius", None)
                graph.nodes[u]["trim"] = old_trim_u
                graph.nodes[v]["trim"] = old_trim_v
                continue
            # Restore the single-step target_extra_r (in case max_feasible was probed above).
            req_u = _required_corner_trim(
                graph, u, v, junc_edge, config.min_radius + target_extra_r
            )
            req_v = _required_corner_trim(
                graph, v, u, junc_edge, config.min_radius + target_extra_r
            )
            graph.edges[junc_edge]["extra_radius"] = target_extra_r
            graph.nodes[u]["trim"] = max(old_trim_u, req_u)
            graph.nodes[v]["trim"] = max(old_trim_v, req_v)
            return True
        return False

    for _ in range(4):
        node_points, node_dirs, _ = _trimmed_offset_snapshot(
            graph, config, snap_cache=snap_cache
        )
        junc_curves = build_junction_curves(graph, node_points, node_dirs, config)
        by_node = {}
        by_vertex = {}
        for key, info in junc_curves.items():
            by_node.setdefault(info["A"], []).append((key, info["routeA"], info["B"]))
            by_node.setdefault(info["B"], []).append((key, info["routeB"], info["A"]))
            if not info["used_fallback"] and info["A"][0] == info["B"][0]:
                d_a, d_b = node_dirs[info["A"]], node_dirs[info["B"]]
                ang = float(np.arctan2(abs(_cross2d(d_a, d_b)), np.dot(d_a, d_b)))
                if np.deg2rad(35.0) <= ang <= np.deg2rad(145.0):
                    by_vertex.setdefault(info["A"][0], []).append((key, info))

        widened = False

        for k_mid, info in junc_curves.items():
            if not info["used_fallback"]:
                continue
            A, B = info["A"], info["B"]
            rA, rB = info["routeA"], info["routeB"]
            seqA = graph.edges[fullEdge(A)]["sequence"]
            seqB = graph.edges[fullEdge(B)]["sequence"]
            if rA not in seqA or rB not in seqB:
                continue
            idxA, idxB = seqA.index(rA), seqB.index(rB)

            nbrs_A = [
                (k, o, target_curve_spacing(graph, A, rA, r, config))
                for k, r, o in by_node.get(A, ())
                if k != k_mid
                and r != rA
                and o != B
                and not junc_curves[k]["used_fallback"]
                and r in seqA
                and abs(seqA.index(r) - idxA) == 1
                and are_non_crossing_at_node(graph, A, rA, B, r, o)
            ]
            nbrs_B = [
                (k, o, target_curve_spacing(graph, B, rB, r, config))
                for k, r, o in by_node.get(B, ())
                if k != k_mid
                and r != rB
                and o != A
                and not junc_curves[k]["used_fallback"]
                and r in seqB
                and abs(seqB.index(r) - idxB) == 1
                and are_non_crossing_at_node(graph, B, rB, A, r, o)
            ]

            for (k1, o1, sep1), (k2, o2, sep2) in product(nbrs_A, nbrs_B):
                if o1 == o2:
                    continue
                ls1, ls2 = junc_curves[k1]["ls"], junc_curves[k2]["ls"]
                gap = ls1.distance(ls2)
                needed = sep1 + sep2
                if gap >= needed * 0.9:
                    continue
                d1 = info["ls"].distance(ls1)
                d2 = info["ls"].distance(ls2)
                if min(d1, d2) >= min(sep1, sep2) * 0.85:
                    continue

                candidates = sorted(
                    (k1, k2),
                    key=lambda k: (
                        junc_curves[k]["n_routes"],
                        graph.edges[k[0]].get("extra_radius", 0.0),
                    ),
                )
                if _widen_corner(candidates, k1, k2, gap, needed - gap, node_dirs):
                    widened = True

        worst_by_junc_pair = {}
        for items in by_vertex.values():
            if len(items) < 2:
                continue
            for (k1, i1), (k2, i2) in combinations(items, 2):
                A1, B1 = i1["A"], i1["B"]
                A2, B2 = i2["A"], i2["B"]
                shared = {A1, B1} & {A2, B2}
                if len(shared) == 0:
                    order = graph.nodes[A1]["order"]
                    if B1 not in order or A2 not in order or B2 not in order:
                        continue
                    ib = order.index(B1)
                    ia2 = order.index(A2)
                    ib2 = order.index(B2)
                    if not ((ia2 < ib and ib2 < ib) or (ia2 > ib and ib2 > ib)):
                        continue
                elif len(shared) == 1 and k1[0] != k2[0]:
                    # Opposite-approach turns merging onto the same arm (e.g. W->N and E->N)
                    # can pass anti-parallel through the intersection too closely.
                    if i1["ls"].crosses(i2["ls"]) or shares_route_endpoint(i1, i2):
                        continue
                    sh = next(iter(shared))
                    opp1 = B1 if A1 == sh else A1
                    opp2 = B2 if A2 == sh else A2
                    if opp1 not in node_dirs or opp2 not in node_dirs:
                        continue
                    if float(np.dot(node_dirs[opp1], node_dirs[opp2])) > -0.7:
                        continue
                else:
                    continue
                sep = _HALF_FACTOR * (_curve_slot_width(i1) + _curve_slot_width(i2))
                gap = i1["ls"].distance(i2["ls"])
                if gap >= sep * 0.9:
                    continue
                deficit = sep - gap
                cand_pair = (k1, k2)
                if len(shared) == 1:
                    p_n1, p_n2 = nearest_points(i1["ls"], i2["ls"])
                    v12 = np.array([p_n1.x - p_n2.x, p_n1.y - p_n2.y], dtype=float)
                    v12_len = float(np.linalg.norm(v12))
                    if v12_len > 1e-6:
                        u12 = v12 / v12_len
                        valid_cands = []
                        for kc, ic, away in ((k1, i1, u12), (k2, i2, -u12)):
                            in_vec = ic["dA"] + ic["dB"]
                            in_len = float(np.linalg.norm(in_vec))
                            if in_len > 1e-6 and float(np.dot(in_vec / in_len, away)) > 0.1:
                                valid_cands.append(kc)
                        if not valid_cands:
                            continue
                        cand_pair = tuple(valid_cands)
                jp = (k1[0], k2[0]) if k1[0] <= k2[0] else (k2[0], k1[0])
                prev = worst_by_junc_pair.get(jp)
                if prev is None or deficit > prev[0]:
                    worst_by_junc_pair[jp] = (deficit, gap, k1, k2, cand_pair)

        for deficit, gap, k1, k2, cand_pair in worst_by_junc_pair.values():
            candidates = sorted(
                cand_pair,
                key=lambda k: (
                    junc_curves[k]["n_routes"],
                    graph.edges[k[0]].get("extra_radius", 0.0),
                ),
            )
            if _widen_corner(candidates, k1, k2, gap, deficit, node_dirs):
                widened = True

        if not widened:
            break


def resolve_corner_overshoots(graph, config: LayoutConfig, *, snap_cache=None):
    """Increase trims when post-trim simplification sharpens a corner and causes inner routes to overshoot."""
    slot_w = config.standard_slot
    fine_tol = TRIM_FINE_TOL_SLOTS * slot_w
    step_tol = TRIM_STEP_TOL_SLOTS * slot_w
    rem_margin = TRIM_REMNANT_MARGIN_SLOTS * slot_w
    max_overshoot = max(TRIM_MAX_OVERSHOOT_SLOTS * slot_w, 2.0 * config.min_radius)
    for _ in range(4):
        node_points, node_dirs, _ = _trimmed_offset_snapshot(
            graph, config, snap_cache=snap_cache
        )
        extra_trims = {}
        for edge in graph.edges:
            if not graph.edges[edge]["junction"]:
                continue
            A, B = edge
            if A not in node_points or B not in node_points:
                continue
            current_edge = graph.edges[edge]
            edgeA = graph.edges[fullEdge(A)]
            edgeB = graph.edges[fullEdge(B)]
            dA = node_dirs[A]
            dB = node_dirs[B]
            sinAB = _cross2d(dA, dB)
            cosAB = float(np.dot(dA, dB))
            angle = float(np.arctan2(abs(sinAB), cosAB))
            if abs(np.sin(angle)) < np.sin(config.max_angle) or abs(sinAB) <= 1e-9:
                continue
            tan_half = float(np.tan(angle / 2.0))
            if abs(tan_half) <= 1e-9:
                continue

            raw_pairs = [
                (rA, rB)
                for rA, rB, _ in junction_route_pairs(current_edge, A, B)
                if rA in edgeA["offsets"]
                and rB in edgeB["offsets"]
                and rA in node_points[A]
                and rB in node_points[B]
            ]
            if not raw_pairs:
                continue
            base_r = config.min_radius + current_edge.get("extra_radius", 0.0)
            pair_radii = _pair_radii_for_junction(
                graph, A, B, current_edge, sinAB, raw_pairs, base_r
            )
            for rA, rB in raw_pairs:
                radius = pair_radii[(rA, rB)]
                setback = radius / tan_half
                if abs(setback - radius) / radius > 1.0:
                    continue
                ptA = np.array(node_points[A][rA])
                ptB = np.array(node_points[B][rB])
                corner = intersection(ptA, dA, ptB, dB)
                if corner is None or not np.isfinite(corner).all():
                    continue
                endA = corner + dA * setback
                endB = corner + dB * setback
                overA = float(np.dot(endA - ptA, dA))
                overB = float(np.dot(endB - ptB, dB))
                max_obtuse_overshoot = max(
                    TRIM_OBTUSE_MAX_OVERSHOOT_SLOTS * slot_w, config.min_radius
                )
                if (
                    cosAB < TRIM_OBTUSE_BEND_COS_THRESHOLD
                    and min(overA, overB) < -config.min_radius
                    and max(overA, overB) > max_obtuse_overshoot
                ):
                    continue
                if fine_tol < overA <= max_overshoot:
                    extra_trims[A] = max(extra_trims.get(A, 0.0), overA + step_tol)
                if fine_tol < overB <= max_overshoot:
                    extra_trims[B] = max(extra_trims.get(B, 0.0), overB + step_tol)

        if not extra_trims:
            break
        applied = False
        for node, extra in extra_trims.items():
            fe = fullEdge(node)
            other = fe[1] if node == fe[0] else fe[0]
            g_len = graph.edges[fe]["geom"].length
            cur_trim = graph.nodes[node]["trim"]
            other_trim = graph.nodes[other]["trim"]
            if cur_trim + extra + other_trim < g_len - rem_margin:
                graph.nodes[node]["trim"] = cur_trim + extra
                applied = True
        if not applied:
            break


def balance_t_stub_radii(graph, config: LayoutConfig):
    """Widen the smaller-bundle turn at asymmetric dead-end T-stubs to balance both fans."""
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        fe = fullEdge(edge[0])
        hub_end = None
        j_end = None
        for end in fe:
            if len(graph.nodes[end]["order"]) == 0:
                hub_end = end
                j_end = fe[1] if end == fe[0] else fe[0]
                break
        if hub_end is None or j_end is None:
            continue

        nbrs = graph.nodes[j_end]["order"]
        if len(nbrs) != 2:
            continue
        leg1, leg2 = nbrs
        if (leg1, j_end) not in graph.edges or (leg2, j_end) not in graph.edges:
            continue

        fe_stub = fullEdge(j_end)
        fe1 = fullEdge(leg1)
        fe2 = fullEdge(leg2)
        _, d_j = getDirection(graph.edges[fe_stub]["geom"], firstNode(j_end))
        _, d1 = getDirection(graph.edges[fe1]["geom"], firstNode(leg1))
        _, d2 = getDirection(graph.edges[fe2]["geom"], firstNode(leg2))
        if float(np.dot(d1, d2)) > -0.7:
            continue
        if abs(float(np.dot(d1, d_j))) > 0.5 or abs(float(np.dot(d2, d_j))) > 0.5:
            continue

        r1 = {rA for rA, _, _ in junction_route_pairs(graph.edges[leg1, j_end], leg1, j_end)}
        r2 = {rA for rA, _, _ in junction_route_pairs(graph.edges[leg2, j_end], leg2, j_end)}
        shared = r1 & r2
        if len(shared) < 2:
            continue

        w1 = graph.edges[fe1].get("width", 0.0)
        w2 = graph.edges[fe2].get("width", 0.0)
        width_diff = abs(w1 - w2)
        if width_diff < config.standard_slot:
            continue

        small_leg = leg1 if w1 < w2 else leg2
        junc_edge = (
            (small_leg, j_end)
            if (small_leg, j_end) in graph.edges
            else (j_end, small_leg)
        )
        slot_w = config.standard_slot
        step_tol = TRIM_STEP_TOL_SLOTS * slot_w
        cur_extra_r = graph.edges[junc_edge].get("extra_radius", 0.0)
        max_extra_r = max(TRIM_MAX_OVERSHOOT_SLOTS * slot_w, 2.0 * config.min_radius)
        target_extra_r = min(max_extra_r, max(cur_extra_r, 0.7 * width_diff))
        if target_extra_r <= cur_extra_r + step_tol:
            continue

        d_s = d1 if small_leg == leg1 else d2
        angle = float(np.arctan2(abs(_cross2d(d_s, d_j)), np.dot(d_s, d_j)))
        tan_half = math.tan(angle / 2.0)
        if tan_half <= 1e-6:
            continue

        for w, opp in ((small_leg, j_end), (j_end, small_leg)):
            fe_w = fullEdge(w)
            other_end = fe_w[1] if w == fe_w[0] else fe_w[0]
            g_len = graph.edges[fe_w]["geom"].length
            max_trim = (
                g_len - graph.nodes[other_end]["trim"] - max(TRIM_T_STUB_KEEP_SLOTS * slot_w, g_len * 0.15)
            )
            req = _required_corner_trim(
                graph, w, opp, junc_edge, config.min_radius + target_extra_r
            )
            if req > max_trim:
                excess = req - max_trim
                target_extra_r = min(
                    target_extra_r,
                    max(cur_extra_r, target_extra_r - excess * tan_half),
                )

        if target_extra_r <= cur_extra_r + step_tol:
            continue
        req_s = _required_corner_trim(
            graph, small_leg, j_end, junc_edge, config.min_radius + target_extra_r
        )
        req_j = _required_corner_trim(
            graph, j_end, small_leg, junc_edge, config.min_radius + target_extra_r
        )
        graph.edges[junc_edge]["extra_radius"] = target_extra_r
        graph.nodes[small_leg]["trim"] = max(graph.nodes[small_leg]["trim"], req_s)
        graph.nodes[j_end]["trim"] = max(graph.nodes[j_end]["trim"], req_j)


def expand_width_step_taper_trims(graph, config: LayoutConfig) -> None:
    """Expand thinner-side setbacks at straight degree-2 width steps up to the taper length.

    Runs after collapse and corner-clearance passes so taper setbacks never cause a surviving
    edge to collapse. On a short thin stretch whose ends both need tapers, both setbacks are
    shortened proportionally to fit while keeping the thicker sides flush at the joints.
    """
    taper_len = TAPER_LENGTH_PX * config.pixel_size
    if taper_len <= 0.0:
        return
    t_rot = np.array([[0, 1], [-1, 0]])
    sin_max = math.sin(config.max_angle)
    center_tol = STRAIGHT_WIDTH_STEP_CENTER_TOL_SLOTS * config.standard_slot
    wanted: dict[object, float] = {}

    for edge in graph.edges:
        junc_edge = graph.edges[edge]
        if not junc_edge.get("junction"):
            continue
        node_a, node_b = edge
        if (
            len(graph.nodes[node_a].get("order", ())) != 1
            or len(graph.nodes[node_b].get("order", ())) != 1
        ):
            continue
        fe_a, fe_b = fullEdge(node_a), fullEdge(node_b)
        if not graph.has_edge(*fe_a) or not graph.has_edge(*fe_b):
            continue
        edge_a, edge_b = graph.edges[fe_a], graph.edges[fe_b]
        if edge_a.get("junction") or edge_b.get("junction"):
            continue
        raw_pairs = [
            (r_a, r_b)
            for r_a, r_b, _ in junction_route_pairs(junc_edge, node_a, node_b)
            if r_a in edge_a.get("offsets", {}) and r_b in edge_b.get("offsets", {})
        ]
        if not raw_pairs:
            continue
        a_thinner = any(
            config.corridor_route_line_thickness(fe_a, r_a)
            < config.corridor_route_line_thickness(fe_b, r_b) - _CORRIDOR_WIDTH_EPS_M
            for r_a, r_b in raw_pairs
        )
        b_thinner = any(
            config.corridor_route_line_thickness(fe_b, r_b)
            < config.corridor_route_line_thickness(fe_a, r_a) - _CORRIDOR_WIDTH_EPS_M
            for r_a, r_b in raw_pairs
        )
        if not a_thinner and not b_thinner:
            continue
        end_a, d_a = getDirection(edge_a["geom"], firstNode(node_a))
        end_b, d_b = getDirection(edge_b["geom"], firstNode(node_b))
        cos_ab = float(np.dot(d_a, d_b))
        sin_ab = _cross2d(d_a, d_b)
        if cos_ab >= 0.0 or abs(sin_ab) >= sin_max:
            continue
        center_lat = abs(_cross2d(end_b - end_a, d_a))
        if center_lat > center_tol:
            continue
        max_lat = 0.0
        for r_a, r_b in raw_pairs:
            off_a = edge_a["offsets"][r_a] if firstNode(node_a) else -edge_a["offsets"][r_a]
            off_b = edge_b["offsets"][r_b] if firstNode(node_b) else -edge_b["offsets"][r_b]
            p_a = end_a + off_a * np.dot(d_a, t_rot)
            p_b = end_b + off_b * np.dot(d_b, t_rot)
            max_lat = max(max_lat, abs(_cross2d(p_b - p_a, d_a)))
        target = max(taper_len, STRAIGHT_WIDTH_STEP_SLOPE_RATIO * max_lat)
        if a_thinner and not b_thinner:
            wanted[node_a] = max(wanted.get(node_a, 0.0), target)
        elif b_thinner and not a_thinner:
            wanted[node_b] = max(wanted.get(node_b, 0.0), target)
        else:
            half_target = _HALF_FACTOR * target
            wanted[node_a] = max(wanted.get(node_a, 0.0), half_target)
            wanted[node_b] = max(wanted.get(node_b, 0.0), half_target)

    if not wanted:
        return

    for edge in graph.edges:
        if graph.edges[edge].get("junction"):
            continue
        node_u, node_v = fullEdge(edge[0])
        want_u = wanted.get(node_u)
        want_v = wanted.get(node_v)
        if want_u is None and want_v is None:
            continue
        length = float(graph.edges[edge]["geom"].length)
        min_keep = min(
            TRIM_MIN_KEEP_SLOTS * config.standard_slot,
            _MIN_KEEP_LENGTH_SHARE * length,
        )
        budget = max(0.0, length - min_keep)
        cur_u = float(graph.nodes[node_u]["trim"])
        cur_v = float(graph.nodes[node_v]["trim"])
        extra_u = max(0.0, (want_u - cur_u) if want_u is not None else 0.0)
        extra_v = max(0.0, (want_v - cur_v) if want_v is not None else 0.0)
        free = max(0.0, budget - cur_u - cur_v)
        if free <= 0.0 or (extra_u <= 0.0 and extra_v <= 0.0):
            continue
        if extra_u + extra_v <= free:
            graph.nodes[node_u]["trim"] = cur_u + extra_u
            graph.nodes[node_v]["trim"] = cur_v + extra_v
        elif extra_u > 0.0 and extra_v > 0.0:
            half_budget = _HALF_FACTOR * budget
            if cur_u <= half_budget and cur_v <= half_budget:
                assert want_u is not None and want_v is not None
                graph.nodes[node_u]["trim"] = max(cur_u, min(want_u, half_budget))
                graph.nodes[node_v]["trim"] = max(cur_v, min(want_v, half_budget))
            else:
                scale = free / (extra_u + extra_v)
                graph.nodes[node_u]["trim"] = cur_u + extra_u * scale
                graph.nodes[node_v]["trim"] = cur_v + extra_v * scale
        else:
            if extra_u > 0.0:
                graph.nodes[node_u]["trim"] = cur_u + min(extra_u, free)
            else:
                graph.nodes[node_v]["trim"] = cur_v + min(extra_v, free)


def trim_and_collapse_edges(graph, config: LayoutConfig):
    """Run all edge-trim and collapse passes and slice every surviving corridor geometry."""
    run_trim_collapses(graph, config)
    collapse_crowded_branch_stubs(graph, config)
    resolve_reversal_trims(graph, config)
    snap_cache = {}
    resolve_corner_overshoots(graph, config, snap_cache=snap_cache)
    resolve_branch_clearances(graph, config, snap_cache=snap_cache)
    resolve_pinched_corners(graph, config, snap_cache=snap_cache)
    resolve_mid_curve_pinches(graph, config, snap_cache=snap_cache)
    resolve_scurve_chords(graph, config, snap_cache=snap_cache)
    balance_t_stub_radii(graph, config)
    expand_width_step_taper_trims(graph, config)

    simplify_tol = max(TRIM_SIMPLIFY_MIN_M, TRIM_SIMPLIFY_PX * config.pixel_size)
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            A, B = fullEdge(edge[0])
            geom = slice_edge_geom(
                graph.edges[edge]["geom"],
                graph.nodes[A]["trim"],
                graph.nodes[B]["trim"],
                simplify_tol=simplify_tol,
            )
            graph.edges[edge]["geom"] = geom
