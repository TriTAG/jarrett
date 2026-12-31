"""Corridor layout: route ordering (ILP), transverse offsets, and parallel corridor separation."""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import shapely
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix
from shapely import STRtree, box
from shapely.geometry import LineString, Point

from .config import ServiceLevelConfig, StationMarkerStyle, StyleConfig
from .graph import junction_route_pairs
from .log import format_duration
from .route_groups import ResolvedRouteGroups
from .topology import CanonicalEdge, _build_shape_to_routes, canonical_edge
from .util import firstNode, fullEdge, getDirection, tangents_at_dists
from .util import tangent_at_dist as _tangent_at_dist

if TYPE_CHECKING:
    from .multiscale import ProvenanceMap

logger = logging.getLogger(__name__)


# Web Mercator equatorial scale for MapLibre 512 px tiles: 40,075,016.686 m / 512 px.
METRES_PER_PIXEL_Z0_512 = 78271.516964
# Default MapLibre 512 px Reference Zoom (matches legacy GRT street scale, ~3.47 m/px at 43.45°N).
DEFAULT_REFERENCE_ZOOM = 14.0
# Default max segment length (metres) when subdividing polylines before pushing/smoothing.
DEFAULT_DENSIFY_MAX_SEG_M = 25.0

# ILP route-ordering objective weights (relative priority hierarchy, unitless):
#   junction crossings (2.0-4.0) > cross-zoom consistency prior (1.25)
#   > branch/geo tie-breakers (0.5-0.625) > node/gap terms (0.25) > forced crossing (0.05).
# Soft cross-zoom prior weight keeping coarse corridor orders aligned with finer bands (design §4.2).
DEFAULT_CONSISTENCY_PRIOR_WEIGHT = 1.25
# Scale applied to cross-zoom consistency priors on chains ending near a station so clean
# branching (ILP_BRANCH_ORDER_BASE_WEIGHT = 0.5) beats a stale fine-band order (1.25 * 0.2 = 0.25)
# while remaining a tie-breaker on symmetric junctions.
ILP_STATION_PRIOR_SCALE = 0.2
# Distance from a configured station (in standard Route Slots; ~250 m at city z12, ~94 m at
# urban z14) within which a chain endpoint relaxes its cross-zoom consistency prior.
ILP_STATION_PRIOR_RADIUS_SLOTS = 6.0
# Tie-breaker weight favoring each route's geographic lateral side when no fine edge is shared (e.g. Couplets).
DEFAULT_GEO_TIEBREAK_WEIGHT = 0.5
# Crossing penalty across a degree-2 junction joining two chains directly.
ILP_DEG2_CROSSING_WEIGHT = 4.0
# Crossing penalty for straight-through pairs at a degree >= 3 junction (dot < max dot below).
ILP_THROUGH_JUNCTION_CROSSING_WEIGHT = 3.0
# Crossing penalty for turning pairs at a degree >= 3 junction.
ILP_TURN_JUNCTION_CROSSING_WEIGHT = 2.0
# Maximum tangent dot product treated as straight-through (~148 deg; cos(148 deg) ≈ -0.85).
ILP_THROUGH_JUNCTION_MAX_DOT = -0.85
# Discount subtracted from w_junc when both routes share another arm at the junction (co-split parity).
ILP_CO_SPLIT_CROSSING_DISCOUNT = 0.5
# Per-node indicator penalty encouraging unavoidable crossings to concentrate at fewer nodes.
ILP_NODE_CROSSING_PENALTY = 0.25
# Degree-2 lane-gap alignment weight keeping terminating route slots 1-to-1 parallel across junctions.
ILP_DEG2_GAP_ALIGNMENT_WEIGHT = 0.25
# Base branch-order penalty ordering arms cleanly at a junction without crossing.
ILP_BRANCH_ORDER_BASE_WEIGHT = 0.5
# Fractional bonus on ILP_BRANCH_ORDER_BASE_WEIGHT for shallow-angle merges (scaled by max(0, dot)).
ILP_SHALLOW_BRANCH_BONUS = 0.25
# Penalty for two routes weaving between the branches of a loop instead of running concentrically.
ILP_WOVEN_LOOP_WEIGHT = 0.25
# Penalty for flipping two routes onto a loop branch, scaled by how much straighter it runs on from
# the trunk than the other branch (the through- vs. turn-junction difference, without its cutoff).
ILP_LOOP_STRAIGHT_FLIP_WEIGHT = 1.0
# Crossing penalty for straight-through pairs crossing a dead-end U-turn stub (e.g. a mall
# station driveway). Matches ILP_THROUGH_JUNCTION_CROSSING_WEIGHT and exceeds
# ILP_TURN_JUNCTION_CROSSING_WEIGHT so routes keep their main-corridor side across the station
# instead of flipping through the turnaround.
ILP_STUB_THROUGH_CROSSING_WEIGHT = 3.0
# Minimum tangent dot product ceiling matches ILP_THROUGH_JUNCTION_MAX_DOT.
# Minimum shared routes required to treat a dead-end stub pair as a through-continuation.
STUB_MIN_SHARED_ROUTES = 2
# Number of branches at each end of a loop that two routes can run around concentrically.
LOOP_BRANCH_COUNT = 2
# Residual weight when a branch pair is already forced to cross regardless of corridor order.
ILP_FORCED_BRANCH_CROSSING_WEIGHT = 0.05


@dataclass(frozen=True)
class OrderingPriors:
    """Reference pairwise route orderings on ``G_fine`` edges plus per-chain soft priors."""

    fine_orders: Mapping[CanonicalEdge, Mapping[tuple[str, str], int]] = field(
        default_factory=dict
    )
    fine_graph: object | None = None
    provenance: ProvenanceMap | None = None
    fine_edge_routes: Mapping[CanonicalEdge, Collection[str]] | None = None
    w_consistency: float = DEFAULT_CONSISTENCY_PRIOR_WEIGHT
    w_geo: float = DEFAULT_GEO_TIEBREAK_WEIGHT
    chain_priors: Mapping[int, Mapping[tuple[str, str], tuple[int, float]]] | None = None
    geo_priors: Mapping[int, Mapping[tuple[str, str], tuple[int, float]]] | None = None

    def for_chain(self, cid: int) -> dict[tuple[str, str], tuple[int, float]]:
        """Return merged ``(r1, r2) -> (p_ref, weight)`` soft priors for chain *cid*."""
        merged: dict[tuple[str, str], tuple[int, float]] = {}
        if self.geo_priors:
            merged.update(self.geo_priors.get(cid, ()))
        if self.chain_priors:
            merged.update(self.chain_priors.get(cid, ()))
        return merged


def extract_corridor_orders(graph) -> dict[CanonicalEdge, dict[tuple[str, str], int]]:
    """Extract canonical pairwise route orders ``(r1, r2) -> 0|1`` for every corridor edge."""
    orders: dict[CanonicalEdge, dict[tuple[str, str], int]] = {}
    for edge in graph.edges:
        data = graph.edges[edge]
        if data.get("junction"):
            continue
        seq = data.get("sequence")
        if not seq or len(seq) < 2:
            continue
        canon = fullEdge(edge[0])
        ek = canon[0][1]
        ce = canonical_edge(ek[0], ek[1], ek[2])
        pos = {r: idx for idx, r in enumerate(seq)}
        orders[ce] = {
            (r1, r2): (1 if pos[r1] < pos[r2] else 0)
            for r1, r2 in combinations(sorted(pos), 2)
        }
    return orders


def _fine_edge_geom(fine_graph, fe: CanonicalEdge) -> LineString | None:
    if fine_graph is None:
        return None
    u, v, k = fe
    if fine_graph.is_multigraph():
        if fine_graph.has_edge(u, v, key=k):
            return fine_graph[u][v][k]["geom"]
        if fine_graph.has_edge(v, u, key=k):
            return LineString(list(reversed(fine_graph[v][u][k]["geom"].coords)))
        return None
    half = ((u, fe), (v, fe))
    if half in fine_graph.edges:
        return fine_graph.edges[half]["geom"]
    return None


def _get_fine_edge_routes(
    fine_graph,
    fe: CanonicalEdge,
    fine_edge_routes: Mapping[CanonicalEdge, Collection[str]] | None,
) -> Collection[str] | None:
    if fine_edge_routes is not None:
        return fine_edge_routes.get(fe, ())
    if fine_graph is None:
        return None
    u, v, k = fe
    if fine_graph.is_multigraph():
        if fine_graph.has_edge(u, v, key=k):
            return fine_graph[u][v][k].get("routes")
        if fine_graph.has_edge(v, u, key=k):
            return fine_graph[v][u][k].get("routes")
        return None
    half = ((u, fe), (v, fe))
    if half in fine_graph.edges:
        return fine_graph.edges[half].get("routes")
    return None


def _longitudinal_projected_length(fine_geom: LineString, coarse_geom: LineString) -> float:
    """Return longitudinal projected length ``sum(seg_len * |dot(dir_fine, dir_coarse)|)``."""
    coords = np.asarray(fine_geom.coords, dtype=float)
    if len(coords) < 2:
        return 0.0
    deltas = coords[1:] - coords[:-1]
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    valid = seg_lens > 1e-9
    if not np.any(valid):
        return 0.0
    deltas = deltas[valid]
    seg_lens = seg_lens[valid]
    mids = 0.5 * (coords[:-1][valid] + coords[1:][valid])
    s_vals = shapely.line_locate_point(coarse_geom, shapely.points(mids))
    tangents = tangents_at_dists(coarse_geom, s_vals)
    dots = np.sum(deltas * tangents, axis=1) / seg_lens
    return float(np.sum(seg_lens * np.abs(dots)))


def _chain_fine_sources(
    coarse_graph,
    chain: _CorridorChain,
    provenance: ProvenanceMap | None,
) -> list[tuple[CanonicalEdge, int, float, LineString, int]]:
    """Return ``(fine_edge, rel_ori, overlap_m, coarse_geom, coarse_dir_sign)`` for *chain*."""
    entries: list[tuple[CanonicalEdge, int, float, LineString, int]] = []
    for orig_e, flip in chain.edges:
        coarse_geom = coarse_graph.edges[orig_e]["geom"]
        ek = orig_e[0][1]
        ce = canonical_edge(ek[0], ek[1], ek[2])
        coarse_dir_sign = -1 if flip else 1
        if provenance is None:
            entries.append((ce, coarse_dir_sign, float(coarse_geom.length), coarse_geom, coarse_dir_sign))
        else:
            for fe, prov_ori, ov in provenance.fine_sources(ce):
                entries.append((fe, prov_ori * coarse_dir_sign, float(ov), coarse_geom, coarse_dir_sign))
    return entries


def _signed_lateral_side(
    fine_geom: LineString,
    coarse_geom: LineString,
    coarse_dir_sign: int,
) -> float:
    """Return signed lateral offset of *fine_geom*'s midpoint from directed *coarse_geom* (< 0 is right)."""
    mid = fine_geom.interpolate(0.5 * float(fine_geom.length))
    s_c = float(coarse_geom.project(mid))
    q = coarse_geom.interpolate(s_c)
    t_c = _tangent_at_dist(coarse_geom, s_c)
    tx = float(coarse_dir_sign) * float(t_c[0])
    ty = float(coarse_dir_sign) * float(t_c[1])
    return tx * (float(mid.y) - float(q.y)) - ty * (float(mid.x) - float(q.x))


def _route_mean_lateral_side(
    route: str,
    enriched: list[tuple[CanonicalEdge, int, float, Collection[str] | None, float]],
) -> float | None:
    num = 0.0
    den = 0.0
    for _, _, proj, f_routes, side in enriched:
        if proj <= 1e-9 or not f_routes or route not in f_routes:
            continue
        num += proj * side
        den += proj
    if den <= 1e-9:
        return None
    return num / den


def build_fine_edge_routes(
    paths: Mapping[str, list[tuple[int, int, int]]],
    schedule,
) -> dict[CanonicalEdge, frozenset[str]]:
    """Map each canonical ``G_fine`` edge to the set of route IDs traversing it."""
    shape_to_routes = _build_shape_to_routes(schedule)
    edge_routes: dict[CanonicalEdge, set[str]] = {}
    for sid, path in paths.items():
        routes = shape_to_routes.get(sid)
        if not routes:
            continue
        for u, v, k in path:
            edge_routes.setdefault(canonical_edge(u, v, k), set()).update(routes)
    return {ce: frozenset(rs) for ce, rs in edge_routes.items()}


def record_fine_orders(
    prior_fine_orders: dict[CanonicalEdge, dict[tuple[str, str], int]],
    corridor_orders: Mapping[CanonicalEdge, Mapping[tuple[str, str], int]],
    provenance: ProvenanceMap | None,
    *,
    fine_edge_routes: Mapping[CanonicalEdge, Collection[str]] | None = None,
    fine_graph=None,
) -> None:
    """Record newly solved pairwise orders onto *prior_fine_orders* keyed by ``G_fine`` edges."""
    if provenance is None:
        for ce, pairs in corridor_orders.items():
            dst = prior_fine_orders.setdefault(ce, {})
            for pair, val in pairs.items():
                dst.setdefault(pair, val)
        return

    routes_cache: dict[CanonicalEdge, Collection[str] | None] = {}
    for ce, pairs in corridor_orders.items():
        if not pairs:
            continue
        # fine_sources() is ordered by descending overlap_m; keep strongest entry per fine edge.
        best_ori_by_fine: dict[CanonicalEdge, int] = {}
        for fe, prov_ori, _ in provenance.fine_sources(ce):
            best_ori_by_fine.setdefault(fe, prov_ori)
        for fe, prov_ori in best_ori_by_fine.items():
            if fe not in routes_cache:
                routes_cache[fe] = _get_fine_edge_routes(fine_graph, fe, fine_edge_routes)
            f_routes = routes_cache[fe]
            dst = prior_fine_orders.setdefault(fe, {})
            for (r1, r2), coarse_val in pairs.items():
                if f_routes is not None and (r1 not in f_routes or r2 not in f_routes):
                    continue
                fine_val = coarse_val if prov_ori >= 0 else 1 - coarse_val
                dst.setdefault((r1, r2), fine_val)


def _chain_near_station(
    coarse_graph,
    chain: _CorridorChain,
    station_coords: Sequence[tuple[float, float]],
    radius_sq: float,
) -> bool:
    """Return True if either endpoint of *chain* lies within *sqrt(radius_sq)* of a station."""
    if not station_coords or chain.is_cycle:
        return False
    ends = (
        (chain.start_end,)
        if chain.start_end == chain.end_end
        else (chain.start_end, chain.end_end)
    )
    for end in ends:
        if end is None:
            continue
        geom = coarse_graph.edges[fullEdge(end)]["geom"]
        coord = geom.coords[0] if firstNode(end) else geom.coords[-1]
        ex, ey = float(coord[0]), float(coord[1])
        for sx, sy in station_coords:
            dx = ex - sx
            dy = ey - sy
            if dx * dx + dy * dy <= radius_sq:
                return True
    return False


def compute_ordering_priors(
    coarse_graph,
    chains: list[_CorridorChain],
    fine_graph,
    provenance: ProvenanceMap | None,
    prior_fine_orders: Mapping[CanonicalEdge, Mapping[tuple[str, str], int]],
    *,
    w_consistency: float = DEFAULT_CONSISTENCY_PRIOR_WEIGHT,
    w_geo: float = DEFAULT_GEO_TIEBREAK_WEIGHT,
    fine_edge_routes: Mapping[CanonicalEdge, Collection[str]] | None = None,
    station_catalog=None,
    station_prior_radius: float = 0.0,
    station_prior_scale: float = ILP_STATION_PRIOR_SCALE,
) -> OrderingPriors:
    """Aggregate fine-edge pairwise orders onto each coarse chain via projected-length voting."""
    chain_priors: dict[int, dict[tuple[str, str], tuple[int, float]]] = {}
    geo_priors: dict[int, dict[tuple[str, str], tuple[int, float]]] = {}
    station_coords: list[tuple[float, float]] = []
    radius_sq = float(station_prior_radius) * float(station_prior_radius)
    if (
        station_catalog is not None
        and station_prior_radius > 0.0
        and station_prior_scale < 1.0
    ):
        station_coords = [
            (float(st.x), float(st.y))
            for st in getattr(station_catalog, "stations", ())
        ]

    for cid, chain in enumerate(chains):
        if chain.is_cycle or len(chain.routes) < 2:
            continue
        sources = _chain_fine_sources(coarse_graph, chain, provenance)
        if not sources:
            continue
        near_station = _chain_near_station(
            coarse_graph, chain, station_coords, radius_sq
        )
        chain_w_consistency = (
            w_consistency * station_prior_scale if near_station else w_consistency
        )

        # Apportion a fine edge's length if it spans multiple coarse edges in the same chain.
        total_ov_by_fine: dict[CanonicalEdge, float] = {}
        for fe, _, ov, _, _ in sources:
            total_ov_by_fine[fe] = total_ov_by_fine.get(fe, 0.0) + max(0.0, ov)

        enriched: list[tuple[CanonicalEdge, int, float, Collection[str] | None, float]] = []
        geom_cache: dict[CanonicalEdge, LineString | None] = {}
        routes_cache: dict[CanonicalEdge, Collection[str] | None] = {}
        for fe, rel_ori, ov, coarse_geom, coarse_dir_sign in sources:
            if fe not in geom_cache:
                geom_cache[fe] = _fine_edge_geom(fine_graph, fe)
                routes_cache[fe] = _get_fine_edge_routes(fine_graph, fe, fine_edge_routes)
            fg = geom_cache[fe]
            if fg is None:
                continue
            proj = _longitudinal_projected_length(fg, coarse_geom)
            total_ov = total_ov_by_fine.get(fe, 0.0)
            if total_ov > 0.0 and ov > 0.0 and ov < total_ov:
                proj *= ov / total_ov
            side = _signed_lateral_side(fg, coarse_geom, coarse_dir_sign)
            enriched.append((fe, rel_ori, proj, routes_cache[fe], side))

        c_out: dict[tuple[str, str], tuple[int, float]] = {}
        g_out: dict[tuple[str, str], tuple[int, float]] = {}
        for r1, r2 in combinations(sorted(chain.routes), 2):
            vote_1 = 0.0
            vote_0 = 0.0
            shared_fine_edge = False
            for fe, rel_ori, proj, f_routes, _ in enriched:
                if f_routes is not None and (r1 not in f_routes or r2 not in f_routes):
                    continue
                if f_routes is not None:
                    shared_fine_edge = True
                prior_val = prior_fine_orders.get(fe, {}).get((r1, r2))
                if prior_val is None or proj <= 1e-9:
                    continue
                p_vote = prior_val if rel_ori >= 0 else 1 - prior_val
                if p_vote == 1:
                    vote_1 += proj
                else:
                    vote_0 += proj
            total_proj = vote_1 + vote_0
            if total_proj > 1e-9:
                if vote_1 != vote_0:
                    p_ref = 1 if vote_1 > vote_0 else 0
                    w_eff = chain_w_consistency * abs(vote_1 - vote_0) / total_proj
                    if w_eff > 0.0:
                        c_out[r1, r2] = (p_ref, w_eff)
            elif not shared_fine_edge and w_geo > 0.0:
                s1 = _route_mean_lateral_side(r1, enriched)
                s2 = _route_mean_lateral_side(r2, enriched)
                if s1 is not None and s2 is not None and abs(s1 - s2) > 1e-6:
                    # Verified convention: offsets[0] < 0 is right side (cross2d < 0),
                    # so p_ref[r1, r2] = 1 when r1 sits farther right than r2.
                    g_out[r1, r2] = (1 if s1 < s2 else 0, w_geo)
        if c_out:
            chain_priors[cid] = c_out
        if g_out:
            geo_priors[cid] = g_out

    return OrderingPriors(
        fine_orders=prior_fine_orders,
        fine_graph=fine_graph,
        provenance=provenance,
        fine_edge_routes=fine_edge_routes,
        w_consistency=w_consistency,
        w_geo=w_geo,
        chain_priors=chain_priors,
        geo_priors=geo_priors,
    )


def _resolve_level_styles(
    service_levels: Sequence[ServiceLevelConfig],
    style: StyleConfig,
) -> tuple[dict[str, float], dict[str, str], float | None]:
    """Return ``(level_widths, level_colors, all_day_width)`` with band overrides applied."""
    level_widths = {
        lvl.name: float(style.level_widths.get(lvl.name, lvl.width))
        for lvl in service_levels
    }
    level_colors = {lvl.name: lvl.color for lvl in service_levels}
    all_day_level = next((lvl for lvl in service_levels if lvl.kind == "all-day"), None)
    if all_day_level is None:
        all_day_level = next((lvl for lvl in service_levels if lvl.name == "all-day"), None)
    all_day_width = level_widths[all_day_level.name] if all_day_level is not None else None
    return level_widths, level_colors, all_day_width


def _resolve_route_rule_effects(
    route_metadata: Mapping[str, Mapping[str, object]],
    style: StyleConfig,
    route_groups: ResolvedRouteGroups | None,
) -> tuple[dict[str, tuple[str, float]], dict[str, str]]:
    """Evaluate ordered Route Style Rules into ``(width_rules, rule_colors)`` (last match wins)."""
    groups = (
        ResolvedRouteGroups.from_metadata({}, route_metadata)
        if route_groups is None
        else route_groups
    )
    width_rules: dict[str, tuple[str, float]] = {}
    rule_colors: dict[str, str] = {}
    for rule in style.route_rules:
        members = groups.members(rule.groups)
        for route_id in members:
            if rule.width is not None:
                width_rules[route_id] = ("replace", float(rule.width))
            elif rule.width_multiplier is not None:
                width_rules[route_id] = ("scale", float(rule.width_multiplier))
            if rule.color is not None:
                rule_colors[route_id] = rule.color
    return width_rules, rule_colors


def _apply_width_rule(base_width: float, rule_effect: tuple[str, float] | None) -> float:
    if rule_effect is None:
        return base_width
    mode, value = rule_effect
    if mode == "replace":
        return value
    return base_width * value


def resolve_route_styles(
    route_metadata: Mapping[str, Mapping[str, object]],
    style: StyleConfig,
    *,
    route_groups: ResolvedRouteGroups | None = None,
    service_levels: Sequence[ServiceLevelConfig] | None = None,
    route_service_levels: Mapping[str, str] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Evaluate Service Level defaults and cascading Route Style Rules for every route.

    Returns ``(route_widths, route_colors)`` keyed by ``route_id`` (colors without leading ``#``).
    Rules are applied in order on top of base defaults (last-match-wins per property).
    When *service_levels* and *route_service_levels* are provided, each route's base width
    and fallback colour come from its overall Service Level (with ``style.level_widths``
    overrides applied), and ``style.thickness`` does not apply. Colour precedence is:
    Route Style Rule > non-blank GTFS ``route_color`` > overall Service Level colour >
    ``style.fallback_color``.
    """
    classification_active = (
        service_levels is not None and route_service_levels is not None
    )
    level_widths: dict[str, float] = {}
    level_colors: dict[str, str] = {}
    all_day_width: float | None = None
    if classification_active:
        assert service_levels is not None
        level_widths, level_colors, all_day_width = _resolve_level_styles(
            service_levels, style
        )
    default_base_width = (
        all_day_width if all_day_width is not None else float(style.thickness)
    )
    width_rules, rule_colors = _resolve_route_rule_effects(
        route_metadata, style, route_groups
    )

    widths: dict[str, float] = {}
    colors: dict[str, str] = {}
    for route_id, info in route_metadata.items():
        if classification_active:
            assert route_service_levels is not None
            lvl_name = route_service_levels.get(route_id)
            base_width = (
                level_widths[lvl_name]
                if lvl_name is not None and lvl_name in level_widths
                else default_base_width
            )
        else:
            lvl_name = None
            base_width = float(style.thickness)
        widths[route_id] = _apply_width_rule(base_width, width_rules.get(route_id))

        if route_id in rule_colors:
            color = rule_colors[route_id]
        else:
            gtfs_color = info.get("route_color")
            gtfs_color_str = str(gtfs_color).strip() if gtfs_color is not None else ""
            if gtfs_color_str:
                color = gtfs_color_str
            elif (
                classification_active
                and lvl_name is not None
                and lvl_name in level_colors
            ):
                color = level_colors[lvl_name]
            else:
                color = style.fallback_color
        colors[route_id] = color
    return widths, colors


def pixel_size_for_zoom(latitude: float, reference_zoom: float) -> float:
    """Return ground metres per 512 px tile pixel at *latitude* and *reference_zoom*."""
    return METRES_PER_PIXEL_Z0_512 * math.cos(math.radians(latitude)) / (2.0 ** reference_zoom)


# Tuple lengths for normalizing Corridor references in corridor_edge_key().
_CORRIDOR_REF_TUPLE_LEN = 2  # Full edge (A, B) or half-edge node (u, edge_key)
_HALF_EDGE_NODE_LEN = 2  # Half-edge node (u, (a, b, i))
_EDGE_KEY_LEN = 3  # Canonical Road Topology edge key (a, b, i)


def corridor_edge_key(corridor: object) -> object:
    """Normalize a Corridor reference (full edge, half-edge node, or edge key) to ``(a, b, i)``."""
    if isinstance(corridor, tuple) and len(corridor) == _CORRIDOR_REF_TUPLE_LEN:
        first = corridor[0]
        if (
            isinstance(first, tuple)
            and len(first) == _HALF_EDGE_NODE_LEN
            and isinstance(first[1], tuple)
            and len(first[1]) == _EDGE_KEY_LEN
        ):
            return first[1]
        if isinstance(corridor[1], tuple) and len(corridor[1]) == _EDGE_KEY_LEN:
            return corridor[1]
    return corridor


def _scale_one_way_width(width: float, scale: float, min_width: float) -> float:
    """Scale *width* by *scale* with floor *min_width*, never widening a thinner line."""
    return min(width, max(min_width, width * scale))


@dataclass(frozen=True)
class LayoutConfig:
    """Resolved visual and geometric parameters shared across all layout and scene stages."""

    thickness: float = 3
    spacing: float = 1
    pixel_size: float = 1.0
    min_radius: float = 10
    max_angle: float = math.radians(20.0)
    route_widths: Mapping[str, float] = field(default_factory=dict)
    route_colors: Mapping[str, str] = field(default_factory=dict)
    fallback_color: str = "666666"
    station_marker: StationMarkerStyle = field(default_factory=StationMarkerStyle)
    standard_thickness: float | None = None
    corridor_route_widths: Mapping[tuple[object, str], float] = field(default_factory=dict)
    _normalized_corridor_route_widths: dict[tuple[object, str], float] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        normalized = {
            (corridor_edge_key(corridor), str(route)): float(width)
            for (corridor, route), width in self.corridor_route_widths.items()
        }
        object.__setattr__(self, "_normalized_corridor_route_widths", normalized)

    @classmethod
    def from_style(
        cls,
        style: StyleConfig,
        route_metadata: Mapping[str, Mapping[str, object]],
        latitude: float,
        *,
        reference_zoom: float = DEFAULT_REFERENCE_ZOOM,
        route_groups: ResolvedRouteGroups | None = None,
        service_levels: Sequence[ServiceLevelConfig] | None = None,
        route_service_levels: Mapping[str, str] | None = None,
        corridor_service_levels: Mapping[tuple[object, str], str] | None = None,
        corridor_one_way: Collection[tuple[object, str]] | None = None,
    ) -> "LayoutConfig":
        """Resolve *style* and *route_metadata* into ground-metre layout parameters."""
        pixel_size = pixel_size_for_zoom(latitude, reference_zoom)
        classification_active = service_levels is not None and (
            route_service_levels is not None or corridor_service_levels is not None
        )
        eff_route_levels = (
            route_service_levels
            if route_service_levels is not None
            else ({} if classification_active else None)
        )
        route_widths, route_colors = resolve_route_styles(
            route_metadata,
            style,
            route_groups=route_groups,
            service_levels=service_levels if classification_active else None,
            route_service_levels=eff_route_levels,
        )
        standard_thickness: float | None = None
        thickness = style.thickness
        corridor_route_widths: dict[tuple[object, str], float] = {}
        if classification_active:
            assert service_levels is not None
            level_widths, _, all_day_width = _resolve_level_styles(
                service_levels, style
            )
            default_base_width = (
                all_day_width if all_day_width is not None else float(style.thickness)
            )
            if all_day_width is not None:
                standard_thickness = all_day_width
                thickness = all_day_width
            if corridor_service_levels is not None:
                width_rules, _ = _resolve_route_rule_effects(
                    route_metadata, style, route_groups
                )
                for (ce, route_id), lvl_name in corridor_service_levels.items():
                    r_key = str(route_id)
                    base_w = (
                        level_widths[lvl_name]
                        if lvl_name in level_widths
                        else route_widths.get(r_key, default_base_width)
                    )
                    corridor_route_widths[(corridor_edge_key(ce), r_key)] = (
                        _apply_width_rule(base_w, width_rules.get(r_key))
                    )
        if corridor_one_way and style.one_way_width_scale != 1.0:
            for ce, route_id in corridor_one_way:
                r_key = str(route_id)
                key = (corridor_edge_key(ce), r_key)
                base_w = corridor_route_widths.get(
                    key, route_widths.get(r_key, float(thickness))
                )
                corridor_route_widths[key] = _scale_one_way_width(
                    base_w, style.one_way_width_scale, style.one_way_min_width
                )
        return cls(
            thickness=thickness,
            spacing=style.spacing,
            pixel_size=pixel_size,
            min_radius=style.min_radius * pixel_size,
            max_angle=math.radians(style.max_angle),
            route_widths=route_widths,
            route_colors=route_colors,
            fallback_color=style.fallback_color,
            station_marker=style.station_marker,
            standard_thickness=standard_thickness,
            corridor_route_widths=corridor_route_widths,
        )

    @property
    def standard_line_thickness(self) -> float:
        """Stroke thickness (px) for the standard Route Slot used by fixed clearances and details."""
        return self.standard_thickness if self.standard_thickness is not None else self.thickness

    @property
    def standard_slot(self) -> float:
        """Standard Route Slot width (metres) used for fixed clearances and details."""
        return (self.standard_line_thickness + self.spacing) * self.pixel_size

    @property
    def total_thickness(self) -> float:
        """Alias for ``standard_slot`` retained for backward compatibility with existing tests."""
        return self.standard_slot

    def whole_route_line_thickness(self, route) -> float:
        """Return whole-route stroke thickness (px) for *route*."""
        return self.route_widths.get(str(route), self.thickness)

    def corridor_route_line_thickness(self, corridor, route) -> float:
        """Return stroke thickness (px) for *route* on *corridor*, falling back to whole-route width."""
        key = (corridor_edge_key(corridor), str(route))
        if key in self._normalized_corridor_route_widths:
            return self._normalized_corridor_route_widths[key]
        return self.whole_route_line_thickness(route)

    def corridor_route_total_thickness(self, corridor, route) -> float:
        """Return Route Slot width (metres) for *route* on *corridor*."""
        return (self.corridor_route_line_thickness(corridor, route) + self.spacing) * self.pixel_size

    def route_line_thickness(self, route) -> float:
        """Backward-compatible alias for ``whole_route_line_thickness`` (tests only)."""
        return self.whole_route_line_thickness(route)

    def route_total_thickness(self, route) -> float:
        """Backward-compatible alias for whole-route slot width (tests only)."""
        return (self.whole_route_line_thickness(route) + self.spacing) * self.pixel_size

    def route_color(self, route) -> str:
        """Return resolved hex color (without leading ``#``) for *route*."""
        return self.route_colors.get(str(route), self.fallback_color)

    def route_hex_color(self, route) -> str:
        """Return resolved CSS hex color (with leading ``#``) for *route*."""
        return "#" + self.route_color(route)


def _densify_coords(coords, max_seg=DEFAULT_DENSIFY_MAX_SEG_M):
    """Subdivide polyline segments longer than *max_seg* metres."""
    out = [np.asarray(coords[0], dtype=float)]
    for p0, p1 in zip(coords[:-1], coords[1:]):
        a = np.asarray(p0, dtype=float)
        b = np.asarray(p1, dtype=float)
        seg_len = float(np.linalg.norm(b - a))
        if seg_len > max_seg:
            steps = int(math.ceil(seg_len / max_seg))
            for k in range(1, steps + 1):
                out.append(a + (k / steps) * (b - a))
        else:
            out.append(b)
    return out


@dataclass(frozen=True)
class _CorridorChain:
    """Contracted maximal degree-2 chain (or cycle) of corridor edges with identical routes."""

    edges: tuple[tuple[tuple, bool], ...]
    routes: tuple[str, ...]
    start_end: object | None
    end_end: object | None
    is_cycle: bool = False


def _is_contractible_deg2_junction(graph, end1, end2, rsets):
    """Return True if *(end1, end2)* is a pure degree-2 passthrough preserving all routes identically."""
    e1 = fullEdge(end1)
    e2 = fullEdge(end2)
    if e1 == e2 or e1 not in rsets or e2 not in rsets:
        return False
    if graph.nodes[end1].get("order") != [end2] or graph.nodes[end2].get("order") != [end1]:
        return False
    if (end1, end2) not in graph.edges:
        return False
    rs = rsets[e1]
    if rsets[e2] != rs:
        return False
    pairs = {
        (rA, rB)
        for rA, rB, _ in junction_route_pairs(graph.edges[end1, end2], end1, end2)
        if rA in rs and rB in rs
    }
    return pairs == {(r, r) for r in rs}


def _contract_degree2_chains(graph, edge_routes):
    """Contract maximal degree-2 chains of edges sharing identical route sets.

    Returns ``(chains, edge_to_chain, end_is_start)`` where each edge entry
    ``(edge, flip)`` indicates whether *edge*'s canonical orientation is reversed
    relative to the chain walk direction.
    """
    rsets = {e: frozenset(rs) for e, rs in edge_routes.items()}
    link = {}
    for e in edge_routes:
        for end in e:
            order = graph.nodes[end].get("order", ())
            if len(order) == 1 and _is_contractible_deg2_junction(graph, end, order[0], rsets):
                link[end] = order[0]

    visited = set()
    chains: list[_CorridorChain] = []
    edge_to_chain = {}
    end_is_start = {}

    def _walk_chain(start_edge, start_entry):
        chain_edges = []
        cur_edge = start_edge
        cur_entry = start_entry
        while True:
            visited.add(cur_edge)
            flip = cur_entry != cur_edge[0]
            cur_exit = cur_edge[0] if flip else cur_edge[1]
            chain_edges.append((cur_edge, flip))
            nxt_entry = link.get(cur_exit)
            if nxt_entry is None:
                return tuple(chain_edges), start_entry, cur_exit, False
            nxt_edge = fullEdge(nxt_entry)
            if nxt_edge == start_edge:
                start_flip = start_entry != start_edge[0]
                same_first_node = firstNode(cur_exit) == firstNode(start_entry)
                parity_ok = nxt_entry == start_entry and (not same_first_node) == (flip == start_flip)
                if parity_ok:
                    return tuple(chain_edges), None, None, True
                return tuple(chain_edges), start_entry, cur_exit, False
            if nxt_edge in visited:
                return tuple(chain_edges), start_entry, cur_exit, False
            cur_edge = nxt_edge
            cur_entry = nxt_entry

    def _record_chain(start_edge, start_entry):
        ce, se, ee, is_cyc = _walk_chain(start_edge, start_entry)
        cid = len(chains)
        chains.append(
            _CorridorChain(
                edges=ce,
                routes=tuple(edge_routes[start_edge]),
                start_end=se,
                end_end=ee,
                is_cycle=is_cyc,
            )
        )
        for orig_e, _ in ce:
            edge_to_chain[orig_e] = cid
        if not is_cyc:
            end_is_start[se] = True
            end_is_start[ee] = False

    # Walk open linear chains from uncontracted endpoints first so cycles stay isolated.
    for e in edge_routes:
        if e in visited:
            continue
        c0 = e[0] in link
        c1 = e[1] in link
        if not (c0 and c1):
            _record_chain(e, e[0] if not c0 else e[1])

    for e in edge_routes:
        if e not in visited:
            _record_chain(e, e[0])

    return chains, edge_to_chain, end_is_start


class _MilpModel:
    """Lightweight sparse MILP builder solved in-process via SciPy HiGHS."""

    def __init__(self) -> None:
        self._n_vars = 0
        self._obj: list[float] = []
        self._integrality: list[int] = []
        self._var_lb: list[float] = []
        self._var_ub: list[float] = []
        self._rows: list[int] = []
        self._cols: list[int] = []
        self._vals: list[float] = []
        self._con_ub: list[float] = []
        self.obj_const: float = 0.0
        self.has_objective: bool = False

    def add_var(
        self, lb: float = 0.0, ub: float = 1.0, *, binary: bool = False
    ) -> int:
        idx = self._n_vars
        self._n_vars += 1
        self._obj.append(0.0)
        self._integrality.append(1 if binary else 0)
        self._var_lb.append(lb)
        self._var_ub.append(ub)
        return idx

    def add_obj(self, var: int, coeff: float) -> None:
        self._obj[var] += coeff
        self.has_objective = True

    def add_obj_const(self, val: float) -> None:
        self.obj_const += val
        self.has_objective = True

    def add_le(self, terms: Sequence[tuple[int, float]], rhs: float) -> None:
        row = len(self._con_ub)
        self._con_ub.append(rhs)
        for col, val in terms:
            self._rows.append(row)
            self._cols.append(col)
            self._vals.append(val)

    def solve(self, time_limit: float) -> tuple[np.ndarray | None, float | None]:
        if self._n_vars == 0 or not self.has_objective:
            return None, None
        c = np.asarray(self._obj, dtype=float)
        integrality = np.asarray(self._integrality, dtype=np.int8)
        bounds = Bounds(
            lb=np.asarray(self._var_lb, dtype=float),
            ub=np.asarray(self._var_ub, dtype=float),
        )
        n_cons = len(self._con_ub)
        if n_cons > 0:
            matrix = csc_matrix(
                (
                    np.asarray(self._vals, dtype=float),
                    (
                        np.asarray(self._rows, dtype=np.int32),
                        np.asarray(self._cols, dtype=np.int32),
                    ),
                ),
                shape=(n_cons, self._n_vars),
            )
            constraints = LinearConstraint(
                matrix,
                lb=np.full(n_cons, -np.inf, dtype=float),
                ub=np.asarray(self._con_ub, dtype=float),
            )
        else:
            constraints = ()
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": float(time_limit)},
        )
        if res.status != 0:
            fallback = "the default route order" if res.x is None else "the best order found"
            logger.warning(
                "Route-order solver did not finish (%s); using %s.",
                res.message,
                fallback,
            )
        if res.x is None:
            return None, None
        obj = float(res.fun) + self.obj_const if res.fun is not None else None
        return res.x, obj


def _add_lop_chain_vars(model: _MilpModel, routes):
    """Create pairwise binary LOP ordering variables and 3-cycle transitivity constraints."""
    p_map = {}
    for r1, r2 in combinations(routes, 2):
        p_map[r1, r2] = model.add_var(0.0, 1.0, binary=True)
    for a, b, c in combinations(routes, 3):
        p_ab = p_map[a, b]
        p_bc = p_map[b, c]
        p_ac = p_map[a, c]
        model.add_le(((p_ab, 1.0), (p_bc, 1.0), (p_ac, -1.0)), 1.0)
        model.add_le(((p_ac, 1.0), (p_ab, -1.0), (p_bc, -1.0)), 0.0)
    return p_map


def _shared_arms(graph, end, pair):
    """Return the arms at *end* onto which both routes of *pair* continue."""
    return [
        o
        for o in graph.nodes[end]["order"]
        if pair
        <= {rA for rA, rB, _ in junction_route_pairs(graph.edges[end, o], end, o) if rA == rB}
    ]


def _find_shared_loops(graph, chains, end_is_start):
    """Find loops that a pair of routes shares both sides of, on the way between two trunks.

    Returns ``{(trunk_end, branch_end, pair): loop_fork}`` for the two branches at each of the
    loop's two trunk ends, where *loop_fork* identifies the trunk end and route pair.
    """
    opposite = {}
    for ch in chains:
        if not ch.is_cycle and ch.start_end != ch.end_end:
            opposite[ch.start_end] = ch.end_end
            opposite[ch.end_end] = ch.start_end

    loops = {}
    for trunk in end_is_start:
        if trunk not in opposite:
            continue
        for pair in combinations(sorted(graph.edges[fullEdge(trunk)]["routes"]), 2):
            routes = set(pair)
            arms = _shared_arms(graph, trunk, routes)
            if len(arms) != LOOP_BRANCH_COUNT or any(arm not in opposite for arm in arms):
                continue
            # Both branches must run on, unbroken, to one shared trunk at the far side.
            far_trunks = [set(_shared_arms(graph, opposite[arm], routes)) for arm in arms]
            if any(len(far) != 1 for far in far_trunks) or far_trunks[0] != far_trunks[1]:
                continue
            # A loop that returns to its own trunk already runs concentrically.
            if trunk in far_trunks[0]:
                continue
            for arm in arms:
                loops[trunk, arm, pair] = (trunk, pair)
    return loops


def _find_dead_end_stubs(graph, chains, end_is_start):
    """Find straight-through arm pairs bridged by a dead-end U-turn stub.

    Returns ``[(arm_a, arm_b, shared_routes), ...]`` where *arm_a* and *arm_b* both meet the
    same degree-1 stub endpoint with opposite tangents and share at least two continuing routes.
    """
    opposite = {}
    for ch in chains:
        if not ch.is_cycle and ch.start_end != ch.end_end:
            opposite[ch.start_end] = ch.end_end
            opposite[ch.end_end] = ch.start_end

    stubs = []
    for stub_end, far_end in opposite.items():
        if graph.nodes[far_end]["order"]:
            continue
        for a, b in combinations(graph.nodes[stub_end]["order"], 2):
            if a not in end_is_start or b not in end_is_start:
                continue
            _, d_a = getDirection(graph.edges[fullEdge(a)]["geom"], firstNode(a))
            _, d_b = getDirection(graph.edges[fullEdge(b)]["geom"], firstNode(b))
            if float(np.dot(d_a, d_b)) >= ILP_THROUGH_JUNCTION_MAX_DOT:
                continue
            r_a = {
                rA
                for rA, rB, _ in junction_route_pairs(graph.edges[stub_end, a], stub_end, a)
                if rA == rB
            }
            r_b = {
                rA
                for rA, rB, _ in junction_route_pairs(graph.edges[stub_end, b], stub_end, b)
                if rA == rB
            }
            shared = sorted(r_a & r_b)
            if len(shared) >= STUB_MIN_SHARED_ROUTES:
                stubs.append((a, b, tuple(shared)))
    return stubs


def sort_routes(
    graph,
    config: LayoutConfig,
    time_limit=30,
    *,
    order_priors: OrderingPriors | None = None,
    station_catalog=None,
):
    """Order routes on every corridor edge via LOP ILP to minimize junction crossings."""
    edge_routes = {}
    for edge in graph.edges:
        current_edge = graph.edges[edge]
        if not current_edge["junction"]:
            canon = fullEdge(edge[0])
            routes = [
                r for r in sorted(current_edge["routes"])
                if config.route_colors.get(r, "") != ""
            ]
            if len(routes) <= 1:
                for r in routes:
                    current_edge.setdefault("sequence", []).append(r)
                    current_edge["width"] = current_edge.get("width", 0.0) + config.corridor_route_total_thickness(canon, r)
            else:
                edge_routes[canon] = routes

    chains, edge_to_chain, end_is_start = _contract_degree2_chains(graph, edge_routes)
    shared_loops = _find_shared_loops(graph, chains, end_is_start)
    dead_end_stubs = _find_dead_end_stubs(graph, chains, end_is_start)
    rsets = {e: frozenset(rs) for e, rs in edge_routes.items()}
    active_priors = order_priors
    if (
        active_priors is not None
        and active_priors.chain_priors is None
        and active_priors.geo_priors is None
        and active_priors.fine_graph is not None
    ):
        active_priors = compute_ordering_priors(
            graph,
            chains,
            active_priors.fine_graph,
            active_priors.provenance,
            active_priors.fine_orders,
            w_consistency=active_priors.w_consistency,
            w_geo=active_priors.w_geo,
            fine_edge_routes=active_priors.fine_edge_routes,
            station_catalog=station_catalog,
            station_prior_radius=ILP_STATION_PRIOR_RADIUS_SLOTS * config.standard_slot,
        )

    comp_graph = nx.Graph()
    for cid, ch in enumerate(chains):
        comp_graph.add_node(cid)
        if ch.is_cycle:
            continue
        rset = frozenset(ch.routes)
        ends = (ch.start_end,) if ch.start_end == ch.end_end else (ch.start_end, ch.end_end)
        for end in ends:
            for other in graph.nodes[end]["order"]:
                other_e = fullEdge(other)
                other_cid = edge_to_chain.get(other_e)
                if other_cid is None or other_cid == cid:
                    continue
                other_rset = rsets[other_e]
                j_pairs = [
                    (rA, rB)
                    for rA, rB, _ in junction_route_pairs(
                        graph.edges[end, other], end, other
                    )
                    if rA in rset and rB in other_rset
                ]
                if len(j_pairs) >= 2:
                    comp_graph.add_edge(cid, other_cid)

    t_solve = time.perf_counter()
    total_obj = 0.0
    for comp in sorted(nx.connected_components(comp_graph), key=len, reverse=True):
        model = _MilpModel()
        pre_vars: dict[int, dict[tuple[str, str], int]] = {}

        for cid in comp:
            ch = chains[cid]
            if not ch.is_cycle:
                pre_vars[cid] = _add_lop_chain_vars(model, ch.routes)
                if active_priors is not None:
                    p_edge = pre_vars[cid]
                    for (r1, r2), (p_ref, w_eff) in active_priors.for_chain(cid).items():
                        if w_eff <= 0.0:
                            continue
                        if r1 > r2:
                            r1, r2 = r2, r1
                            p_ref = 1 - p_ref
                        var = p_edge.get((r1, r2))
                        if var is None:
                            continue
                        if p_ref == 1:
                            model.add_obj_const(w_eff)
                            model.add_obj(var, -w_eff)
                        else:
                            model.add_obj(var, w_eff)

        loop_flips: dict[tuple, list[tuple[float, float, int]]] = {}
        node_ind: dict[object, int] = {}

        def _get_node_ind(nid):
            y = node_ind.get(nid)
            if y is None:
                y = model.add_var(0.0, 1.0, binary=False)
                node_ind[nid] = y
                model.add_obj(y, ILP_NODE_CROSSING_PENALTY)
            return y

        for cid in comp:
            ch = chains[cid]
            if ch.is_cycle:
                continue
            rset = frozenset(ch.routes)
            p_edge = pre_vars[cid]
            ends = (ch.start_end,) if ch.start_end == ch.end_end else (ch.start_end, ch.end_end)
            for end in ends:
                current_node = graph.nodes[end]
                order = current_node["order"]
                is_deg2 = len(order) == 1
                _, d_end = getDirection(graph.edges[fullEdge(end)]["geom"], firstNode(end))
                end_start = end_is_start[end]
                nid = end[0]

                arm_dirs = {}
                arm_routes = {}
                for o in order:
                    oe = fullEdge(o)
                    _, arm_dirs[o] = getDirection(graph.edges[oe]["geom"], firstNode(o))
                    arm_routes[o] = {
                        rA
                        for rA, _, _ in junction_route_pairs(graph.edges[end, o], end, o)
                        if rA in rset
                    }

                for other in order:
                    # Constrain each unordered junction pair {end, other} exactly once.
                    if end >= other or other not in end_is_start:
                        continue
                    other_e = fullEdge(other)
                    other_cid = edge_to_chain[other_e]
                    if other_cid not in pre_vars:
                        continue
                    if is_deg2:
                        w_junc = ILP_DEG2_CROSSING_WEIGHT
                    else:
                        w_junc = (
                            ILP_THROUGH_JUNCTION_CROSSING_WEIGHT
                            if float(np.dot(d_end, arm_dirs[other])) < ILP_THROUGH_JUNCTION_MAX_DOT
                            else ILP_TURN_JUNCTION_CROSSING_WEIGHT
                        )
                    p_other = pre_vars[other_cid]
                    other_rset = rsets[other_e]
                    j_pairs = [
                        (rA, rB)
                        for rA, rB, _ in junction_route_pairs(
                            graph.edges[end, other], end, other
                        )
                        if rA in rset and rB in other_rset
                    ]
                    oth_start = end_is_start[other]
                    other_arm_routes = {
                        oo: {
                            rB
                            for rB, _, _ in junction_route_pairs(
                                graph.edges[other, oo], other, oo
                            )
                            if rB in other_rset
                        }
                        for oo in graph.nodes[other]["order"]
                        if oo != end
                    }
                    for (r1_a, r1_b), (r2_a, r2_b) in combinations(j_pairs, 2):
                        if r1_a == r2_a or r1_b == r2_b:
                            continue
                        co_split = not is_deg2 and (
                            any(
                                r1_a in arm_routes[oo] and r2_a in arm_routes[oo]
                                for oo in order
                                if oo != other
                            )
                            or any(
                                r1_b in rs_oo and r2_b in rs_oo
                                for rs_oo in other_arm_routes.values()
                            )
                        )
                        w_pair = (w_junc - ILP_CO_SPLIT_CROSSING_DISCOUNT) if co_split else w_junc
                        if r1_a < r2_a:
                            va, sa, ca = p_edge[r1_a, r2_a], 1.0, 0.0
                        else:
                            va, sa, ca = p_edge[r2_a, r1_a], -1.0, 1.0
                        if r1_b < r2_b:
                            vb, sb, cb = p_other[r1_b, r2_b], 1.0, 0.0
                        else:
                            vb, sb, cb = p_other[r2_b, r1_b], -1.0, 1.0
                        y = _get_node_ind(nid)
                        c = model.add_var(0.0, 1.0, binary=False)
                        if end_start == oth_start:
                            model.add_le(((va, sa), (vb, sb), (c, -1.0)), 1.0 - ca - cb)
                            model.add_le(((va, -sa), (vb, -sb), (c, -1.0)), ca + cb - 1.0)
                        else:
                            model.add_le(((va, sa), (vb, -sb), (c, -1.0)), cb - ca)
                            model.add_le(((va, -sa), (vb, sb), (c, -1.0)), ca - cb)
                        model.add_le(((c, 1.0), (y, -1.0)), 0.0)
                        pair = tuple(sorted((r1_a, r2_a)))
                        loop_fork = shared_loops.get((end, other, pair)) or shared_loops.get(
                            (other, end, pair)
                        )
                        if loop_fork is None:
                            model.add_obj(c, w_pair)
                        else:
                            # Bound c from above too, so it is exactly 1 on a flip and 0 otherwise.
                            if end_start == oth_start:
                                model.add_le(((c, 1.0), (va, sa), (vb, -sb)), 1.0 - ca + cb)
                                model.add_le(((c, 1.0), (va, -sa), (vb, sb)), 1.0 + ca - cb)
                            else:
                                model.add_le(((c, 1.0), (va, -sa), (vb, -sb)), ca + cb)
                                model.add_le(((c, 1.0), (va, sa), (vb, sb)), 2.0 - ca - cb)
                            straightness = max(0.0, -float(np.dot(d_end, arm_dirs[other])))
                            loop_flips.setdefault(loop_fork, []).append((w_pair, straightness, c))

                    if (
                        is_deg2
                        and len(j_pairs) >= 2
                        and (len(rset) > len(j_pairs) or len(other_rset) > len(j_pairs))
                    ):
                        other_routes = chains[other_cid].routes
                        pos_a: dict[str, tuple[dict[int, float], float]] = {}
                        for r in {rA for rA, _ in j_pairs}:
                            terms: dict[int, float] = {}
                            const = 0.0
                            for x in ch.routes:
                                if x == r:
                                    continue
                                if x < r:
                                    v = p_edge[x, r]
                                    terms[v] = terms.get(v, 0.0) + 1.0
                                else:
                                    v = p_edge[r, x]
                                    terms[v] = terms.get(v, 0.0) - 1.0
                                    const += 1.0
                            pos_a[r] = (terms, const)
                        pos_b: dict[str, tuple[dict[int, float], float]] = {}
                        for r in {rB for _, rB in j_pairs}:
                            terms = {}
                            const = 0.0
                            for x in other_routes:
                                if x == r:
                                    continue
                                if x < r:
                                    v = p_other[x, r]
                                    terms[v] = terms.get(v, 0.0) + 1.0
                                else:
                                    v = p_other[r, x]
                                    terms[v] = terms.get(v, 0.0) - 1.0
                                    const += 1.0
                            pos_b[r] = (terms, const)
                        b_sign = 1.0 if end_start == oth_start else -1.0
                        for (r1_a, r1_b), (r2_a, r2_b) in combinations(j_pairs, 2):
                            if r1_a == r2_a or r1_b == r2_b:
                                continue
                            t_a2, c_a2 = pos_a[r2_a]
                            t_a1, c_a1 = pos_a[r1_a]
                            t_b2, c_b2 = pos_b[r2_b]
                            t_b1, c_b1 = pos_b[r1_b]
                            diff_terms: dict[int, float] = {}
                            for v, coeff in t_a2.items():
                                diff_terms[v] = diff_terms.get(v, 0.0) + coeff
                            for v, coeff in t_a1.items():
                                diff_terms[v] = diff_terms.get(v, 0.0) - coeff
                            for v, coeff in t_b2.items():
                                diff_terms[v] = diff_terms.get(v, 0.0) + b_sign * coeff
                            for v, coeff in t_b1.items():
                                diff_terms[v] = diff_terms.get(v, 0.0) - b_sign * coeff
                            diff_const = (c_a2 - c_a1) + b_sign * (c_b2 - c_b1)
                            g_var = model.add_var(0.0, np.inf, binary=False)
                            pos_list = [(v, coeff) for v, coeff in diff_terms.items() if coeff != 0.0]
                            model.add_le(pos_list + [(g_var, -1.0)], -diff_const)
                            model.add_le(
                                [(v, -coeff) for v, coeff in pos_list] + [(g_var, -1.0)],
                                diff_const,
                            )
                            model.add_obj(g_var, ILP_DEG2_GAP_ALIGNMENT_WEIGHT)

                idx_map = {o: i for i, o in enumerate(order)}
                arm_nbr_indices = {}
                if len(order) >= 3:
                    for o in order:
                        r_to_idxs = {}
                        for o_other in order:
                            if o_other == o or (o, o_other) not in graph.edges:
                                continue
                            for rA, _, _ in junction_route_pairs(
                                graph.edges[o, o_other], o, o_other
                            ):
                                r_to_idxs.setdefault(rA, set()).add(idx_map[o_other])
                        arm_nbr_indices[o] = r_to_idxs
                for o1, o2 in combinations(order, 2):
                    j1 = graph.edges[end, o1]
                    j2 = graph.edges[end, o2]
                    jr1 = list(
                        dict.fromkeys(
                            (rA, rB)
                            for rA, rB, _ in junction_route_pairs(j1, end, o1)
                            if rA in rset
                        )
                    )
                    jr2 = list(
                        dict.fromkeys(
                            (rA, rB)
                            for rA, rB, _ in junction_route_pairs(j2, end, o2)
                            if rA in rset
                        )
                    )
                    i1, i2 = idx_map[o1], idx_map[o2]
                    shallow = max(0.0, float(np.dot(arm_dirs[o1], arm_dirs[o2])))
                    w_base = ILP_BRANCH_ORDER_BASE_WEIGHT * (1.0 + ILP_SHALLOW_BRANCH_BONUS * shallow)
                    for (r1, r1_o), (r2, r2_o) in product(jr1, jr2):
                        if r1 == r2:
                            continue
                        already_crosses = any(
                            ix < i1 for ix in arm_nbr_indices.get(o2, {}).get(r2_o, ())
                        ) or any(
                            ix > i2 for ix in arm_nbr_indices.get(o1, {}).get(r1_o, ())
                        )
                        w_branch = ILP_FORCED_BRANCH_CROSSING_WEIGHT if already_crosses else w_base
                        reverse = not end_start
                        if r1 > r2:
                            p = p_edge[r2, r1]
                            reverse = not reverse
                        else:
                            p = p_edge[r1, r2]
                        if reverse:
                            model.add_obj_const(w_branch)
                            model.add_obj(p, -w_branch)
                            if not already_crosses:
                                y = _get_node_ind(nid)
                                model.add_le(((p, -1.0), (y, -1.0)), -1.0)
                        else:
                            model.add_obj(p, w_branch)
                            if not already_crosses:
                                y = _get_node_ind(nid)
                                model.add_le(((p, 1.0), (y, -1.0)), 0.0)

        # Two routes sharing both sides of a loop must cross once where it opens, either between the
        # branches (woven) or on the trunk, with one route inside the other all the way around
        # (concentric, i.e. the order flips onto exactly one branch). Only a second flip is an
        # avoidable crossing; between the other two, prefer concentric.
        for flips in loop_flips.values():
            extra = model.add_var(0.0, np.inf, binary=False)
            woven = model.add_var(0.0, np.inf, binary=False)
            model.add_le([(c, 1.0) for _, _, c in flips] + [(extra, -1.0)], 1.0)
            model.add_le([(c, -1.0) for _, _, c in flips] + [(woven, -1.0)], -1.0)
            model.add_obj(extra, min(w for w, _, _ in flips))
            # Put the flip on whichever branch turns more.
            least_straight = min(straightness for _, straightness, _ in flips)
            for _, straightness, c in flips:
                if straightness > least_straight:
                    model.add_obj(
                        c, ILP_LOOP_STRAIGHT_FLIP_WEIGHT * (straightness - least_straight)
                    )
            model.add_obj(woven, ILP_WOVEN_LOOP_WEIGHT)

        # Keep straight-through routes in consistent transverse order across dead-end U-turn stubs
        # rather than flipping sides via two individually crossing-free turns into the turnaround.
        for arm_a, arm_b, shared_routes in dead_end_stubs:
            cid_a = edge_to_chain[fullEdge(arm_a)]
            cid_b = edge_to_chain[fullEdge(arm_b)]
            if cid_a not in pre_vars or cid_b not in pre_vars:
                continue
            p_a = pre_vars[cid_a]
            p_b = pre_vars[cid_b]
            a_start = end_is_start[arm_a]
            b_start = end_is_start[arm_b]
            for r1, r2 in combinations(shared_routes, 2):
                va = p_a.get((r1, r2))
                vb = p_b.get((r1, r2))
                if va is None or vb is None:
                    continue
                c = model.add_var(0.0, 1.0, binary=False)
                if a_start == b_start:
                    model.add_le(((va, 1.0), (vb, 1.0), (c, -1.0)), 1.0)
                    model.add_le(((va, -1.0), (vb, -1.0), (c, -1.0)), -1.0)
                else:
                    model.add_le(((va, 1.0), (vb, -1.0), (c, -1.0)), 0.0)
                    model.add_le(((va, -1.0), (vb, 1.0), (c, -1.0)), 0.0)
                model.add_obj(c, ILP_STUB_THROUGH_CROSSING_WEIGHT)

        sol_x, obj = model.solve(time_limit)
        if obj is not None:
            total_obj += obj

        for cid in comp:
            ch = chains[cid]
            routes = ch.routes
            if cid in pre_vars and model.has_objective:
                pos = {r: 0.0 for r in routes}
                for (r1, r2), var in pre_vars[cid].items():
                    val = 1.0 if sol_x is None else float(sol_x[var])
                    pos[r2] += val
                    pos[r1] += 1.0 - val
                chain_seq = [r for _, r in sorted((pos[r], r) for r in routes)]
            else:
                chain_seq = list(routes)
            for orig_e, flip in ch.edges:
                seq = list(reversed(chain_seq)) if flip else list(chain_seq)
                current_edge = graph.edges[orig_e]
                current_edge.setdefault("sequence", []).extend(seq)
                current_edge["width"] = current_edge.get("width", 0.0) + sum(
                    config.corridor_route_total_thickness(orig_e, r) for r in seq
                )
    logger.debug(
        "Route-order MILP solved: total crossings objective = %.4g (%s)",
        total_obj,
        format_duration(time.perf_counter() - t_solve),
    )
    return total_obj


# Maximum lateral shift of a Corridor from its road centreline (in standard Route Slots).
# 1.5 slots absorbs a frequent + all-day pair joining/leaving one side of a straight trunk
# (e.g. routes 16 and 4 alongside 7 and 301 on King St) without drifting off the street.
CENTRELINE_OFFSET_MAX_SLOTS = float(__import__('os').environ.get('COMAX','1.5'))  # PROTOTYPE
# Corridor length (in standard Route Slots; ~1,560 m at z14) at which the centering penalty
# equals one continuing route's straight-through jog weight, keeping long low-route roads centered.
CENTRELINE_OFFSET_REF_LENGTH_SLOTS = float(__import__('os').environ.get('COREF','200'))  # PROTOTYPE
# Tangent dot-product ceiling for moderate bends (cos(120 deg) = -0.5, i.e. up to 60 deg deflection)
# where centreline-offset discontinuities between connected Corridors are penalized.
CENTRELINE_OFFSET_BEND_MAX_DOT = -0.5
# Per-route penalty weight on |s1*delta1 + s2*delta2| across moderate bends (32-60 deg) so the LP
# does not dump jogs into shallow curves or Y-merges (equal to straight jog weight so moving a jog
# from a straight junction onto a bend is never profitable).
CENTRELINE_OFFSET_BEND_CONTINUITY_WEIGHT = 1.0
# Distance from a configured station (in standard Route Slots, with a metre floor) within which
# ending Corridors are pinned to centreline_offset = 0 so station approaches do not pull apart.
CENTRELINE_OFFSET_STATION_PIN_SLOTS = 5.0
CENTRELINE_OFFSET_STATION_PIN_MIN_M = 60.0
# Snap-to-zero tolerance (metres) for near-zero offsets and jogs.
CENTRELINE_OFFSET_ZERO_EPS = 1e-9
# Half-width multiplier used when centering routes around a Corridor's width.
_HALF_WIDTH_FACTOR = 0.5


def _station_pinned_edges(graph, config: LayoutConfig, station_catalog) -> set[CanonicalEdge]:
    """Return Corridor edges ending near hub, terminus, or rail+bus interchange stations.

    Simple mid-corridor through-stops whose incident Corridors all carry the station's own routes
    shift rigidly with their trunk, whereas hub/terminus/interchange stations where distinct
    connecting corridors converge must stay centered so approaches do not skew or pull apart.
    """
    if __import__('os').environ.get('NOPIN') == '1':  # PROTOTYPE: let trunks run straight past stations
        return set()
    if station_catalog is None or not getattr(station_catalog, "stations", ()):
        return set()
    pin_radius = max(
        CENTRELINE_OFFSET_STATION_PIN_MIN_M,
        CENTRELINE_OFFSET_STATION_PIN_SLOTS * config.standard_slot,
    )
    pin_radius_sq = pin_radius * pin_radius
    corridor_entries: list[tuple[CanonicalEdge, tuple[float, float], tuple[float, float], set[str]]] = []
    for edge in graph.edges:
        ed = graph.edges[edge]
        if ed["junction"] or not ed.get("offsets"):
            continue
        coords = ed["geom"].coords
        corridor_entries.append(
            (fullEdge(edge[0]), (coords[0][0], coords[0][1]), (coords[-1][0], coords[-1][1]), set(ed["offsets"]))
        )

    pinned: set[CanonicalEdge] = set()
    for st in station_catalog.stations:
        sx, sy = float(st.x), float(st.y)
        st_routes = set(getattr(st, "station_routes", ()))
        near: list[tuple[CanonicalEdge, set[str]]] = []
        for fe, p0, p1, routes in corridor_entries:
            if (
                (p0[0] - sx) * (p0[0] - sx) + (p0[1] - sy) * (p0[1] - sy) <= pin_radius_sq
                or (p1[0] - sx) * (p1[0] - sx) + (p1[1] - sy) * (p1[1] - sy) <= pin_radius_sq
            ):
                near.append((fe, routes))
        if not near:
            continue
        if getattr(st, "is_hub", False) or getattr(st, "is_terminus", False):
            pinned.update(fe for fe, _ in near)
        elif st_routes:
            # At non-hub stations, pin only separate connecting corridors (disjoint from the
            # station's own routes, e.g. bus approaches at a rail station) while letting the
            # station's own trunk continue aligning straight through.
            pinned.update(
                fe for fe, routes in near if routes.isdisjoint(st_routes)
            )
    return pinned


def _solve_centreline_offsets(
    graph,
    config: LayoutConfig,
    *,
    max_offset_slots: float | None = None,
    ref_length_slots: float | None = None,
    pinned_edges: Collection[CanonicalEdge] | None = None,
) -> dict[CanonicalEdge, float]:
    """Solve a sparse LP for per-Corridor centreline offsets minimizing straight-through jogs."""
    eff_max_slots = (
        CENTRELINE_OFFSET_MAX_SLOTS if max_offset_slots is None else max_offset_slots
    )
    eff_ref_slots = (
        CENTRELINE_OFFSET_REF_LENGTH_SLOTS
        if ref_length_slots is None
        else ref_length_slots
    )
    slot = config.standard_slot
    if slot <= 0.0 or eff_max_slots <= 0.0:
        return {}

    edges = sorted(
        {
            fullEdge(edge[0])
            for edge in graph.edges
            if not graph.edges[edge]["junction"] and graph.edges[edge].get("offsets")
        }
    )
    if not edges:
        return {}
    edge_idx = {e: i for i, e in enumerate(edges)}
    pinned_set = set(pinned_edges) if pinned_edges else set()

    # (i1, i2, s1, s2, const_jog, weight)
    jog_terms: list[tuple[int, int, float, float, float, float]] = []
    seen_junctions: set[tuple[object, object]] = set()
    has_nonzero_jog = False
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            continue
        end1, end2 = edge[0], edge[1]
        jkey = (end1, end2) if end1 < end2 else (end2, end1)
        if jkey in seen_junctions:
            continue
        seen_junctions.add(jkey)
        e1 = fullEdge(end1)
        e2 = fullEdge(end2)
        if e1 == e2 or e1 not in edge_idx or e2 not in edge_idx:
            continue
        d1_data = graph.edges[e1]
        d2_data = graph.edges[e2]
        _, d1 = getDirection(d1_data["geom"], firstNode(end1))
        _, d2 = getDirection(d2_data["geom"], firstNode(end2))
        dot_val = float(np.dot(d1, d2))
        if dot_val >= CENTRELINE_OFFSET_BEND_MAX_DOT:
            continue
        is_straight = dot_val < ILP_THROUGH_JUNCTION_MAX_DOT
        s1 = 1.0 if firstNode(end1) else -1.0
        s2 = 1.0 if firstNode(end2) else -1.0
        o1 = d1_data["offsets"]
        o2 = d2_data["offsets"]
        i1 = edge_idx[e1]
        i2 = edge_idx[e2]
        for r1, r2, _ in junction_route_pairs(graph.edges[end1, end2], end1, end2):
            if r1 not in o1 or r2 not in o2:
                continue
            if is_straight:
                const_jog = s1 * o1[r1] + s2 * o2[r2]
                if abs(const_jog) > CENTRELINE_OFFSET_ZERO_EPS:
                    has_nonzero_jog = True
                jog_terms.append((i1, i2, s1, s2, const_jog, 1.0))
            else:
                # Penalize artificial centreline-offset jumps across moderate bends (32-60 deg)
                # without trying to shift bundles to cancel geometric corner offsets.
                jog_terms.append(
                    (i1, i2, s1, s2, 0.0, CENTRELINE_OFFSET_BEND_CONTINUITY_WEIGHT)
                )

    if not has_nonzero_jog:
        return {}

    n_e = len(edges)
    n_j = len(jog_terms)
    n_vars = n_e + n_e + n_j
    c = np.zeros(n_vars, dtype=float)
    max_off = eff_max_slots * slot
    ref_len_m = eff_ref_slots * slot
    bounds: list[tuple[float | None, float | None]] = []
    for i, e in enumerate(edges):
        edge_len = float(graph.edges[e]["geom"].length)
        c[n_e + i] = edge_len / ref_len_m
        if e in pinned_set:
            bounds.append((0.0, 0.0))
        else:
            bounds.append((-max_off, max_off))
    bounds.extend((0.0, None) for _ in range(n_e + n_j))

    jog_col_base = n_e + n_e
    for k, (_, _, _, _, _, weight) in enumerate(jog_terms):
        c[jog_col_base + k] = weight

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    n_constraints = (n_e + n_j) + (n_e + n_j)
    b_ub = np.zeros(n_constraints, dtype=float)
    row = 0
    for i in range(n_e):
        rows.extend((row, row))
        cols.extend((i, n_e + i))
        vals.extend((1.0, -1.0))
        row += 1
        rows.extend((row, row))
        cols.extend((i, n_e + i))
        vals.extend((-1.0, -1.0))
        row += 1

    for k, (i1, i2, s1, s2, const_jog, _) in enumerate(jog_terms):
        j_col = jog_col_base + k
        rows.extend((row, row, row))
        cols.extend((i1, i2, j_col))
        vals.extend((s1, s2, -1.0))
        b_ub[row] = -const_jog
        row += 1
        rows.extend((row, row, row))
        cols.extend((i1, i2, j_col))
        vals.extend((-s1, -s2, -1.0))
        b_ub[row] = const_jog
        row += 1

    a_ub = csc_matrix((vals, (rows, cols)), shape=(row, n_vars))
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return {}

    deltas: dict[CanonicalEdge, float] = {}
    for i, e in enumerate(edges):
        d = float(res.x[i])
        deltas[e] = 0.0 if abs(d) < CENTRELINE_OFFSET_ZERO_EPS else d
    return deltas


def find_offsets(
    graph,
    config: LayoutConfig,
    *,
    optimize_centreline: bool = True,
    station_catalog=None,
):
    """Compute signed transverse offsets for every route along each corridor edge."""
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            fe = fullEdge(edge[0])
            offset = -graph.edges[edge]["width"] * _HALF_WIDTH_FACTOR
            graph.edges[edge]["offsets"] = {}
            graph.edges[edge]["centreline_offset"] = 0.0
            for route in graph.edges[edge]["sequence"]:
                thickness = config.corridor_route_total_thickness(fe, route)
                offset += thickness * _HALF_WIDTH_FACTOR
                graph.edges[edge]["offsets"][route] = (
                    0.0 if abs(offset) < CENTRELINE_OFFSET_ZERO_EPS else offset
                )
                offset += thickness * _HALF_WIDTH_FACTOR

    if not optimize_centreline:
        return

    pinned = _station_pinned_edges(graph, config, station_catalog)
    deltas = _solve_centreline_offsets(graph, config, pinned_edges=pinned)
    for fe, delta in deltas.items():
        if delta == 0.0:
            continue
        ed = graph.edges[fe]
        ed["centreline_offset"] = delta
        offs = ed["offsets"]
        for route in offs:
            shifted = offs[route] + delta
            offs[route] = 0.0 if abs(shifted) < CENTRELINE_OFFSET_ZERO_EPS else shifted


# Parallel corridor separation thresholds expressed as multiples of the standard Route Slot
# (config.standard_slot = (standard_line_thickness + spacing) * pixel_size).
# Multipliers preserve legacy GRT z_ML=14 behaviour (S ≈ 13.87 m) when scaled across Zoom Bands.
# Max length of a connecting cross-street stub still treated as linking two corridors (~20 m at z14).
PARALLEL_CORRIDOR_LINK_STUB_SLOTS = 1.5
# Edges below this length are skipped as push targets/crowders but kept in adjacency (~1 m at z14).
PARALLEL_CORRIDOR_TINY_STUB_SLOTS = 0.1
PARALLEL_CORRIDOR_TINY_STUB_MIN_M = 1.0
# Minimum length for an edge to act as a movable corridor or wide crowder (~60 m at z14).
PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS = 4.3
# Max segment length when densifying a corridor polyline prior to pushing (~25 m at z14).
PARALLEL_CORRIDOR_DENSIFY_STEP_SLOTS = 1.8
# Distance over which transverse push fades to zero approaching a fixed endpoint (~35 m at z14).
PARALLEL_CORRIDOR_ENDPOINT_TAPER_SLOTS = 2.5
# Extra clearance added between adjacent parallel corridor bundles beyond half their combined widths.
PARALLEL_CORRIDOR_EXTRA_GAP_SLOTS = 0.75
# Minimum |cos(angle)| between corridor tangents to push them as parallel (0.5 = 60 deg).
PARALLEL_CORRIDOR_MIN_ALIGNMENT_DOT = 0.5
# Number of 1-2-1 Laplacian smoothing passes applied after pushing corridor vertices.
PARALLEL_CORRIDOR_SMOOTHING_PASSES = 4
# 1-2-1 Laplacian smoothing kernel weights (neighbor + self + neighbor = 1.0).
PARALLEL_CORRIDOR_SMOOTH_NEIGHBOR_WEIGHT = 0.25
PARALLEL_CORRIDOR_SMOOTH_SELF_WEIGHT = 0.5
# Douglas-Peucker simplification tolerance applied after smoothing, as a fraction of one Route Slot.
PARALLEL_CORRIDOR_SIMPLIFY_SLOTS = 0.5


# Number of edges incident to a level-split node treated as a continuous straight joint.
_LEVEL_SPLIT_CHAIN_DEGREE = 2


def _unsplit_corridor_chains(
    graph,
    non_junc_edges,
) -> tuple[list[tuple[list[object], list[object], list[bool], list[float], float]], dict[object, float]]:
    """Group non-junction edges into ordered chains across degree-2 ``level_split`` nodes.

    Returns ``(chains, unsplit_len)`` where each chain is
    ``(chain_edges, chain_nodes, chain_dirs, cum_s, total_len)``.
    """
    topo_node_edges: dict[object, list[object]] = {}
    for fe in non_junc_edges:
        u, v = fe[0][0], fe[1][0]
        topo_node_edges.setdefault(u, []).append(fe)
        topo_node_edges.setdefault(v, []).append(fe)

    degree2_splits = {
        u
        for fe in non_junc_edges
        for side in (0, 1)
        if graph.nodes[fe[side]].get("level_split")
        for u in (fe[side][0],)
        if len(topo_node_edges.get(u, ())) == _LEVEL_SPLIT_CHAIN_DEGREE
    }

    visited: set[object] = set()
    chains: list[tuple[list[object], list[object], list[bool], list[float], float]] = []
    unsplit_len: dict[object, float] = {}

    for start in non_junc_edges:
        if start in visited:
            continue
        # Walk back to an outer (non-degree-2-split) endpoint, or stop if cyclic.
        head_node = start[0][0]
        head_edge = start
        walked_back: set[object] = {start}
        while head_node in degree2_splits:
            candidates = [
                e for e in topo_node_edges[head_node] if e not in walked_back
            ]
            if not candidates:
                break
            prev_edge = candidates[0]
            walked_back.add(prev_edge)
            head_edge = prev_edge
            head_node = (
                prev_edge[0][0] if prev_edge[1][0] == head_node else prev_edge[1][0]
            )

        # Walk forward along the chain from head_node through head_edge.
        chain_edges: list[object] = []
        chain_nodes: list[object] = [head_node]
        chain_dirs: list[bool] = []
        cum_s: list[float] = [0.0]
        cur_node = head_node
        cur_edge = head_edge
        while cur_edge is not None and cur_edge not in visited:
            visited.add(cur_edge)
            chain_edges.append(cur_edge)
            fwd = cur_edge[0][0] == cur_node
            chain_dirs.append(fwd)
            next_node = cur_edge[1][0] if fwd else cur_edge[0][0]
            chain_nodes.append(next_node)
            cum_s.append(cum_s[-1] + float(graph.edges[cur_edge]["geom"].length))
            cur_node = next_node
            if cur_node not in degree2_splits:
                break
            next_candidates = [
                e for e in topo_node_edges[cur_node] if e not in visited
            ]
            cur_edge = next_candidates[0] if next_candidates else None

        total_len = cum_s[-1]
        for fe in chain_edges:
            unsplit_len[fe] = total_len
        chains.append((chain_edges, chain_nodes, chain_dirs, cum_s, total_len))

    return chains, unsplit_len


def _unsplit_corridor_lengths(
    graph,
    non_junc_edges,
) -> dict[object, float]:
    """Return full unsplit Corridor length per edge across degree-2 ``level_split`` nodes."""
    _, unsplit_len = _unsplit_corridor_chains(graph, non_junc_edges)
    return unsplit_len


def _corridor_max_reach(edge_data: Mapping[str, object]) -> float:
    """Return the maximum lateral reach (metres) of a Corridor from its road centreline."""
    return (
        float(edge_data["width"]) * _HALF_WIDTH_FACTOR
        + abs(float(edge_data.get("centreline_offset", 0.0)))
    )


def _corridor_side_reach(
    edge_data: Mapping[str, object],
    tangent: np.ndarray,
    toward_vec: np.ndarray,
) -> float:
    """Return a Corridor's lateral reach (metres) on the side facing *toward_vec*."""
    half_w = float(edge_data["width"]) * _HALF_WIDTH_FACTOR
    delta = float(edge_data.get("centreline_offset", 0.0))
    if delta == 0.0:
        return half_w
    left_dot = -float(tangent[1]) * float(toward_vec[0]) + float(tangent[0]) * float(toward_vec[1])
    return max(0.0, half_w + delta if left_dot >= 0.0 else half_w - delta)


def separate_parallel_corridors(graph, config: LayoutConfig):
    """Push smaller non-touching parallel corridors away from wider bundles to prevent crowding."""
    slot_w = config.standard_slot
    short_edge_len = PARALLEL_CORRIDOR_LINK_STUB_SLOTS * slot_w
    tiny_edge_len = max(PARALLEL_CORRIDOR_TINY_STUB_MIN_M, PARALLEL_CORRIDOR_TINY_STUB_SLOTS * slot_w)
    min_corridor_len = PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS * slot_w
    densify_seg = PARALLEL_CORRIDOR_DENSIFY_STEP_SLOTS * slot_w
    taper_len = PARALLEL_CORRIDOR_ENDPOINT_TAPER_SLOTS * slot_w

    all_non_junc = [
        fullEdge(edge[0])
        for edge in graph.edges
        if not graph.edges[edge]["junction"] and graph.edges[edge].get("width", 0.0) > 0.0
    ]
    unsplit_len = _unsplit_corridor_lengths(graph, all_non_junc)

    non_junc = []
    topo_node_edges = {}
    topo_adj = {}
    short_adj = {}
    for fe in all_non_junc:
        u, v = fe[0][0], fe[1][0]
        topo_node_edges.setdefault(u, []).append(fe)
        topo_node_edges.setdefault(v, []).append(fe)
        topo_adj.setdefault(u, set()).add(v)
        topo_adj.setdefault(v, set()).add(u)
        edge_len = unsplit_len[fe]
        if edge_len < short_edge_len:
            short_adj.setdefault(u, set()).add(v)
            short_adj.setdefault(v, set()).add(u)
        if edge_len < tiny_edge_len:
            continue
        non_junc.append(fe)

    movable_nodes = {
        u
        for u, elist in topo_node_edges.items()
        if len(elist) == _LEVEL_SPLIT_CHAIN_DEGREE
        and all(unsplit_len[fe] >= min_corridor_len for fe in elist)
    }
    bounds = {fe: graph.edges[fe]["geom"].bounds for fe in non_junc}
    extra_gap = PARALLEL_CORRIDOR_EXTRA_GAP_SLOTS * slot_w
    wide_geoms = [graph.edges[fe]["geom"] for fe in non_junc]
    wide_tree = STRtree(wide_geoms) if wide_geoms else None
    max_reach = max((_corridor_max_reach(graph.edges[fe]) for fe in non_junc), default=0.0)

    crowders = {}
    for e_small in non_junc:
        d_small = graph.edges[e_small]
        w_small = d_small["width"]
        g_small = d_small["geom"]
        if unsplit_len[e_small] < min_corridor_len or wide_tree is None:
            continue
        bs = bounds[e_small]
        query_clear = max_reach + _corridor_max_reach(d_small) + extra_gap
        cand_indices = wide_tree.query(
            box(
                bs[0] - query_clear,
                bs[1] - query_clear,
                bs[2] + query_clear,
                bs[3] + query_clear,
            )
        )
        if len(cand_indices) == 0:
            continue
        nodes_s = {e_small[0][0], e_small[1][0]}
        short_near_s = set(nodes_s)
        near_nodes_s = set(nodes_s)
        for u in nodes_s:
            short_near_s.update(short_adj.get(u, ()))
            near_nodes_s.update(topo_adj.get(u, ()))
        seq_s = set(d_small.get("sequence", ()))
        for cand_i in sorted(int(ci) for ci in cand_indices):
            e_wide = non_junc[cand_i]
            if e_wide == e_small:
                continue
            d_wide = graph.edges[e_wide]
            w_wide = d_wide["width"]
            if w_wide <= w_small + 1e-6:
                continue
            if unsplit_len[e_wide] < max(min_corridor_len, w_wide):
                continue
            nodes_w = {e_wide[0][0], e_wide[1][0]}
            if not short_near_s.isdisjoint(nodes_w):
                continue
            if not near_nodes_s.isdisjoint(nodes_w) and not seq_s.isdisjoint(
                d_wide.get("sequence", ())
            ):
                continue
            min_clear = _corridor_max_reach(d_wide) + _corridor_max_reach(d_small) + extra_gap
            bw = bounds[e_wide]
            if (
                bs[2] + min_clear < bw[0]
                or bw[2] + min_clear < bs[0]
                or bs[3] + min_clear < bw[1]
                or bw[3] + min_clear < bs[1]
            ):
                continue
            g_wide = d_wide["geom"]
            if g_small.distance(g_wide) >= min_clear or g_small.crosses(g_wide):
                continue
            crowders.setdefault(e_small, []).append((e_wide, min_clear))

    if not crowders:
        return

    node_pushes = {}
    updated_pts = {}
    for e_small, wide_list in crowders.items():
        g_small = graph.edges[e_small]["geom"]
        pts = _densify_coords(list(g_small.coords), max_seg=densify_seg)
        n = len(pts)
        pts_arr = np.asarray(pts, dtype=float)
        seg_deltas = np.diff(pts_arr, axis=0)
        seg_lens = np.hypot(seg_deltas[:, 0], seg_deltas[:, 1])
        cum_s = np.empty(n, dtype=float)
        cum_s[0] = 0.0
        cum_s[1:] = np.cumsum(seg_lens)
        total_len = float(cum_s[-1])
        start_fixed = e_small[0][0] not in movable_nodes
        end_fixed = e_small[1][0] not in movable_nodes
        new_pts = [p.copy() for p in pts]
        displaced = [False] * n

        tapers = np.ones(n, dtype=float)
        if start_fixed:
            tapers = np.minimum(tapers, np.minimum(1.0, cum_s / taper_len))
        if end_fixed:
            tapers = np.minimum(tapers, np.minimum(1.0, (total_len - cum_s) / taper_len))
        active_mask = tapers > 1e-3
        if start_fixed:
            active_mask[0] = False
        if end_fixed:
            active_mask[n - 1] = False

        if np.any(active_mask):
            tangents = np.empty((n, 2), dtype=float)
            if n >= 2:
                tangents[0] = pts_arr[1] - pts_arr[0]
                tangents[-1] = pts_arr[-1] - pts_arr[-2]
                if n > 2:
                    tangents[1:-1] = pts_arr[2:] - pts_arr[:-2]
            else:
                tangents[:] = [1.0, 0.0]
            tn = np.hypot(tangents[:, 0], tangents[:, 1])
            ok_t = tn > 1e-9
            tangents[ok_t] /= tn[ok_t, None]
            tangents[~ok_t] = [1.0, 0.0]

            best_mags = np.zeros(n, dtype=float)
            best_pushes: list[np.ndarray | None] = [None] * n
            d_small = graph.edges[e_small]

            for e_wide, max_clear in wide_list:
                d_wide = graph.edges[e_wide]
                g_wide = d_wide["geom"]
                bw = bounds[e_wide]
                in_box = (
                    active_mask
                    & (pts_arr[:, 0] >= bw[0] - max_clear)
                    & (pts_arr[:, 0] <= bw[2] + max_clear)
                    & (pts_arr[:, 1] >= bw[1] - max_clear)
                    & (pts_arr[:, 1] <= bw[3] + max_clear)
                )
                cand_idx = np.flatnonzero(in_box)
                if len(cand_idx) == 0:
                    continue
                cand_xy = pts_arr[cand_idx]
                s_qs = shapely.line_locate_point(g_wide, shapely.points(cand_xy))
                q_xy = shapely.get_coordinates(shapely.line_interpolate_point(g_wide, s_qs))
                vecs = cand_xy - q_xy
                dists = np.hypot(vecs[:, 0], vecs[:, 1])
                near_mask = (dists < max_clear) & (dists >= 1e-3)
                near_pos = np.flatnonzero(near_mask)
                for k in near_pos:
                    i = int(cand_idx[k])
                    dist = float(dists[k])
                    if max_clear - dist <= best_mags[i]:
                        continue
                    t_w = _tangent_at_dist(g_wide, float(s_qs[k]))
                    t_s = tangents[i]
                    if (
                        abs(float(t_s[0] * t_w[0] + t_s[1] * t_w[1]))
                        < PARALLEL_CORRIDOR_MIN_ALIGNMENT_DOT
                    ):
                        continue
                    vec = vecs[k]
                    req_clear = (
                        _corridor_side_reach(d_wide, t_w, vec)
                        + _corridor_side_reach(d_small, t_s, -vec)
                        + extra_gap
                    )
                    need = req_clear - dist
                    if need > best_mags[i]:
                        best_mags[i] = need
                        best_pushes[i] = (vec / dist) * need

            for i in np.flatnonzero(best_mags > 0.0):
                i = int(i)
                best_push = best_pushes[i]
                best_mag = float(best_mags[i])
                if best_push is None:
                    continue
                if i == 0:
                    u = e_small[0][0]
                    prev = node_pushes.get(u)
                    if prev is None or best_mag > float(np.linalg.norm(prev)):
                        node_pushes[u] = best_push
                elif i == n - 1:
                    u = e_small[1][0]
                    prev = node_pushes.get(u)
                    if prev is None or best_mag > float(np.linalg.norm(prev)):
                        node_pushes[u] = best_push
                else:
                    new_pts[i] = pts[i] + best_push * float(tapers[i])
                    displaced[i] = True

        if any(displaced) or e_small[0][0] in node_pushes or e_small[1][0] in node_pushes:
            updated_pts[e_small] = (new_pts, displaced)

    for u, push in node_pushes.items():
        push_norm = float(np.linalg.norm(push))
        push_dir = push / push_norm if push_norm > 1e-9 else None
        for fe in topo_node_edges[u]:
            orig_pts = _densify_coords(list(graph.edges[fe]["geom"].coords), max_seg=densify_seg)
            entry = updated_pts.get(fe)
            if entry is None:
                pts = [p.copy() for p in orig_pts]
                disp = [False] * len(pts)
            else:
                pts, disp = entry
            n = len(pts)
            cum_s = [0.0]
            for a, b in zip(orig_pts[:-1], orig_pts[1:]):
                cum_s.append(cum_s[-1] + float(np.linalg.norm(b - a)))
            total_len = cum_s[-1]
            if fe[0][0] == u:
                pts[0] = pts[0] + push
                if push_dir is not None and total_len > 1e-6:
                    for k in range(1, n - 1):
                        blend = (1.0 - cum_s[k] / total_len) * push_norm
                        existing = float(np.dot(pts[k] - orig_pts[k], push_dir))
                        if blend > existing:
                            pts[k] = pts[k] + (blend - existing) * push_dir
                        disp[k] = True
            if fe[1][0] == u:
                pts[-1] = pts[-1] + push
                if push_dir is not None and total_len > 1e-6:
                    for k in range(1, n - 1):
                        blend = (cum_s[k] / total_len) * push_norm
                        existing = float(np.dot(pts[k] - orig_pts[k], push_dir))
                        if blend > existing:
                            pts[k] = pts[k] + (blend - existing) * push_dir
                        disp[k] = True
            updated_pts[fe] = (pts, disp)

    node_min_clear = {}
    for u in node_pushes:
        reqs = []
        for fe in topo_node_edges[u]:
            r_s = _corridor_max_reach(graph.edges[fe])
            for e_wide, _ in crowders.get(fe, ()):
                r_w = _corridor_max_reach(graph.edges[e_wide])
                reqs.append((graph.edges[e_wide]["geom"], r_w + r_s))
        node_min_clear[u] = reqs

    # Apply 1-2-1 Laplacian smoothing to pushed vertices and degree-2 joins.
    for _ in range(PARALLEL_CORRIDOR_SMOOTHING_PASSES):
        for fe, (pts, disp) in updated_pts.items():
            n = len(pts)
            if n >= 3 and any(disp):
                nxt = [p.copy() for p in pts]
                for i in range(1, n - 1):
                    if disp[i]:
                        nxt[i] = (
                            PARALLEL_CORRIDOR_SMOOTH_NEIGHBOR_WEIGHT * pts[i - 1]
                            + PARALLEL_CORRIDOR_SMOOTH_SELF_WEIGHT * pts[i]
                            + PARALLEL_CORRIDOR_SMOOTH_NEIGHBOR_WEIGHT * pts[i + 1]
                        )
                updated_pts[fe] = (nxt, disp)
        for u in node_pushes:
            elist = topo_node_edges[u]
            if len(elist) != 2:
                continue
            fe1, fe2 = elist
            pts1, _ = updated_pts[fe1]
            pts2, _ = updated_pts[fe2]
            if len(pts1) < 2 or len(pts2) < 2:
                continue
            i1, nb1 = (0, 1) if fe1[0][0] == u else (-1, -2)
            i2, nb2 = (0, 1) if fe2[0][0] == u else (-1, -2)
            p_u = pts1[i1]
            p_cand = (
                PARALLEL_CORRIDOR_SMOOTH_NEIGHBOR_WEIGHT * pts1[nb1]
                + PARALLEL_CORRIDOR_SMOOTH_SELF_WEIGHT * p_u
                + PARALLEL_CORRIDOR_SMOOTH_NEIGHBOR_WEIGHT * pts2[nb2]
            )
            pt_cand = Point(p_cand)
            if all(pt_cand.distance(g_w) >= req for g_w, req in node_min_clear.get(u, ())):
                pts1[i1] = p_cand
                pts2[i2] = p_cand

    for fe, (pts, _) in updated_pts.items():
        graph.edges[fe]["geom"] = LineString([tuple(p) for p in pts]).simplify(
            config.standard_slot * PARALLEL_CORRIDOR_SIMPLIFY_SLOTS
        )


# Minimum |cos(angle)| between two blocks to treat them as neighbouring parallel streets (~32 deg).
LINKED_BLOCK_MIN_ALIGNMENT_DOT = 0.85
# Maximum |cos(angle)| between a block and the cross street linking it to its neighbour (60 deg).
LINKED_BLOCK_MAX_LINK_DOT = 0.5
# Minimum block length for its strokes to run visibly beside the neighbouring street's.
LINKED_BLOCK_MIN_LENGTH_SLOTS = 1.0
# Largest extent of the group of short edges that may move together with a block.
LINKED_BLOCK_MAX_GROUP_SLOTS = 8.0
# Distance over which longer edges leaving a moved block blend back to their own street.
LINKED_BLOCK_BLEND_SLOTS = 10.0


def _outgoing_dir(geom, from_start):
    """Return the unit chord direction of *geom* leaving its start (or its end)."""
    a, b = (geom.coords[0], geom.coords[-1]) if from_start else (geom.coords[-1], geom.coords[0])
    d = np.array(b, dtype=float) - np.array(a, dtype=float)
    norm = float(np.linalg.norm(d))
    return d / norm if norm > 1e-9 else None


def _blend_chain_piece(
    geom,
    push_start,
    push_end,
    blend_len,
    max_seg,
    *,
    s_start: float,
    s_end: float,
    chain_len: float,
    forward: bool,
):
    """Displace a piece of a chain identically to blending the full unsplit chain."""
    pts = _densify_coords(list(geom.coords), max_seg=max_seg)
    local_s = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        local_s.append(local_s[-1] + float(np.linalg.norm(b - a)))
    piece_len = max(local_s[-1], 1e-9)
    span = s_end - s_start
    reach = max(min(blend_len, chain_len), 1e-9)
    out = []
    for p, ls in zip(pts, local_s):
        frac = ls / piece_len
        s = s_start + frac * span if forward else s_end - frac * span
        out.append(
            tuple(
                p
                + push_start * max(0.0, 1.0 - s / reach)
                + push_end * max(0.0, 1.0 - (chain_len - s) / reach)
            )
        )
    return LineString(out)


def separate_linked_parallel_blocks(graph, config: LayoutConfig):
    """Move neighbouring one-block corridors apart where a short cross street joins them.

    When two parallel streets are closer than their bundles are wide, the bundles would be drawn
    over each other. ``separate_parallel_corridors`` leaves corridors joined by a cross street
    alone, since pushing one edge would tear it from the shared node. Here each block moves
    rigidly with its nodes and short neighbours, which lengthens the cross street instead.
    """
    slot_w = config.standard_slot
    max_block_len = PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS * slot_w
    min_block_len = LINKED_BLOCK_MIN_LENGTH_SLOTS * slot_w
    max_group_extent = LINKED_BLOCK_MAX_GROUP_SLOTS * slot_w

    edges = [
        fullEdge(edge[0])
        for edge in graph.edges
        if not graph.edges[edge]["junction"] and graph.edges[edge].get("width", 0.0) > 0.0
    ]
    chains, unsplit_len = _unsplit_corridor_chains(graph, edges)
    incident = {}
    node_xy = {}
    for fe in edges:
        geom = graph.edges[fe]["geom"]
        for side, coord in ((0, geom.coords[0]), (1, geom.coords[-1])):
            incident.setdefault(fe[side][0], []).append((fe, side))
            node_xy[fe[side][0]] = np.array(coord, dtype=float)

    def _group(block, excluded_edges):
        """Nodes that move with *block*: those reachable over short edges outside *excluded_edges*."""
        group = {block[0][0], block[1][0]}
        stack = list(group)
        while stack:
            for fe, side in incident[stack.pop()]:
                other = fe[1 - side][0]
                if fe in excluded_edges or other in group or unsplit_len[fe] >= max_block_len:
                    continue
                group.add(other)
                stack.append(other)
        xy = np.array([node_xy[n] for n in group])
        extent = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
        return group if extent <= max_group_extent else None

    node_push = {}
    for chain_edges, chain_nodes, _, _, _ in chains:
        u, v = chain_nodes[0], chain_nodes[-1]
        chain_set = set(chain_edges)
        link_vec = node_xy[v] - node_xy[u]
        link_len = float(np.linalg.norm(link_vec))
        if u == v or link_len < 1e-3:
            continue
        link_dir = link_vec / link_len
        best = None
        for (block_u, side_u), (block_v, side_v) in product(incident[u], incident[v]):
            if block_u in chain_set or block_v in chain_set or block_u == block_v:
                continue
            du, dv = graph.edges[block_u], graph.edges[block_v]
            if any(
                not min_block_len <= unsplit_len[b_fe] < max_block_len
                for b_fe in (block_u, block_v)
            ):
                continue
            if len(set(du["sequence"]) | set(dv["sequence"])) < 2:
                continue
            dir_u = _outgoing_dir(du["geom"], side_u == 0)
            dir_v = _outgoing_dir(dv["geom"], side_v == 0)
            if dir_u is None or dir_v is None:
                continue
            if float(np.dot(dir_u, dir_v)) < LINKED_BLOCK_MIN_ALIGNMENT_DOT:
                continue
            if abs(float(np.dot(dir_u, link_dir))) > LINKED_BLOCK_MAX_LINK_DOT:
                continue
            t_u = dir_u if side_u == 0 else -dir_u
            t_v = dir_v if side_v == 0 else -dir_v
            need = (
                _corridor_side_reach(du, t_u, link_dir)
                + _corridor_side_reach(dv, t_v, -link_dir)
                - du["geom"].distance(dv["geom"])
            )
            if need > 1e-6 and (best is None or need > best[0]):
                best = (need, block_u, block_v, du["width"], dv["width"])
        if best is None:
            continue
        need, block_u, block_v, width_u, width_v = best
        group_u, group_v = _group(block_u, chain_set), _group(block_v, chain_set)
        if group_u is None or group_v is None or group_u & group_v:
            continue
        if (group_u | group_v) & node_push.keys():
            continue
        # The narrower block gives way; equal blocks share the move.
        share_u = 0.5 if abs(width_u - width_v) <= 1e-6 else float(width_u < width_v)
        node_push.update((n, -share_u * need * link_dir) for n in group_u)
        node_push.update((n, (1.0 - share_u) * need * link_dir) for n in group_v)

    still = np.zeros(2)
    max_seg = PARALLEL_CORRIDOR_DENSIFY_STEP_SLOTS * slot_w
    simplify_tol = config.standard_slot * PARALLEL_CORRIDOR_SIMPLIFY_SLOTS
    for chain_edges, chain_nodes, chain_dirs, cum_s, total_len in chains:
        push_u = node_push.get(chain_nodes[0])
        push_v = node_push.get(chain_nodes[-1])
        if push_u is None and push_v is None:
            continue
        pu = still if push_u is None else push_u
        pv = still if push_v is None else push_v
        blend_len = total_len if total_len < max_block_len else LINKED_BLOCK_BLEND_SLOTS * slot_w
        for idx, (fe, fwd) in enumerate(zip(chain_edges, chain_dirs)):
            geom = graph.edges[fe]["geom"]
            graph.edges[fe]["geom"] = _blend_chain_piece(
                geom,
                pu,
                pv,
                blend_len,
                max_seg,
                s_start=cum_s[idx],
                s_end=cum_s[idx + 1],
                chain_len=total_len,
                forward=fwd,
            ).simplify(simplify_tol)


def layout_corridors(
    graph,
    config: LayoutConfig,
    time_limit=30,
    *,
    order_priors: OrderingPriors | None = None,
    station_catalog=None,
):
    """Run full corridor layout: route ordering, transverse offsets, and parallel separation."""
    if __import__('os').environ.get('FAIR') == '1':  # PROTOTYPE
        from .fairing import fair_centrelines
        import time
        t0 = time.perf_counter()
        print('faired', fair_centrelines(graph, config.standard_slot, station_catalog), 'points in %.1f s' % (time.perf_counter() - t0))
    sort_routes(
        graph,
        config,
        time_limit=time_limit,
        order_priors=order_priors,
        station_catalog=station_catalog,
    )
    find_offsets(graph, config, station_catalog=station_catalog)
    separate_linked_parallel_blocks(graph, config)
    separate_parallel_corridors(graph, config)
