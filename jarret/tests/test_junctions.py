"""Unit tests for junction curve consistency, clearance validation, and trim scaling."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from ..corridors import LayoutConfig
from ..junctions import (
    _keep_turns_matched,
    _min_polyline_dot,
    align_branch_points,
    build_junction_curves,
    build_junction_points,
    curves_strictly_cross,
    oriented_offset_curve,
    resolve_branch_crossings,
)
from ..scene import _hub_extent_line
from ..trimming import (
    STRAIGHT_WIDTH_STEP_SLOPE_RATIO,
    STRAIGHT_WIDTH_STEP_SLOPE_SLOTS,
    calc_edge_trim,
    resolve_corner_overshoots,
    resolve_pinched_corners,
    slice_edge_geom,
    trim_and_collapse_edges,
)
from ..util import cubic_bezier_points, fullEdge, getDirection


def test_calc_edge_trim_outer_lanes_with_thick_intervening_route_on_one_leg():
    """Per-pair concentric radii trim outer lanes enough to avoid fallback when one leg adds a thick route."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    n1, n2A = (1, eA), (2, eA)
    n2B, n3 = (2, eB), (3, eB)

    # ~128 deg interior corner (52 deg deflection).
    theta = math.radians(52.0)
    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2A, order=[n2B], trim=0.0)
    g.add_node(n2B, order=[n2A], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)

    seq_a = ["27", "48", "30", "47", "56", "41", "36", "32"]
    offs_a = {
        "27": -193.5,
        "48": -138.2,
        "30": -82.9,
        "47": -27.6,
        "56": 27.6,
        "41": 82.9,
        "36": 138.2,
        "32": 193.5,
    }
    # On leg B, thick route "KI" joins between "47" and "30", shifting outer lanes ("30","48","27") outward.
    seq_b = ["32", "36", "41", "56", "47", "KI", "30", "48", "27"]
    offs_b = {
        "32": -241.9,
        "36": -186.6,
        "41": -131.3,
        "56": -76.0,
        "47": -20.7,
        "KI": 55.3,
        "30": 131.3,
        "48": 186.6,
        "27": 241.9,
    }

    g.add_edge(
        n1,
        n2A,
        junction=False,
        geom=LineString([(0.0, 0.0), (1500.0, 0.0)]),
        sequence=seq_a,
        offsets=offs_a,
    )
    g.add_edge(
        n2B,
        n3,
        junction=False,
        geom=LineString([(1500.0, 0.0), (1500.0 + 1500.0 * math.cos(theta), 1500.0 * math.sin(theta))]),
        sequence=seq_b,
        offsets=offs_b,
    )
    g.add_edge(n2A, n2B, junction=True, routes={r: [("t", 1)] for r in seq_a})

    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=13.82, min_radius=120.0, max_angle=math.radians(20.0))
    trim_a = calc_edge_trim(g, n2A, g.edges[n1, n2A], cfg)
    trim_b = calc_edge_trim(g, n2B, g.edges[n2B, n3], cfg)

    # Outer lanes shifted by thick KI on leg B require > 110 m on leg B (vs ~45 m under uniform min_radius).
    assert trim_b > 110.0, f"Expected outer-lane trim > 110m on leg B, got {trim_b:.1f}m"

    g.nodes[n2A]["trim"] = trim_a
    g.nodes[n2B]["trim"] = trim_b
    node_points, node_dirs = {}, {}
    for edge in (eA, eB):
        u, v = (edge[0], edge), (edge[1], edge)
        ce = g.edges[u, v]
        trimmed = slice_edge_geom(ce["geom"], g.nodes[u]["trim"], g.nodes[v]["trim"])
        centre = trimmed.simplify(cfg.total_thickness / 2.0)
        _, node_dirs[u] = getDirection(centre, True)
        _, node_dirs[v] = getDirection(centre, False)
        node_points[u], node_points[v] = {}, {}
        for r in ce["sequence"]:
            off_ls = oriented_offset_curve(centre, ce["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    assert len(curves) == len(seq_a)
    assert all(not info["used_fallback"] for info in curves.values())


def test_calc_edge_trim_falls_back_to_min_radius_without_sequence():
    """Edges lacking 'sequence' fall back cleanly to base min_radius."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    n2A, n2B = (2, eA), (2, eB)
    g = nx.Graph()
    g.add_node((1, eA), order=[])
    g.add_node(n2A, order=[n2B])
    g.add_node(n2B, order=[n2A])
    g.add_node((3, eB), order=[])

    g.add_edge((1, eA), n2A, junction=False, geom=LineString([(0.0, 0.0), (500.0, 0.0)]), offsets={"A": -40.0, "B": 40.0})
    g.add_edge(n2B, (3, eB), junction=False, geom=LineString([(500.0, 0.0), (500.0, 500.0)]), offsets={"A": -40.0, "B": 40.0})
    g.add_edge(n2A, n2B, junction=True, routes={"A": [("t", 1)], "B": [("t", 1)]})

    cfg = LayoutConfig(min_radius=120.0, max_angle=math.radians(20.0))
    # At 90 deg with symmetric offsets +/-40m, innermost lane B has offset=-40 -> adjustment=+40 -> trim=120+40=160m.
    trim_a = calc_edge_trim(g, n2A, g.edges[(1, eA), n2A], cfg)
    assert math.isclose(trim_a, 160.0, abs_tol=1e-6)


def test_resolve_corner_overshoots_scales_cap_with_min_radius():
    """Overshoots > 50m (up to 2 * min_radius) are fixed when min_radius is large."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    a1, a2 = (1, eA), (2, eA)
    b2, b3 = (2, eB), (3, eB)

    g = nx.Graph()
    g.add_node(a1, order=[], trim=0.0)
    g.add_node(a2, order=[b2], trim=40.0)
    g.add_node(b2, order=[a2], trim=130.0)
    g.add_node(b3, order=[], trim=0.0)

    g.add_edge(
        a1,
        a2,
        junction=False,
        geom=LineString([(0.0, 0.0), (600.0, 0.0)]),
        sequence=["R1"],
        offsets={"R1": 0.0},
    )
    g.add_edge(
        b2,
        b3,
        junction=False,
        geom=LineString([(600.0, 0.0), (600.0, 600.0)]),
        sequence=["R1"],
        offsets={"R1": 0.0},
    )
    g.add_edge(a2, b2, junction=True, routes={"R1": [("t", 1)]})

    # At 90 deg and min_radius=120m, setback=120m; a2 starts with 40m trim -> 80m overshoot (> 50m, < 240m).
    cfg = LayoutConfig(min_radius=120.0, max_angle=math.radians(20.0), pixel_size=1.0)
    resolve_corner_overshoots(g, cfg)
    assert g.nodes[a2]["trim"] >= 120.0


def test_resolve_pinched_corners_scales_extra_radius_cap_with_min_radius():
    """At larger min_radius, resolve_pinched_corners can widen extra_radius beyond 60m."""
    e_nw = (1, 2, 0)
    e_ne = (2, 3, 0)
    e_sw = (4, 2, 0)
    e_se = (2, 5, 0)
    n_nw, n_ne = (2, e_nw), (2, e_ne)
    n_sw, n_se = (2, e_sw), (2, e_se)

    g = nx.Graph()
    for end, opp, trim in (
        (n_nw, (1, e_nw), 130.0),
        (n_ne, (3, e_ne), 130.0),
        (n_sw, (4, e_sw), 270.0),
        (n_se, (5, e_se), 270.0),
    ):
        g.add_node(opp, order=[], trim=0.0)
        g.add_node(end, order=[], trim=trim)
    g.nodes[n_nw]["order"] = [n_ne, n_se, n_sw]
    g.nodes[n_ne]["order"] = [n_se, n_sw, n_nw]
    g.nodes[n_sw]["order"] = [n_nw, n_ne, n_se]
    g.nodes[n_se]["order"] = [n_sw, n_nw, n_ne]

    # Two opposite 90 deg turns meeting back-to-back where the 6-route bundle crowds the 1-route turn.
    b_routes = ["B1", "B2", "B3", "B4", "B5", "B6"]
    b_offs = {r: -150.0 + 60.0 * i for i, r in enumerate(b_routes)}
    g.add_edge((1, e_nw), n_nw, junction=False, geom=LineString([(-800.0, 0.0), (0.0, 0.0)]), sequence=["A"], offsets={"A": 0.0}, width=60.0)
    g.add_edge(n_ne, (3, e_ne), junction=False, geom=LineString([(0.0, 0.0), (0.0, 800.0)]), sequence=["A"], offsets={"A": 0.0}, width=60.0)
    g.add_edge((4, e_sw), n_sw, junction=False, geom=LineString([(0.0, -800.0), (0.0, 0.0)]), sequence=b_routes, offsets=b_offs, width=360.0)
    g.add_edge(n_se, (5, e_se), junction=False, geom=LineString([(0.0, 0.0), (800.0, 0.0)]), sequence=b_routes, offsets=b_offs, width=360.0)

    g.add_edge(n_nw, n_ne, junction=True, routes={"A": [("t1", 1)]})
    g.add_edge(n_sw, n_se, junction=True, routes={r: [("t", 1)] for r in b_routes})

    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=15.0, min_radius=120.0, max_angle=math.radians(20.0))
    resolve_pinched_corners(g, cfg)
    assert g.edges[n_nw, n_ne].get("extra_radius", 0.0) > 60.0


def test_build_junction_points_avoids_microsegment_and_endpoint_crossing_jitter():
    """Circular arcs snap exact endpoints without 1e-9m micro-segments that falsely trigger crossing."""
    ptA = np.array([100.0, 200.0])
    dA = np.array([-1.0, 0.0])
    ptB_corner = np.array([280.0, 380.0])
    dB_corner = np.array([0.0, 1.0])
    pts_arc, fb_arc = build_junction_points(
        ptA, dA, ptB_corner, dB_corner, radius=180.0, right=False, angle=math.pi / 2.0, max_angle=math.radians(20.0)
    )
    assert not fb_arc
    assert np.linalg.norm(np.array(pts_arc[1]) - np.array(pts_arc[0])) > 1e-3
    assert np.linalg.norm(np.array(pts_arc[-1]) - np.array(pts_arc[-2])) > 1e-3

    # Nearly straight sibling at exact same ptA slightly angled downward/upward with sub-micron endpoint touch.
    ptB_str = np.array([360.0, 205.0])
    dB_str = np.array([1.0, 0.02])
    dB_str /= np.linalg.norm(dB_str)
    pts_str, fb_str = build_junction_points(
        ptA, dA, ptB_str, dB_str, radius=120.0, right=False, angle=math.radians(178.9), max_angle=math.radians(20.0)
    )
    assert fb_str
    assert not curves_strictly_cross(LineString(pts_arc), LineString(pts_str))


def _skewed_hairpin():
    """Two corridors 30 degrees apart whose ends are staggered, like route 204 at Central Station."""
    ptA, ptB = np.array([0.0, 0.0]), np.array([-95.0, 95.0])
    dA = np.array([math.cos(math.radians(-18.0)), math.sin(math.radians(-18.0))])
    dB = np.array([math.cos(math.radians(12.0)), math.sin(math.radians(12.0))])
    pts, fallback = build_junction_points(
        ptA, dA, ptB, dB, radius=40.0, right=False, angle=math.radians(30.0),
        max_angle=math.radians(20.0), slot_width=55.0,
    )
    return ptA, dA, ptB, dB, np.array(pts), fallback


def test_build_junction_points_curves_skewed_hairpin():
    """A staggered hairpin leaves both ends smoothly instead of cutting straight across the turn."""
    ptA, dA, ptB, dB, pts, fallback = _skewed_hairpin()
    assert fallback
    assert pts[0] == pytest.approx(ptA) and pts[-1] == pytest.approx(ptB)
    start, end = pts[1] - pts[0], pts[-2] - pts[-1]
    min_smooth_dot = 0.9
    assert np.dot(start / np.linalg.norm(start), -dA) > min_smooth_dot
    assert np.dot(end / np.linalg.norm(end), -dB) > min_smooth_dot
    assert LineString(pts).is_simple


def test_hub_extent_line_ignores_hairpin_bulge():
    """A hub covering a hairpin is sized to the turn's ends, not to its inward bulge."""
    ptA, dA, ptB, dB, pts, _ = _skewed_hairpin()
    info = {"ptA": ptA, "dA": dA, "ptB": ptB, "dB": dB, "ls": LineString(pts)}
    assert _hub_extent_line(info).equals(LineString([ptA, ptB]))
    # A right-angle turn still counts as drawn.
    assert _hub_extent_line({**info, "dB": np.array([-dA[1], dA[0]])}) is info["ls"]


def test_resolve_branch_crossings_milton_derry_preserves_concentric_bundle():
    """Fitting a straight branch around a multi-route concentric corner preserves all corner arcs cleanly."""
    def _build_milton_bundle(shift_straight_y: float):
        e_in = (1, 2, 0)
        e_up = (2, 3, 0)
        e_right = (2, 4, 0)
        n_in, n_up, n_right = (2, e_in), (2, e_up), (2, e_right)

        routes = ["48", "27", "21", "43"]
        step = 55.28
        offs_in = {r: -1.5 * step + i * step for i, r in enumerate(routes)}
        offs_up = dict(offs_in)
        edge_in = {"junction": False, "sequence": routes, "offsets": offs_in}
        edge_up = {"junction": False, "sequence": routes, "offsets": offs_up}
        edge_right = {"junction": False, "sequence": ["21"], "offsets": {"21": 0.0}}

        g = nx.Graph()
        g.add_node((1, e_in), order=[])
        g.add_node(n_in, order=[n_up, n_right])
        g.add_node(n_up, order=[n_right, n_in])
        g.add_node(n_right, order=[n_in, n_up])
        g.add_node((3, e_up), order=[])
        g.add_node((4, e_right), order=[])
        g.add_edge((1, e_in), n_in, **edge_in)
        g.add_edge(n_up, (3, e_up), **edge_up)
        g.add_edge(n_right, (4, e_right), **edge_right)
        g.add_edge(n_in, n_up, junction=True, routes={r: [("t", 1)] for r in routes})
        g.add_edge(n_in, n_right, junction=True, routes={"21": [("t2", 1)]})

        dA = np.array([-1.0, 0.0])
        dB_up = np.array([0.0, 1.0])
        dB_right = np.array([1.0, -0.03])
        dB_right /= np.linalg.norm(dB_right)

        cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=13.82, min_radius=120.0, max_angle=math.radians(20.0))
        junc_curves = {}
        # Concentric circular arcs centered at (cx, cy) = (200, 400) turning East -> North.
        cx, cy = 200.0, 400.0
        for idx, r in enumerate(routes):
            rad = 120.0 + idx * step
            ptA = np.array([cx, cy - rad])
            ptB = np.array([cx + rad, cy])
            pts, fb = build_junction_points(ptA, dA, ptB, dB_up, rad, False, math.pi / 2.0, cfg.max_angle)
            junc_curves[((n_in, n_up), r)] = {
                "pts": pts,
                "ls": LineString(pts),
                "used_fallback": fb,
                "radius": rad,
                "A": n_in,
                "B": n_up,
                "routeA": r,
                "routeB": r,
                "is_interline": False,
                "ptA": ptA,
                "ptB": ptB,
                "dA": dA,
                "dB": dB_up,
                "edgeA": edge_in,
                "edgeB": edge_up,
                "n_routes": len(routes),
            }

        ptA_21 = junc_curves[((n_in, n_up), "21")]["ptA"]
        ptB_str = np.array([cx + 420.0, ptA_21[1] + shift_straight_y])
        pts_str = cubic_bezier_points(ptA_21, ptA_21 + 120.0 * (-dA), ptB_str - 120.0 * dB_right, ptB_str)
        junc_curves[((n_in, n_right), "21")] = {
            "pts": pts_str,
            "ls": LineString(pts_str),
            "used_fallback": True,
            "radius": 120.0,
            "A": n_in,
            "B": n_right,
            "routeA": "21",
            "routeB": "21",
            "is_interline": False,
            "ptA": ptA_21,
            "ptB": ptB_str,
            "dA": dA,
            "dB": dB_right,
            "edgeA": edge_in,
            "edgeB": edge_right,
            "n_routes": 1,
        }
        return g, junc_curves, cfg, routes, n_in, n_up

    # Case A: straight branch leaves cleanly without crossing; corner 21 must not get filleted.
    g_a, jc_a, cfg_a, routes, n_in, n_up = _build_milton_bundle(shift_straight_y=-5.0)
    resolve_branch_crossings(g_a, jc_a, {}, cfg_a)
    corner_keys = [((n_in, n_up), r) for r in routes]
    for ck in corner_keys:
        assert not jc_a[ck]["used_fallback"]

    # Case B: straight branch bends upward across corner 21's arc; Pass 1 must reject any pinched fillet
    # and Pass 2 must refit straight 21, keeping all 4 corner curves concentric circular arcs with full spacing.
    g_b, jc_b, cfg_b, _, n_in_b, n_up_b = _build_milton_bundle(shift_straight_y=120.0)
    str_key = next(k for k in jc_b if jc_b[k]["n_routes"] == 1)
    k21 = ((n_in_b, n_up_b), "21")
    assert curves_strictly_cross(jc_b[k21]["ls"], jc_b[str_key]["ls"])

    resolve_branch_crossings(g_b, jc_b, {}, cfg_b)
    for r in routes:
        assert not jc_b[((n_in_b, n_up_b), r)]["used_fallback"], f"Corner route {r} unexpectedly fell back to Bezier"
    assert not curves_strictly_cross(jc_b[k21]["ls"], jc_b[str_key]["ls"])
    for r1, r2 in zip(routes[:-1], routes[1:]):
        assert jc_b[((n_in_b, n_up_b), r1)]["ls"].distance(jc_b[((n_in_b, n_up_b), r2)]["ls"]) >= 50.0


def test_build_junction_curves_expands_tortuous_sharp_bundle():
    """Sharp corners with large surplus leg setbacks expand concentric radii so curves avoid tortuosity."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    n1, n2A = (1, eA), (2, eA)
    n2B, n3 = (2, eB), (3, eB)
    # Interior bend ~67 deg (113 deg deflection) with long trimmed legs (large excess setback).
    ang = math.radians(113.0)
    g = nx.Graph()
    g.add_node(n1, order=[])
    g.add_node(n2A, order=[n2B])
    g.add_node(n2B, order=[n2A])
    g.add_node(n3, order=[])

    routes = ["36", "32"]
    offs_a = {"36": -27.64, "32": 27.64}
    offs_b = {"36": -27.64, "32": 27.64}
    geom_a = LineString([(-1200.0, 0.0), (0.0, 0.0)])
    geom_b = LineString([(0.0, 0.0), (1200.0 * math.cos(ang), 1200.0 * math.sin(ang))])
    g.add_edge(n1, n2A, junction=False, geom=geom_a, sequence=routes, offsets=offs_a)
    g.add_edge(n2B, n3, junction=False, geom=geom_b, sequence=routes, offsets=offs_b)
    g.add_edge(n2A, n2B, junction=True, routes={"36": [("t1", 1)], "32": [("t2", 1)]})

    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=13.82, min_radius=120.0, max_angle=math.radians(20.0))
    trimmed_a = slice_edge_geom(geom_a, 0.0, 900.0)
    trimmed_b = slice_edge_geom(geom_b, 900.0, 0.0)
    node_points = {n2A: {}, n2B: {}}
    node_dirs = {}
    _, node_dirs[n2A] = getDirection(trimmed_a, False)
    _, node_dirs[n2B] = getDirection(trimmed_b, True)
    for r in routes:
        node_points[n2A][r] = oriented_offset_curve(trimmed_a, offs_a[r]).coords[-1]
        node_points[n2B][r] = oriented_offset_curve(trimmed_b, offs_b[r]).coords[0]

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    assert len(curves) == 2
    for info in curves.values():
        assert not info["used_fallback"]
        chord = float(np.linalg.norm(info["ptB"] - info["ptA"]))
        assert info["ls"].length / chord <= 1.45


def test_resolve_branch_crossings_bramalea_end_to_end_clearance():
    """End-to-end trim+collapse + curve synthesis keeps outer corner concentric and branches well-spaced."""
    e_stem = (1, 2, 0)
    e_stub = (2, 3, 0)
    e_main = (3, 4, 0)
    e_branch = (2, 5, 0)

    n1, n2_s = (1, e_stem), (2, e_stem)
    n2_st, n3_st = (2, e_stub), (3, e_stub)
    n3_m, n4 = (3, e_main), (4, e_main)
    n2_br, n5 = (2, e_branch), (5, e_branch)

    routes_shared = ["27", "48", "30", "47", "56", "41", "36", "32"]
    routes_main = ["32", "36", "41", "56", "47", "KI", "30", "48", "27"]
    step = 55.28
    offs_stem = {r: -3.5 * step + i * step for i, r in enumerate(routes_shared)}
    offs_main = {
        "32": -241.9, "36": -186.6, "41": -131.3, "56": -76.0, "47": -20.7,
        "KI": 55.3, "30": 131.3, "48": 186.6, "27": 241.9,
    }

    theta = math.radians(52.0)
    theta_br = math.radians(15.0)
    p2 = (1400.0, 0.0)
    p3 = (p2[0] + 60.0 * math.cos(theta * 0.5), 60.0 * math.sin(theta * 0.5))
    p4 = (p3[0] + 1500.0 * math.cos(theta), p3[1] + 1500.0 * math.sin(theta))
    p5 = (p2[0] + 1500.0 * math.cos(theta_br), p2[1] + 1500.0 * math.sin(theta_br))

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2_s, order=[n2_br, n2_st], trim=0.0)
    g.add_node(n2_st, order=[n2_s, n2_br], trim=0.0)
    g.add_node(n2_br, order=[n2_st, n2_s], trim=0.0)
    g.add_node(n3_st, order=[n3_m], trim=0.0)
    g.add_node(n3_m, order=[n3_st], trim=0.0)
    g.add_node(n4, order=[], trim=0.0)
    g.add_node(n5, order=[], trim=0.0)

    g.add_edge(n1, n2_s, junction=False, geom=LineString([(0.0, 0.0), p2]), sequence=routes_shared, offsets=offs_stem, routes={r: [("t", 1)] for r in routes_shared})
    g.add_edge(n2_st, n3_st, junction=False, geom=LineString([p2, p3]), sequence=routes_shared, offsets=offs_stem, routes={r: [("t", 1)] for r in routes_shared})
    g.add_edge(n3_m, n4, junction=False, geom=LineString([p3, p4]), sequence=routes_main, offsets=offs_main, routes={r: [("t", 1)] for r in routes_main})
    g.add_edge(n2_br, n5, junction=False, geom=LineString([p2, p5]), sequence=["27"], offsets={"27": 0.0}, routes={"27": [("t_br", 1)]})

    g.add_edge(n2_s, n2_st, junction=True, routes={r: [("t", 1)] for r in routes_shared})
    g.add_edge(n3_st, n3_m, junction=True, routes={r: [("t", 1)] for r in routes_shared})
    g.add_edge(n2_s, n2_br, junction=True, routes={"27": [("t_br", 1)]})
    g.add_edge(n2_st, n2_br, junction=True, routes={})

    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=13.82, min_radius=120.0, max_angle=math.radians(20.0))
    trim_and_collapse_edges(g, cfg)

    node_points, node_dirs, seg_geoms = {}, {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"].simplify(cfg.total_thickness / 2.0)
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]
            seg_geoms[(u, r)] = off_ls
            seg_geoms[(v, r)] = off_ls

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    resolve_branch_crossings(g, curves, seg_geoms, cfg)

    main_curves = {k[1]: info for k, info in curves.items() if len(routes_shared) == info["n_routes"]}
    assert set(main_curves) == set(routes_shared)
    for r, info in main_curves.items():
        assert not info["used_fallback"], f"Corner curve {r} unexpectedly fell back to Bezier"

    branch_info = next(info for info in curves.values() if info["n_routes"] == 1)
    assert branch_info["ls"].is_simple
    assert _min_polyline_dot(branch_info["pts"]) >= 0.2
    assert branch_info["ls"].distance(main_curves["48"]["ls"]) >= 35.0


def test_expand_tortuous_bundle_preserves_nominal_radius_for_sibling_fillet():
    """Tortuosity expansion must preserve nominal radius so Pass-1 sibling fillets stay compact."""
    e_s = (1, 2, 0)
    e_n = (1, 3, 0)
    e_e = (1, 4, 0)
    n_s, n_n, n_e = (1, e_s), (1, e_n), (1, e_e)
    g = nx.Graph()
    for n in (n_s, n_n, n_e, (2, e_s), (3, e_n), (4, e_e)):
        g.add_node(n, order=[])
    g.nodes[n_s]["order"] = [n_e, n_n]
    g.nodes[n_n]["order"] = [n_s, n_e]
    g.nodes[n_e]["order"] = [n_n, n_s]

    g.add_edge(n_s, (2, e_s), junction=False, sequence=["10"], offsets={"10": 0.0})
    g.add_edge(n_n, (3, e_n), junction=False, sequence=["10"], offsets={"10": 0.0})
    g.add_edge(n_e, (4, e_e), junction=False, sequence=["10"], offsets={"10": 0.0})
    g.add_edge(n_s, n_n, junction=True, routes={"10": [("t1", 1)]})
    g.add_edge(n_n, n_e, junction=True, routes={"10": [("t2", 1)]})

    # NNE (+69.4 deg) and ENE (+11.8 deg) form a 57.6 deg interior angle (122.4 deg turn)
    # with unequal leg setbacks (as from corridor lane offsets), so the N-E curve runs along
    # the straight S-N sibling before turning and triggers Pass-1 sibling filleting.
    d_s = np.array([math.cos(math.radians(-110.6)), math.sin(math.radians(-110.6))])
    d_n = np.array([math.cos(math.radians(69.4)), math.sin(math.radians(69.4))])
    d_e = np.array([math.cos(math.radians(11.8)), math.sin(math.radians(11.8))])

    node_points = {
        n_s: {"10": tuple(100.0 * d_s + np.array([2.0, 0.0]))},
        n_n: {"10": tuple(130.0 * d_n)},
        n_e: {"10": tuple(100.0 * d_e)},
    }
    node_dirs = {n_s: d_s, n_n: d_n, n_e: d_e}
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0, max_angle=math.radians(20.0)
    )

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    turn_key = next(k for k in curves if set(k[0]) == {n_n, n_e})
    assert abs(curves[turn_key]["radius"] - 10.0) < 1e-6

    resolve_branch_crossings(g, curves, {}, cfg)
    # After Pass-1 filleting off the straight S-N sibling, the fillet arc should stay compact (~10m)
    # near the origin rather than inheriting the tortuosity-expanded radius (~55m).
    pts = [np.asarray(p) for p in curves[turn_key]["pts"]]
    arc_mid = pts[len(pts) // 2]
    assert np.linalg.norm(arc_mid) < 25.0


def test_parallel_straight_scurve_bundle_stays_smooth_and_nested():
    """Multi-route straight-through S-curves use concentric trims and stay nested through Pass 3."""
    e_in = (1, 2, 0)
    e_out = (2, 3, 0)
    n1, n2_in = (1, e_in), (2, e_in)
    n2_out, n3 = (2, e_out), (3, e_out)

    routes = ["12", "29", "202"]
    offs_in = {"12": -19.1, "29": -5.2, "202": 13.9}
    offs_out = {"12": -32.9, "29": -19.1, "202": 0.0}

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2_in, order=[n2_out], trim=0.0)
    g.add_node(n2_out, order=[n2_in], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)

    g.add_edge(
        n1, n2_in, junction=False,
        geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
        sequence=routes, offsets=offs_in,
        routes={r: [("t", 1)] for r in routes},
    )
    g.add_edge(
        n2_out, n3, junction=False,
        geom=LineString([(200.0, 0.0), (400.0, 0.0)]),
        sequence=routes, offsets=offs_out,
        routes={r: [("t", 1)] for r in routes},
    )
    g.add_edge(n2_in, n2_out, junction=True, routes={r: [("t", 1)] for r in routes})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    trim_and_collapse_edges(g, cfg)

    node_points, node_dirs, seg_geoms = {}, {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"].simplify(cfg.total_thickness / 2.0)
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]
            seg_geoms[(u, r)] = off_ls
            seg_geoms[(v, r)] = off_ls

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    before_pts = {k: [tuple(p) for p in info["pts"]] for k, info in curves.items()}
    resolve_branch_crossings(g, curves, seg_geoms, cfg)

    # Pass 3 must not individually warp a pure same-junction parallel S-curve bundle.
    for k, info in curves.items():
        assert [tuple(p) for p in info["pts"]] == before_pts[k]
        assert info["ls"].length >= 35.0
    by_r = {info["routeA"]: info["ls"] for info in curves.values()}
    assert by_r["12"].distance(by_r["29"]) >= 11.5
    assert by_r["29"].distance(by_r["202"]) >= 15.5


def test_resolve_branch_crossings_prevents_cusp_on_s_curve():
    """Pass 3 spacing refinement must not introduce a sharp cusp into a straight-through S-curve."""
    e_in = (1, 2, 0)
    e_out = (2, 3, 0)
    e_branch = (2, 4, 0)
    n1, n2_in = (1, e_in), (2, e_in)
    n2_out, n3 = (2, e_out), (3, e_out)
    n2_br, n4 = (2, e_branch), (4, e_branch)

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2_in, order=[n2_br, n2_out], trim=0.0)
    g.add_node(n2_out, order=[n2_in, n2_br], trim=0.0)
    g.add_node(n2_br, order=[n2_out, n2_in], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)
    g.add_node(n4, order=[], trim=0.0)

    # Mirror the 301/201 geometry where 301 continues NW with an S-offset while 201 turns SW.
    g.add_edge(
        n1, n2_in, junction=False,
        geom=LineString([(200.0, -100.0), (54.0, 0.0)]),
        sequence=["201", "301"], offsets={"201": -12.14, "301": 12.14},
        routes={"201": [("t1", 1)], "301": [("t2", 1)]},
    )
    g.add_edge(
        n2_out, n3, junction=False,
        geom=LineString([(0.0, 17.4), (-160.0, 130.0)]),
        sequence=["301"], offsets={"301": 0.0},
        routes={"301": [("t2", 1)]},
    )
    g.add_edge(
        n2_br, n4, junction=False,
        geom=LineString([(4.0, -24.0), (-90.0, -135.0)]),
        sequence=["201"], offsets={"201": 0.0},
        routes={"201": [("t1", 1)]},
    )
    g.add_edge(n2_in, n2_out, junction=True, routes={"301": [("t2", 1)]})
    g.add_edge(n2_in, n2_br, junction=True, routes={"201": [("t1", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    node_points, node_dirs, seg_geoms = {}, {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"]
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]
            seg_geoms[(u, r)] = off_ls
            seg_geoms[(v, r)] = off_ls

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    resolve_branch_crossings(g, curves, seg_geoms, cfg)
    c301 = next(info for info in curves.values() if info["routeA"] == "301")
    assert _min_polyline_dot(c301["pts"]) >= 0.96, (
        f"Expected cusp-free 301 curve (min_dot >= 0.96), got {_min_polyline_dot(c301['pts']):.4f}"
    )


def test_resolve_branch_crossings_preserves_multi_route_bezier_nesting():
    """Pass 3 must not individually warp one lane of a multi-route nested Bezier bundle."""
    e_in = (1, 2, 0)
    e_out = (2, 3, 0)
    e_br = (2, 4, 0)
    n1, n2_in = (1, e_in), (2, e_in)
    n2_out, n3 = (2, e_out), (3, e_out)
    n2_br, n4 = (2, e_br), (4, e_br)

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2_in, order=[n2_out, n2_br], trim=0.0)
    g.add_node(n2_out, order=[n2_br, n2_in], trim=0.0)
    g.add_node(n2_br, order=[n2_in, n2_out], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)
    g.add_node(n4, order=[], trim=0.0)

    # Mirror Conestoga: 3-route bundle (14, 31, 29) makes a tight fallback Bezier turn,
    # while route 7 joins from e_br next to 29 on e_out.
    g.add_edge(
        n1, n2_in, junction=False,
        geom=LineString([(20.0, 120.0), (0.0, 0.0)]),
        sequence=["14", "31", "29"], offsets={"14": -13.87, "31": 0.0, "29": 13.87},
        routes={r: [("t", 1)] for r in ("14", "31", "29")},
    )
    g.add_edge(
        n2_out, n3, junction=False,
        geom=LineString([(-60.0, -25.0), (-120.0, 50.0)]),
        sequence=["14", "31", "29", "7"],
        offsets={"14": -27.74, "31": -13.87, "29": 0.0, "7": 19.07},
        routes={r: [("t", 1)] for r in ("14", "31", "29", "7")},
    )
    g.add_edge(
        n2_br, n4, junction=False,
        geom=LineString([(-25.0, -120.0), (-25.0, -250.0)]),
        sequence=["7"], offsets={"7": 0.0},
        routes={"7": [("t", 1)]},
    )
    g.add_edge(n2_in, n2_out, junction=True, routes={r: [("t", 1)] for r in ("14", "31", "29")})
    g.add_edge(n2_br, n2_out, junction=True, routes={"7": [("t", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    node_points, node_dirs, seg_geoms = {}, {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"]
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]
            seg_geoms[(u, r)] = off_ls
            seg_geoms[(v, r)] = off_ls

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    before_29 = [tuple(p) for p in next(v["pts"] for v in curves.values() if v["routeA"] == "29")]
    resolve_branch_crossings(g, curves, seg_geoms, cfg)
    after_29 = [tuple(p) for p in next(v["pts"] for v in curves.values() if v["routeA"] == "29")]
    assert after_29 == before_29


def test_resolve_pinched_corners_clears_deep_opposite_turn_double_crossing():
    """Opposite turns across wide outer offsets can widen beyond 60m extra_radius to clear a double-crossing."""
    e_s = (1, 2, 0)
    e_w = (2, 3, 0)
    e_e = (2, 4, 0)
    e_n = (2, 5, 0)
    n_s, n_w, n_e, n_n = (2, e_s), (2, e_w), (2, e_e), (2, e_n)

    g = nx.Graph()
    g.add_node((1, e_s), order=[], trim=0.0)
    g.add_node((3, e_w), order=[], trim=0.0)
    g.add_node((4, e_e), order=[], trim=0.0)
    g.add_node((5, e_n), order=[], trim=0.0)
    g.add_node(n_s, order=[n_e, n_n, n_w], trim=0.0)
    g.add_node(n_e, order=[n_n, n_w, n_s], trim=0.0)
    g.add_node(n_n, order=[n_w, n_s, n_e], trim=0.0)
    g.add_node(n_w, order=[n_s, n_e, n_n], trim=0.0)

    # Mirror node 19601: 65 turns S->W on the outer (NE) side of S/W bundles, while another
    # branch of 65 turns E->N to the outer (W) side of the N bundle.
    g.add_edge(
        (1, e_s), n_s, junction=False,
        geom=LineString([(0.0, -300.0), (0.0, 0.0)]),
        sequence=["65", "60", "53", "58"],
        offsets={"65": -20.8, "60": -6.9, "53": 6.9, "58": 20.8},
        routes={r: [("t", 1)] for r in ("65", "60", "53", "58")},
    )
    g.add_edge(
        n_w, (3, e_w), junction=False,
        geom=LineString([(0.0, 0.0), (-300.0, 0.0)]),
        sequence=["65", "60", "203"],
        offsets={"65": -19.1, "60": -5.2, "203": 13.9},
        routes={r: [("t", 1)] for r in ("65", "60", "203")},
    )
    g.add_edge(
        n_e, (4, e_e), junction=False,
        geom=LineString([(0.0, 0.0), (300.0, 0.0)]),
        sequence=["65"],
        offsets={"65": 0.0},
        routes={"65": [("t", 1)]},
    )
    g.add_edge(
        n_n, (5, e_n), junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 300.0)]),
        sequence=["203", "53", "58", "65"],
        offsets={"203": -20.8, "53": -1.7, "58": 12.1, "65": 26.0},
        routes={r: [("t", 1)] for r in ("203", "53", "58", "65")},
    )
    g.add_edge(n_s, n_w, junction=True, routes={"65": [("t1", 1)], "60": [("t2", 1)]})
    g.add_edge(n_e, n_n, junction=True, routes={"65": [("t3", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    trim_and_collapse_edges(g, cfg)

    node_points, node_dirs = {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"].simplify(cfg.total_thickness / 2.0)
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    c65 = [info["ls"] for info in curves.values() if info["routeA"] == "65"]
    assert len(c65) == 2
    assert not c65[0].crosses(c65[1]), "Route 65 curves should not double-cross"
    assert c65[0].distance(c65[1]) >= 12.0, f"Expected >= 12m spacing, got {c65[0].distance(c65[1]):.2f}m"


def test_resolve_pinched_corners_widens_opposite_approach_turns_on_shared_arm():
    """Opposite-approach turns (W->N and E->N) passing anti-parallel too closely widen the smaller bundle."""
    e_w = (1, 2, 0)
    e_e = (2, 3, 0)
    e_n = (2, 4, 0)
    n_w, n_e, n_n = (2, e_w), (2, e_e), (2, e_n)

    g = nx.Graph()
    g.add_node((1, e_w), order=[], trim=0.0)
    g.add_node((3, e_e), order=[], trim=0.0)
    g.add_node((4, e_n), order=[], trim=0.0)
    g.add_node(n_w, order=[n_e, n_n], trim=0.0)
    g.add_node(n_e, order=[n_n, n_w], trim=0.0)
    g.add_node(n_n, order=[n_w, n_e], trim=0.0)

    # Mirror node 20808: 50 from west turns onto east side of N arm, while 203 from east
    # turns onto west side of N arm, passing anti-parallel 6.9m apart before widening.
    g.add_edge(
        (1, e_w), n_w, junction=False,
        geom=LineString([(-300.0, 0.0), (0.0, 0.0)]),
        sequence=["50"], offsets={"50": 0.0},
        routes={"50": [("t1", 1)]},
    )
    g.add_edge(
        n_e, (3, e_e), junction=False,
        geom=LineString([(0.0, 0.0), (300.0, 0.0)]),
        sequence=["60", "203"], offsets={"60": 12.14, "203": -6.93},
        routes={"60": [("t2", 1)], "203": [("t3", 1)]},
    )
    g.add_edge(
        n_n, (4, e_n), junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 300.0)]),
        sequence=["60", "50", "203"], offsets={"60": -38.1, "50": -24.3, "203": 32.9},
        routes={"60": [("t2", 1)], "50": [("t1", 1)], "203": [("t3", 1)]},
    )
    g.add_edge(n_w, n_n, junction=True, routes={"50": [("t1", 1)]})
    g.add_edge(n_e, n_n, junction=True, routes={"60": [("t2", 1)], "203": [("t3", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    trim_and_collapse_edges(g, cfg)
    assert g.edges[n_w, n_n].get("extra_radius", 0.0) > 15.0
    # The opposite corner (203) would move *toward* 50 if widened, so it must stay untouched.
    assert g.edges[n_e, n_n].get("extra_radius", 0.0) == 0.0


def test_resolve_pinched_corners_ignores_same_route_y_merge_on_shared_arm():
    """Opposite-approach turns of the same route merging onto one lane share an endpoint and must not inflate radius."""
    e_s = (1, 2, 0)
    e_n = (2, 3, 0)
    e_e = (2, 4, 0)
    n_s, n_n, n_e = (2, e_s), (2, e_n), (2, e_e)

    g = nx.Graph()
    g.add_node((1, e_s), order=[], trim=0.0)
    g.add_node((3, e_n), order=[], trim=0.0)
    g.add_node((4, e_e), order=[], trim=0.0)
    g.add_node(n_s, order=[n_e, n_n], trim=0.0)
    g.add_node(n_n, order=[n_s, n_e], trim=0.0)
    g.add_node(n_e, order=[n_n, n_s], trim=0.0)

    # Route 10 turns onto the east arm from both the south (with a multi-route bundle)
    # and the north (alone). Because both turns terminate at route 10's shared lane on the
    # east arm, their distance is identically 0 and neither corner should be widened.
    g.add_edge(
        (1, e_s), n_s, junction=False,
        geom=LineString([(0.0, -300.0), (0.0, 0.0)]),
        sequence=["10", "16"], offsets={"10": -6.93, "16": 6.93},
        routes={"10": [("t1", 1)], "16": [("t2", 1)]},
    )
    g.add_edge(
        n_n, (3, e_n), junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 300.0)]),
        sequence=["16", "10"], offsets={"16": -6.93, "10": 6.93},
        routes={"16": [("t2", 1)], "10": [("t1", 1)]},
    )
    g.add_edge(
        n_e, (4, e_e), junction=False,
        geom=LineString([(0.0, 0.0), (300.0, 0.0)]),
        sequence=["10", "16"], offsets={"10": -6.93, "16": 6.93},
        routes={"10": [("t1", 1)], "16": [("t2", 1)]},
    )
    g.add_edge(n_s, n_n, junction=True, routes={"10": [("t1", 1)], "16": [("t2", 1)]})
    g.add_edge(n_s, n_e, junction=True, routes={"10": [("t1", 1)], "16": [("t2", 1)]})
    g.add_edge(n_n, n_e, junction=True, routes={"10": [("t1", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    trim_and_collapse_edges(g, cfg)
    assert g.edges[n_n, n_e].get("extra_radius", 0.0) == 0.0
    assert g.edges[n_s, n_e].get("extra_radius", 0.0) == 0.0


def test_full_pipeline_asymmetric_y_branch_keeps_matching_turn_radii():
    """Full trim + scene build on a node-871-like T-junction keeps both Route 10 Y-turns at nominal radius."""
    from ..audit import _estimate_arc_radius
    from ..scene import build_scene
    from ..util import utm_projector_for_lon

    e_s = (2, 1, 0)
    e_n = (2, 3, 0)
    e_e = (2, 4, 0)
    n_s, n_n, n_e = (2, e_s), (2, e_n), (2, e_e)

    # 8-route corridor matching node 871 (201, 10, 16, 76, 36, 57, 61, 203):
    # S->N and S->E carry all 8 routes; N->E carries only Route 10.
    routes = ["201", "10", "16", "76", "36", "57", "61", "203"]
    step = 13.87
    offsets_fwd = {r: (i - 3.5) * step for i, r in enumerate(routes)}
    offsets_rev = {r: -offsets_fwd[r] for r in routes}
    route_trips = {r: [(f"t_{r}", 1)] for r in routes}

    # Angles mirroring node 871: S->N ~180 deg, S->E ~121 deg, N->E ~58 deg.
    cx, cy = 547700.0, 4804200.0
    dx_sn, dy_sn = math.sin(math.radians(20.0)), math.cos(math.radians(20.0))
    dx_e, dy_e = math.cos(math.radians(12.0)), math.sin(math.radians(12.0))

    g = nx.Graph()
    g.add_node((1, e_s), order=[], trim=0.0)
    g.add_node((3, e_n), order=[], trim=0.0)
    g.add_node((4, e_e), order=[], trim=0.0)
    g.add_node(n_s, order=[n_e, n_n], trim=0.0)
    g.add_node(n_n, order=[n_s, n_e], trim=0.0)
    g.add_node(n_e, order=[n_n, n_s], trim=0.0)

    g.add_edge(
        n_s, (1, e_s), junction=False,
        geom=LineString([(cx, cy), (cx - 300.0 * dx_sn, cy - 300.0 * dy_sn)]),
        sequence=list(routes), offsets=dict(offsets_fwd), routes=dict(route_trips),
    )
    g.add_edge(
        n_n, (3, e_n), junction=False,
        geom=LineString([(cx, cy), (cx + 300.0 * dx_sn, cy + 300.0 * dy_sn)]),
        sequence=list(reversed(routes)), offsets=dict(offsets_rev), routes=dict(route_trips),
    )
    g.add_edge(
        n_e, (4, e_e), junction=False,
        geom=LineString([(cx, cy), (cx + 300.0 * dx_e, cy + 300.0 * dy_e)]),
        sequence=list(routes), offsets=dict(offsets_fwd), routes=dict(route_trips),
    )
    g.add_edge(n_s, n_n, junction=True, routes=dict(route_trips))
    g.add_edge(n_s, n_e, junction=True, routes=dict(route_trips))
    g.add_edge(n_n, n_e, junction=True, routes={"10": [("t_10", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    trim_and_collapse_edges(g, cfg)
    assert g.edges[n_n, n_e].get("extra_radius", 0.0) == 0.0
    assert g.edges[n_s, n_e].get("extra_radius", 0.0) == 0.0

    scene = build_scene(g, cfg, utm_projector_for_lon(-80.41))
    rt10_turns = [
        jc for jc in scene.junctions if jc.route == "10" and jc.angles != "bezier"
    ]
    assert len(rt10_turns) == 2
    radii = [_estimate_arc_radius(list(jc.geometry.coords)) for jc in rt10_turns]
    assert all(r is not None for r in radii)
    for r in radii:
        assert 8.5 <= r <= 12.5, f"Expected nominal ~10m turn radius, got {r:.2f}m"
    assert max(radii) / min(radii) <= 1.25


def test_shares_route_endpoint_and_index_junction_curves():
    """shares_route_endpoint identifies shared (node, route) lane endpoints including interlines."""
    from ..junctions import index_junction_curves, shares_route_endpoint

    n_s, n_n, n_e = (2, (2, 1, 0)), (2, (2, 3, 0)), (2, (2, 4, 0))
    c_se_10 = {"A": n_s, "B": n_e, "routeA": "10", "routeB": "10"}
    c_ne_10 = {"A": n_n, "B": n_e, "routeA": "10", "routeB": "10"}
    c_se_16 = {"A": n_s, "B": n_e, "routeA": "16", "routeB": "16"}
    c_il = {"A": n_n, "B": n_e, "routeA": "7", "routeB": "10"}

    assert shares_route_endpoint(c_se_10, c_ne_10) is True
    assert shares_route_endpoint(c_se_10, c_il) is True
    assert shares_route_endpoint(c_se_10, c_se_16) is False
    assert shares_route_endpoint(c_ne_10, c_se_16) is False

    curves = {
        ((n_s, n_e), "10"): c_se_10,
        ((n_n, n_e), "10"): c_ne_10,
        ((n_s, n_e), "16"): c_se_16,
    }
    by_node_route, by_node, by_junc = index_junction_curves(curves)
    assert len(by_node_route[(n_e, "10")]) == 2
    assert len(by_node[n_e]) == 3
    assert len(by_junc[(n_s, n_e)]) == 2
    assert len(by_junc[(n_n, n_e)]) == 1


def test_round_corridor_corners_fillets_bundle_concentrically():
    """Sharp interior corridor bends are filleted so outer, centre, and inner offset routes all curve smoothly."""
    from ..junctions import round_corridor_corners

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0, max_angle=math.radians(20.0)
    )
    # 55-degree left bend on a 3-route corridor (offsets -19.07, 0.0, +19.07).
    bend = LineString([(0.0, 0.0), (200.0, 0.0), (200.0 + 150.0 * math.cos(math.radians(55.0)), 150.0 * math.sin(math.radians(55.0)))])
    offsets = (-19.07, 0.0, 19.07)
    rounded = round_corridor_corners(bend, offsets, cfg)

    # Endpoints and endpoint tangents must be preserved.
    assert np.allclose(rounded.coords[0], bend.coords[0])
    assert np.allclose(rounded.coords[-1], bend.coords[-1])
    _, d0_raw = getDirection(bend, True)
    _, d0_rnd = getDirection(rounded, True)
    _, d1_raw = getDirection(bend, False)
    _, d1_rnd = getDirection(rounded, False)
    assert np.allclose(d0_rnd, d0_raw, atol=1e-6)
    assert np.allclose(d1_rnd, d1_raw, atol=1e-6)

    # Every offset route (outer, centre, inner) must have smooth turns (no hard 55-deg corner).
    for off in offsets:
        og = oriented_offset_curve(rounded, off)
        assert og.is_simple
        assert _min_polyline_dot(list(og.coords)) >= math.cos(math.radians(10.0)), (
            f"Hard corner remaining on offset {off}: min_dot={_min_polyline_dot(list(og.coords)):.4f}"
        )


def test_resolve_branch_crossings_preserves_s_bend_curvature_radius():
    """Pass 3 must not crush an S-bend Bezier's curvature radius with asymmetric handles to gain minor spacing."""
    from ..junctions import _min_polyline_radius

    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    e_c = (2, 4, 0)
    n_a, n_b, n_c = (2, e_a), (2, e_b), (2, e_c)

    g = nx.Graph()
    g.add_node((1, e_a), order=[], trim=0.0)
    g.add_node((3, e_b), order=[], trim=0.0)
    g.add_node((4, e_c), order=[], trim=0.0)
    g.add_node(n_a, order=[n_b, n_c], trim=0.0)
    g.add_node(n_b, order=[n_c, n_a], trim=0.0)
    g.add_node(n_c, order=[n_a, n_b], trim=0.0)

    # Mirror node 7522 / 5628: route 203 enters solo on e_a and shifts laterally onto shared e_b,
    # while route 62 joins e_b from side branch e_c.
    g.add_edge(
        (1, e_a), n_a, junction=False,
        geom=LineString([(-200.0, 0.0), (-9.0, 0.0)]),
        sequence=["203"], offsets={"203": 0.0},
        routes={"203": [("t1", 1)]},
    )
    g.add_edge(
        n_b, (3, e_b), junction=False,
        geom=LineString([(8.0, 0.0), (200.0, 0.0)]),
        sequence=["62", "203"], offsets={"62": 12.14, "203": -6.93},
        routes={"62": [("t2", 1)], "203": [("t1", 1)]},
    )
    g.add_edge(
        n_c, (4, e_c), junction=False,
        geom=LineString([(0.0, 20.0), (0.0, 200.0)]),
        sequence=["62"], offsets={"62": 0.0},
        routes={"62": [("t2", 1)]},
    )
    g.add_edge(n_a, n_b, junction=True, routes={"203": [("t1", 1)]})
    g.add_edge(n_c, n_b, junction=True, routes={"62": [("t2", 1)]})

    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.467,
        min_radius=10.0,
        max_angle=math.radians(20.0),
        route_widths={"203": 6.0, "62": 3.0},
    )
    node_points, node_dirs, seg_geoms = {}, {}, {}
    for u, v, data in g.edges(data=True):
        if data["junction"]:
            continue
        geom = data["geom"]
        node_points[u], node_points[v] = {}, {}
        _, node_dirs[u] = getDirection(geom, True)
        _, node_dirs[v] = getDirection(geom, False)
        for r in data["sequence"]:
            off_ls = oriented_offset_curve(geom, data["offsets"][r])
            node_points[u][r] = off_ls.coords[0]
            node_points[v][r] = off_ls.coords[-1]
            seg_geoms[(u, r)] = off_ls
            seg_geoms[(v, r)] = off_ls

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    resolve_branch_crossings(g, curves, seg_geoms, cfg)
    c203 = next(info for info in curves.values() if info["routeA"] == "203")
    assert _min_polyline_dot(c203["pts"]) >= 0.975, (
        f"Expected smooth S-bend for 203, got min_dot={_min_polyline_dot(c203['pts']):.4f}"
    )
    assert _min_polyline_radius(c203["pts"]) >= 7.0, (
        f"Expected cusp-free curvature radius >= 7m for 203, got {_min_polyline_radius(c203['pts']):.2f}m"
    )


def test_junction_curve_construction_scales_proportionally_with_pixel_size():
    """Doubling pixel_size and coordinates doubles fallback Bezier and corridor fillet geometry."""
    import pytest

    from ..junctions import round_corridor_corners

    def _fallback_curve(scale: float) -> list[tuple[float, float]]:
        px = 3.47 * scale
        cfg = LayoutConfig(
            thickness=3.0,
            spacing=1.0,
            pixel_size=px,
            min_radius=0.5 * px,  # below 0.35 * S so fallback handle floor governs
            max_angle=math.radians(20.0),
        )
        # Use tangents perpendicular to chord (dotA == dotB == 0 in [-0.2, 0.1])
        # so the fallback handle floor max(radius, 0.35 * S) governs both endpoints.
        ptA = np.array([0.0, 0.0])
        ptB = np.array([10.0 * scale, 10.0 * scale])
        inv = 1.0 / math.sqrt(2.0)
        dA = np.array([inv, -inv])   # tA = (-inv, inv)
        dB = np.array([inv, -inv])   # tB = (inv, -inv)
        pts, fb = build_junction_points(
            ptA,
            dA,
            ptB,
            dB,
            cfg.min_radius,
            True,
            math.pi / 2.0,
            cfg.max_angle,
            slot_width=cfg.total_thickness,
        )
        assert fb is True
        return [(float(p[0]), float(p[1])) for p in pts]

    pts_1x = _fallback_curve(1.0)
    pts_2x = _fallback_curve(2.0)
    assert len(pts_1x) == len(pts_2x)
    for (x1, y1), (x2, y2) in zip(pts_1x, pts_2x):
        assert x2 == pytest.approx(2.0 * x1, abs=1e-6)
        assert y2 == pytest.approx(2.0 * y1, abs=1e-6)

    def _short_fillet(scale: float) -> list[tuple[float, float]]:
        px = 3.47 * scale
        cfg = LayoutConfig(
            thickness=3.0,
            spacing=1.0,
            pixel_size=px,
            min_radius=2.9 * px,
            max_angle=math.radians(20.0),
        )
        # Segment length 2.0*scale makes endpoint_margin (0.08*S ~= 1.11*scale) govern the setback
        # while still exceeding min_setback (0.04*S ~= 0.555*scale) so an arc is emitted.
        geom = LineString([(0.0, 0.0), (2.0 * scale, 0.0), (2.0 * scale, 2.0 * scale)])
        return list(round_corridor_corners(geom, (0.0,), cfg).coords)

    f1 = _short_fillet(1.0)
    f2 = _short_fillet(2.0)
    assert len(f1) > 3
    assert len(f1) == len(f2)
    for (x1, y1), (x2, y2) in zip(f1, f2):
        assert x2 == pytest.approx(2.0 * x1, abs=1e-6)
        assert y2 == pytest.approx(2.0 * y1, abs=1e-6)


def test_is_short_s_curve_bridge_compares_metres_to_spacing_times_pixel_size():
    """max_lat (metres) must compare against config.spacing * config.pixel_size, not bare pixels."""
    from ..trimming import _is_short_s_curve_bridge

    e_l = (1, 2, 0)
    e_b = (2, 3, 0)
    e_r = (3, 4, 0)
    n_l, n_bl, n_br, n_r = (2, e_l), (2, e_b), (3, e_b), (3, e_r)
    g = nx.Graph()
    g.add_node((1, e_l), order=[], trim=0.0)
    g.add_node((4, e_r), order=[], trim=0.0)
    g.add_node(n_l, order=[n_bl], trim=0.0)
    g.add_node(n_bl, order=[n_l], trim=0.0)
    g.add_node(n_br, order=[n_r], trim=0.0)
    g.add_node(n_r, order=[n_br], trim=0.0)

    # Outer arms shifted laterally by 2.0 m (< 1.0 px * 3.47 m/px = 3.47 m, but > 1.0 bare px).
    bridge_geom = LineString([(0.0, 0.0), (3.0, 0.0)])
    g.add_edge(
        (1, e_l), n_l, junction=False,
        geom=LineString([(-100.0, 2.0), (0.0, 2.0)]),
        sequence=["A"], offsets={"A": 0.0}, routes={"A": [("t1", 1)]},
    )
    g.add_edge(
        n_bl, n_br, junction=False,
        geom=bridge_geom,
        sequence=["A"], offsets={"A": 0.0}, routes={"A": [("t1", 1)]},
    )
    g.add_edge(
        n_r, (4, e_r), junction=False,
        geom=LineString([(3.0, -2.0), (103.0, -2.0)]),
        sequence=["A"], offsets={"A": 0.0}, routes={"A": [("t1", 1)]},
    )
    g.add_edge(n_l, n_bl, junction=True, routes={"A": [("t1", 1)]})
    g.add_edge(n_br, n_r, junction=True, routes={"A": [("t1", 1)]})

    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.47,
        min_radius=2.9 * 3.47,
        max_angle=math.radians(20.0),
    )
    assert _is_short_s_curve_bridge(g, n_bl, n_br, g.edges[n_bl, n_br], 0.0, 0.0, cfg) is False


def test_trim_and_collapse_edges_scales_proportionally_with_pixel_size():
    """Doubling pixel_size and corridor geometry doubles trims and keeps simplification scale-invariant."""
    import pytest

    def _run_trim(scale: float):
        px = 3.47 * scale
        cfg = LayoutConfig(
            thickness=3.0,
            spacing=1.0,
            pixel_size=px,
            min_radius=2.9 * px,
            max_angle=math.radians(20.0),
        )
        e_w = (1, 2, 0)
        e_n = (2, 3, 0)
        n_w, n_n = (2, e_w), (2, e_n)
        g = nx.Graph()
        g.add_node((1, e_w), order=[], trim=0.0)
        g.add_node((3, e_n), order=[], trim=0.0)
        g.add_node(n_w, order=[n_n], trim=0.0)
        g.add_node(n_n, order=[n_w], trim=0.0)

        # Include a small interior jog of amplitude 0.8*scale m (< 0.3 * px = 1.041*scale m)
        # so scale-aware slice_edge_geom simplification removes it at both 1x and 2x.
        g.add_edge(
            (1, e_w), n_w, junction=False,
            geom=LineString([
                (-200.0 * scale, 0.0),
                (-100.0 * scale, 0.8 * scale),
                (0.0, 0.0),
            ]),
            sequence=["A"], offsets={"A": 0.0}, routes={"A": [("t1", 1)]},
        )
        g.add_edge(
            n_n, (3, e_n), junction=False,
            geom=LineString([(0.0, 0.0), (0.0, 200.0 * scale)]),
            sequence=["A"], offsets={"A": 0.0}, routes={"A": [("t1", 1)]},
        )
        g.add_edge(n_w, n_n, junction=True, routes={"A": [("t1", 1)]})

        trim_and_collapse_edges(g, cfg)
        return (
            g.nodes[n_w]["trim"],
            g.nodes[n_n]["trim"],
            list(g.edges[(1, e_w), n_w]["geom"].coords),
        )

    trim_w1, trim_n1, coords_1x = _run_trim(1.0)
    trim_w2, trim_n2, coords_2x = _run_trim(2.0)

    assert trim_w2 == pytest.approx(2.0 * trim_w1, abs=1e-6)
    assert trim_n2 == pytest.approx(2.0 * trim_n1, abs=1e-6)
    assert len(coords_1x) == 2
    assert len(coords_2x) == len(coords_1x)
    for (x1, y1), (x2, y2) in zip(coords_1x, coords_2x):
        assert x2 == pytest.approx(2.0 * x1, abs=1e-6)
        assert y2 == pytest.approx(2.0 * y1, abs=1e-6)




def _fork_with_short_branch_stub(bend, far):
    """Return a fork where route A bends at *bend*, a short way past the split from route B."""
    trunk, stub, a_arm, b_arm = (1, 2, 0), (2, 3, 0), (3, 4, 0), (2, 5, 0)
    t2, s2, b2 = (2, trunk), (2, stub), (2, b_arm)
    s3, a3 = (3, stub), (3, a_arm)
    routes_a, routes_b = {"A": [("ta", 1)]}, {"B": [("tb", 1)]}
    slot = 97.08
    g = nx.Graph()
    for node, order in {
        (1, trunk): [], t2: [s2, b2], s2: [b2, t2], b2: [t2, s2],
        s3: [a3], a3: [s3], (4, a_arm): [], (5, b_arm): [],
    }.items():
        g.add_node(node, order=order, trim=0.0)
    g.add_edge(
        (1, trunk), t2, junction=False,
        geom=LineString([(-642.0, 289.0), (-326.0, 175.0), (-84.0, -12.0)]),
        sequence=["A", "B"], offsets={"A": -slot / 2, "B": slot / 2}, width=2 * slot,
        routes={**routes_a, **routes_b},
    )
    for ends, coords, routes in (
        ((s2, s3), [(-84.0, -12.0), bend], routes_a),
        ((a3, (4, a_arm)), [bend, far], routes_a),
        ((b2, (5, b_arm)), [(-84.0, -12.0), (426.0, 174.0), (925.0, 289.0)], routes_b),
    ):
        (name,) = routes
        g.add_edge(
            *ends, junction=False, geom=LineString(coords),
            sequence=[name], offsets={name: 0.0}, width=slot, routes=routes,
        )
    g.add_edge(t2, s2, junction=True, routes=dict(routes_a))
    g.add_edge(t2, b2, junction=True, routes=dict(routes_b))
    g.add_edge(s2, b2, junction=True, routes={})
    g.add_edge(s3, a3, junction=True, routes=dict(routes_a))
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=13.87, min_radius=40.2,
        max_angle=math.radians(20.0), route_widths={"A": 6.0, "B": 6.0},
    )
    return g, cfg


def test_branch_that_bends_before_clearing_its_sibling_does_not_overlap_it():
    """Route 201 turns onto Manitou just after leaving 301; at city zoom it was drawn over 301."""
    from ..scene import build_scene
    from ..util import utm_projector_for_lon

    g, cfg = _fork_with_short_branch_stub(bend=(60.0, -32.0), far=(421.0, -492.0))
    trim_and_collapse_edges(g, cfg)
    scene = build_scene(g, cfg, utm_projector_for_lon(-80.45))
    drawn = {
        route: unary_union(
            [f.geometry for f in (*scene.strokes, *scene.junctions) if f.route == route]
        )
        for route in ("A", "B")
    }
    assert drawn["A"].geom_type in ("LineString", "MultiLineString")
    assert drawn["A"].distance(drawn["B"]) >= 6.0 * cfg.pixel_size


def test_build_junction_curves_scurve_bundle_preserves_parallel_spacing():
    """An 8-route angled S-curve bundle (mirroring issue 94354d) keeps ~1.0x spacing mid-curve."""
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    n1, n_a = (1, e_a), (2, e_a)
    n_b, n3 = (2, e_b), (3, e_b)

    # Mirror the 8-route S-curve: widths [6, 6, 6, 2.5, 3.5, 3.5, 6, 3.5] px at 1.7336 m/px.
    px = 1.73357863311037
    routes = ["201", "10", "16", "76", "36", "57", "61", "203"]
    widths_px = {"201": 6.0, "10": 6.0, "16": 6.0, "76": 2.5, "36": 3.5, "57": 3.5, "61": 6.0, "203": 3.5}
    gap_m = 1.0 * px
    offsets = {}
    pos = 0.0
    for r in routes:
        w = widths_px[r] * px
        offsets[r] = pos + 0.5 * w
        pos += w + gap_m
    center_shift = 0.5 * (offsets[routes[0]] + offsets[routes[-1]])
    offsets = {r: v - center_shift for r, v in offsets.items()}

    ang_a = math.radians(13.36)
    ang_b = math.radians(5.83)
    t_a = np.array([math.cos(ang_a), math.sin(ang_a)])
    t_b = np.array([math.cos(ang_b), math.sin(ang_b)])
    d_a = -t_a
    d_b = t_b
    n_a_vec = np.array([-t_a[1], t_a[0]])
    n_b_vec = np.array([-t_b[1], t_b[0]])
    p_a0 = np.array([0.0, 0.0])
    p_b0 = np.array([83.36, -27.42])

    g = nx.Graph()
    g.add_node(n1, order=[])
    g.add_node(n_a, order=[n_b])
    g.add_node(n_b, order=[n_a])
    g.add_node(n3, order=[])
    g.add_edge(n1, n_a, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_b, n3, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_a, n_b, junction=True, routes={r: [("t", 1)] for r in routes})

    node_points = {
        n_a: {r: tuple(p_a0 + offsets[r] * n_a_vec) for r in routes},
        n_b: {r: tuple(p_b0 + offsets[r] * n_b_vec) for r in routes},
    }
    node_dirs = {n_a: d_a, n_b: d_b}
    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=px,
        min_radius=5.027,
        max_angle=math.radians(20.0),
        route_widths=widths_px,
    )

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    assert len(curves) == len(routes)
    by_r = {info["routeA"]: info for info in curves.values()}
    for r in routes:
        info = by_r[r]
        assert info["ls"].is_simple
        assert np.allclose(info["pts"][0], node_points[n_a][r], atol=1e-6)
        assert np.allclose(info["pts"][-1], node_points[n_b][r], atol=1e-6)
        assert _min_polyline_dot(info["pts"]) >= 0.9

    # Independent cubic Beziers pinch to ~0.74-0.77x; shared bi-arc stays ~1.0x.
    for r1, r2 in zip(routes[:-1], routes[1:]):
        expected = abs(offsets[r2] - offsets[r1])
        actual = by_r[r1]["ls"].distance(by_r[r2]["ls"])
        assert actual >= expected * 0.98, (
            f"Pair {r1}-{r2} pinched to {actual:.2f}m vs {expected:.2f}m expected"
        )


def test_build_junction_curves_scurve_bundle_handles_equal_tangents():
    """Parallel equal-tangent S-curve bundle (mirroring 13/29) preserves ~1.0x spacing."""
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    n1, n_a = (1, e_a), (2, e_a)
    n_b, n3 = (2, e_b), (3, e_b)

    routes = ["13", "29"]
    sep = 7.801
    offsets = {"13": -0.5 * sep, "29": 0.5 * sep}
    d_a = np.array([-1.0, 0.0])
    d_b = np.array([1.0, 0.0])

    g = nx.Graph()
    g.add_node(n1, order=[])
    g.add_node(n_a, order=[n_b])
    g.add_node(n_b, order=[n_a])
    g.add_node(n3, order=[])
    g.add_edge(n1, n_a, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_b, n3, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_a, n_b, junction=True, routes={r: [("t", 1)] for r in routes})

    node_points = {
        n_a: {r: (0.0, offsets[r]) for r in routes},
        n_b: {r: (24.0, 5.89 + offsets[r]) for r in routes},
    }
    node_dirs = {n_a: d_a, n_b: d_b}
    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=1.7336,
        min_radius=5.027,
        max_angle=math.radians(20.0),
    )

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    by_r = {info["routeA"]: info for info in curves.values()}
    actual = by_r["13"]["ls"].distance(by_r["29"]["ls"])
    assert actual >= sep * 0.99, f"Expected ~{sep:.2f}m spacing, got {actual:.2f}m"
    for r in routes:
        assert by_r[r]["ls"].is_simple
        assert np.allclose(by_r[r]["pts"][0], node_points[n_a][r], atol=1e-6)
        assert np.allclose(by_r[r]["pts"][-1], node_points[n_b][r], atol=1e-6)


def test_build_junction_curves_scurve_bundle_falls_back_when_inner_radius_too_tight():
    """Tight multi-route S-curves whose bi-arc inner radius collapses fall back cleanly without inversions."""
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    n1, n_a = (1, e_a), (2, e_a)
    n_b, n3 = (2, e_b), (3, e_b)

    routes = ["A", "B", "C", "D"]
    sep = 8.0
    offsets = {r: -1.5 * sep + i * sep for i, r in enumerate(routes)}
    d_a = np.array([-1.0, 0.0])
    d_b = np.array([1.0, 0.0])

    g = nx.Graph()
    g.add_node(n1, order=[])
    g.add_node(n_a, order=[n_b])
    g.add_node(n_b, order=[n_a])
    g.add_node(n3, order=[])
    g.add_edge(n1, n_a, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_b, n3, junction=False, sequence=routes, offsets=offsets)
    g.add_edge(n_a, n_b, junction=True, routes={r: [("t", 1)] for r in routes})

    # Very short horizontal run with lateral shift: equal-R bi-arc R = (10^2 + 10^2)/(4*10) = 5m < half-width (12m).
    node_points = {
        n_a: {r: (0.0, offsets[r]) for r in routes},
        n_b: {r: (10.0, 10.0 + offsets[r]) for r in routes},
    }
    node_dirs = {n_a: d_a, n_b: d_b}
    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=1.7336,
        min_radius=5.0,
        max_angle=math.radians(20.0),
    )

    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    assert len(curves) == len(routes)
    for info in curves.values():
        assert info["ls"].is_simple
        assert _min_polyline_dot(info["pts"]) >= 0.0


def test_branch_stub_that_clears_its_sibling_is_kept():
    g, cfg = _fork_with_short_branch_stub(bend=(20.0, -200.0), far=(421.0, -492.0))
    trim_and_collapse_edges(g, cfg)
    assert any(node[0] == 3 for node in g.nodes)


def test_straight_level_split_sets_back_thinner_side_as_clean_slope():
    """Straight degree-2 width step keeps the thicker side at the joint and slopes the thinner side."""
    from ..audit import audit_geojson_data
    from ..corridors import find_offsets
    from ..scene import build_scene
    from ..util import utm_projector_for_lon

    e_thick = (1, 2, 0)
    e_thin = (2, 3, 0)
    fe_thick = ((1, e_thick), (2, e_thick))
    fe_thin = ((2, e_thin), (3, e_thin))
    n_thick = (2, e_thick)
    n_thin = (2, e_thin)

    g = nx.Graph()
    g.add_edge(
        *fe_thick,
        junction=False,
        geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
        routes={"51": [("t1", 1)], "other": [("t2", 1)]},
        sequence=["51", "other"],
    )
    g.add_edge(
        *fe_thin,
        junction=False,
        geom=LineString([(200.0, 0.0), (400.0, 0.0)]),
        routes={"51": [("t1", 1)], "other": [("t2", 1)]},
        sequence=["51", "other"],
    )
    g.add_edge(n_thick, n_thin, junction=True, routes={"51": [("t1", 1)], "other": [("t2", 1)]})
    for n in (*fe_thick, *fe_thin):
        g.nodes[n]["order"] = []
        g.nodes[n]["trim"] = 0.0
    g.nodes[n_thick]["order"] = [n_thin]
    g.nodes[n_thin]["order"] = [n_thick]
    g.nodes[n_thick]["level_split"] = True
    g.nodes[n_thin]["level_split"] = True

    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=2.0,
        min_radius=5.8,
        route_widths={"51": 6.0, "other": 3.5},
        route_colors={"51": "c8102e", "other": "00857c"},
        corridor_route_widths={
            (e_thick, "51"): 6.0,
            (e_thin, "51"): 3.5,
            (e_thick, "other"): 3.5,
            (e_thin, "other"): 3.5,
        },
    )
    for fe in (fe_thick, fe_thin):
        g.edges[fe]["width"] = sum(
            cfg.corridor_route_total_thickness(fe, r) for r in g.edges[fe]["sequence"]
        )
    find_offsets(g, cfg)

    trim_thick = calc_edge_trim(g, n_thick, g.edges[fe_thick], cfg)
    trim_thin = calc_edge_trim(g, n_thin, g.edges[fe_thin], cfg)
    expected_slope = max(
        STRAIGHT_WIDTH_STEP_SLOPE_SLOTS * cfg.standard_slot,
        STRAIGHT_WIDTH_STEP_SLOPE_RATIO * 1.25 * cfg.pixel_size,
    )
    assert trim_thick == 0.0
    assert trim_thin == pytest.approx(expected_slope)

    trim_and_collapse_edges(g, cfg)
    scene = build_scene(g, cfg, utm_projector_for_lon(-80.5, 43.45))
    audit = audit_geojson_data(scene.to_geojson(), pixel_size=cfg.pixel_size)
    assert audit["counts"]["sharp_bend"] == 0
    assert audit["counts"]["endpoint_reversal"] == 0
    assert audit["counts"]["zero_chord_loop"] == 0
    assert audit["counts"]["self_intersect"] == 0
    # Route 51 keeps one colour across both stretches while changing width from 6.0 to 3.5.
    r51_strokes = [s for s in scene.strokes if s.route == "51"]
    assert {s.stroke_width for s in r51_strokes} == {6.0, 3.5}
    assert {s.stroke_color for s in r51_strokes} == {"#c8102e"}
    # Neighbouring route stays 3.5 px and slopes smoothly across the setback.
    other_juncs = [j for j in scene.junctions if j.route == "other"]
    assert len(other_juncs) == 1
    assert other_juncs[0].geometry.length >= expected_slope


def test_straight_level_split_equal_width_swap_shares_slope():
    """When two routes swap widths so total Corridor width is equal, both sides share the slope."""
    from ..corridors import find_offsets

    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    fe_a = ((1, e_a), (2, e_a))
    fe_b = ((2, e_b), (3, e_b))
    n_a, n_b = (2, e_a), (2, e_b)

    g = nx.Graph()
    for fe in (fe_a, fe_b):
        coords = [(0.0, 0.0), (200.0, 0.0)] if fe == fe_a else [(200.0, 0.0), (400.0, 0.0)]
        g.add_edge(
            *fe,
            junction=False,
            geom=LineString(coords),
            routes={"A": [("t1", 1)], "B": [("t2", 1)]},
            sequence=["A", "B"],
        )
    g.add_edge(n_a, n_b, junction=True, routes={"A": [("t1", 1)], "B": [("t2", 1)]})
    for n in (*fe_a, *fe_b):
        g.nodes[n]["order"] = []
        g.nodes[n]["trim"] = 0.0
    g.nodes[n_a]["order"] = [n_b]
    g.nodes[n_b]["order"] = [n_a]
    g.nodes[n_a]["level_split"] = True
    g.nodes[n_b]["level_split"] = True

    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=2.0,
        min_radius=5.8,
        corridor_route_widths={
            (e_a, "A"): 6.0,
            (e_a, "B"): 3.5,
            (e_b, "A"): 3.5,
            (e_b, "B"): 6.0,
        },
    )
    for fe in (fe_a, fe_b):
        g.edges[fe]["width"] = sum(
            cfg.corridor_route_total_thickness(fe, r) for r in g.edges[fe]["sequence"]
        )
    find_offsets(g, cfg, optimize_centreline=False)

    trim_a = calc_edge_trim(g, n_a, g.edges[fe_a], cfg)
    trim_b = calc_edge_trim(g, n_b, g.edges[fe_b], cfg)
    expected_half = 0.5 * STRAIGHT_WIDTH_STEP_SLOPE_SLOTS * cfg.standard_slot
    assert trim_a == pytest.approx(expected_half)
    assert trim_b == pytest.approx(expected_half)


def test_build_junction_points_flattens_sub_pixel_bend_to_chord():
    """Shallow, short bends whose curve deviates negligibly from the chord collapse to 2 points.

    Prevents tippecanoe integer-grid quantization from turning sub-grid-unit Bezier samples
    into 90-degree staircases that render as tiny box-like artifacts along straight corridors.
    """
    from ..junctions import build_junction_points

    ang_a = math.radians(63.9)
    ang_b = math.radians(65.3)
    d_a = np.array([-math.cos(ang_a), -math.sin(ang_a)])
    d_b = np.array([math.cos(ang_b), math.sin(ang_b)])
    chord_len = 0.9
    ang_mid = 0.5 * (ang_a + ang_b)
    pt_a = np.array([0.0, 0.0])
    pt_b = np.array([chord_len * math.cos(ang_mid), chord_len * math.sin(ang_mid)])
    slot_width = 7.8

    pts, used_fallback = build_junction_points(
        pt_a,
        d_a,
        pt_b,
        d_b,
        radius=5.0,
        right=False,
        angle=math.pi - (ang_b - ang_a),
        max_angle=math.radians(20.0),
        slot_width=slot_width,
    )
    assert pts is not None
    assert len(pts) == 2
    assert np.allclose(pts[0], pt_a)
    assert np.allclose(pts[1], pt_b)
    assert used_fallback is True


def test_build_junction_points_preserves_visible_bezier_bend():
    """Bends with visible lateral deviation keep their multi-point Bezier curve."""
    from ..junctions import build_junction_points

    d_a = np.array([0.0, -1.0])
    d_b = np.array([0.0, 1.0])
    pt_a = np.array([0.0, 0.0])
    pt_b = np.array([10.0, 20.0])
    slot_width = 7.8

    pts, used_fallback = build_junction_points(
        pt_a,
        d_a,
        pt_b,
        d_b,
        radius=5.0,
        right=True,
        angle=math.pi,
        max_angle=math.radians(20.0),
        slot_width=slot_width,
    )
    assert pts is not None
    assert len(pts) > 2
    assert used_fallback is True


def test_expand_width_step_taper_trims_full_and_short_thin_stretch():
    """Straight degree-2 width steps expand thinner-side setback to TAPER_LENGTH_PX, shortening both on short stretches."""
    from ..corridors import find_offsets
    from ..junctions import TAPER_LENGTH_PX
    from ..trimming import TRIM_MIN_KEEP_SLOTS, expand_width_step_taper_trims

    def _build_chain(thin_len_m: float):
        e_l = (1, 2, 0)
        e_m = (2, 3, 0)
        e_r = (3, 4, 0)
        fe_l = ((1, e_l), (2, e_l))
        fe_m = ((2, e_m), (3, e_m))
        fe_r = ((3, e_r), (4, e_r))
        g = nx.Graph()
        g.add_edge(
            *fe_l,
            junction=False,
            geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
            routes={"51": [("t1", 1)], "other": [("t2", 1)]},
            sequence=["51", "other"],
        )
        g.add_edge(
            *fe_m,
            junction=False,
            geom=LineString([(200.0, 0.0), (200.0 + thin_len_m, 0.0)]),
            routes={"51": [("t1", 1)], "other": [("t2", 1)]},
            sequence=["51", "other"],
        )
        g.add_edge(
            *fe_r,
            junction=False,
            geom=LineString([(200.0 + thin_len_m, 0.0), (400.0 + thin_len_m, 0.0)]),
            routes={"51": [("t1", 1)], "other": [("t2", 1)]},
            sequence=["51", "other"],
        )
        g.add_edge((2, e_l), (2, e_m), junction=True, routes={"51": [("t1", 1)], "other": [("t2", 1)]})
        g.add_edge((3, e_m), (3, e_r), junction=True, routes={"51": [("t1", 1)], "other": [("t2", 1)]})
        for n in (*fe_l, *fe_m, *fe_r):
            g.nodes[n]["order"] = []
            g.nodes[n]["trim"] = 0.0
        g.nodes[(2, e_l)]["order"] = [(2, e_m)]
        g.nodes[(2, e_m)]["order"] = [(2, e_l)]
        g.nodes[(3, e_m)]["order"] = [(3, e_r)]
        g.nodes[(3, e_r)]["order"] = [(3, e_m)]
        cfg = LayoutConfig(
            thickness=3.5,
            standard_thickness=3.5,
            spacing=1.0,
            pixel_size=2.0,
            min_radius=5.8,
            corridor_route_widths={
                (e_l, "51"): 6.0,
                (e_m, "51"): 3.5,
                (e_r, "51"): 6.0,
                (e_l, "other"): 3.5,
                (e_m, "other"): 3.5,
                (e_r, "other"): 3.5,
            },
        )
        for fe in (fe_l, fe_m, fe_r):
            g.edges[fe]["width"] = sum(
                cfg.corridor_route_total_thickness(fe, r) for r in g.edges[fe]["sequence"]
            )
        find_offsets(g, cfg)
        return g, cfg, e_l, e_m, e_r

    # Long thin stretch: both ends get the full taper setback; thick ends stay at 0.
    g_long, cfg, e_l, e_m, e_r = _build_chain(200.0)
    expand_width_step_taper_trims(g_long, cfg)
    expected_taper = TAPER_LENGTH_PX * cfg.pixel_size
    assert g_long.nodes[(2, e_l)]["trim"] == 0.0
    assert g_long.nodes[(3, e_r)]["trim"] == 0.0
    assert g_long.nodes[(2, e_m)]["trim"] == pytest.approx(expected_taper)
    assert g_long.nodes[(3, e_m)]["trim"] == pytest.approx(expected_taper)

    # Short thin stretch (24 m < 2 * 16 m): both tapers shorten equally to fit.
    g_short, cfg, e_l, e_m, e_r = _build_chain(24.0)
    expand_width_step_taper_trims(g_short, cfg)
    min_keep = TRIM_MIN_KEEP_SLOTS * cfg.standard_slot
    expected_half = 0.5 * (24.0 - min_keep)
    assert g_short.nodes[(2, e_l)]["trim"] == 0.0
    assert g_short.nodes[(3, e_r)]["trim"] == 0.0
    assert g_short.nodes[(2, e_m)]["trim"] == pytest.approx(expected_half)
    assert g_short.nodes[(3, e_m)]["trim"] == pytest.approx(expected_half)


def test_expand_width_step_taper_trims_uses_per_route_width_not_corridor_total():
    """Setback sits on the tapering route's thinner side even when extra routes make that
    Corridor wider overall."""
    from ..corridors import find_offsets
    from ..junctions import TAPER_LENGTH_PX
    from ..trimming import expand_width_step_taper_trims

    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    fe_a = ((1, e_a), (2, e_a))
    fe_b = ((2, e_b), (3, e_b))
    g = nx.Graph()
    g.add_edge(
        *fe_a,
        junction=False,
        geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
        routes={"51": [("t1", 1)], "extra1": [("t2", 1)], "extra2": [("t3", 1)]},
        sequence=["51", "extra1", "extra2"],
    )
    g.add_edge(
        *fe_b,
        junction=False,
        geom=LineString([(200.0, 0.0), (400.0, 0.0)]),
        routes={"51": [("t1", 1)]},
        sequence=["51"],
    )
    g.add_edge((2, e_a), (2, e_b), junction=True, routes={"51": [("t1", 1)]})
    for n in (*fe_a, *fe_b):
        g.nodes[n]["order"] = []
        g.nodes[n]["trim"] = 0.0
    g.nodes[(2, e_a)]["order"] = [(2, e_b)]
    g.nodes[(2, e_b)]["order"] = [(2, e_a)]
    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=2.0,
        min_radius=5.8,
        corridor_route_widths={
            (e_a, "51"): 3.5,
            (e_a, "extra1"): 3.5,
            (e_a, "extra2"): 3.5,
            (e_b, "51"): 6.0,
        },
    )
    for fe in (fe_a, fe_b):
        g.edges[fe]["width"] = sum(
            cfg.corridor_route_total_thickness(fe, r) for r in g.edges[fe]["sequence"]
        )
    assert g.edges[fe_a]["width"] > g.edges[fe_b]["width"]
    find_offsets(g, cfg)
    expand_width_step_taper_trims(g, cfg)
    expected_taper = TAPER_LENGTH_PX * cfg.pixel_size
    assert g.nodes[(2, e_a)]["trim"] == pytest.approx(expected_taper)
    assert g.nodes[(2, e_b)]["trim"] == 0.0


def _forked_route(station_points=(), *, turn_from_north=False, north_start=60.0):
    """A route up a wide trunk that both runs on north (a lane to the west) and turns east."""
    e_trunk, e_on, e_turn = (1, 2, 0), (2, 3, 0), (2, 4, 0)
    n_trunk, n_on, n_turn = (2, e_trunk), (2, e_on), (2, e_turn)
    geoms = {
        n_trunk: LineString([(0.0, -500.0), (0.0, -60.0)]),
        n_on: LineString([(-10.0, north_start), (-10.0, 500.0)]),
        n_turn: LineString([(60.0, 0.0), (500.0, 0.0)]),
    }
    g = nx.Graph()
    for node, edge, end in ((n_trunk, e_trunk, 1), (n_on, e_on, 3), (n_turn, e_turn, 4)):
        g.add_edge(
            (end, edge), node,
            junction=False, geom=geoms[node], sequence=["7"], offsets={"7": 0.0},
        )
    pairs = [(n_trunk, n_on), (n_trunk, n_turn)]
    if turn_from_north:
        pairs.append((n_on, n_turn))
    for a, b in pairs:
        g.add_edge(a, b, junction=True, routes={"7": [("t", 1)]})

    cfg = LayoutConfig(
        pixel_size=1.0,
        min_radius=5.0,
        corridor_route_widths={(e_trunk, "7"): 6.0},
    )
    node_points, node_dirs, seg_geoms = {}, {}, {}
    for node, geom in geoms.items():
        starts = node != n_trunk
        node_points[node] = {"7": geom.coords[0 if starts else -1]}
        _, node_dirs[node] = getDirection(geom, starts)
        seg_geoms[(fullEdge(node), "7")] = geom
    curves = build_junction_curves(g, node_points, node_dirs, cfg)
    lanes = align_branch_points(curves, seg_geoms, cfg, station_points)
    ends = {frozenset((info["A"], info["B"])): info for info in curves.values()}
    turn_ends = (n_on, n_turn) if turn_from_north else (n_trunk, n_turn)
    return (
        lanes,
        ends[frozenset((n_trunk, n_on))],
        ends[frozenset(turn_ends)],
        (fullEdge(n_trunk), "7"),
    )


def test_align_branch_points_forks_where_the_turn_starts():
    lanes, through, turn, trunk_key = _forked_route()

    # The turn's 5 m fillet starts at y = -5, so the trunk runs on to there.
    fork = (0.0, -5.0)
    assert lanes[trunk_key].coords[-1] == pytest.approx(fork)
    assert through["ls"].coords[0] == pytest.approx(fork)
    assert turn["ls"].coords[0] == pytest.approx(fork)
    # The sideways shift is over by where the northbound lane already began.
    assert through["ls"].coords[-1] == pytest.approx((-10.0, 60.0))


def test_align_branch_points_shifts_the_trunk_first_when_the_turn_starts_late():
    lanes, through, turn, trunk_key = _forked_route(north_start=20.0)

    # No room to fork and then shift before y = 20, so the trunk moves into the northbound
    # lane first and the turn leaves from there; nothing bends north of the fork.
    fork = lanes[trunk_key].coords[-1]
    assert fork[0] == pytest.approx(-10.0)
    assert turn["ls"].coords[0] == pytest.approx(fork)
    assert through["ls"].coords[0] == pytest.approx(fork)
    assert through["ls"].coords[-1] == pytest.approx((-10.0, 20.0))


def test_align_branch_points_turns_off_the_shifted_line_from_the_far_side():
    _, through, far_turn, _ = _forked_route(turn_from_north=True)

    peel, end = sorted((far_turn["ls"].coords[0], far_turn["ls"].coords[-1]))
    assert end == pytest.approx((60.0, 0.0))
    # It leaves the straight-through line just short of the junction, instead of running
    # down the northbound lane to the corner at x = -10.
    assert through["ls"].distance(Point(peel)) < 0.1
    assert peel[1] < 10.0


def test_align_branch_points_leaves_forks_beside_stations():
    lanes, through, turn, _ = _forked_route(station_points=[(20.0, -20.0)])

    assert not lanes
    assert through["ls"].coords[0] == pytest.approx((0.0, -60.0))
    assert turn["ls"].coords[0] == pytest.approx((0.0, -60.0))


def test_keep_turns_matched_undoes_expansion_beside_a_tight_turn_into_the_same_lane():
    wide = [(0.0, 0.0), (40.0, 40.0)]
    tight = [(0.0, 0.0), (0.0, 35.0), (40.0, 40.0)]
    base = {"is_interline": False, "used_fallback": False, "dA": (0.0, 1.0), "dB": (1.0, 0.0)}
    north, south, lane = ("north",), ("south",), ("east",)
    curves = {
        (("n", "e"), "10"): {**base, "A": north, "B": lane, "routeA": "10", "routeB": "10",
                             "pts": wide, "ls": LineString(wide)},
        (("s", "e"), "10"): {**base, "A": south, "B": lane, "routeA": "10", "routeB": "10",
                             "pts": tight, "ls": LineString(tight)},
    }

    _keep_turns_matched(curves, {("n", "e"): {(("n", "e"), "10"): tight}}, math.radians(20.0))

    assert curves[(("n", "e"), "10")]["pts"] == tight
