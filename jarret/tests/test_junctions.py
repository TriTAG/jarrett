"""Unit tests for junction curve consistency, clearance validation, and trim scaling."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
from shapely.geometry import LineString

from ..corridors import LayoutConfig
from ..junctions import (
    build_junction_curves,
    oriented_offset_curve,
)
from ..trimming import (
    calc_edge_trim,
    resolve_corner_overshoots,
    resolve_pinched_corners,
    slice_edge_geom,
)
from ..util import getDirection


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
