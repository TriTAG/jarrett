"""Unit tests for edge trimming passes: mid-curve pinch trims and obtuse-bend overshoots."""

from __future__ import annotations

import math

import networkx as nx
from shapely.geometry import LineString

from ..corridors import LayoutConfig
from ..junctions import build_junction_curves
from ..trimming import (
    _trimmed_offset_snapshot,
    resolve_mid_curve_pinches,
)


def test_resolve_mid_curve_pinches_clears_moderate_scurve_vs_turning_arc():
    """Mirror issue 421789: a continuing S-curve at ~0.87x spacing next to a turning arc trims back to ~1.0x."""
    e_stem = (1, 2, 0)
    e_nw = (2, 3, 0)
    e_ne = (2, 4, 0)
    n1, n2_s = (1, e_stem), (2, e_stem)
    n2_nw, n3 = (2, e_nw), (3, e_nw)
    n2_ne, n4 = (2, e_ne), (4, e_ne)

    sep = 7.801
    # Stem runs east-to-west (left is -y, right is +y); NE is on the +y (right) side, so offsets go
    # 13 (+sep) < 29 (0) < 5 (-sep) < 4 (-2*sep) moving toward the NE turn. Route 4 sits inside
    # Route 5's turn, giving Route 5 its wider concentric circular arc radius (mirroring issue 421789).
    stem_routes = ["13", "29", "5", "4"]
    stem_offs = {"13": sep, "29": 0.0, "5": -sep, "4": -2.0 * sep}
    nw_routes = ["13", "29"]
    nw_offs = {"13": 0.5 * sep, "29": -0.5 * sep}
    ne_routes = ["5", "4"]
    ne_offs = {"5": -0.5 * sep, "4": 0.5 * sep}

    g = nx.Graph()
    for node, order, trim in (
        (n1, [], 0.0),
        (n2_s, [n2_ne, n2_nw], 0.0),
        (n2_nw, [n2_s, n2_ne], 0.0),
        (n2_ne, [n2_nw, n2_s], 0.0),
        (n3, [], 0.0),
        (n4, [], 0.0),
    ):
        g.add_node(node, order=order, trim=trim)

    # Stem runs east-to-west toward (0, 0); NW continues along (-1, 0) shifted +5.89 m (+y)
    # over a 24.6 m gap; NE turns right onto (+0.7, +0.7) heading NE.
    g.add_edge(
        n1, n2_s, junction=False,
        geom=LineString([(200.0, 0.0), (0.0, 0.0)]),
        sequence=stem_routes, offsets=stem_offs,
        routes={r: [("t", 1)] for r in stem_routes},
    )
    g.add_edge(
        n2_nw, n3, junction=False,
        geom=LineString([(-24.0, 9.79), (-300.0, 9.79)]),
        sequence=nw_routes, offsets=nw_offs,
        routes={r: [("t", 1)] for r in nw_routes},
    )
    g.add_edge(
        n2_ne, n4, junction=False,
        geom=LineString([(0.0, 26.0), (150.0, 176.0)]),
        sequence=ne_routes, offsets=ne_offs,
        routes={r: [("t", 1)] for r in ne_routes},
    )
    g.add_edge(n2_s, n2_nw, junction=True, routes={r: [("t", 1)] for r in nw_routes})
    g.add_edge(n2_s, n2_ne, junction=True, routes={r: [("t", 1)] for r in ne_routes})
    # Extra radius simulates the inner 202/204 lanes in the full Kitchener fork.
    g.edges[n2_s, n2_ne]["extra_radius"] = 20.0

    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=1.7336,
        min_radius=5.027,
        max_angle=math.radians(20.0),
    )
    g.nodes[n2_s]["trim"] = 0.0
    g.nodes[n2_nw]["trim"] = 4.0
    g.nodes[n2_ne]["trim"] = 10.0

    np_before, nd_before, _ = _trimmed_offset_snapshot(g, cfg)
    jc_before = build_junction_curves(g, np_before, nd_before, cfg)
    by_r_before = {info["routeA"]: info["ls"] for info in jc_before.values()}
    dist_before = by_r_before["29"].distance(by_r_before["5"])
    assert 0.75 * sep <= dist_before < 0.92 * sep, (
        f"Expected fixture initial 29-5 distance in [0.75, 0.92]*sep, got {dist_before / sep:.3f}*sep"
    )

    resolve_mid_curve_pinches(g, cfg)
    np_after, nd_after, _ = _trimmed_offset_snapshot(g, cfg)
    jc_after = build_junction_curves(g, np_after, nd_after, cfg)
    by_r_after = {info["routeA"]: info["ls"] for info in jc_after.values()}
    dist_29_5 = by_r_after["29"].distance(by_r_after["5"])
    dist_13_29 = by_r_after["13"].distance(by_r_after["29"])
    assert dist_29_5 >= sep * 0.95, f"Expected 29-5 >= 0.95*sep ({sep * 0.95:.2f}m), got {dist_29_5:.2f}m"
    assert dist_13_29 >= sep * 0.98, f"Expected 13-29 >= 0.98*sep ({sep * 0.98:.2f}m), got {dist_13_29:.2f}m"
