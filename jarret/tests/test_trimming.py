"""Unit tests for edge trimming passes: mid-curve pinch trims and obtuse-bend overshoots."""

from __future__ import annotations

import math

import networkx as nx
from shapely.geometry import LineString

from ..corridors import LayoutConfig
from ..junctions import build_junction_curves
from ..trimming import (
    _trimmed_offset_snapshot,
    resolve_corner_overshoots,
    resolve_mid_curve_pinches,
    resolve_scurve_chords,
)


def _count_inflections(pts) -> int:
    """Return number of curvature sign changes along polyline *pts*."""
    signs = []
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        ux, uy = float(b[0] - a[0]), float(b[1] - a[1])
        vx, vy = float(c[0] - b[0]), float(c[1] - b[1])
        ul, vl = math.hypot(ux, uy), math.hypot(vx, vy)
        if ul > 1e-4 and vl > 1e-4:
            cross = (ux * vy - uy * vx) / (ul * vl)
            if abs(cross) > 1e-4:
                signs.append(1 if cross > 0.0 else -1)
    return sum(1 for x, y in zip(signs[:-1], signs[1:]) if x != y)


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


def test_resolve_corner_overshoots_fixes_obtuse_bend_with_small_overshoot():
    """Obtuse bends (135-155 deg) with small positive overshoot trim to monotonic circular arcs."""
    px = 1.7336
    slot = 7.801
    min_r = 5.027

    # Mirror Kitchener City Hall (issue 6bec24): 146.5 deg interior angle, cos = -0.834 < -0.7,
    # 3-route bundle (301, 8, 204) with small positive overA (~4.4 m) and surplus overB (~-9.1 m).
    routes = ["301", "8", "204"]
    widths_px = {"301": 9.0, "8": 6.0, "204": 6.0}
    offs = {
        "301": 0.0,
        "8": 0.5 * (9.0 + 6.0) * px + px,
        "204": (9.0 + 6.0) * px + 2.0 * px + 0.5 * (6.0 + 6.0) * px,
    }
    center_shift = 0.5 * (offs["301"] + offs["204"])
    offs = {r: v - center_shift for r, v in offs.items()}
    cfg = LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=px,
        min_radius=min_r,
        max_angle=math.radians(20.0),
        route_widths=widths_px,
    )

    deflection = math.radians(33.5)
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    n1, n_a = (1, e_a), (2, e_a)
    n_b, n3 = (2, e_b), (3, e_b)
    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n_a, order=[n_b], trim=0.0)
    g.add_node(n_b, order=[n_a], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)
    g.add_edge(
        n1, n_a, junction=False,
        geom=LineString([(-120.0, 0.0), (0.0, 0.0)]),
        sequence=routes, offsets=offs,
        routes={r: [("t", 1)] for r in routes},
    )
    g.add_edge(
        n_b, n3, junction=False,
        geom=LineString([(0.0, 0.0), (120.0 * math.cos(deflection), 120.0 * math.sin(deflection))]),
        sequence=routes, offsets=offs,
        routes={r: [("t", 1)] for r in routes},
    )
    g.add_edge(n_a, n_b, junction=True, routes={r: [("t", 1)] for r in routes})

    # Seed trims giving overA = +4.4 m and overB = -9.1 m (< -min_radius = -5.03 m).
    angle = math.pi - deflection
    sb_301 = min_r / math.tan(angle / 2.0)
    off_inner = -offs["301"]
    exact_trim = sb_301 + off_inner / math.tan(angle / 2.0)
    g.nodes[n_a]["trim"] = max(0.0, exact_trim - 4.4)
    g.nodes[n_b]["trim"] = exact_trim + 9.1

    resolve_corner_overshoots(g, cfg)

    np_after, nd_after, _ = _trimmed_offset_snapshot(g, cfg)
    jc = build_junction_curves(g, np_after, nd_after, cfg)
    assert len(jc) == len(routes)
    by_r = {info["routeA"]: info for info in jc.values()}
    for r in routes:
        info = by_r[r]
        assert not info["used_fallback"], f"Route {r} fell back to Bezier instead of circular arc"
        assert _count_inflections(info["pts"]) == 0, f"Route {r} has an inflection / zig-zag"
    for r1, r2 in zip(routes[:-1], routes[1:]):
        expected = abs(offs[r2] - offs[r1])
        actual = by_r[r1]["ls"].distance(by_r[r2]["ls"])
        assert actual >= expected * 0.98, f"{r1}-{r2} pinched to {actual:.2f}m vs {expected:.2f}m"
    assert g.nodes[n_a]["trim"] <= exact_trim + slot


def test_resolve_corner_overshoots_skips_obtuse_bend_with_large_overshoot():
    """Obtuse bends with large outer-lane offset mismatch (> 1 slot) are still left alone."""
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    n_a, n_b = (2, e_a), (2, e_b)
    g = nx.Graph()
    g.add_node((1, e_a), order=[], trim=0.0)
    g.add_node(n_a, order=[n_b], trim=0.0)
    g.add_node(n_b, order=[n_a], trim=6.8)
    g.add_node((3, e_b), order=[], trim=0.0)
    g.add_edge(
        (1, e_a), n_a, junction=False,
        geom=LineString([(0.0, 128.8), (51.9, 10.8)]),
        sequence=["20"], offsets={"20": 0.0},
    )
    g.add_edge(
        n_b, (3, e_b), junction=False,
        geom=LineString([(66.0, 10.5), (730.0, -266.0)]),
        sequence=["20"], offsets={"20": -50.3},
    )
    g.add_edge(n_a, n_b, junction=True, routes={"20": [("t1", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=math.radians(20.0))
    resolve_corner_overshoots(g, cfg)
    assert g.nodes[n_a]["trim"] == 0.0
    assert g.nodes[n_b]["trim"] == 6.8


def _wide_scurve_graph(shift: float, routes: list[str], sep: float, gap: float = 60.0):
    """Two straight corridors joined by a junction that moves a whole bundle sideways by *shift*."""
    e_in, e_out = (1, 2, 0), (2, 3, 0)
    n1, n2_in, n2_out, n3 = (1, e_in), (2, e_in), (2, e_out), (3, e_out)
    offs = {r: (i - 0.5 * (len(routes) - 1)) * sep for i, r in enumerate(routes)}

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2_in, order=[n2_out], trim=0.0)
    g.add_node(n2_out, order=[n2_in], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)
    for u, v, line in (
        (n1, n2_in, [(0.0, 0.0), (200.0, 0.0)]),
        (n2_out, n3, [(200.0 + gap, shift), (400.0 + gap, shift)]),
    ):
        g.add_edge(
            u, v, junction=False, geom=LineString(line),
            sequence=routes, offsets=offs, routes={r: [("t", 1)] for r in routes},
        )
    g.add_edge(n2_in, n2_out, junction=True, routes={r: [("t", 1)] for r in routes})
    return g


def _curves(graph, cfg):
    node_points, node_dirs, _ = _trimmed_offset_snapshot(graph, cfg, collect_segs=True)
    return build_junction_curves(graph, node_points, node_dirs, cfg)


def _min_radius(pts) -> float:
    """Smallest circumradius of three consecutive vertices."""
    radii = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area > 1e-6:
            radii.append(math.dist(a, b) * math.dist(b, c) * math.dist(a, c) / (2.0 * area))
    return min(radii)


def test_resolve_scurve_chords_eases_the_inner_lanes_of_a_wide_bundle():
    routes = [str(i) for i in range(8)]
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=1.7336, min_radius=2.9, max_angle=math.radians(20.0)
    )
    g = _wide_scurve_graph(46.0, routes, 7.8)
    before = _curves(g, cfg)
    assert all(info["chord_shortfall"] > 0.0 for info in before.values())

    resolve_scurve_chords(g, cfg)
    after = _curves(g, cfg)

    assert all(info["chord_shortfall"] < 0.5 for info in after.values())
    tightest_before = min(_min_radius(info["pts"]) for info in before.values())
    tightest_after = min(_min_radius(info["pts"]) for info in after.values())
    assert tightest_after > 2.0 * tightest_before


def test_scurve_bundle_falls_back_rather_than_kink_an_inner_lane():
    """A shared bi-arc would turn the inner lane at about 3 m here, well inside min_radius."""
    routes = [str(i) for i in range(8)]
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=1.7336, min_radius=2.9, max_angle=math.radians(20.0)
    )
    curves = _curves(_wide_scurve_graph(8.0, routes, 7.8, gap=30.0), cfg)

    assert min(_min_radius(info["pts"]) for info in curves.values()) >= cfg.min_radius
