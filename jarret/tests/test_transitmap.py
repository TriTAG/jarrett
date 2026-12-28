"""Unit tests for junction geometry generation in jarret.transitmap."""

from __future__ import annotations

import math
from types import SimpleNamespace

import network_topology as nt
import networkx as nx
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString, Point

from ..audit import audit_geojson_data
from ..config import ConfigError, RouteStyleRule, StyleConfig
from ..corridors import (
    LayoutConfig,
    pixel_size_for_zoom,
    resolve_route_styles,
    separate_parallel_corridors,
)
from ..graph import TransitGraph
from ..junctions import (
    build_junction_curves,
    build_junction_points,
    cubic_bezier_points,
    curves_strictly_cross,
    fit_fillet_off_sibling,
    junction_curve_radius,
    oriented_offset_curve,
    resolve_branch_crossings,
)
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig
from ..topology import mergeColinearPassthroughs, pruneSpuriousReversals
from ..transitmap import SimpleMap
from ..trimming import (
    apply_edge_collapses,
    calc_edge_trim,
    resolve_corner_overshoots,
    resolve_pinched_corners,
    resolve_reversal_trims,
    slice_edge_geom,
)


def test_zero_gap_junction_returns_none():
    pt = np.array([100.0, 200.0])
    dA = np.array([1.0, 0.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = build_junction_points(pt, dA, pt, dB, 10.0, True, np.pi / 2, np.deg2rad(20.0))
    assert pts is None
    assert not fallback


def test_clean_right_angle_uses_circular_arc():
    ptA = np.array([-20.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([0.0, 20.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = build_junction_points(ptA, dA, ptB, dB, 10.0, False, np.pi / 2, np.deg2rad(20.0))
    assert not fallback
    ls = LineString(pts)
    assert ls.is_simple
    assert np.allclose(pts[0], ptA)
    assert np.allclose(pts[-1], ptB)


def test_overshooting_corner_falls_back_without_folding():
    # ptA is already past the corner, so a circular fillet would fold backwards.
    ptA = np.array([5.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([25.0, 5.0])
    dB = np.array([1.0, 0.2])
    dB = dB / np.linalg.norm(dB)
    pts, fallback = build_junction_points(ptA, dA, ptB, dB, 15.0, False, np.deg2rad(165.0), np.deg2rad(20.0))
    assert fallback
    ls = LineString(pts)
    assert ls.is_simple
    assert ls.length < 30.0
    assert np.allclose(pts[0], ptA)
    assert np.allclose(pts[-1], ptB)


def test_shallow_s_bend_bezier_is_simple_and_monotonic():
    ptA = np.array([0.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([40.0, 12.0])
    dB = np.array([1.0, 0.0])
    pts, fallback = build_junction_points(ptA, dA, ptB, dB, 25.0, False, np.pi, np.deg2rad(20.0))
    assert fallback
    ls = LineString(pts)
    assert ls.is_simple
    xs = [p[0] for p in pts]
    assert xs == sorted(xs)


def test_resolve_reversal_trims_synchronizes_parallel_unequal_trims():
    # Two edges leaving node 1 at ~11 deg where edge 2 was trimmed deeper than edge 1.
    e1 = (1, 2, 0)
    e2 = (1, 3, 0)
    a1, a2 = (1, e1), (2, e1)
    b1, b2 = (1, e2), (3, e2)

    g = nx.Graph()
    g.add_node(a1, trim=20.0, order=[b1])
    g.add_node(a2, trim=10.0, order=[])
    g.add_node(b1, trim=65.0, order=[a1])
    g.add_node(b2, trim=10.0, order=[])
    g.add_edge(a1, a2, junction=False, geom=LineString([(0.0, 0.0), (150.0, 0.0)]))
    g.add_edge(b1, b2, junction=False, geom=LineString([(0.0, 0.0), (150.0, 30.0)]))
    g.add_edge(a1, b1, junction=True, routes={"6": [0]})

    resolve_reversal_trims(g, LayoutConfig())

    assert g.nodes[a1]["trim"] >= 60.0
    assert abs(g.nodes[a1]["trim"] - g.nodes[b1]["trim"]) < 5.0


def test_resolve_reversal_trims_preserves_edge_with_terminating_routes():
    # Regression for Hwy 407 Bus Terminal (Metrolinx street 43.7847, -79.5227):
    # route "30" enters stub (1, 2) from west/north and terminates at node 2, while
    # route "40" continues onto east. Deep trims leave no room to push node (2, e_stub)
    # further back, so resolve_reversal_trims must not collapse the stub and orphan "30".
    e_stub = (1, 2, 0)
    e_west = (1, 3, 0)
    e_north = (1, 4, 0)
    e_east = (2, 5, 0)

    n_stub_1, n_stub_2 = (1, e_stub), (2, e_stub)
    n_west_1, n_west_3 = (1, e_west), (3, e_west)
    n_north_1, n_north_4 = (1, e_north), (4, e_north)
    n_east_2, n_east_5 = (2, e_east), (5, e_east)

    g = nx.Graph()
    g.add_node(n_stub_1, trim=38.0, order=[n_west_1, n_north_1])
    g.add_node(n_stub_2, trim=3.0, order=[n_east_2])
    g.add_node(n_west_1, trim=20.0, order=[n_stub_1])
    g.add_node(n_west_3, trim=0.0, order=[])
    g.add_node(n_north_1, trim=15.0, order=[n_stub_1])
    g.add_node(n_north_4, trim=0.0, order=[])
    g.add_node(n_east_2, trim=45.0, order=[n_stub_2])
    g.add_node(n_east_5, trim=0.0, order=[])

    g.add_edge(
        n_stub_1,
        n_stub_2,
        junction=False,
        geom=LineString([(0.0, 0.0), (43.0, 0.0)]),
        routes={"30": [("t30w", 1), ("t30n", -1)], "40": [("t40", 1)]},
        offsets={"30": -4.0, "40": 4.0},
        sequence=["30", "40"],
        width=16.0,
    )
    g.add_edge(
        n_west_1,
        n_west_3,
        junction=False,
        geom=LineString([(0.0, 0.0), (-200.0, 0.0)]),
        routes={"30": [("t30w", 1)], "40": [("t40", 1)]},
        offsets={"30": -4.0, "40": 4.0},
        sequence=["30", "40"],
        width=16.0,
    )
    g.add_edge(
        n_north_1,
        n_north_4,
        junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 200.0)]),
        routes={"30": [("t30n", -1)]},
        offsets={"30": 0.0},
        sequence=["30"],
        width=8.0,
    )
    g.add_edge(
        n_east_2,
        n_east_5,
        junction=False,
        geom=LineString([(43.0, 0.0), (-20.0, 40.0)]),
        routes={"40": [("t40", 1)]},
        offsets={"40": 0.0},
        sequence=["40"],
        width=8.0,
    )
    g.add_edge(
        n_west_1, n_stub_1, junction=True, routes={"30": [("t30w", 1)], "40": [("t40", 1)]}
    )
    g.add_edge(n_north_1, n_stub_1, junction=True, routes={"30": [("t30n", -1)]})
    g.add_edge(n_stub_2, n_east_2, junction=True, routes={"40": [("t40", 1)]})

    resolve_reversal_trims(g, LayoutConfig())

    assert (n_stub_1, n_stub_2) in g.edges
    assert (n_west_1, n_stub_1) in g.edges
    assert (n_north_1, n_stub_1) in g.edges
    assert "30" in g.edges[n_west_1, n_stub_1]["routes"]
    assert "30" in g.edges[n_north_1, n_stub_1]["routes"]


def test_resolve_reversal_trims_preserves_level_split_edge():
    e_stub = (1, 2, 0)
    e_west = (1, 3, 0)
    e_east = (2, 4, 0)

    n_stub_1, n_stub_2 = (1, e_stub), (2, e_stub)
    n_west_1, n_west_3 = (1, e_west), (3, e_west)
    n_east_2, n_east_4 = (2, e_east), (4, e_east)

    g = nx.Graph()
    g.add_node(n_stub_1, trim=38.0, order=[n_west_1])
    g.add_node(n_stub_2, trim=3.0, order=[n_east_2], level_split=True)
    g.add_node(n_west_1, trim=20.0, order=[n_stub_1])
    g.add_node(n_west_3, trim=0.0, order=[])
    g.add_node(n_east_2, trim=45.0, order=[n_stub_2])
    g.add_node(n_east_4, trim=0.0, order=[])

    g.add_edge(
        n_stub_1,
        n_stub_2,
        junction=False,
        geom=LineString([(0.0, 0.0), (43.0, 0.0)]),
        routes={"40": [("t40", 1)]},
        offsets={"40": 0.0},
        sequence=["40"],
        width=8.0,
    )
    g.add_edge(
        n_west_1,
        n_west_3,
        junction=False,
        geom=LineString([(0.0, 0.0), (-200.0, 0.0)]),
        routes={"40": [("t40", 1)]},
        offsets={"40": 0.0},
        sequence=["40"],
        width=8.0,
    )
    g.add_edge(
        n_east_2,
        n_east_4,
        junction=False,
        geom=LineString([(43.0, 0.0), (-20.0, 40.0)]),
        routes={"40": [("t40", 1)]},
        offsets={"40": 0.0},
        sequence=["40"],
        width=8.0,
    )
    g.add_edge(n_west_1, n_stub_1, junction=True, routes={"40": [("t40", 1)]})
    g.add_edge(n_stub_2, n_east_2, junction=True, routes={"40": [("t40", 1)]})

    resolve_reversal_trims(g, LayoutConfig())

    assert (n_stub_1, n_stub_2) in g.edges


def test_calc_edge_trim_accounts_for_shifted_endpoint_after_collapse():
    # Edge 2 already starts 30 m north of y=0, so edge 1 should not over-trim as if both met at (0,0).
    e1 = (1, 2, 0)
    e2 = (1, 3, 0)
    a1, a2 = (1, e1), (2, e1)
    b1, b2 = (1, e2), (3, e2)

    g = nx.Graph()
    g.add_node(a1, order=[b1])
    g.add_node(a2, order=[])
    g.add_node(b1, order=[a1])
    g.add_node(b2, order=[])
    g.add_edge(
        a1,
        a2,
        junction=False,
        geom=LineString([(0.0, 0.0), (100.0, 0.0)]),
        offsets={"8": -20.0},
    )
    g.add_edge(
        b1,
        b2,
        junction=False,
        geom=LineString([(0.0, 30.0), (0.0, 130.0)]),
        offsets={"8": 20.0},
    )
    g.add_edge(a1, b1, junction=True, routes={"8": [("t1", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=float(np.deg2rad(20.0)))
    trim_b1 = calc_edge_trim(g, b1, g.edges[b1, b2], cfg)
    # Corner of offset lines y=+20 and x=-20 is at (-20, +20), which is behind b1's start (0, 30);
    # with minRadius=10 setback, b1 needs 0 trim (previously it demanded 40 m).
    assert trim_b1 == 0.0


def test_apply_edge_collapses_preserves_routes_on_existing_triangle_junction():
    e_left = (1, 2, 0)
    e_mid = (2, 3, 0)
    e_right = (3, 4, 0)
    n_l2 = (2, e_left)
    n_m2, n_m3 = (2, e_mid), (3, e_mid)
    n_r3 = (3, e_right)

    g = nx.Graph()
    g.add_node((1, e_left), order=[])
    g.add_node(n_l2, order=[n_m2])
    g.add_node(n_m2, order=[n_l2])
    g.add_node(n_m3, order=[n_r3])
    g.add_node(n_r3, order=[n_m3])
    g.add_node((4, e_right), order=[])

    g.add_edge((1, e_left), n_l2, junction=False, routes={"301": [("trip1", 1)]})
    g.add_edge(n_m2, n_m3, junction=False, routes={"301": [("trip1", 1)]})
    g.add_edge(n_r3, (4, e_right), junction=False, routes={"301": [("trip1", -1)]})
    g.add_edge(n_l2, n_m2, junction=True, routes={"301": [("trip1", 1)]})
    g.add_edge(n_m3, n_r3, junction=True, routes={"301": [("trip1", -1)]})
    # Pre-existing empty junction edge from an earlier triangle neighbor
    g.add_edge(n_l2, n_r3, junction=True, routes={})

    apply_edge_collapses(g, [(n_m2, n_m3)])

    assert "301" in g.edges[n_l2, n_r3]["routes"]


def test_perpendicular_crossing_over_wide_parallel_corridor_does_not_loop():
    """End-to-end Central Station regression: perpendicular routes cross cleanly without looping."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4981, 43.4529)

    # Wide parallel east-west corridor west of x=0 (bus on y=0 + rail 7 m south turning south at x=0)
    # crossed perpendicularly at x=0 by a north-south bus route, plus a short-turn terminal near x=0.
    shapes_utm = {
        "ew_bus": LineString([(ox - 260.0, oy), (ox + 200.0, oy)]),
        "rail_turn": LineString([(ox - 260.0, oy - 7.0), (ox - 4.0, oy - 7.0), (ox - 4.0, oy - 220.0)]),
        "ns_bus": LineString([(ox, oy - 220.0), (ox, oy + 220.0)]),
        "ns_short": LineString([(ox, oy + 220.0), (ox, oy + 25.0)]),
    }
    terminals = [
        Point(pt)
        for ls in shapes_utm.values()
        for pt in (ls.coords[0], ls.coords[-1])
    ]

    G = nt.getNetworkTopology(
        list(shapes_utm.values()),
        thickness=8.0,
        minInnerPerimeter=150.0,
        splitAtTeriminals=terminals,
        turnThreshold=10.0,
    )
    paths = nt.getMatchedRoutes(shapes_utm, G, increment=50, scope=35)
    paths = pruneSpuriousReversals(paths, G, shapes_utm)
    G, paths = mergeColinearPassthroughs(G, paths)

    lon_min, lat_min = utm17(ox - 300.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 300.0, oy + 300.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "7", "route_color": "CC0000"},
                {"route_id": "301", "route_color": "006BB7"},
                {"route_id": "6", "route_color": "009933"},
                {"route_id": "34", "route_color": "886600"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "7", "trip_id": "t_ew", "shape_id": "ew_bus", "block_id": ""},
                {"route_id": "301", "trip_id": "t_rail", "shape_id": "rail_turn", "block_id": ""},
                {"route_id": "6", "trip_id": "t_ns", "shape_id": "ns_bus", "block_id": ""},
                {"route_id": "34", "trip_id": "t_short", "shape_id": "ns_short", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    tg = TransitGraph(G, paths, schedule)
    geojson = SimpleMap(tg).build_scene().to_geojson()
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected geometric anomalies: {report['anomalies']}"

    # Every rendered piece of north-south route 6 (segments + junctions matching its color)
    # must stay near x = ox instead of detouring west along the wide parallel corridor.
    ns_features = [
        f for f in geojson["features"] if f["properties"].get("stroke", "").lower() == "#009933"
    ]
    assert ns_features
    max_west_excursion = max(
        ox - utm17(lon, lat)[0]
        for f in ns_features
        for lon, lat in f["geometry"]["coordinates"]
    )
    assert max_west_excursion < 30.0, f"Perpendicular route detoured {max_west_excursion:.1f}m west"


def test_branch_convergence_straight_and_right_turn_does_not_self_cross():
    """Route branching straight (shifted) and turning right at a T-junction must not cross itself."""
    from itertools import combinations

    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4981, 43.4529)

    # Mirror King/Francis: stem from west carries 301, 91, 7; east branch adds 8 and 204
    # (pushing 301 south), while 301 also branches south onto Francis St.
    shapes_utm = {
        "r301_straight": LineString([(ox - 250.0, oy), (ox + 250.0, oy)]),
        "r301_south": LineString([(ox - 250.0, oy), (ox, oy), (ox, oy - 200.0)]),
        "r91": LineString([(ox - 250.0, oy), (ox + 250.0, oy)]),
        "r7": LineString([(ox - 250.0, oy), (ox + 250.0, oy)]),
        "r204_e": LineString([(ox, oy + 180.0), (ox, oy), (ox + 250.0, oy)]),
        "r8_e": LineString([(ox, oy + 180.0), (ox, oy), (ox + 250.0, oy)]),
    }
    terminals = [
        Point(pt)
        for ls in shapes_utm.values()
        for pt in (ls.coords[0], ls.coords[-1])
    ]
    G = nt.getNetworkTopology(
        list(shapes_utm.values()),
        thickness=8.0,
        minInnerPerimeter=150.0,
        splitAtTeriminals=terminals,
        turnThreshold=10.0,
    )
    paths = nt.getMatchedRoutes(shapes_utm, G, increment=50, scope=35)
    paths = pruneSpuriousReversals(paths, G, shapes_utm)
    G, paths = mergeColinearPassthroughs(G, paths)

    lon_min, lat_min = utm17(ox - 300.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 300.0, oy + 300.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "301", "route_color": "006BB7"},
                {"route_id": "91", "route_color": "CC0000"},
                {"route_id": "7", "route_color": "009933"},
                {"route_id": "204", "route_color": "886600"},
                {"route_id": "8", "route_color": "AA00AA"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "301", "trip_id": "t1", "shape_id": "r301_straight", "block_id": ""},
                {"route_id": "301", "trip_id": "t2", "shape_id": "r301_south", "block_id": ""},
                {"route_id": "91", "trip_id": "t3", "shape_id": "r91", "block_id": ""},
                {"route_id": "7", "trip_id": "t4", "shape_id": "r7", "block_id": ""},
                {"route_id": "204", "trip_id": "t5", "shape_id": "r204_e", "block_id": ""},
                {"route_id": "8", "trip_id": "t6", "shape_id": "r8_e", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("7", "200-299", "301"))},
        {"7": {}, "201": {}, "204": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    )
    geojson = (
        SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
        .build_scene()
        .to_geojson()
    )
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"

    r301_lines = [
        LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
        for f in geojson["features"]
        if f["properties"].get("stroke", "").lower() == "#006bb7"
    ]
    assert len(r301_lines) >= 4
    for l1, l2 in combinations(r301_lines, 2):
        assert not l1.crosses(l2), "Route 301 branches crossed each other"


def test_branch_convergence_straight_and_wide_turning_bundle_does_not_self_cross():
    """Single-route straight branch meeting a wide multi-route turning bundle must not self-cross."""
    from itertools import combinations

    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4963, 43.4523)

    # Mirror Central Station / King & Water: 5-route bundle turns north from west stem,
    # while route 91 also continues straight east alone.
    shapes_utm = {
        "r91_north": LineString([(ox - 200.0, oy), (ox, oy), (ox, oy + 200.0)]),
        "r91_east": LineString([(ox - 200.0, oy), (ox + 200.0, oy)]),
        "r8": LineString([(ox - 200.0, oy), (ox, oy), (ox, oy + 200.0)]),
        "r7": LineString([(ox - 200.0, oy), (ox, oy), (ox, oy + 200.0)]),
        "r204": LineString([(ox - 200.0, oy), (ox, oy), (ox, oy + 200.0)]),
        "r301": LineString([(ox - 200.0, oy), (ox, oy), (ox, oy + 200.0)]),
    }
    terminals = [
        Point(pt)
        for ls in shapes_utm.values()
        for pt in (ls.coords[0], ls.coords[-1])
    ]
    G = nt.getNetworkTopology(
        list(shapes_utm.values()),
        thickness=8.0,
        minInnerPerimeter=150.0,
        splitAtTeriminals=terminals,
        turnThreshold=10.0,
    )
    paths = nt.getMatchedRoutes(shapes_utm, G, increment=50, scope=35)
    paths = pruneSpuriousReversals(paths, G, shapes_utm)
    G, paths = mergeColinearPassthroughs(G, paths)

    lon_min, lat_min = utm17(ox - 250.0, oy - 250.0, inverse=True)
    lon_max, lat_max = utm17(ox + 250.0, oy + 250.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "91", "route_color": "CC0000"},
                {"route_id": "8", "route_color": "AA00AA"},
                {"route_id": "7", "route_color": "009933"},
                {"route_id": "204", "route_color": "886600"},
                {"route_id": "301", "route_color": "006BB7"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "91", "trip_id": "t1", "shape_id": "r91_north", "block_id": ""},
                {"route_id": "91", "trip_id": "t2", "shape_id": "r91_east", "block_id": ""},
                {"route_id": "8", "trip_id": "t3", "shape_id": "r8", "block_id": ""},
                {"route_id": "7", "trip_id": "t4", "shape_id": "r7", "block_id": ""},
                {"route_id": "204", "trip_id": "t5", "shape_id": "r204", "block_id": ""},
                {"route_id": "301", "trip_id": "t6", "shape_id": "r301", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("7", "200-299", "301"))},
        {"7": {}, "201": {}, "204": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    )
    geojson = (
        SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
        .build_scene()
        .to_geojson()
    )
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"

    r91_lines = [
        LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
        for f in geojson["features"]
        if f["properties"].get("stroke", "").lower() == "#cc0000"
    ]
    assert len(r91_lines) >= 4
    for l1, l2 in combinations(r91_lines, 2):
        if not l1.crosses(l2):
            continue
        # A fillet branching off a sibling curve attaches at an endpoint on the
        # sibling's interior; floating-point / WGS84 round-trip (~1e-9 m) can
        # flip Shapely's touches() to crosses() right at that attachment point.
        inter = l1.intersection(l2)
        pts = (
            [inter]
            if inter.geom_type == "Point"
            else list(inter.geoms)
            if inter.geom_type == "MultiPoint"
            else []
        )
        endpoints = (
            Point(l1.coords[0]),
            Point(l1.coords[-1]),
            Point(l2.coords[0]),
            Point(l2.coords[-1]),
        )
        assert pts and all(
            min(pt.distance(ep) for ep in endpoints) < 1e-3 for pt in pts
        ), "Route 91 branches crossed each other"


def test_route_style_rules_cascading_widths_and_colors():
    meta = {
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3, "route_color": "009900"},
        "201": {"route_id": "201", "route_short_name": "201", "route_type": 3, "route_color": None},
        "opaque_ion": {"route_id": "opaque_ion", "route_short_name": "301", "route_type": 0, "route_color": "E11D48"},
        "6": {"route_id": "6", "route_short_name": "6", "route_type": 3, "route_color": "112233"},
    }
    style = StyleConfig(
        thickness=3.0,
        spacing=1.0,
        min_radius=3.0,
        fallback_color="666666",
        route_rules=(
            RouteStyleRule(groups=("rail",), width_multiplier=2.5, color="ff0000"),
            RouteStyleRule(groups=("rapid",), width_multiplier=2.0),
            RouteStyleRule(groups=("king",), width=7.5),
        ),
    )
    groups = ResolvedRouteGroups.from_metadata(
        {
            "rail": RouteGroupConfig(route_types=(0, 1, 2)),
            "rapid": RouteGroupConfig(routes=("7", "200-299", "301")),
            "king": RouteGroupConfig(routes=("7",)),
        },
        meta,
    )
    widths, colors = resolve_route_styles(meta, style, route_groups=groups)
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=2.0, route_widths=widths)

    assert cfg.route_line_thickness("7") == 7.5
    assert cfg.route_line_thickness("201") == 6.0
    assert cfg.route_total_thickness("201") == (6.0 + 1.0) * 2.0
    assert cfg.route_line_thickness("opaque_ion") == 6.0
    assert cfg.route_line_thickness("6") == 3.0
    assert cfg.route_total_thickness("6") == cfg.total_thickness

    # Color cascaded from rule 1 for opaque_ion, GTFS for 7 and 6, fallback for 201.
    assert colors["opaque_ion"] == "ff0000"
    assert colors["7"] == "009900"
    assert colors["201"] == "666666"
    assert colors["6"] == "112233"

    # Canonical 512 px MapLibre numbering: z_ML=14 matches legacy z_256=15; z_ML=12 matches z_256=13.
    legacy_grt_px = 156543.03392 * math.cos(math.radians(43.45)) / (2.0 ** 15)
    legacy_metrolinx_px = 156543.03392 * math.cos(math.radians(43.7)) / (2.0 ** 13)
    assert math.isclose(pixel_size_for_zoom(43.45, 14), legacy_grt_px, rel_tol=1e-6)
    assert math.isclose(pixel_size_for_zoom(43.7, 12), legacy_metrolinx_px, rel_tol=1e-6)

    resolved = LayoutConfig.from_style(style, meta, latitude=43.45, route_groups=groups)
    assert math.isclose(resolved.pixel_size, pixel_size_for_zoom(43.45, 14.0))
    assert math.isclose(resolved.min_radius, style.min_radius * resolved.pixel_size)
    assert math.isclose(resolved.max_angle, math.radians(style.max_angle))
    assert resolved.route_line_thickness("7") == 7.5
    assert resolved.route_hex_color("opaque_ion") == "#ff0000"
    assert resolved.route_hex_color("unknown_route") == "#666666"
    assert resolved.station_marker == style.station_marker

    zoomed_out = LayoutConfig.from_style(
        style, meta, latitude=43.45, reference_zoom=12, route_groups=groups
    )
    assert math.isclose(zoomed_out.pixel_size, resolved.pixel_size * 4.0)
    assert math.isclose(zoomed_out.min_radius, style.min_radius * zoomed_out.pixel_size)

    try:
        resolve_route_styles(
            meta,
            StyleConfig(route_rules=(RouteStyleRule(groups=("missing",), width=5.0),)),
            route_groups=groups,
        )
    except ConfigError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("Expected ConfigError for unknown Route Group")


def test_obtuse_bend_with_offset_shift_does_not_overtrim_one_leg():
    """A gentle ~23 deg bend with a lateral offset shift must not push the corner far down one leg."""
    e_sw = (1, 2, 0)
    e_ne = (1, 3, 0)
    n_sw1, n_sw2 = (1, e_sw), (2, e_sw)
    n_ne1, n_ne2 = (1, e_ne), (3, e_ne)

    g = nx.Graph()
    g.add_node(n_sw1, order=[n_ne1])
    g.add_node(n_sw2, order=[])
    g.add_node(n_ne1, order=[n_sw1])
    g.add_node(n_ne2, order=[])
    g.add_edge(
        n_sw1,
        n_sw2,
        junction=False,
        geom=LineString([(0.0, 0.0), (-50.6, -86.3)]),
        offsets={"20": -20.8},
    )
    g.add_edge(
        n_ne1,
        n_ne2,
        junction=False,
        geom=LineString([(0.0, 0.0), (80.4, 59.5)]),
        offsets={"20": 0.0},
    )
    g.add_edge(n_sw1, n_ne1, junction=True, routes={"20": [("t1", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=float(np.deg2rad(20.0)))
    trim_sw = calc_edge_trim(g, n_sw1, g.edges[n_sw1, n_sw2], cfg)
    trim_ne = calc_edge_trim(g, n_ne1, g.edges[n_ne1, n_ne2], cfg)
    assert trim_sw < 20.0, f"SW leg over-trimmed to {trim_sw:.1f}m"
    assert trim_ne > 0.0, "NE leg should share the transition trim"


def test_obtuse_crossing_maintains_clearance_around_turning_corner():
    """Route crossing an intersection on a slight bend must not cross or pinch an adjacent turning route."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4865, 43.4511)

    # Mirror Frederick & Weber: Route 20 crosses Weber with a ~23 deg bend from Frederick NE to SW,
    # while Routes 1 and 8 turn from Weber SE onto Frederick SW and Route 4 turns from Weber NW.
    p_sw = (ox - 120.0 * 0.506, oy - 120.0 * 0.863)
    p_ne = (ox + 180.0 * 0.804, oy + 180.0 * 0.595)
    p_se = (ox + 180.0 * 0.851, oy - 180.0 * 0.526)
    p_nw = (ox - 140.0 * 0.872, oy + 140.0 * 0.489)
    p_mid = (ox, oy)

    shapes_utm = {
        "r20": LineString([p_ne, p_mid, p_sw]),
        "r1": LineString([p_se, p_mid, p_sw]),
        "r8": LineString([p_se, p_mid, p_sw]),
        "r4": LineString([p_nw, p_mid, p_sw]),
    }
    terminals = [
        Point(pt)
        for ls in shapes_utm.values()
        for pt in (ls.coords[0], ls.coords[-1])
    ]
    G = nt.getNetworkTopology(
        list(shapes_utm.values()),
        thickness=8.0,
        minInnerPerimeter=150.0,
        splitAtTeriminals=terminals,
        turnThreshold=10.0,
    )
    paths = nt.getMatchedRoutes(shapes_utm, G, increment=50, scope=35)
    paths = pruneSpuriousReversals(paths, G, shapes_utm)
    G, paths = mergeColinearPassthroughs(G, paths)

    lon_min, lat_min = utm17(ox - 250.0, oy - 250.0, inverse=True)
    lon_max, lat_max = utm17(ox + 250.0, oy + 250.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "20", "route_color": "0077CC"},
                {"route_id": "1", "route_color": "0033AA"},
                {"route_id": "8", "route_color": "CC0077"},
                {"route_id": "4", "route_color": "009933"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "20", "trip_id": "t20", "shape_id": "r20", "block_id": ""},
                {"route_id": "1", "trip_id": "t1", "shape_id": "r1", "block_id": ""},
                {"route_id": "8", "trip_id": "t8", "shape_id": "r8", "block_id": ""},
                {"route_id": "4", "trip_id": "t4", "shape_id": "r4", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("7", "200-299", "301"))},
        {"7": {}, "201": {}, "204": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    )
    geojson = (
        SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
        .build_scene()
        .to_geojson()
    )
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"

    r20_lines = [
        LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
        for f in geojson["features"]
        if f["properties"].get("stroke", "").lower() == "#0077cc"
    ]
    r1_lines = [
        LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
        for f in geojson["features"]
        if f["properties"].get("stroke", "").lower() == "#0033aa"
    ]
    assert r20_lines and r1_lines
    min_dist = min(l20.distance(l1) for l20 in r20_lines for l1 in r1_lines)
    assert min_dist >= 10.0, f"Route 20 came within {min_dist:.2f}m of Route 1 at corner"


def test_pinched_middle_route_widens_smaller_turning_corner():
    """A straight route squeezed between two opposite turning corners widens the smaller turn."""

    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.5455, 43.4740)

    # Mirror Columbia & Hagey:
    # - Route 9 turns from Hagey NNW onto Columbia ENE (1-route turn)
    # - Route 91 goes straight from Hagey NNW to Hagey SSE
    # - Routes 13, 201, 31 turn from Columbia WSW onto Hagey SSE (3-route turn)
    p_mid = (ox, oy)
    p_nnw = (ox - 250.0 * 0.448, oy + 250.0 * 0.894)
    p_sse = (ox + 250.0 * 0.454, oy - 250.0 * 0.891)
    p_ene = (ox + 250.0 * 0.902, oy + 250.0 * 0.432)
    p_wsw = (ox - 250.0 * 0.895, oy - 250.0 * 0.446)

    shapes_utm = {
        "r9": LineString([p_nnw, p_mid, p_ene]),
        "r91": LineString([p_nnw, p_mid, p_sse]),
        "r13": LineString([p_wsw, p_mid, p_sse]),
        "r201": LineString([p_wsw, p_mid, p_sse]),
        "r31": LineString([p_wsw, p_mid, p_sse]),
    }
    terminals = [
        Point(pt)
        for ls in shapes_utm.values()
        for pt in (ls.coords[0], ls.coords[-1])
    ]
    G = nt.getNetworkTopology(
        list(shapes_utm.values()),
        thickness=8.0,
        minInnerPerimeter=150.0,
        splitAtTeriminals=terminals,
        turnThreshold=10.0,
    )
    paths = nt.getMatchedRoutes(shapes_utm, G, increment=50, scope=35)
    paths = pruneSpuriousReversals(paths, G, shapes_utm)
    G, paths = mergeColinearPassthroughs(G, paths)

    lon_min, lat_min = utm17(ox - 300.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 300.0, oy + 300.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "9", "route_color": "66AA00"},
                {"route_id": "91", "route_color": "CC0033"},
                {"route_id": "13", "route_color": "008888"},
                {"route_id": "201", "route_color": "006633"},
                {"route_id": "31", "route_color": "0044AA"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "9", "trip_id": "t9", "shape_id": "r9", "block_id": ""},
                {"route_id": "91", "trip_id": "t91", "shape_id": "r91", "block_id": ""},
                {"route_id": "13", "trip_id": "t13", "shape_id": "r13", "block_id": ""},
                {"route_id": "201", "trip_id": "t201", "shape_id": "r201", "block_id": ""},
                {"route_id": "31", "trip_id": "t31", "shape_id": "r31", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("7", "200-299", "301"))},
        {"7": {}, "201": {}, "204": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    )
    geojson = (
        SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
        .build_scene()
        .to_geojson()
    )
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"

    def route_lines(color):
        return [
            LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
            for f in geojson["features"]
            if f["properties"].get("stroke", "").lower() == color
        ]

    r9_lines = route_lines("#66aa00")
    r91_lines = route_lines("#cc0033")
    r13_lines = route_lines("#008888")
    assert r9_lines and r91_lines and r13_lines
    min_9_91 = min(a.distance(b) for a in r9_lines for b in r91_lines)
    min_91_13 = min(a.distance(b) for a in r91_lines for b in r13_lines)
    assert min_9_91 >= 10.0, f"Route 91 pinched against Route 9 ({min_9_91:.2f}m)"
    assert min_91_13 >= 10.0, f"Route 91 pinched against Route 13 ({min_91_13:.2f}m)"


def test_opposite_turning_corners_widen_smaller_bundle_without_middle_route():
    """Two opposite turning corners at a 4-way intersection widen the smaller corner so they do not overlap."""

    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.54637, 43.47474)

    # Mirror Columbia & Hagey without a middle route separating 9 and 13:
    # - Route 9 turns from Hagey NNW onto Columbia ENE (1-route turn)
    # - Routes 13, 201, 31 turn from Columbia WSW onto Hagey SSE (3-route turn with thick 201)
    p_mid = (ox, oy)
    p_nnw = (ox - 250.0 * 0.448, oy + 250.0 * 0.894)
    p_sse = (ox + 250.0 * 0.454, oy - 250.0 * 0.891)
    p_ene = (ox + 250.0 * 0.902, oy + 250.0 * 0.432)
    p_wsw = (ox - 250.0 * 0.895, oy - 250.0 * 0.446)

    G = nx.MultiDiGraph()
    coords = {1: p_mid, 2: p_nnw, 3: p_ene, 4: p_wsw, 5: p_sse}
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (1, 3), (1, 4), (1, 5)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "r9": [(2, 1, 0), (1, 3, 0)],
        "r13": [(4, 1, 0), (1, 5, 0)],
        "r201": [(4, 1, 0), (1, 5, 0)],
        "r31": [(4, 1, 0), (1, 5, 0)],
    }
    lon_min, lat_min = utm17(ox - 300.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 300.0, oy + 300.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [
                {"route_id": "9", "route_color": "66AA00"},
                {"route_id": "13", "route_color": "008888"},
                {"route_id": "201", "route_color": "006633"},
                {"route_id": "31", "route_color": "0044AA"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "9", "trip_id": "t9", "shape_id": "r9", "block_id": ""},
                {"route_id": "13", "trip_id": "t13", "shape_id": "r13", "block_id": ""},
                {"route_id": "201", "trip_id": "t201", "shape_id": "r201", "block_id": ""},
                {"route_id": "31", "trip_id": "t31", "shape_id": "r31", "block_id": ""},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("7", "200-299", "301"))},
        {"7": {}, "201": {}, "204": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    )
    geojson = (
        SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
        .build_scene()
        .to_geojson()
    )
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"

    def route_lines(color):
        return [
            LineString([utm17(lon, lat) for lon, lat in f["geometry"]["coordinates"]])
            for f in geojson["features"]
            if f["properties"].get("stroke", "").lower() == color
        ]

    r9_lines = route_lines("#66aa00")
    r13_lines = route_lines("#008888")
    assert r9_lines and r13_lines
    min_9_13 = min(a.distance(b) for a in r9_lines for b in r13_lines)
    assert min_9_13 >= 11.0, f"Route 9 overlaps or crowds Route 13 ({min_9_13:.2f}m)"


def test_pinched_corners_ignores_shared_exit_arm_on_y_junction():
    """On a 3-way Y-junction, two turning curves sharing the same exit arm must not trigger corner widening."""
    e_se = (1, 2, 0)
    e_sw = (2, 3, 0)
    e_nw = (4, 2, 0)
    n_se = (2, e_se)
    n_sw = (2, e_sw)
    n_nw = (2, e_nw)

    g = nx.Graph()
    g.add_node((1, e_se), order=[], trim=0.0)
    g.add_node((3, e_sw), order=[], trim=0.0)
    g.add_node((4, e_nw), order=[], trim=0.0)
    g.add_node(n_se, order=[n_nw, n_sw], trim=17.0)
    g.add_node(n_sw, order=[n_se, n_nw], trim=28.0)
    g.add_node(n_nw, order=[n_sw, n_se], trim=10.0)

    # Mirror Old Carriage & Homer Watson: 3-way Y-junction where 201 (SE->NW) and 76 (SW->NW)
    # both exit onto the same NW arm, while 10 runs SE->SW.
    g.add_edge((1, e_se), n_se, junction=False, geom=LineString([(300.0, -75.0), (0.0, 0.0)]),
               sequence=["201", "10", "16"], offsets={"201": -16.5, "10": 0.0, "16": 13.9}, width=47.0)
    g.add_edge(n_sw, (3, e_sw), junction=False, geom=LineString([(0.0, 0.0), (-60.0, -60.0), (-200.0, -90.0)]),
               sequence=["10", "76", "16"], offsets={"10": -13.9, "76": 0.0, "16": 13.9}, width=41.6)
    g.add_edge((4, e_nw), n_nw, junction=False, geom=LineString([(-120.0, 300.0), (0.0, 0.0)]),
               sequence=["76", "201"], offsets={"76": -8.25, "201": 8.25}, width=33.0)

    g.add_edge(n_se, n_sw, junction=True, routes={"10": [("t1", 1)], "16": [("t2", 1)]})
    g.add_edge(n_se, n_nw, junction=True, routes={"201": [("t3", 1)]})
    g.add_edge(n_sw, n_nw, junction=True, routes={"76": [("t4", 1)]})

    cfg = LayoutConfig(
        thickness=3,
        spacing=1,
        pixel_size=3.47,
        min_radius=10.0,
        max_angle=float(np.deg2rad(20.0)),
    )
    resolve_pinched_corners(g, cfg)

    assert g.edges[n_sw, n_nw].get("extra_radius", 0.0) == 0.0
    assert g.nodes[n_sw]["trim"] == 28.0
    assert g.nodes[n_nw]["trim"] == 10.0


def test_resolve_corner_overshoots_fixes_inner_route_when_simplification_sharpens_bend():
    """Post-trim simplification sharpening a corner must not leave the innermost route overshooting."""
    eA = (1, 2, 0)
    eB = (0, 2, 0)
    a1, a2 = (1, eA), (2, eA)
    b0, b2 = (0, eB), (2, eB)

    # Mirror Ring Rd northern corner (7102000020034):
    # Edge A approaches node 2 with a short gentler final segment that simplification drops after trimming,
    # sharpening the corner from ~131 deg to ~120 deg.
    g = nx.Graph()
    g.add_node(a1, order=[], trim=42.2)
    g.add_node(a2, order=[b2], trim=19.4)
    g.add_node(b2, order=[a2], trim=19.4)
    g.add_node(b0, order=[], trim=33.5)

    seq = ["91", "13", "201", "31", "30"]
    offsets_A = {"91": -32.94, "13": -19.07, "201": 0.0, "31": 19.07, "30": 32.94}
    offsets_B = {"30": -32.94, "31": -19.07, "201": 0.0, "13": 19.07, "91": 32.94}
    g.add_edge(
        a1,
        a2,
        junction=False,
        geom=LineString(
            [(537047.0, 4813511.1), (536994.8, 4813615.2), (536978.1, 4813635.7), (536932.7, 4813656.8)]
        ),
        sequence=seq,
        offsets=offsets_A,
    )
    g.add_edge(
        b0,
        b2,
        junction=False,
        geom=LineString([(536725.8, 4813566.3), (536932.7, 4813656.8)]),
        sequence=list(reversed(seq)),
        offsets=offsets_B,
    )
    g.add_edge(a2, b2, junction=True, routes={r: [("t", 1)] for r in seq})

    cfg = LayoutConfig(
        thickness=3,
        spacing=1,
        pixel_size=13.87 / 4.0,
        min_radius=10.0,
        max_angle=float(np.deg2rad(20.0)),
    )
    resolve_corner_overshoots(g, cfg)

    # Both legs should be trimmed further so all 5 routes use concentric circular arcs (used_fallback=False).
    assert g.nodes[a2]["trim"] > 20.0
    assert g.nodes[b2]["trim"] > 20.0

    from ..util import getDirection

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
    assert len(curves) == 5
    by_route = {info["routeA"]: info for info in curves.values()}
    # All 5 routes must curve smoothly forward (no 2-point backwards stub) with monotonic lengths.
    for r in seq:
        info = by_route[r]
        assert len(info["pts"]) >= 5, f"Route {r} collapsed to straight stub"
        assert info["ls"].is_simple
        chord = info["ptB"] - info["ptA"]
        u_chord = chord / np.linalg.norm(chord)
        assert float(np.dot(-info["dA"], u_chord)) > 0.3, f"Route {r} reversed at start"
        assert float(np.dot(info["dB"], u_chord)) > 0.3, f"Route {r} reversed at end"
    lengths = [by_route[r]["ls"].length for r in reversed(seq)]
    assert lengths == sorted(lengths), f"Expected monotonic lengths from inner to outer, got {lengths}"


def test_separate_parallel_corridors_pushes_smaller_path_away_from_wide_bundle():
    """A single-route parallel road crowded by a wide bundle is pushed out to ~1.75x spacing."""
    e_wide = (1, 2, 0)
    e_small = (3, 4, 0)
    w1, w2 = (1, e_wide), (2, e_wide)
    s1, s2 = (3, e_small), (4, e_small)

    g = nx.Graph()
    for n in (w1, w2, s1, s2):
        g.add_node(n, order=[])
    # Wide 3-route corridor (width=52m) along x=0, smaller 1-route corridor (width=13.87m)
    # running parallel only 22m to the west (closer than half-widths + 0.75*totalThickness = 43.3m).
    g.add_edge(
        w1,
        w2,
        junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 300.0)]),
        sequence=["202", "29", "12"],
        width=52.0,
    )
    g.add_edge(
        s1,
        s2,
        junction=False,
        geom=LineString([(-22.0, 0.0), (-22.0, 300.0)]),
        sequence=["30"],
        width=13.87,
    )

    separate_parallel_corridors(g, LayoutConfig(pixel_size=13.87 / 4.0))

    wide_geom = g.edges[w1, w2]["geom"]
    small_geom = g.edges[s1, s2]["geom"]
    # Wide corridor stays anchored at x=0; smaller corridor bows west at its midpoint to >= 40m clearance.
    assert wide_geom.coords[0][0] == 0.0 and wide_geom.coords[-1][0] == 0.0
    mid_pt = small_geom.interpolate(0.5, normalized=True)
    assert mid_pt.distance(wide_geom) >= 40.0, f"Expected >= 40m separation, got {mid_pt.distance(wide_geom):.1f}m"


def test_separate_parallel_corridors_ignores_adjacent_corridor_linked_by_submeter_stub():
    """A sub-1m intersection stub must keep its incident intersection fixed and exclude adjacent wide arms."""
    e_stub = (1, 2, 0)
    e_wide = (2, 3, 0)
    e_small = (1, 4, 0)
    e_other = (1, 5, 0)

    g = nx.Graph()
    for ek in (e_stub, e_wide, e_small, e_other):
        g.add_node((ek[0], ek), order=[])
        g.add_node((ek[1], ek), order=[])

    # Node 1 and node 2 are 0.6m apart at a T-intersection (like Franklin/Ottawa or Langs/Hespeler).
    g.add_edge((1, e_stub), (2, e_stub), junction=False, geom=LineString([(0.0, 0.0), (0.6, 0.0)]), width=30.0)
    g.add_edge((2, e_wide), (3, e_wide), junction=False, geom=LineString([(0.6, 0.0), (300.0, 0.0)]), width=40.0)
    g.add_edge((1, e_small), (4, e_small), junction=False, geom=LineString([(0.0, 0.0), (200.0, -80.0)]), width=13.87)
    g.add_edge((1, e_other), (5, e_other), junction=False, geom=LineString([(0.0, 0.0), (-200.0, 0.0)]), width=20.0)

    separate_parallel_corridors(g, LayoutConfig(pixel_size=13.87 / 4.0))

    # Neither the intersection vertex (0, 0) nor the small approach should be pushed away from e_wide.
    small_geom = g.edges[(1, e_small), (4, e_small)]["geom"]
    assert small_geom.coords[0] == (0.0, 0.0)
    assert len(small_geom.coords) == 2


def test_separate_parallel_corridors_separates_disjoint_routes_linked_by_cross_street():
    """Two disjoint-route parallel corridors linked by a >= 20m cross-street should still separate."""
    e_cross = (1, 2, 0)
    e_wide = (1, 3, 0)
    e_small = (2, 4, 0)

    g = nx.Graph()
    for ek in (e_cross, e_wide, e_small):
        g.add_node((ek[0], ek), order=[])
        g.add_node((ek[1], ek), order=[])

    g.add_edge(
        (1, e_cross),
        (2, e_cross),
        junction=False,
        geom=LineString([(0.0, 0.0), (27.0, 0.0)]),
        width=80.0,
        sequence=["201", "31", "13", "91", "30"],
    )
    g.add_edge(
        (1, e_wide),
        (3, e_wide),
        junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 200.0)]),
        width=80.0,
        sequence=["201", "31", "13", "91", "30"],
    )
    g.add_edge(
        (2, e_small),
        (4, e_small),
        junction=False,
        geom=LineString([(27.0, 0.0), (27.0, 260.0)]),
        width=24.3,
        sequence=["301"],
    )

    separate_parallel_corridors(g, LayoutConfig(pixel_size=13.87 / 4.0))

    wide_geom = g.edges[(1, e_wide), (3, e_wide)]["geom"]
    small_geom = g.edges[(2, e_small), (4, e_small)]["geom"]
    mid_pt = small_geom.interpolate(0.5, normalized=True)
    assert mid_pt.distance(wide_geom) >= 50.0, (
        f"Expected >= 50m separation between disjoint parallel corridors, got {mid_pt.distance(wide_geom):.1f}m"
    )


def test_separate_parallel_corridors_blends_degree2_node_push_without_elbow():
    """Pushing a movable degree-2 node on a curved ramp blends smoothly along incident edges without an outward elbow."""
    e_wide = (1, 2, 0)
    e_r1 = (3, 4, 0)
    e_r2 = (4, 5, 0)
    e_r3 = (5, 6, 0)

    g = nx.Graph()
    for ek in (e_wide, e_r1, e_r2, e_r3):
        g.add_node((ek[0], ek), order=[])
        g.add_node((ek[1], ek), order=[])

    # Mirror Sportsworld Dr (wide bundle) next to Highway 8 circular on-ramp (e_r1 -> e_r2 -> e_r3).
    g.add_edge((1, e_wide), (2, e_wide), junction=False,
               geom=LineString([(97.9, 90.0), (56.4, 3.8)]), width=90.1)
    g.add_edge((3, e_r1), (4, e_r1), junction=False,
               geom=LineString([(45.3, -1.1), (53.4, 63.3)]), width=24.3)
    g.add_edge((4, e_r2), (5, e_r2), junction=False,
               geom=LineString([(53.4, 63.3), (45.6, 91.3), (20.9, 117.1)]), width=24.3)
    # Short third leg (< 60m) keeps node 5 fixed, just like on the Sportsworld ramp.
    g.add_edge((5, e_r3), (6, e_r3), junction=False,
               geom=LineString([(20.9, 117.1), (-7.7, 123.7)]), width=24.3)

    separate_parallel_corridors(g, LayoutConfig(pixel_size=13.87 / 4.0))

    geom_r2 = g.edges[(4, e_r2), (5, e_r2)]["geom"]
    # Before fix, an unblended interior point stuck out to x=33.2 while endpoints were at x~18-21.
    max_x = max(pt[0] for pt in geom_r2.coords)
    assert max_x <= 25.0, f"Expected smooth ramp without outward elbow, got coords={list(geom_r2.coords)}"


def test_separate_parallel_corridors_ignores_short_wide_stub_that_will_collapse():
    """A short wide terminal/intersection stub (shorter than its own width) must not push a parallel highway."""
    e_stub = (1, 2, 0)
    e_hwy = (3, 4, 0)

    g = nx.Graph()
    for ek in (e_stub, e_hwy):
        g.add_node((ek[0], ek), order=[])
        g.add_node((ek[1], ek), order=[])

    # Mirror Sportsworld Station's 55.6m x 90m-wide loop stub next to Highway 8 eastbound (540m).
    g.add_edge((1, e_stub), (2, e_stub), junction=False,
               geom=LineString([(0.0, -45.0), (55.0, -45.0)]), width=90.1)
    g.add_edge((3, e_hwy), (4, e_hwy), junction=False,
               geom=LineString([(-200.0, 0.0), (300.0, 0.0)]), width=24.3)

    separate_parallel_corridors(g, LayoutConfig(pixel_size=13.87 / 4.0))

    hwy_geom = g.edges[(3, e_hwy), (4, e_hwy)]["geom"]
    assert all(abs(y) < 1e-6 for _, y in hwy_geom.coords)


def test_apply_edge_collapses_preserves_block_turnaround_across_chained_collapses():
    """Same-route block turnaround survives collapsing short edges on both sides of the hub."""
    # Chain: 1 --e0-- 2 --e1-- 3 (turnaround hub) --e2-- 4 --e3-- 5
    # Plus an unrelated branch 2 --e_other-- 6 carrying a different trip of route "205".
    G = nx.MultiDiGraph()
    coords = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        3: (120.0, 0.0),
        4: (140.0, 0.0),
        5: (240.0, 0.0),
        6: (100.0, 100.0),
    }
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 5), (2, 6)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    paths = {
        "in_shape": [(1, 2, 0), (2, 3, 0)],
        "out_shape": [(3, 4, 0), (4, 5, 0)],
        "other_shape": [(6, 2, 0)],
    }
    trips_df = pd.DataFrame(
        [
            {"route_id": "205", "trip_id": "t_in", "shape_id": "in_shape", "block_id": "b1"},
            {"route_id": "205", "trip_id": "t_out", "shape_id": "out_shape", "block_id": "b1"},
            {"route_id": "205", "trip_id": "t_other", "shape_id": "other_shape", "block_id": "b2"},
        ]
    )
    stop_times_df = pd.DataFrame(
        [
            {"trip_id": "t_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t_out", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "t_other", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
        ]
    )
    schedule = SimpleNamespace(trips=trips_df, stop_times=stop_times_df, routes=pd.DataFrame())

    tg = TransitGraph(G, paths, schedule)
    e0, e1, e2, e3, e_other = (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (2, 6, 0)

    # _linkBlocks should record both t_in and t_out plus the block_pairs entry at hub 3.
    hub_junc = tg.graph.edges[(3, e1), (3, e2)]
    hub_tids = {t[0] for t in hub_junc["routes"]["205"]}
    assert hub_tids == {"t_in", "t_out"}
    assert ("t_in", "t_out") in hub_junc["block_pairs"]["205"]

    # Collapse e1 (inbound approach to hub): turnaround must survive on (2, e0) <-> (3, e2).
    apply_edge_collapses(tg.graph, [((2, e1), (3, e1))])
    assert "205" in tg.graph.edges[(2, e0), (3, e2)]["routes"]
    # Unrelated branch e_other (t_other) must NOT be falsely linked to outbound e2.
    assert "205" not in tg.graph.edges[(2, e_other), (3, e2)]["routes"]

    # Collapse e2 (outbound departure from hub): turnaround must STILL survive on (2, e0) <-> (4, e3).
    apply_edge_collapses(tg.graph, [((3, e2), (4, e2))])
    assert "205" in tg.graph.edges[(2, e0), (4, e3)]["routes"]
    assert "205" not in tg.graph.edges[(2, e_other), (4, e3)]["routes"]


def _graph_with_shared_loop_entry(paths):
    """Highway 1, street 6 and loop 3-4-5 meeting at the short link 2-3, as at Highway 8 and King."""
    coords = {
        1: (300.0, 0.0),
        2: (20.0, 0.0),
        3: (0.0, 0.0),
        4: (-200.0, 300.0),
        5: (100.0, 300.0),
        6: (0.0, -300.0),
    }
    G = nx.MultiDiGraph()
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 2), (6, 3)):
        for a, b in ((u, v), (v, u)):
            ls = LineString([coords[a], coords[b]])
            G.add_edge(a, b, key=0, geom=ls, length=ls.length, terminal=False)
    trips_df = pd.DataFrame(
        [{"route_id": "302", "trip_id": f"t_{sid}", "shape_id": sid} for sid in paths]
    )
    schedule = SimpleNamespace(trips=trips_df, stop_times=pd.DataFrame(), routes=pd.DataFrame())
    return TransitGraph(G, paths, schedule).graph


def test_apply_edge_collapses_does_not_bisect_loop_entered_and_left_over_same_edge():
    """A trip crossing a collapsed edge twice keeps its two crossings apart.

    Routes 206 and 302 cross the link where Highway 8 meets King before and after their loop.
    Joining the first crossing's way in to the second's way out drew a line across the loop.
    """
    # Highway -> link -> ramp -> King -> link again -> street.
    graph = _graph_with_shared_loop_entry(
        {"loop": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 2, 0), (2, 3, 0), (3, 6, 0)]}
    )
    link, highway, ramp = (2, 3, 0), (1, 2, 0), (3, 4, 0)
    loop_end, street = (2, 5, 0), (3, 6, 0)

    apply_edge_collapses(graph, [((2, link), (3, link))])

    assert "302" in graph.edges[(2, highway), (3, ramp)]["routes"]
    assert "302" in graph.edges[(2, loop_end), (3, street)]["routes"]
    assert "302" not in graph.edges[(2, loop_end), (3, ramp)]["routes"]
    assert "302" not in graph.edges[(2, highway), (3, street)]["routes"]


def test_apply_edge_collapses_keeps_crossings_apart_across_chained_collapses():
    """Merged junctions still know which crossing they came from when a neighbour collapses next."""
    graph = _graph_with_shared_loop_entry(
        {"loop": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 2, 0), (2, 3, 0), (3, 6, 0)]}
    )
    link, highway, ramp = (2, 3, 0), (1, 2, 0), (3, 4, 0)
    king, loop_end, street = (4, 5, 0), (2, 5, 0), (3, 6, 0)

    apply_edge_collapses(graph, [((2, link), (3, link))])
    apply_edge_collapses(graph, [((2, loop_end), (5, loop_end))])

    assert "302" in graph.edges[(5, king), (3, street)]["routes"]
    assert "302" not in graph.edges[(5, king), (3, ramp)]["routes"]
    assert "302" not in graph.edges[(5, king), (2, highway)]["routes"]


def test_link_head_to_tail_ends_closes_interlined_loop_and_survives_collapse():
    """A route whose arriving and departing dangling ends meet at a hub closes cleanly even without same-route blocks."""
    # Chain: 1 --e0-- 2 --e1-- 3 (hub) --e2-- 4
    # Route "61" has same-route block b_61 at hub 3 (so 61 is not dangling).
    # Route "36" is 100% interlined with 61 (b_a: 36_in -> 61_out; b_b: 61_in -> 36_out),
    # leaving 36 with one arriving dangling end and one departing dangling end at hub 3.
    G = nx.MultiDiGraph()
    coords = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (120.0, 0.0), 4: (220.0, 0.0)}
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    paths = {
        "in_shape": [(1, 2, 0), (2, 3, 0)],
        "out_shape": [(3, 4, 0)],
    }
    trips_df = pd.DataFrame(
        [
            {"route_id": "61", "trip_id": "t61_in", "shape_id": "in_shape", "block_id": "b_61"},
            {"route_id": "61", "trip_id": "t61_out", "shape_id": "out_shape", "block_id": "b_61"},
            {"route_id": "36", "trip_id": "t36_in", "shape_id": "in_shape", "block_id": "b_a"},
            {"route_id": "61", "trip_id": "t61_out2", "shape_id": "out_shape", "block_id": "b_a"},
            {"route_id": "61", "trip_id": "t61_in2", "shape_id": "in_shape", "block_id": "b_b"},
            {"route_id": "36", "trip_id": "t36_out", "shape_id": "out_shape", "block_id": "b_b"},
        ]
    )
    stop_times_df = pd.DataFrame(
        [
            {"trip_id": "t61_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t61_out", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "t36_in", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
            {"trip_id": "t61_out2", "arrival_time": "09:30:00", "departure_time": "09:30:00"},
            {"trip_id": "t61_in2", "arrival_time": "10:00:00", "departure_time": "10:00:00"},
            {"trip_id": "t36_out", "arrival_time": "10:30:00", "departure_time": "10:30:00"},
        ]
    )
    schedule = SimpleNamespace(trips=trips_df, stop_times=stop_times_df, routes=pd.DataFrame())

    tg = TransitGraph(G, paths, schedule)
    e0, e1, e2 = (1, 2, 0), (2, 3, 0), (3, 4, 0)

    # Route 36 should be closed head-to-tail across hub 3.
    hub_junc = tg.graph.edges[(3, e1), (3, e2)]
    assert "36" in hub_junc["routes"]
    assert ("t36_in", "t36_out") in hub_junc["block_pairs"]["36"]
    assert not tg._is_dangling_end("36", (3, e1))
    assert not tg._is_dangling_end("36", (3, e2))

    # Collapsing short approach edge e1 must preserve route 36 on the merged junction.
    apply_edge_collapses(tg.graph, [((2, e1), (3, e1))])
    assert "36" in tg.graph.edges[(2, e0), (3, e2)]["routes"]


def test_sort_routes_pushes_loop_crossings_to_branching_point():
    """Unavoidable loop-reversal crossings are pushed to the deg-3 branch node, keeping deg-2 loop bends crossing-free."""
    # Lollipop topology: stem 1 -- 2 (branch), loop 2 -- 3 -- 4 -- 2 with 3 routes going 1->2->3->4->2->1.
    G = nx.MultiDiGraph()
    coords = {1: (0.0, 0.0), 2: (0.0, 200.0), 3: (100.0, 300.0), 4: (-100.0, 300.0)}
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 2)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    paths = {
        "in_s": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "out_s": [(4, 2, 0), (2, 1, 0)],
    }
    trips_rows = []
    st_rows = []
    for r in ("3", "22", "205"):
        trips_rows.append({"route_id": r, "trip_id": f"{r}_in", "shape_id": "in_s", "block_id": f"b_{r}"})
        trips_rows.append({"route_id": r, "trip_id": f"{r}_out", "shape_id": "out_s", "block_id": f"b_{r}"})
        st_rows.append({"trip_id": f"{r}_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"})
        st_rows.append({"trip_id": f"{r}_out", "arrival_time": "08:15:00", "departure_time": "08:15:00"})
    routes_df = pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("3", "22", "205")])
    stops_df = pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.415, "stop_lon": -80.517}])
    schedule = SimpleNamespace(
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(st_rows),
        routes=routes_df,
        stops=stops_df,
    )

    tg = TransitGraph(G, paths, schedule)
    m = SimpleMap(tg)

    # At degree-2 loop bends 3 and 4, routes must preserve exact parallel order (0 inversions).
    from jarret.util import fullEdge

    for bend_node in (3, 4):
        for edge in m.graph.edges:
            if not m.graph.edges[edge]["junction"]:
                continue
            A, B = edge
            if A[0] != bend_node:
                continue
            eA, eB = fullEdge(A), fullEdge(B)
            seqA = m.graph.edges[eA]["sequence"]
            seqB = m.graph.edges[eB]["sequence"]
            in_seq = list(seqA) if A == eA[1] else list(reversed(seqA))
            out_seq = list(seqB) if B == eB[0] else list(reversed(seqB))
            assert in_seq == out_seq, f"Expected 0 crossings at deg-2 bend {bend_node}, got {in_seq} -> {out_seq}"

    # At branching node 2, all 3 unavoidable crossings must concentrate on ONE turn (0 on the other).
    branch_crossing_juncs = 0
    for edge in m.graph.edges:
        if not m.graph.edges[edge]["junction"] or not m.graph.edges[edge]["routes"]:
            continue
        A, B = edge
        if A[0] != 2:
            continue
        eA, eB = fullEdge(A), fullEdge(B)
        seqA = m.graph.edges[eA]["sequence"]
        seqB = m.graph.edges[eB]["sequence"]
        in_seq = list(seqA) if A == eA[1] else list(reversed(seqA))
        out_seq = list(seqB) if B == eB[0] else list(reversed(seqB))
        if in_seq != out_seq:
            branch_crossing_juncs += 1
    assert branch_crossing_juncs == 1, f"Expected crossings on 1 branch turn, got {branch_crossing_juncs}"


def test_junction_curve_radius_skips_nesting_for_crossing_routes():
    """Crossing routes on a reversing junction keep base_r; non-crossing routes keep nested radius."""
    # Routes A, B, C, D reverse order across the junction; route E stays outside without crossing.
    edgeA = {"offsets": {"A": 0.0, "B": 10.0, "C": 20.0, "D": 30.0, "E": 40.0}}
    edgeB = {"offsets": {"D": 0.0, "C": 10.0, "B": 20.0, "A": 30.0, "E": 40.0}}
    routesA = ["A", "B", "C", "D", "E"]
    routesB = ["D", "C", "B", "A", "E"]
    idxA = {r: i for i, r in enumerate(routesA)}
    idxB = {r: i for i, r in enumerate(routesB)}
    pairs = [(r, r) for r in routesA]
    base_r = 10.0

    for r in ("A", "B", "C", "D"):
        rad = junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, r, r, base_r)
        assert rad == base_r, f"Crossing route {r} should keep base_r={base_r}, got {rad}"

    # Non-crossing outer route E keeps nested radius base_r + 40.0.
    rad_e = junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, "E", "E", base_r)
    assert rad_e == base_r + 40.0

    # Normal parallel non-crossing turn keeps nested radii for all routes.
    idxB_par = dict(idxA)
    for r, off in edgeA["offsets"].items():
        rad = junction_curve_radius(edgeA, edgeA, 0.0, 0.0, idxA, idxB_par, pairs, r, r, base_r)
        assert rad == base_r + off


def test_junction_curve_radius_outer_crossing_group_clears_inner_nested_routes():
    """An outer crossing group keeps the clearance of its innermost member above inner routes."""
    edgeA = {"offsets": {"I1": 0.0, "I2": 10.0, "A": 20.0, "B": 30.0, "C": 40.0}}
    edgeB = {"offsets": {"I1": 0.0, "I2": 10.0, "C": 20.0, "B": 30.0, "A": 40.0}}
    routesA = ["I1", "I2", "A", "B", "C"]
    routesB = ["I1", "I2", "C", "B", "A"]
    idxA = {r: i for i, r in enumerate(routesA)}
    idxB = {r: i for i, r in enumerate(routesB)}
    pairs = [(r, r) for r in routesA]
    base_r = 10.0

    assert junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, "I1", "I1", base_r) == 10.0
    assert junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, "I2", "I2", base_r) == 20.0
    for r in ("A", "B", "C"):
        rad = junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, r, r, base_r)
        assert rad == base_r + 20.0, f"Expected {base_r + 20.0} for outer crossing route {r}, got {rad}"


def test_junction_curve_radius_crossing_group_ignores_route_on_pivot():
    """A crossing group keeps the base radius when the only route inside it is on the pivot."""
    edgeA = {"offsets": {"P": 0.0, "A": 10.0, "B": 20.0, "C": 30.0}}
    edgeB = {"offsets": {"P": 0.0, "C": 10.0, "B": 20.0, "A": 30.0}}
    routesA = ["P", "A", "B", "C"]
    routesB = ["P", "C", "B", "A"]
    idxA = {r: i for i, r in enumerate(routesA)}
    idxB = {r: i for i, r in enumerate(routesB)}
    pairs = [(r, r) for r in routesA]
    base_r = 10.0

    for r in routesA:
        rad = junction_curve_radius(edgeA, edgeB, 0.0, 0.0, idxA, idxB, pairs, r, r, base_r)
        assert rad == base_r, f"Expected {base_r} for route {r}, got {rad}"


def test_calc_edge_trim_keeps_corner_trim_for_wide_121deg_turn():
    """A 121-degree wide-bundle turn computes full corner trim instead of straight-through fallback."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    nA = (2, eA)
    nB = (2, eB)
    # 121-degree interior angle (59-degree turn): cos(121 deg) = -0.515 < -0.5.
    theta = np.radians(59.0)
    g = nx.Graph()
    g.add_node((1, eA), order=[])
    g.add_node(nA, order=[nB])
    g.add_node(nB, order=[nA])
    g.add_node((3, eB), order=[])
    g.add_edge(
        (1, eA),
        nA,
        junction=False,
        geom=LineString([(0.0, 0.0), (0.0, 200.0)]),
        offsets={"201": -50.0, "203": 50.0},
    )
    g.add_edge(
        nB,
        (3, eB),
        junction=False,
        geom=LineString([(0.0, 200.0), (200.0 * np.sin(theta), 200.0 + 200.0 * np.cos(theta))]),
        offsets={"201": 50.0, "203": -50.0},
    )
    g.add_edge(nA, nB, junction=True, routes={"201": [("t1", 1)], "203": [("t2", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=float(np.radians(15.0)))
    trimA = calc_edge_trim(g, nA, g.edges[(1, eA), nA], cfg)
    trimB = calc_edge_trim(g, nB, g.edges[nB, (3, eB)], cfg)
    # Both outermost reversing routes require substantial corner trims (> 40 m), not ~10 m straight fallback.
    assert trimA > 40.0, f"Expected full corner trim on A (>40m), got {trimA:.1f}m"
    assert trimB > 40.0, f"Expected full corner trim on B (>40m), got {trimB:.1f}m"


def test_calc_edge_trim_uses_straight_trim_for_obtuse_136deg_outer_offset_mismatch():
    """An obtuse (~136 deg) bend with a large outer-lane offset mismatch avoids over-trimming."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    nA = (2, eA)
    nB = (2, eB)
    # Reproduce Duke St W at Francis St N: 136.3-degree interior angle (43.7-degree bend),
    # cosAO = -0.723 < -0.7, single-route corridor (offset 0m) meeting 6-route outer lane (50m).
    g = nx.Graph()
    g.add_node((1, eA), order=[])
    g.add_node(nA, order=[nB])
    g.add_node(nB, order=[nA])
    g.add_node((3, eB), order=[])
    g.add_edge(
        (1, eA),
        nA,
        junction=False,
        geom=LineString([(0.0, 128.8), (51.9, 10.8)]),
        sequence=["20"],
        offsets={"20": 0.0},
    )
    g.add_edge(
        nB,
        (3, eB),
        junction=False,
        geom=LineString([(66.0, 10.5), (730.0, -266.0)]),
        sequence=["20"],
        offsets={"20": -50.3},
    )
    g.add_edge(nA, nB, junction=True, routes={"20": [("t1", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=float(np.radians(20.0)))
    trimA = calc_edge_trim(g, nA, g.edges[(1, eA), nA], cfg)
    trimB = calc_edge_trim(g, nB, g.edges[nB, (3, eB)], cfg)
    # Without straight-trim fallback, trimA explodes to ~84 m (leaving < 2 m of the corridor).
    assert trimA < 40.0, f"Expected straight-trim fallback on A (<40m), got {trimA:.1f}m"
    assert trimB < 20.0, f"Expected small trim on B (<20m), got {trimB:.1f}m"

    # resolve_corner_overshoots must not re-inflate trimA back toward the far-off arc corner.
    g.nodes[(1, eA)]["trim"] = 43.0
    g.nodes[nA]["trim"] = trimA
    g.nodes[nB]["trim"] = max(trimB, 6.8)
    g.nodes[(3, eB)]["trim"] = 0.0
    resolve_corner_overshoots(g, cfg)
    assert g.nodes[nA]["trim"] == trimA


def test_resolve_branch_crossings_ignores_topologically_crossing_peers():
    """A turning branch on a reversing junction avoids self-crossing even while crossing peer routes."""
    e_stem = (1, 2, 0)
    e_straight = (2, 3, 0)
    e_turn = (2, 4, 0)
    n_stem = (2, e_stem)
    n_straight = (2, e_straight)
    n_turn = (2, e_turn)

    edge_stem = {"sequence": ["A", "B"], "offsets": {"A": -15.0, "B": 15.0}}
    edge_straight = {"sequence": ["A", "B"], "offsets": {"A": -15.0, "B": 15.0}}
    # Reversed order on turn edge: A and B topologically cross on (n_stem, n_turn).
    edge_turn = {"sequence": ["B", "A"], "offsets": {"B": -15.0, "A": 15.0}}

    g = nx.Graph()
    for n in ((1, e_stem), n_stem, n_straight, (3, e_straight), n_turn, (4, e_turn)):
        g.add_node(n, order=[])
    g.add_edge((1, e_stem), n_stem, junction=False, **edge_stem)
    g.add_edge(n_straight, (3, e_straight), junction=False, **edge_straight)
    g.add_edge(n_turn, (4, e_turn), junction=False, **edge_turn)

    ptA_b = np.array([15.0, 0.0])
    dA = np.array([0.0, -1.0])  # entering upward along +y
    # Straight-through curve leans slightly right to (35, 160).
    ptB_str = np.array([35.0, 160.0])
    dB_str = np.array([0.1, 0.995])
    pts_str = cubic_bezier_points(ptA_b, ptA_b + np.array([0.0, 56.0]), ptB_str - 56.0 * dB_str, ptB_str)

    # Turning curve goes straight up along x=15 to y=120 then right to (120, 130) -> crosses pts_str!
    ptB_turn = np.array([120.0, 130.0])
    dB_turn = np.array([1.0, 0.0])
    pts_turn = [ptA_b, np.array([15.0, 120.0]), np.array([25.0, 130.0]), ptB_turn]

    # Peer route A on the same reversing turn junction crosses B's turning curve.
    ptA_a = np.array([-15.0, 0.0])
    ptB_a = np.array([120.0, 100.0])
    pts_peer = [ptA_a, np.array([-15.0, 90.0]), np.array([-5.0, 100.0]), ptB_a]

    k_str = ((n_stem, n_straight), "B")
    k_turn = ((n_stem, n_turn), "B")
    k_peer = ((n_stem, n_turn), "A")
    junc_curves = {
        k_str: {
            "pts": pts_str,
            "ls": LineString(pts_str),
            "used_fallback": True,
            "A": n_stem,
            "B": n_straight,
            "routeA": "B",
            "routeB": "B",
            "is_interline": False,
            "ptA": ptA_b,
            "ptB": ptB_str,
            "dA": dA,
            "dB": dB_str,
            "edgeA": edge_stem,
            "edgeB": edge_straight,
            "n_routes": 2,
        },
        k_turn: {
            "pts": pts_turn,
            "ls": LineString(pts_turn),
            "used_fallback": False,
            "A": n_stem,
            "B": n_turn,
            "routeA": "B",
            "routeB": "B",
            "is_interline": False,
            "ptA": ptA_b,
            "ptB": ptB_turn,
            "dA": dA,
            "dB": dB_turn,
            "edgeA": edge_stem,
            "edgeB": edge_turn,
            "n_routes": 2,
        },
        k_peer: {
            "pts": pts_peer,
            "ls": LineString(pts_peer),
            "used_fallback": False,
            "A": n_stem,
            "B": n_turn,
            "routeA": "A",
            "routeB": "A",
            "is_interline": False,
            "ptA": ptA_a,
            "ptB": ptB_a,
            "dA": dA,
            "dB": dB_turn,
            "edgeA": edge_stem,
            "edgeB": edge_turn,
            "n_routes": 2,
        },
    }
    assert curves_strictly_cross(junc_curves[k_str]["ls"], junc_curves[k_turn]["ls"])

    resolve_branch_crossings(g, junc_curves, {}, LayoutConfig(min_radius=10.0))

    assert not curves_strictly_cross(junc_curves[k_str]["ls"], junc_curves[k_turn]["ls"])
    # Both turning branches should preserve a tight circular arc (used_fallback=False).
    assert not junc_curves[k_turn]["used_fallback"]


def test_resolve_branch_crossings_respects_parallel_same_junction_neighbor():
    """Refitting a Bézier away from a branching neighbor must not crowd its parallel same-junction neighbor."""
    eA = (1, 2, 0)
    eB = (2, 3, 0)
    eTurn = (2, 4, 0)
    nA = (2, eA)
    nB = (2, eB)
    nTurn = (2, eTurn)

    g = nx.Graph()
    g.add_node((1, eA), order=[])
    g.add_node(nA, order=[nTurn, nB])
    g.add_node(nB, order=[nA, nTurn])
    g.add_node(nTurn, order=[nB, nA])
    g.add_node((3, eB), order=[])
    g.add_node((4, eTurn), order=[])

    # Shared S-curve junction (nA -> nB) carries parallel routes "13" (left) and "29" (middle),
    # while "202" (right) branches off to nTurn and crowds "29" on the right.
    edgeA = {"junction": False, "sequence": ["202", "29", "13"], "offsets": {"202": -19.0, "29": 0.0, "13": 14.0}}
    edgeB = {"junction": False, "sequence": ["13", "29"], "offsets": {"13": -7.0, "29": 7.0}}
    edgeT = {"junction": False, "sequence": ["202"], "offsets": {"202": 0.0}}
    g.add_edge((1, eA), nA, **edgeA)
    g.add_edge(nB, (3, eB), **edgeB)
    g.add_edge(nTurn, (4, eTurn), **edgeT)
    g.add_edge(nA, nB, junction=True, routes={"13": [("t1", 1)], "29": [("t2", 1)]})
    g.add_edge(nA, nTurn, junction=True, routes={"202": [("t3", 1)]})

    # S-curve geometry: dA points south (0, -1), dB points north (0, 1) with a lateral shift.
    dA = np.array([0.0, -1.0])
    dB = np.array([0.0, 1.0])
    ptA_29, ptB_29 = np.array([0.0, 0.0]), np.array([-20.0, 90.0])
    ptA_13, ptB_13 = np.array([-14.0, 0.0]), np.array([-34.0, 90.0])

    def _init_bez(p0, p3):
        chord_len = float(np.linalg.norm(p3 - p0))
        pts = cubic_bezier_points(p0, p0 + 0.35 * chord_len * (-dA), p3 - 0.35 * chord_len * dB, p3, steps=10)
        return pts, LineString(pts)

    pts_29, ls_29 = _init_bez(ptA_29, ptB_29)
    pts_13, ls_13 = _init_bez(ptA_13, ptB_13)
    # Turning route "202" curves rightward but bulges close to "29" near the lower-middle of the S-curve.
    pts_202 = [np.array([19.0, 0.0]), np.array([6.0, 28.0]), np.array([25.0, 55.0])]
    ls_202 = LineString(pts_202)

    k_29 = ((nA, nB), "29")
    k_13 = ((nA, nB), "13")
    k_202 = ((nA, nTurn), "202")
    junc_curves = {
        k_29: {
            "pts": pts_29, "ls": ls_29, "used_fallback": True,
            "A": nA, "B": nB, "routeA": "29", "routeB": "29", "is_interline": False,
            "ptA": ptA_29, "ptB": ptB_29, "dA": dA, "dB": dB,
            "edgeA": edgeA, "edgeB": edgeB, "n_routes": 2,
        },
        k_13: {
            "pts": pts_13, "ls": ls_13, "used_fallback": True,
            "A": nA, "B": nB, "routeA": "13", "routeB": "13", "is_interline": False,
            "ptA": ptA_13, "ptB": ptB_13, "dA": dA, "dB": dB,
            "edgeA": edgeA, "edgeB": edgeB, "n_routes": 2,
        },
        k_202: {
            "pts": pts_202, "ls": ls_202, "used_fallback": False,
            "A": nA, "B": nTurn, "routeA": "202", "routeB": "202", "is_interline": False,
            "ptA": pts_202[0], "ptB": pts_202[-1], "dA": dA, "dB": np.array([1.0, 0.0]),
            "edgeA": edgeA, "edgeB": edgeT, "n_routes": 1,
        },
    }

    cfg = LayoutConfig(thickness=3, spacing=1, pixel_size=3.5, min_radius=10.0)
    resolve_branch_crossings(g, junc_curves, {}, cfg)

    gap_13_29 = junc_curves[k_13]["ls"].distance(junc_curves[k_29]["ls"])
    # Before fix, pushing 29 away from 202 ignored 13 and crushed gap_13_29 to ~4.5m;
    # with parallel-neighbor awareness, both shift together and preserve >= 9.5m spacing.
    assert gap_13_29 >= 9.5, f"Expected parallel routes 13 and 29 to stay spaced, got {gap_13_29:.2f}m"


def test_fit_fillet_off_sibling_handles_two_sided_branch_at_min_radius():
    """Both north and south branches peeling off a curved straight-through sibling get min-radius fillets."""
    # Gently curved north-south straight-through sibling from (0, 0) to (10, 200).
    pt_s = np.array([0.0, 0.0])
    pt_n = np.array([10.0, 200.0])
    str_pts = cubic_bezier_points(pt_s, np.array([0.0, 70.0]), np.array([10.0, 130.0]), pt_n)
    str_ls = LineString(str_pts)

    # Eastbound branch approaching from (120, 100) along (-1, 0) (so dB = (1, 0)).
    pt_e = np.array([120.0, 100.0])
    dB = np.array([1.0, 0.0])

    fillet_s = fit_fillet_off_sibling(str_pts, pt_e, dB, radius=10.0)
    fillet_n = fit_fillet_off_sibling(list(reversed(str_pts)), pt_e, dB, radius=10.0)
    assert fillet_s is not None and fillet_n is not None
    assert not curves_strictly_cross(fillet_s[1], str_ls)
    assert not curves_strictly_cross(fillet_n[1], str_ls)
    assert not fillet_s[1].crosses(fillet_n[1])

    # Tight clearance (dist_b = 4m < minRadius setback): still fits a smaller non-crossing circular fillet.
    pt_tight = np.array([9.0, 100.0])
    fillet_tight = fit_fillet_off_sibling(str_pts, pt_tight, dB, radius=10.0)
    assert fillet_tight is not None
    assert not LineString(fillet_tight[0][1:]).crosses(str_ls)


def test_calc_edge_trim_scales_longitudinal_span_for_large_s_curve_jog():
    """Large lateral S-curve jogs trim proportionally to lat_shift so parallel lines stay separated."""
    eA = (1, 2, 0)
    eB = (3, 4, 0)
    nA = (2, eA)
    nB = (3, eB)
    g = nx.Graph()
    g.add_node((1, eA), order=[])
    g.add_node(nA, order=[nB])
    g.add_node(nB, order=[nA])
    g.add_node((4, eB), order=[])
    # Parallel horizontal corridors separated by 34 m laterally and 6 m longitudinally.
    g.add_edge((1, eA), nA, junction=False, geom=LineString([(0.0, 34.0), (200.0, 34.0)]), offsets={"201": 0.0})
    g.add_edge(nB, (4, eB), junction=False, geom=LineString([(206.0, 0.0), (406.0, 0.0)]), offsets={"201": 0.0})
    g.add_edge(nA, nB, junction=True, routes={"201": [("t1", 1)]})

    cfg = LayoutConfig(min_radius=10.0, max_angle=float(np.radians(15.0)))
    trimA = calc_edge_trim(g, nA, g.edges[(1, eA), nA], cfg)
    trimB = calc_edge_trim(g, nB, g.edges[nB, (4, eB)], cfg)
    # Total longitudinal span (6 + trimA + trimB) should be ~2.5 * lat_shift (>= 80 m) for a 34 m jog.
    assert 6.0 + trimA + trimB >= 80.0, f"Expected >= 80m S-curve span, got {6.0 + trimA + trimB:.1f}m"


def test_sort_routes_keeps_straight_through_arm_crossing_free_on_t_loop():
    """On a P-shaped T-branch loop, unavoidable crossings land on the 90-deg turn, not the 180-deg straight arm."""
    from jarret.util import fullEdge

    # P-shaped loop: stem (1->2) goes straight north into (2->4), 90-deg turn goes east (2->3),
    # top of loop connects 3->5->4.
    G = nx.MultiDiGraph()
    coords = {1: (0.0, 0.0), 2: (0.0, 200.0), 3: (150.0, 200.0), 5: (150.0, 350.0), 4: (0.0, 350.0)}
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 5), (5, 4), (4, 2)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    paths = {
        "in_s": [(1, 2, 0), (2, 3, 0), (3, 5, 0)],
        "out_s": [(5, 4, 0), (4, 2, 0), (2, 1, 0)],
    }
    trips_rows, st_rows = [], []
    for r in ("22", "205", "3", "35"):
        trips_rows.append({"route_id": r, "trip_id": f"{r}_in", "shape_id": "in_s", "block_id": f"b_{r}"})
        trips_rows.append({"route_id": r, "trip_id": f"{r}_out", "shape_id": "out_s", "block_id": f"b_{r}"})
        st_rows.append({"trip_id": f"{r}_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"})
        st_rows.append({"trip_id": f"{r}_out", "arrival_time": "08:15:00", "departure_time": "08:15:00"})
    routes_df = pd.DataFrame([{"route_id": r, "route_color": "cc3333"} for r in ("22", "205", "3", "35")])
    stops_df = pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.415, "stop_lon": -80.517}])
    schedule = SimpleNamespace(
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(st_rows),
        routes=routes_df,
        stops=stops_df,
    )

    tg = TransitGraph(G, paths, schedule)
    m = SimpleMap(tg)

    # Straight-through arm (1-2 <-> 2-4) at node 2 must have 0 crossings!
    e_stem = fullEdge((2, (1, 2, 0)))
    e_straight = fullEdge((2, (2, 4, 0)))
    seq_stem = m.graph.edges[e_stem]["sequence"]
    seq_straight = m.graph.edges[e_straight]["sequence"]
    # Both edges oriented upward (1->2 and 2->4), so sequences must match identically.
    assert seq_stem == seq_straight, f"Expected 0 crossings on straight-through arm, got {seq_stem} vs {seq_straight}"


def test_sort_routes_discounts_already_crossing_through_branch():
    """When a route already crosses another at a 4-way intersection, prefer branching on the side avoiding a downstream crossing."""
    from jarret.util import fullEdge

    # Layout (mirroring Northfield between Parkside=2 and Kumpf=3):
    #   Route 9:  west(1) -> Parkside(2) -> Kumpf(3) -> east(6)
    #   Route 19: south(4) -> Parkside(2) -> north(5)   (already crosses route 9 at node 2)
    #             AND south(4) -> Parkside(2) -> Kumpf(3) -> north_kumpf(7)
    G = nx.MultiDiGraph()
    coords = {
        1: (-200.0, 0.0),    # west
        2: (0.0, 0.0),       # 4-way intersection (Parkside)
        3: (200.0, 0.0),     # T-junction (Kumpf)
        4: (0.0, -200.0),    # south
        5: (0.0, 200.0),     # north (Parkside)
        6: (400.0, 0.0),     # east
        7: (200.0, 200.0),   # north (Kumpf)
    }
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 6), (4, 2), (2, 5), (3, 7)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    paths = {
        "r9": [(1, 2, 0), (2, 3, 0), (3, 6, 0)],
        "r19_ns": [(4, 2, 0), (2, 5, 0)],
        "r19_ek": [(4, 2, 0), (2, 3, 0), (3, 7, 0)],
    }
    trips_rows = [
        {"route_id": "9", "trip_id": "t9", "shape_id": "r9"},
        {"route_id": "19", "trip_id": "t19_a", "shape_id": "r19_ns"},
        {"route_id": "19", "trip_id": "t19_b", "shape_id": "r19_ek"},
    ]
    routes_df = pd.DataFrame([
        {"route_id": "9", "route_color": "666666"},
        {"route_id": "19", "route_color": "666666"},
    ])
    stops_df = pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.497, "stop_lon": -80.546}])
    schedule = SimpleNamespace(
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(),
        routes=routes_df,
        stops=stops_df,
    )

    tg = TransitGraph(G, paths, schedule)
    m = SimpleMap(tg)

    # Edge (2, 3, 0) runs west->east, so positive offset = north (above) and negative = south (below).
    # Route 19 should be placed north (above) route 9 so it exits north at node 3 with 0 crossings.
    e_shared = fullEdge((2, (2, 3, 0)))
    offsets = m.graph.edges[e_shared]["offsets"]
    assert offsets["19"] > offsets["9"], (
        f"Expected route 19 north of route 9 along shared corridor, got offsets={offsets}"
    )


def test_balance_t_stub_radii_widens_smaller_approach_turn():
    """At an asymmetric dead-end T-stub, the narrower approach turn gets extra_radius to balance both fans."""
    G = nx.MultiDiGraph()
    coords = {
        1: (0.0, 250.0),    # north approach
        2: (0.0, 0.0),      # T-junction
        3: (0.0, -250.0),   # south approach
        4: (160.0, 0.0),    # dead-end east stub
    }
    for n, (x, y) in coords.items():
        G.add_node(n, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (2, 4)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        ls_rev = LineString([coords[v], coords[u]])
        G.add_edge(v, u, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

    # 6 north-only routes + 2 shared routes (north=8, south=2) -> big width asymmetry.
    paths = {
        "n_only": [(1, 2, 0), (2, 4, 0)],
        "thru": [(1, 2, 0), (2, 4, 0), (4, 2, 0), (2, 3, 0)],
    }
    n_routes = ["11", "12", "13", "14", "15", "16"]
    shared_routes = ["50", "51"]
    trips_rows = []
    for r in n_routes:
        trips_rows.append({"route_id": r, "trip_id": f"{r}_t", "shape_id": "n_only"})
    for r in shared_routes:
        trips_rows.append({"route_id": r, "trip_id": f"{r}_t", "shape_id": "thru"})
    routes_df = pd.DataFrame(
        [{"route_id": r, "route_color": "336699"} for r in n_routes + shared_routes]
    )
    stops_df = pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.393, "stop_lon": -80.323}])
    schedule = SimpleNamespace(
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(),
        routes=routes_df,
        stops=stops_df,
    )

    tg = TransitGraph(G, paths, schedule)
    m = SimpleMap(tg)

    e_north, e_south, e_stub = (1, 2, 0), (2, 3, 0), (2, 4, 0)
    south_junc = m.graph.edges[(2, e_south), (2, e_stub)]
    north_junc = m.graph.edges[(2, e_north), (2, e_stub)]
    assert south_junc.get("extra_radius", 0.0) >= 20.0
    assert north_junc.get("extra_radius", 0.0) == 0.0


def test_rendered_junction_curves_include_route_and_junction_metadata():
    """Rendered curves and corners include route metadata, junction=True, and route stroke color."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.52, 43.46)
    coords = {
        1: (ox - 150.0, oy),
        2: (ox, oy),
        3: (ox, oy + 150.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {"s7": [(1, 2, 0), (2, 3, 0)]}
    lon_min, lat_min = utm17(ox - 200.0, oy - 200.0, inverse=True)
    lon_max, lat_max = utm17(ox + 200.0, oy + 200.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": "7", "route_color": "009933"}]),
        trips=pd.DataFrame([{"route_id": "7", "trip_id": "t7", "shape_id": "s7", "block_id": ""}]),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    scene = SimpleMap(TransitGraph(G, paths, schedule)).build_scene()
    assert len(scene.strokes) == 2
    assert len(scene.junctions) == 1
    assert scene.junctions[0].route == "7"
    assert scene.junctions[0].stroke_color.lower() == "#009933"

    geojson = scene.to_geojson()
    junc_feats = [f for f in geojson["features"] if f["properties"].get("junction") is True]
    seg_feats = [
        f
        for f in geojson["features"]
        if not f["properties"].get("junction") and f["properties"].get("kind") != "shield"
    ]
    assert len(seg_feats) == 2
    assert len(junc_feats) == 1
    assert junc_feats[0]["properties"]["route"] == "7"
    assert junc_feats[0]["properties"]["stroke"].lower() == "#009933"


def test_through_bundle_clears_adjacent_turning_arc_at_asymmetric_four_way():
    """Straight-through Bezier bundle maintains even spacing from adjacent turning arcs."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.324, 43.395)
    coords = {
        1: (ox, oy - 250.0),  # South
        2: (ox, oy),          # Center
        3: (ox, oy + 350.0),  # North
        4: (ox + 300.0, oy),  # East
        5: (ox - 300.0, oy),  # West
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (2, 4), (2, 5)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    west_routes = ["50", "61"]
    north_routes = ["56", "302", "51"]
    east_routes = ["67", "53", "58", "65", "203a", "203b"]
    all_routes = west_routes + north_routes + east_routes

    paths = {}
    trips = []
    for r in west_routes:
        paths[f"s{r}"] = [(1, 2, 0), (2, 5, 0)]
        trips.append({"route_id": r, "trip_id": f"t{r}", "shape_id": f"s{r}", "block_id": ""})
    for r in north_routes:
        paths[f"s{r}"] = [(1, 2, 0), (2, 3, 0)]
        trips.append({"route_id": r, "trip_id": f"t{r}", "shape_id": f"s{r}", "block_id": ""})
    for r in east_routes:
        paths[f"s{r}"] = [(1, 2, 0), (2, 4, 0)]
        trips.append({"route_id": r, "trip_id": f"t{r}", "shape_id": f"s{r}", "block_id": ""})

    lon_min, lat_min = utm17(ox - 350.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 350.0, oy + 400.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "666666"} for r in all_routes]),
        trips=pd.DataFrame(trips),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )

    m = SimpleMap(TransitGraph(G, paths, schedule))
    scene = m.build_scene()
    juncs = {jc.route: jc.geometry for jc in scene.junctions}

    # Nominal center-to-center spacing for equal-width routes is m.totalThickness.
    east_geoms = [juncs[r] for r in east_routes]
    north_geoms = [juncs[r] for r in north_routes]
    min_east_north = min(eg.distance(ng) for eg in east_geoms for ng in north_geoms)
    assert min_east_north >= 0.85 * m.totalThickness, (
        f"Through bundle pinches adjacent turning arc: "
        f"{min_east_north:.2f}m < {0.85 * m.totalThickness:.2f}m"
    )


def test_short_s_curve_bridge_between_adjacent_intersections_collapses(monkeypatch):
    """A short single-route bridge between two adjacent offset-shifting junctions collapses cleanly."""
    from .. import corridors as corridors_mod

    # Disable centreline offset shifting so both intersections keep S-curve offset shifts.
    monkeypatch.setattr(corridors_mod, "CENTRELINE_OFFSET_MAX_SLOTS", 0.0)
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4786, 43.4342)
    coords = {
        1: (ox, oy - 250.0),       # South approach
        2: (ox, oy - 13.0),        # South junction (route 3 branches west)
        3: (ox, oy + 13.0),        # North junction (route 301 crosses/joins from SE/NW)
        4: (ox, oy + 250.0),       # North continuation
        5: (ox - 120.0, oy + 50.0),  # NW branch for route 3
        6: (ox + 120.0, oy - 80.0),  # SE approach for route 301
        7: (ox - 120.0, oy + 120.0), # NW continuation for route 301
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (2, 5), (6, 3), (3, 7)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "s205": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "s3": [(1, 2, 0), (2, 5, 0)],
        "s301a": [(6, 3, 0), (3, 4, 0)],
        "s301b": [(6, 3, 0), (3, 7, 0)],
    }
    trips = [
        {"route_id": "205", "trip_id": "t205", "shape_id": "s205", "block_id": ""},
        {"route_id": "3", "trip_id": "t3", "shape_id": "s3", "block_id": ""},
        {"route_id": "301", "trip_id": "t301a", "shape_id": "s301a", "block_id": ""},
        {"route_id": "301", "trip_id": "t301b", "shape_id": "s301b", "block_id": ""},
    ]
    lon_min, lat_min = utm17(ox - 200.0, oy - 250.0, inverse=True)
    lon_max, lat_max = utm17(ox + 200.0, oy + 250.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "666666"} for r in ("205", "3", "301")]),
        trips=pd.DataFrame(trips),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )
    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("205", "301"))},
        {"205": {}, "3": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(
            RouteStyleRule(groups=("rapid",), width_multiplier=2.0),
        )
    )
    m = SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
    scene = m.build_scene()

    juncs_205 = [jc for jc in scene.junctions if jc.route == "205"]
    strokes_205 = [st for st in scene.strokes if st.route == "205"]
    # The short 26m bridge between nodes 2 and 3 must collapse so route 205 has a single
    # smooth transition between the south and north corridors (not two stacked S-curves).
    assert len(juncs_205) == 1, f"Expected 1 smooth junction for 205, got {len(juncs_205)}"
    assert len(strokes_205) == 2, f"Expected 2 strokes for 205, got {len(strokes_205)}"
    # Routes 3 and 301 must still have their junctions intact.
    assert any(jc.route == "3" for jc in scene.junctions)
    assert any(jc.route == "301" for jc in scene.junctions)


def test_long_corridor_between_offset_shifts_does_not_collapse(monkeypatch):
    """A genuine city block (100m) between two offset-shifting intersections must NOT collapse."""
    from .. import corridors as corridors_mod

    # Disable centreline offset shifting so both intersections keep S-curve offset shifts.
    monkeypatch.setattr(corridors_mod, "CENTRELINE_OFFSET_MAX_SLOTS", 0.0)
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4786, 43.4342)
    coords = {
        1: (ox, oy - 250.0),
        2: (ox, oy - 50.0),        # 100m bridge between nodes 2 and 3
        3: (ox, oy + 50.0),
        4: (ox, oy + 250.0),
        5: (ox - 120.0, oy),
        6: (ox + 120.0, oy - 40.0),
        7: (ox - 120.0, oy + 160.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (2, 5), (6, 3), (3, 7)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "s205": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "s3": [(1, 2, 0), (2, 5, 0)],
        "s301a": [(6, 3, 0), (3, 4, 0)],
        "s301b": [(6, 3, 0), (3, 7, 0)],
    }
    trips = [
        {"route_id": "205", "trip_id": "t205", "shape_id": "s205", "block_id": ""},
        {"route_id": "3", "trip_id": "t3", "shape_id": "s3", "block_id": ""},
        {"route_id": "301", "trip_id": "t301a", "shape_id": "s301a", "block_id": ""},
        {"route_id": "301", "trip_id": "t301b", "shape_id": "s301b", "block_id": ""},
    ]
    lon_min, lat_min = utm17(ox - 200.0, oy - 250.0, inverse=True)
    lon_max, lat_max = utm17(ox + 200.0, oy + 250.0, inverse=True)
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "666666"} for r in ("205", "3", "301")]),
        trips=pd.DataFrame(trips),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(),
    )
    groups = ResolvedRouteGroups.from_metadata(
        {"rapid": RouteGroupConfig(routes=("205", "301"))},
        {"205": {}, "3": {}, "301": {}},
    )
    style = StyleConfig(
        route_rules=(
            RouteStyleRule(groups=("rapid",), width_multiplier=2.0),
        )
    )
    m = SimpleMap(TransitGraph(G, paths, schedule), style=style, route_groups=groups)
    scene = m.build_scene()

    juncs_205 = [jc for jc in scene.junctions if jc.route == "205"]
    strokes_205 = [st for st in scene.strokes if st.route == "205"]
    assert len(juncs_205) == 2
    assert len(strokes_205) == 3


def test_simplify_corridors_for_ordering_matches_unsplit_chain():
    """Simplifying across a degree-2 level_split node preserves the unsplit chain geometry."""
    import pytest

    from ..transitmap import _simplify_corridors_for_ordering

    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    fe_a = ((1, e_a), (2, e_a))
    fe_b = ((2, e_b), (3, e_b))
    n_a, n_b = (2, e_a), (2, e_b)

    g = nx.Graph()
    g.add_edge(
        *fe_a,
        junction=False,
        geom=LineString([(0.0, 0.0), (50.0, 2.0)]),
        routes={"A": [("t1", 1)], "B": [("t2", 1)]},
    )
    g.add_edge(
        *fe_b,
        junction=False,
        geom=LineString([(50.0, 2.0), (100.0, 0.0)]),
        routes={"A": [("t1", 1)], "B": [("t2", 1)]},
    )
    g.add_edge(n_a, n_b, junction=True, routes={"A": [("t1", 1)], "B": [("t2", 1)]})
    for n in (*fe_a, *fe_b):
        g.nodes[n]["order"] = []
    g.nodes[n_a]["order"] = [n_b]
    g.nodes[n_b]["order"] = [n_a]
    g.nodes[n_a]["level_split"] = True
    g.nodes[n_b]["level_split"] = True

    _simplify_corridors_for_ordering(g, simplify_tol=5.0)
    # The 2 m lateral bump at the split point lies within tol=5.0 of the straight chord,
    # so both sub-edges must now lie squarely on y = 0.0 with zero kink.
    assert g.edges[fe_a]["geom"].coords[-1][1] == pytest.approx(0.0)
    assert g.edges[fe_b]["geom"].coords[0][1] == pytest.approx(0.0)
