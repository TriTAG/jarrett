"""Unit tests for junction geometry generation in jarret.transitmap."""

from __future__ import annotations

from types import SimpleNamespace

import network_topology as nt
import networkx as nx
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString, Point

from ..audit import audit_geojson_data
from ..graph import TransitGraph
from ..jarrett import mergeColinearPassthroughs, pruneSpuriousReversals
from ..transitmap import SimpleMap, _build_junction_points


def test_zero_gap_junction_returns_none():
    pt = np.array([100.0, 200.0])
    dA = np.array([1.0, 0.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = _build_junction_points(pt, dA, pt, dB, 10.0, True, np.pi / 2, np.deg2rad(20.0))
    assert pts is None
    assert not fallback


def test_clean_right_angle_uses_circular_arc():
    ptA = np.array([-20.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([0.0, 20.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 10.0, False, np.pi / 2, np.deg2rad(20.0))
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
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 15.0, False, np.deg2rad(165.0), np.deg2rad(20.0))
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
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 25.0, False, np.pi, np.deg2rad(20.0))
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

    dummy = SimpleMap.__new__(SimpleMap)
    dummy.graph = g
    dummy._resolve_reversal_trims()

    assert g.nodes[a1]["trim"] >= 60.0
    assert abs(g.nodes[a1]["trim"] - g.nodes[b1]["trim"]) < 5.0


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

    dummy = SimpleMap.__new__(SimpleMap)
    dummy.graph = g
    dummy.minRadius = 10.0
    dummy.maxAngle = np.deg2rad(20.0)

    trim_b1 = dummy._calcEdgeTrim(b1, g.edges[b1, b2])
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

    dummy = SimpleMap.__new__(SimpleMap)
    dummy.graph = g
    dummy._apply_edge_collapses([(n_m2, n_m3)])

    assert "301" in g.edges[n_l2, n_r3]["routes"]


def test_perpendicular_crossing_over_wide_parallel_corridor_does_not_loop(tmp_path):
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

    out_file = tmp_path / "central_regression.geojson"
    tg = TransitGraph(G, paths, schedule)
    SimpleMap(tg).renderAsJson(str(out_file))

    import json

    geojson = json.loads(out_file.read_text(encoding="utf-8"))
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
