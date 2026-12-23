"""Unit tests for interlined route detection, overlap trimming, gap bridging, and rendering."""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import pandas as pd
import pyproj
from shapely.geometry import LineString

from ..audit import audit_geojson_data
from ..graph import TransitGraph
from ..transitmap import SimpleMap


def _make_utm_graph(coords_utm: dict[int, tuple[float, float]], edges: list[tuple[int, int]]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for nid, (x, y) in coords_utm.items():
        g.add_node(nid, x=x, y=y)
    for u, v in edges:
        ls = LineString([coords_utm[u], coords_utm[v]])
        g.add_edge(u, v, geom=ls, length=ls.length, terminal=False)
        rev = LineString([coords_utm[v], coords_utm[u]])
        g.add_edge(v, u, geom=rev, length=rev.length, terminal=False)
    return g


def _make_schedule(
    utm17: pyproj.Proj,
    ox: float,
    oy: float,
    routes: list[dict],
    trips: list[dict],
    stop_times: list[dict],
) -> SimpleNamespace:
    lon_min, lat_min = utm17(ox - 300.0, oy - 300.0, inverse=True)
    lon_max, lat_max = utm17(ox + 300.0, oy + 300.0, inverse=True)
    return SimpleNamespace(
        routes=pd.DataFrame(routes),
        trips=pd.DataFrame(trips),
        stops=pd.DataFrame(
            [
                {"stop_id": "s1", "stop_lat": lat_min, "stop_lon": lon_min},
                {"stop_id": "s2", "stop_lat": lat_max, "stop_lon": lon_max},
            ]
        ),
        stop_times=pd.DataFrame(stop_times),
    )


def test_interline_overlap_trims_redundant_segment_and_aligns_routes():
    """Opposite-direction overlap stubs (like 12/8 on University Ave) trim to one handoff node."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.5259, 43.4758)
    coords = {
        1: (ox - 200.0, oy),
        2: (ox - 30.0, oy),
        3: (ox + 30.0, oy),
        4: (ox + 200.0, oy),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4)])
    paths = {
        "r202_eb": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r12_eb": [(1, 2, 0), (2, 3, 0)],
        "r12_wb": [(2, 1, 0)],
        "r8_eb": [(3, 4, 0)],
        "r8_wb": [(4, 3, 0), (3, 2, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "202", "route_color": "AA5500"},
            {"route_id": "12", "route_color": "4444FF"},
            {"route_id": "8", "route_color": "FF00AA"},
        ],
        trips=[
            {"route_id": "202", "trip_id": "t202", "shape_id": "r202_eb", "block_id": "b_202"},
            {"route_id": "12", "trip_id": "t12_eb", "shape_id": "r12_eb", "block_id": "b1"},
            {"route_id": "8", "trip_id": "t8_eb", "shape_id": "r8_eb", "block_id": "b1"},
            {"route_id": "8", "trip_id": "t8_wb", "shape_id": "r8_wb", "block_id": "b2"},
            {"route_id": "12", "trip_id": "t12_wb", "shape_id": "r12_wb", "block_id": "b2"},
        ],
        stop_times=[
            {"trip_id": "t202", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t12_eb", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t8_eb", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "t8_wb", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
            {"trip_id": "t12_wb", "arrival_time": "09:30:00", "departure_time": "09:30:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    mid_edge = ((2, (2, 3, 0)), (3, (2, 3, 0)))
    mid_routes = set(tg.graph.edges[mid_edge]["routes"].keys())
    # Overlap must be eliminated: only one of 12 or 8 remains on (2, 3).
    assert not ({"12", "8"} <= mid_routes), f"Overlap was not trimmed: {mid_routes}"
    assert len(mid_routes & {"12", "8"}) == 1

    # There must be an interline junction linking 12 and 8.
    interlines = [
        k
        for _, _, d in tg.graph.edges(data=True)
        if d.get("junction")
        for k in d.get("interlines", {})
    ]
    assert len(interlines) == 1
    (((_, rA), (_, rB)),) = interlines
    assert {rA, rB} == {"12", "8"}

    m = SimpleMap(tg)
    # 12 on (1,2) and 8 on (3,4) must be aligned on the same side of 202 (equal offset).
    off_12 = m.graph.edges[(1, (1, 2, 0)), (2, (1, 2, 0))]["offsets"]["12"]
    off_8 = m.graph.edges[(3, (3, 4, 0)), (4, (3, 4, 0))]["offsets"]["8"]
    assert abs(off_12 - off_8) < 1e-6

    geojson = m.build_scene().to_geojson()
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_interline_multi_edge_overlap_meets_at_intermediate_intersection():
    """Two-edge opposite-direction overlap (like 34/35 at Central Station) meets at the middle hub."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4981, 43.4529)
    coords = {
        1: (ox - 150.0, oy),
        2: (ox - 30.0, oy),
        3: (ox, oy),
        4: (ox + 30.0, oy),
        5: (ox + 150.0, oy),
        6: (ox, oy - 120.0),
        7: (ox, oy + 120.0),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4), (4, 5), (6, 3), (3, 7)])
    # Mirror 34/35: both routes depart from their dangling ends (opposite one-way overlap on 2-3-4).
    paths = {
        "r34_eb": [(2, 3, 0), (3, 4, 0), (4, 5, 0)],
        "r34_wb": [(5, 4, 0)],
        "r35_wb": [(4, 3, 0), (3, 2, 0), (2, 1, 0)],
        "r35_eb": [(1, 2, 0)],
        "r_cross": [(6, 3, 0), (3, 7, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "34", "route_color": "228822"},
            {"route_id": "35", "route_color": "882288"},
            {"route_id": "7", "route_color": "CC0000"},
        ],
        trips=[
            {"route_id": "35", "trip_id": "t35_eb", "shape_id": "r35_eb", "block_id": "b1"},
            {"route_id": "34", "trip_id": "t34_eb", "shape_id": "r34_eb", "block_id": "b1"},
            {"route_id": "34", "trip_id": "t34_wb", "shape_id": "r34_wb", "block_id": "b2"},
            {"route_id": "35", "trip_id": "t35_wb", "shape_id": "r35_wb", "block_id": "b2"},
            {"route_id": "7", "trip_id": "t7", "shape_id": "r_cross", "block_id": "b3"},
        ],
        stop_times=[
            {"trip_id": "t35_eb", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t34_eb", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "t34_wb", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
            {"trip_id": "t35_wb", "arrival_time": "09:30:00", "departure_time": "09:30:00"},
            {"trip_id": "t7", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    e23 = ((2, (2, 3, 0)), (3, (2, 3, 0)))
    e34 = ((3, (3, 4, 0)), (4, (3, 4, 0)))
    assert "35" in tg.graph.edges[e23]["routes"] and "34" not in tg.graph.edges[e23]["routes"]
    assert "34" in tg.graph.edges[e34]["routes"] and "35" not in tg.graph.edges[e34]["routes"]
    junc = tg.graph.edges[(3, (2, 3, 0)), (3, (3, 4, 0))]
    assert junc.get("interlines"), "Expected interline link at intermediate intersection node 3"


def test_interline_same_node_meet_renders_split_colored_junction():
    """Two interlined routes meeting at a corner render a smooth split-color junction curve."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.5406, 43.4740)
    coords = {
        1: (ox - 150.0, oy),
        2: (ox, oy),
        3: (ox, oy + 150.0),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3)])
    paths = {
        "r13": [(1, 2, 0)],
        "r19": [(2, 3, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "13", "route_color": "FF0000"},
            {"route_id": "19", "route_color": "0000FF"},
        ],
        trips=[
            {"route_id": "13", "trip_id": "t13", "shape_id": "r13", "block_id": "b1"},
            {"route_id": "19", "trip_id": "t19", "shape_id": "r19", "block_id": "b1"},
        ],
        stop_times=[
            {"trip_id": "t13", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t19", "arrival_time": "08:20:00", "departure_time": "08:20:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    scene = SimpleMap(tg).build_scene()

    il_curves = [j for j in scene.junctions if j.interline is not None]
    assert len(il_curves) == 2
    assert {j.stroke_color.upper() for j in il_curves} == {"#FF0000", "#0000FF"}
    assert {j.route for j in il_curves} == {"13", "19"}
    # The two planar half-curves meet at the midpoint.
    assert il_curves[0].geometry.coords[-1] == il_curves[1].geometry.coords[0]

    geojson = scene.to_geojson()
    il_feats = [f for f in geojson["features"] if "interline" in f["properties"]]
    assert len(il_feats) == 2
    assert all(f["properties"].get("junction") is True for f in il_feats)
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_interline_gap_bridges_short_unserved_segment():
    """Interlined dangling ends separated by a short unserved edge are bridged cleanly."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4634, 43.4234)
    coords = {
        1: (ox - 160.0, oy),
        2: (ox - 20.0, oy),
        3: (ox + 20.0, oy),
        4: (ox + 160.0, oy),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4)])
    paths = {
        "r7": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r22": [(1, 2, 0)],
        "r26": [(3, 4, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "7", "route_color": "009900"},
            {"route_id": "22", "route_color": "CC6600"},
            {"route_id": "26", "route_color": "6600CC"},
        ],
        trips=[
            {"route_id": "7", "trip_id": "t7", "shape_id": "r7", "block_id": "b7"},
            {"route_id": "22", "trip_id": "t22", "shape_id": "r22", "block_id": "b1"},
            {"route_id": "26", "trip_id": "t26", "shape_id": "r26", "block_id": "b1"},
        ],
        stop_times=[
            {"trip_id": "t7", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t22", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t26", "arrival_time": "08:25:00", "departure_time": "08:25:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    gap_edge = ((2, (2, 3, 0)), (3, (2, 3, 0)))
    gap_routes = set(tg.graph.edges[gap_edge]["routes"].keys())
    assert len(gap_routes & {"22", "26"}) == 1, f"Expected gap to be bridged: {gap_routes}"

    interlines = [
        k
        for _, _, d in tg.graph.edges(data=True)
        if d.get("junction")
        for k in d.get("interlines", {})
    ]
    assert len(interlines) == 1

    geojson = SimpleMap(tg).build_scene().to_geojson()
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_manual_interlines_links_configured_route_pairs_by_short_name_or_id():
    """Configured manual_interlines link two routes meeting at a hub node (matching short name or route_id)."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4415, 43.4225)
    coords = {
        1: (ox - 120.0, oy),
        2: (ox, oy),
        3: (ox + 120.0, oy),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3)])
    paths = {
        "s301": [(1, 2, 0)],
        "s302": [(3, 2, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "ion_lrt", "route_short_name": "301", "route_color": "E11D48", "route_long_name": "ION light rail", "route_type": 0},
            {"route_id": "ion_bus", "route_short_name": "302", "route_color": "16A34A", "route_long_name": "ION bus", "route_type": 3},
        ],
        trips=[
            {"route_id": "ion_lrt", "trip_id": "t301", "shape_id": "s301", "block_id": "b_rail"},
            {"route_id": "ion_bus", "trip_id": "t302", "shape_id": "s302", "block_id": "b_bus"},
        ],
        stop_times=[
            {"trip_id": "t301", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t302", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
        ],
    )

    # Without manual_interlines, no synthetic link is created.
    tg_none = TransitGraph(g, paths, schedule)
    assert not tg_none.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))].get("interlines")

    # With manual_interlines referencing short names, the pair is linked at node 2.
    tg = TransitGraph(g, paths, schedule, manual_interlines=[("301", "302")])
    junc = tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc.get("interlines"), "Expected 301 <-> 302 manual interline link at node 2"


def test_head_to_tail_bridges_short_same_route_gap():
    """Same-route arriving and departing dangling ends separated by a short bay offset are bridged."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.4634, 43.4234)
    coords = {
        1: (ox - 160.0, oy),
        2: (ox - 10.0, oy),
        3: (ox + 10.0, oy),
        4: (ox + 160.0, oy),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4)])
    paths = {
        "r6": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r22_in": [(1, 2, 0)],
        "r22_out": [(3, 4, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "6", "route_color": "009900"},
            {"route_id": "22", "route_color": "CC6600"},
        ],
        trips=[
            {"route_id": "6", "trip_id": "t6", "shape_id": "r6", "block_id": "b6"},
            {"route_id": "22", "trip_id": "t22_in", "shape_id": "r22_in", "block_id": "b22"},
            {"route_id": "22", "trip_id": "t22_out", "shape_id": "r22_out", "block_id": "b22"},
        ],
        stop_times=[
            {"trip_id": "t6", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t22_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t22_out", "arrival_time": "08:25:00", "departure_time": "08:25:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    gap_edge = ((2, (2, 3, 0)), (3, (2, 3, 0)))
    assert "22" in tg.graph.edges[gap_edge]["routes"]
    assert not tg._is_dangling_end("22", (2, (1, 2, 0)))
    assert not tg._is_dangling_end("22", (3, (3, 4, 0)))

    junc_out = tg.graph.edges[(3, (2, 3, 0)), (3, (3, 4, 0))]
    assert ("t22_in", "t22_out") in junc_out.get("block_pairs", {}).get("22", set())

    geojson = SimpleMap(tg).build_scene().to_geojson()
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_same_route_bidirectional_ends_link_before_cross_route_interline():
    """Two bidirectional ends of the same route meeting at a hub connect to each other rather than interlining to another route."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.313, 43.357)
    coords = {1: (ox - 120.0, oy), 2: (ox, oy), 3: (ox + 120.0, oy)}
    g = _make_utm_graph(coords, [(1, 2), (2, 3)])
    paths = {
        "r55_w_in": [(1, 2, 0)],
        "r55_w_out": [(2, 1, 0)],
        "r55_e_in": [(3, 2, 0)],
        "r55_e_out": [(2, 3, 0)],
        "r50_w": [(2, 1, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "55", "route_color": "E91E63"},
            {"route_id": "50", "route_color": "FF9800"},
        ],
        trips=[
            {"route_id": "55", "trip_id": "t55_wi", "shape_id": "r55_w_in", "block_id": "b1"},
            {"route_id": "55", "trip_id": "t55_wo", "shape_id": "r55_w_out", "block_id": "b2"},
            {"route_id": "55", "trip_id": "t55_ei", "shape_id": "r55_e_in", "block_id": "b3"},
            {"route_id": "55", "trip_id": "t55_eo", "shape_id": "r55_e_out", "block_id": "b4"},
            {"route_id": "50", "trip_id": "t50_w", "shape_id": "r50_w", "block_id": "b3"},
        ],
        stop_times=[
            {"trip_id": "t55_wi", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t55_wo", "arrival_time": "08:10:00", "departure_time": "08:10:00"},
            {"trip_id": "t55_ei", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t55_eo", "arrival_time": "08:10:00", "departure_time": "08:10:00"},
            {"trip_id": "t50_w", "arrival_time": "08:15:00", "departure_time": "08:15:00"},
        ],
    )
    tg = TransitGraph(g, paths, schedule)
    junc = tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert "55" in junc["routes"], "Route 55 should connect to itself across the hub"
    assert not junc.get("interlines"), "Route 55 must not be hijacked into a 55<->50 interline"


def test_allowed_routes_filters_trips_and_drops_interlines_with_absent_partners():
    """Filtering trips to allowed_routes keeps shared shapes and drops inferred/manual Interlines with absent partners."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.49, 43.45)
    coords = {1: (ox - 120.0, oy), 2: (ox, oy), 3: (ox + 120.0, oy)}
    g = _make_utm_graph(coords, [(1, 2), (2, 3)])
    paths = {
        "shared_w": [(1, 2, 0)],
        "east": [(2, 3, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "301", "route_color": "006BB7"},
            {"route_id": "302", "route_color": "003366"},
            {"route_id": "7", "route_color": "009900"},
        ],
        trips=[
            # 301 and 7 share shape "shared_w"; 301 and 302 meet at node 2 via both block_id and manual interline.
            {"route_id": "301", "trip_id": "t301", "shape_id": "shared_w", "block_id": "blk1"},
            {"route_id": "7", "trip_id": "t7", "shape_id": "shared_w", "block_id": "blk2"},
            {"route_id": "302", "trip_id": "t302", "shape_id": "east", "block_id": "blk1"},
        ],
        stop_times=[
            {"trip_id": "t301", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t7", "arrival_time": "08:05:00", "departure_time": "08:05:00"},
            {"trip_id": "t302", "arrival_time": "08:15:00", "departure_time": "08:15:00"},
        ],
    )

    # Full route set preserves both routes on the shared edge and the 301<->302 interline.
    tg_all = TransitGraph(g, paths, schedule, manual_interlines=[("301", "302")])
    junc_all = tg_all.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc_all["interlines"]
    assert set(tg_all.graph.edges[(1, (1, 2, 0)), (2, (1, 2, 0))]["routes"]) == {"301", "7"}

    # Band containing only 301 keeps the shared shape for 301, excludes 7 and 302, and drops the interline.
    tg_301 = TransitGraph(
        g, paths, schedule, manual_interlines=[("301", "302")], allowed_routes={"301"}
    )
    edge_w = tg_301.graph.edges[(1, (1, 2, 0)), (2, (1, 2, 0))]
    edge_e = tg_301.graph.edges[(2, (2, 3, 0)), (3, (2, 3, 0))]
    junc_301 = tg_301.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert set(edge_w["routes"]) == {"301"}
    assert edge_e["routes"] == {}
    assert not junc_301["interlines"]
    assert tg_301._is_dangling_end("301", (2, (1, 2, 0)))


def test_filtered_middle_block_trip_does_not_create_spurious_block_or_interline_link():
    """Filtering out B from A->B->A or A->B->C blocks must not fabricate links across B."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.49, 43.45)
    coords = {1: (ox - 120.0, oy), 2: (ox, oy), 3: (ox + 120.0, oy), 4: (ox, oy + 120.0)}
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (4, 2)])
    paths = {"w": [(1, 2, 0)], "e": [(2, 3, 0)], "n": [(4, 2, 0)]}
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "A", "route_color": "AA0000"},
            {"route_id": "B", "route_color": "00AA00"},
            {"route_id": "C", "route_color": "0000AA"},
        ],
        trips=[
            # Block 1: A -> B -> A at node 2; removing B must NOT link A to A via _linkBlocks.
            {"route_id": "A", "trip_id": "tA1", "shape_id": "w", "block_id": "b_aba"},
            {"route_id": "B", "trip_id": "tB1", "shape_id": "e", "block_id": "b_aba"},
            {"route_id": "A", "trip_id": "tA2", "shape_id": "e", "block_id": "b_aba"},
            # Extra unblocked route A arrival on branch n->2 so _linkHeadToTailEnds does not pair w->e.
            {"route_id": "A", "trip_id": "tA_extra", "shape_id": "n", "block_id": "b_extra"},
            # Block 2: A -> B -> C at node 2; removing B must NOT interline A with C.
            {"route_id": "A", "trip_id": "tA3", "shape_id": "w", "block_id": "b_abc"},
            {"route_id": "B", "trip_id": "tB2", "shape_id": "e", "block_id": "b_abc"},
            {"route_id": "C", "trip_id": "tC1", "shape_id": "e", "block_id": "b_abc"},
        ],
        stop_times=[
            {"trip_id": "tA1", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "tB1", "arrival_time": "08:15:00", "departure_time": "08:15:00"},
            {"trip_id": "tA2", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "tA_extra", "arrival_time": "08:45:00", "departure_time": "08:45:00"},
            {"trip_id": "tA3", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
            {"trip_id": "tB2", "arrival_time": "09:15:00", "departure_time": "09:15:00"},
            {"trip_id": "tC1", "arrival_time": "09:30:00", "departure_time": "09:30:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule, allowed_routes={"A", "C"})
    junc = tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert not junc.get("block_pairs"), f"Unexpected block link across filtered B: {junc}"
    assert not junc.get("interlines"), f"Unexpected interline across filtered B: {junc}"


def test_pattern_deduplication_preserves_interline_fractions_and_block_pairs():
    """Duplicate trips sharing (route_id, shape_id) deduplicate edges while preserving trip-count fractions."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.49, 43.45)
    coords = {1: (ox - 120.0, oy), 2: (ox, oy), 3: (ox + 120.0, oy), 4: (ox + 240.0, oy)}
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4)])
    paths = {"w": [(1, 2, 0)], "e": [(2, 3, 0)], "f": [(3, 4, 0)]}
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "A", "route_color": "AA0000"},
            {"route_id": "B", "route_color": "00AA00"},
        ],
        trips=[
            # 3 trips on A/w, only 1 transitions to B/e (f1 = 1/3 < 0.5 -> must NOT interline).
            # If pattern_counts were lost (n1 = 1), f1 would falsely be 1/1 = 1.0 >= 0.5!
            {"route_id": "A", "trip_id": "tA1", "shape_id": "w", "block_id": "blk_inter"},
            {"route_id": "A", "trip_id": "tA2", "shape_id": "w", "block_id": "blk_a2"},
            {"route_id": "A", "trip_id": "tA3", "shape_id": "w", "block_id": "blk_a3"},
            {"route_id": "B", "trip_id": "tB1", "shape_id": "e", "block_id": "blk_inter"},
            # Same-route block continuation B/e -> B/f repeated twice should deduplicate.
            {"route_id": "B", "trip_id": "tB2", "shape_id": "e", "block_id": "blk_b2"},
            {"route_id": "B", "trip_id": "tB3", "shape_id": "f", "block_id": "blk_b2"},
            {"route_id": "B", "trip_id": "tB4", "shape_id": "e", "block_id": "blk_b3"},
            {"route_id": "B", "trip_id": "tB5", "shape_id": "f", "block_id": "blk_b3"},
        ],
        stop_times=[
            {"trip_id": "tA1", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "tA2", "arrival_time": "08:10:00", "departure_time": "08:10:00"},
            {"trip_id": "tA3", "arrival_time": "08:20:00", "departure_time": "08:20:00"},
            {"trip_id": "tB1", "arrival_time": "08:30:00", "departure_time": "08:30:00"},
            {"trip_id": "tB2", "arrival_time": "09:00:00", "departure_time": "09:00:00"},
            {"trip_id": "tB3", "arrival_time": "09:15:00", "departure_time": "09:15:00"},
            {"trip_id": "tB4", "arrival_time": "10:00:00", "departure_time": "10:00:00"},
            {"trip_id": "tB5", "arrival_time": "10:15:00", "departure_time": "10:15:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    edge_w = tg.graph.edges[(1, (1, 2, 0)), (2, (1, 2, 0))]
    assert edge_w["routes"]["A"] == [("tA1", 1)]
    assert tg._edge_trip_counts[((1, (1, 2, 0)), (2, (1, 2, 0))), "A"] == 3
    junc_ab = tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert not junc_ab.get("interlines")
    junc_bb = tg.graph.edges[(3, (2, 3, 0)), (3, (3, 4, 0))]
    assert junc_bb["block_pairs"]["B"] == {("tB1", "tB3")}


def test_head_to_tail_bounded_search_bridges_near_gap_and_ignores_far_gap():
    """_linkHeadToTailEnds bridges gaps <= max_gap and leaves gaps > max_gap unlinked."""
    utm17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm17(-80.49, 43.45)
    coords = {
        1: (ox - 150.0, oy),
        2: (ox - 50.0, oy),
        3: (ox + 10.0, oy),   # 60 m gap from node 2 (<= 80 m)
        4: (ox + 150.0, oy),
        5: (ox - 150.0, oy + 200.0),
        6: (ox - 60.0, oy + 200.0),
        7: (ox + 60.0, oy + 200.0),  # 120 m gap from node 6 (> 80 m)
        8: (ox + 200.0, oy + 200.0),
    }
    g = _make_utm_graph(coords, [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8)])
    paths = {
        "n_in": [(1, 2, 0)],
        "n_out": [(3, 4, 0)],
        "f_in": [(5, 6, 0)],
        "f_out": [(7, 8, 0)],
    }
    schedule = _make_schedule(
        utm17,
        ox,
        oy,
        routes=[
            {"route_id": "near", "route_color": "0055AA"},
            {"route_id": "far", "route_color": "AA5500"},
        ],
        trips=[
            {"route_id": "near", "trip_id": "tn_in", "shape_id": "n_in"},
            {"route_id": "near", "trip_id": "tn_out", "shape_id": "n_out"},
            {"route_id": "far", "trip_id": "tf_in", "shape_id": "f_in"},
            {"route_id": "far", "trip_id": "tf_out", "shape_id": "f_out"},
        ],
        stop_times=[
            {"trip_id": "tn_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "tn_out", "arrival_time": "08:10:00", "departure_time": "08:10:00"},
            {"trip_id": "tf_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "tf_out", "arrival_time": "08:10:00", "departure_time": "08:10:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    assert "near" in tg.graph.edges[(2, (2, 3, 0)), (3, (2, 3, 0))]["routes"]
    assert not tg._is_dangling_end("near", (2, (1, 2, 0)))
    assert "far" not in tg.graph.edges[(6, (6, 7, 0)), (7, (6, 7, 0))]["routes"]
    assert tg._is_dangling_end("far", (6, (5, 6, 0)))
