"""Unit tests for interlined route detection, overlap trimming, gap bridging, and rendering."""

from __future__ import annotations

import json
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


def test_interline_overlap_trims_redundant_segment_and_aligns_routes(tmp_path):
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

    out_file = tmp_path / "interline_overlap.geojson"
    m.renderAsJson(str(out_file))
    geojson = json.loads(out_file.read_text(encoding="utf-8"))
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


def test_interline_same_node_meet_renders_split_colored_junction(tmp_path):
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
    out_file = tmp_path / "interline_meet.geojson"
    SimpleMap(tg).renderAsJson(str(out_file))
    geojson = json.loads(out_file.read_text(encoding="utf-8"))

    il_feats = [f for f in geojson["features"] if "interline" in f["properties"]]
    assert len(il_feats) == 2
    strokes = {f["properties"]["stroke"].upper() for f in il_feats}
    assert strokes == {"#FF0000", "#0000FF"}
    routes = {f["properties"]["route"] for f in il_feats}
    assert routes == {"13", "19"}
    assert all(f["properties"].get("junction") is True for f in il_feats)
    # The two half-curves meet at the midpoint.
    assert il_feats[0]["geometry"]["coordinates"][-1] == il_feats[1]["geometry"]["coordinates"][0]
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_interline_gap_bridges_short_unserved_segment(tmp_path):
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

    out_file = tmp_path / "interline_gap.geojson"
    SimpleMap(tg).renderAsJson(str(out_file))
    geojson = json.loads(out_file.read_text(encoding="utf-8"))
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"


def test_rapid_transit_extension_links_rail_and_matching_brand_bus():
    """A light rail route and matching-brand bus extension meeting at a hub node are linked."""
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
            {"route_id": "301", "route_color": "E11D48", "route_long_name": "ION light rail", "route_type": 0},
            {"route_id": "302", "route_color": "16A34A", "route_long_name": "ION bus", "route_type": 3},
        ],
        trips=[
            {"route_id": "301", "trip_id": "t301", "shape_id": "s301", "block_id": "b_rail"},
            {"route_id": "302", "trip_id": "t302", "shape_id": "s302", "block_id": "b_bus"},
        ],
        stop_times=[
            {"trip_id": "t301", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t302", "arrival_time": "08:00:00", "departure_time": "08:00:00"},
        ],
    )

    tg = TransitGraph(g, paths, schedule)
    junc = tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc.get("interlines"), "Expected 301 <-> 302 rapid transit extension link at node 2"


def test_head_to_tail_bridges_short_same_route_gap(tmp_path):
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

    out_file = tmp_path / "same_route_gap.geojson"
    SimpleMap(tg).renderAsJson(str(out_file))
    geojson = json.loads(out_file.read_text(encoding="utf-8"))
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0, f"Unexpected anomalies: {report['anomalies']}"
