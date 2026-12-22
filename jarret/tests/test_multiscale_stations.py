"""Unit tests for multi-scale Station Catalog visibility, Station Merge, and Station Thinning (#41)."""

from __future__ import annotations

import gtfs_kit as gk
import networkx as nx
import pandas as pd
import pyproj
from shapely.geometry import LineString

from ..multiscale import ProvenanceMap, ProvenanceTarget
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig
from ..stations import (
    StationCatalog,
    StationRecord,
    merge_couplet_stations,
    thin_stations,
)

_UTM17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")


def _to_wgs84(x: float, y: float) -> tuple[float, float]:
    lon, lat = _UTM17(x, y, inverse=True)
    return float(lat), float(lon)


def _make_feed(
    stops_rows: list[dict[str, object]],
    route_ids: list[tuple[str, str, int]],
    trips_rows: list[dict[str, object]],
    stop_times_rows: list[dict[str, object]],
) -> gk.Feed:
    agency = pd.DataFrame(
        [
            {
                "agency_id": "grt",
                "agency_name": "GRT",
                "agency_url": "https://www.grt.ca",
                "agency_timezone": "America/Toronto",
            }
        ]
    )
    routes = pd.DataFrame(
        [
            {
                "route_id": rid,
                "route_short_name": short,
                "route_type": rtype,
                "route_color": "006BB7",
            }
            for rid, short, rtype in route_ids
        ]
    )
    return gk.Feed(
        dist_units="m",
        agency=agency,
        routes=routes,
        stops=pd.DataFrame(stops_rows),
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(stop_times_rows),
    )


def test_station_catalog_populates_stop_sequence_terminus_and_directions():
    lat0, lon0 = _to_wgs84(540000.0, 4810000.0)
    lat1, lon1 = _to_wgs84(540000.0, 4810500.0)
    lat2, lon2 = _to_wgs84(540150.0, 4810500.0)
    lat3, lon3 = _to_wgs84(540000.0, 4811000.0)

    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_term", "stop_name": "Fairway Station", "stop_lat": lat0, "stop_lon": lon0},
            {"stop_id": "s_nb", "stop_name": "Frederick Station", "stop_lat": lat1, "stop_lon": lon1},
            {"stop_id": "s_sb", "stop_name": "Queen Station", "stop_lat": lat2, "stop_lon": lon2},
            {"stop_id": "s_end", "stop_name": "Conestoga Station", "stop_lat": lat3, "stop_lon": lon3},
        ],
        route_ids=[("301", "301", 0)],
        trips_rows=[
            {"route_id": "301", "service_id": "w", "trip_id": "t_nb", "direction_id": 0},
            {"route_id": "301", "service_id": "w", "trip_id": "t_sb", "direction_id": 1},
        ],
        stop_times_rows=[
            {"trip_id": "t_nb", "stop_id": "s_term", "stop_sequence": 1, "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t_nb", "stop_id": "s_nb", "stop_sequence": 2, "arrival_time": "08:03:00", "departure_time": "08:03:00"},
            {"trip_id": "t_nb", "stop_id": "s_end", "stop_sequence": 3, "arrival_time": "08:06:00", "departure_time": "08:06:00"},
            {"trip_id": "t_sb", "stop_id": "s_end", "stop_sequence": 1, "arrival_time": "08:10:00", "departure_time": "08:10:00"},
            {"trip_id": "t_sb", "stop_id": "s_sb", "stop_sequence": 4, "arrival_time": "08:13:00", "departure_time": "08:13:00"},
            {"trip_id": "t_sb", "stop_id": "s_term", "stop_sequence": 5, "arrival_time": "08:16:00", "departure_time": "08:16:00"},
        ],
    )

    catalog = StationCatalog.from_schedule(feed, _UTM17, resolved_route_ids=["301"])
    by_name = {s.name: s for s in catalog.stations}

    assert by_name["Fairway Station"].is_terminus is True
    assert by_name["Fairway Station"].stop_sequence_by_route == {"301": 1}
    assert by_name["Frederick Station"].is_terminus is False
    assert by_name["Frederick Station"].stop_sequence_by_route == {"301": 2}
    assert by_name["Queen Station"].is_terminus is False
    assert by_name["Queen Station"].stop_sequence_by_route == {"301": 4}
    assert by_name["Conestoga Station"].is_terminus is True
    assert by_name["Conestoga Station"].stop_sequence_by_route == {"301": 3}

    # Backwards-compatible defaults on StationRecord.
    default_rec = StationRecord(name="X", stop_ids=["1"], station_routes=["301"], x=0.0, y=0.0)
    assert default_rec.merged_names == ()
    assert default_rec.stop_sequence_by_route == {}
    assert default_rec.is_terminus is False
    assert default_rec.sort_key == 0.0
    assert default_rec.is_hub is False

    # Direction index exposes opposite directions for couplet stops and both for shared stops.
    assert catalog.stop_route_directions(by_name["Frederick Station"], "301") == frozenset({0})
    assert catalog.stop_route_directions(by_name["Queen Station"], "301") == frozenset({1})
    assert catalog.stop_route_directions(by_name["Fairway Station"], "301") == frozenset({0, 1})


def test_filter_for_band_excludes_hidden_routes_and_empty_extra_stations():
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="ION + Bus",
                stop_ids=["s1"],
                station_routes=["301", "7"],
                x=0.0,
                y=0.0,
                from_station_routes=True,
                stop_sequence_by_route={"301": 2, "7": 9},
            ),
            StationRecord(
                name="Bus Only",
                stop_ids=["s2"],
                station_routes=["7"],
                x=500.0,
                y=0.0,
                from_station_routes=True,
                stop_sequence_by_route={"7": 3},
            ),
            StationRecord(
                name="Extra Near Drawn",
                stop_ids=["s3"],
                station_routes=["12"],
                x=1000.0,
                y=0.0,
                from_station_routes=False,
            ),
            StationRecord(
                name="Extra Empty",
                stop_ids=["s4"],
                station_routes=["12"],
                x=2000.0,
                y=0.0,
                from_station_routes=False,
            ),
        ),
        _stops_by_key={
            "ion + bus": ((0.0, 0.0, ("301", "7", "99")),),
            "extra near drawn": ((1050.0, 0.0, ("301", "12")),),
            "extra empty": ((2050.0, 0.0, ("12",)),),
        },
        _stop_route_directions={("s1", "301"): frozenset({0, 1})},
    )

    filtered = catalog.filter_for_band({"301"})
    by_name = {s.name: s for s in filtered.stations}

    assert set(by_name) == {"ION + Bus", "Extra Near Drawn"}
    assert by_name["ION + Bus"].station_routes == ["301"]
    assert by_name["ION + Bus"].stop_sequence_by_route == {"301": 2}
    assert by_name["Extra Near Drawn"].station_routes == ["301"]
    assert filtered.connecting_routes_for(by_name["ION + Bus"]) == {"301"}
    assert filtered.stop_route_directions(by_name["ION + Bus"], "301") == frozenset({0, 1})


def _make_couplet_graphs():
    fine_g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 50.0),
        2: (1000.0, 50.0),
        3: (0.0, -50.0),
        4: (1000.0, -50.0),
        5: (1000.0, 200.0),
        6: (2000.0, 200.0),
    }
    for nid, (x, y) in coords.items():
        fine_g.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (3, 4), (5, 6)):
        ls = LineString([coords[u], coords[v]])
        fine_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        fine_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    coarse_g = nx.MultiDiGraph()
    ccoords = {10: (0.0, 0.0), 20: (1000.0, 0.0), 30: (2000.0, 0.0)}
    for nid, (x, y) in ccoords.items():
        coarse_g.add_node(nid, x=x, y=y)
    for u, v in ((10, 20), (20, 30)):
        ls = LineString([ccoords[u], ccoords[v]])
        coarse_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        coarse_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)
    return fine_g, coarse_g


def test_merge_couplet_stations_noop_when_provenance_none():
    fine_g, coarse_g = _make_couplet_graphs()
    catalog = StationCatalog(
        stations=(
            StationRecord(name="A", stop_ids=["s1"], station_routes=["301"], x=500.0, y=50.0),
            StationRecord(name="B", stop_ids=["s2"], station_routes=["301"], x=500.0, y=-50.0),
        ),
        _stops_by_key={},
    )
    assert merge_couplet_stations(catalog, fine_g, coarse_g, None, 100.0) == catalog


def test_merge_couplet_stations_merges_opposite_gtfs_directions_in_gtfs_order():
    fine_g, coarse_g = _make_couplet_graphs()
    # Both canonical fine edges share orientation=+1 on coarse edge (10, 20, 0);
    # GTFS direction_id identifies them as opposite directions of route 301.
    prov = ProvenanceMap(
        {
            (1, 2, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
            (3, 4, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
            (5, 6, 0): [ProvenanceTarget((20, 30, 0), orientation=1, overlap_m=1000.0)],
        }
    )
    # Intentionally list Queen (seq 8) before Frederick (seq 5) to verify GTFS ordering.
    queen = StationRecord(
        name="Queen",
        stop_ids=["6011"],
        station_routes=["301", "7"],
        x=520.0,
        y=-50.0,
        stop_sequence_by_route={"301": 8, "7": 2},
        is_terminus=False,
    )
    frederick = StationRecord(
        name="Frederick",
        stop_ids=["6113"],
        station_routes=["301"],
        x=480.0,
        y=50.0,
        stop_sequence_by_route={"301": 5},
        is_terminus=True,
    )
    far_opp = StationRecord(
        name="Far Opp",
        stop_ids=["6999"],
        station_routes=["301"],
        x=1500.0,
        y=200.0,
        stop_sequence_by_route={"301": 12},
    )
    catalog = StationCatalog(
        stations=(queen, frederick, far_opp),
        _stops_by_key={},
        _stop_route_directions={
            ("6113", "301"): frozenset({0}),
            ("6011", "301"): frozenset({1}),
            ("6999", "301"): frozenset({1}),
        },
    )

    merged = merge_couplet_stations(catalog, fine_g, coarse_g, prov, marker_len_m=80.0)
    by_name = {s.name: s for s in merged.stations}
    assert set(by_name) == {"Frederick / Queen", "Far Opp"}

    fq = by_name["Frederick / Queen"]
    assert fq.merged_names == ("Frederick", "Queen")
    assert fq.stop_ids == ["6011", "6113"]
    assert fq.station_routes == ["301", "7"]
    assert fq.stop_sequence_by_route == {"301": 5, "7": 2}
    assert fq.is_terminus is True
    assert fq.x == 500.0
    assert fq.y == 0.0


def test_merge_couplet_stations_respects_orientation_distance_and_bidirectional_guards():
    fine_g, coarse_g = _make_couplet_graphs()
    prov_opp = ProvenanceMap(
        {
            (1, 2, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
            (3, 4, 0): [ProvenanceTarget((10, 20, 0), orientation=-1, overlap_m=1000.0)],
        }
    )
    # 1. Provenance-only opposite orientation within along-corridor marker_len_m merges.
    cat_opp = StationCatalog(
        stations=(
            StationRecord(
                name="Willis Way",
                stop_ids=["s1"],
                station_routes=["301"],
                x=490.0,
                y=50.0,
                stop_sequence_by_route={"301": 3},
            ),
            StationRecord(
                name="Waterloo Public Square",
                stop_ids=["s2"],
                station_routes=["301"],
                x=510.0,
                y=-50.0,
                stop_sequence_by_route={"301": 10},
            ),
        ),
        _stops_by_key={},
    )
    res_opp = merge_couplet_stations(cat_opp, fine_g, coarse_g, prov_opp, marker_len_m=40.0)
    assert [s.name for s in res_opp.stations] == ["Willis Way / Waterloo Public Square"]

    # 2. Same provenance orientation (no GTFS dir info) does NOT merge.
    prov_same = ProvenanceMap(
        {
            (1, 2, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
            (3, 4, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
        }
    )
    res_same = merge_couplet_stations(cat_opp, fine_g, coarse_g, prov_same, marker_len_m=40.0)
    assert len(res_same.stations) == 2

    # 3. Along-corridor distance > marker_len_m does NOT merge.
    cat_far = StationCatalog(
        stations=(
            StationRecord(name="A", stop_ids=["s1"], station_routes=["301"], x=200.0, y=50.0),
            StationRecord(name="B", stop_ids=["s2"], station_routes=["301"], x=350.0, y=-50.0),
        ),
        _stops_by_key={},
    )
    assert len(merge_couplet_stations(cat_far, fine_g, coarse_g, prov_opp, marker_len_m=80.0).stations) == 2

    # 4. Bidirectional {0, 1} stations do NOT merge even when provenance orientations differ.
    cat_bidir = StationCatalog(
        stations=(
            StationRecord(name="A", stop_ids=["s1"], station_routes=["301"], x=500.0, y=50.0),
            StationRecord(name="B", stop_ids=["s2"], station_routes=["301"], x=500.0, y=-50.0),
        ),
        _stops_by_key={},
        _stop_route_directions={
            ("s1", "301"): frozenset({0, 1}),
            ("s2", "301"): frozenset({0, 1}),
        },
    )
    assert len(merge_couplet_stations(cat_bidir, fine_g, coarse_g, prov_opp, marker_len_m=80.0).stations) == 2

    # 5. Stations sharing no route do NOT merge.
    cat_diff_rt = StationCatalog(
        stations=(
            StationRecord(name="A", stop_ids=["s1"], station_routes=["301"], x=500.0, y=50.0),
            StationRecord(name="B", stop_ids=["s2"], station_routes=["7"], x=500.0, y=-50.0),
        ),
        _stops_by_key={},
    )
    assert len(merge_couplet_stations(cat_diff_rt, fine_g, coarse_g, prov_opp, marker_len_m=80.0).stations) == 2


def test_merge_couplet_stations_flattens_multipart_merges():
    fine_g = nx.MultiDiGraph()
    coords = {1: (0.0, 50.0), 2: (1000.0, 50.0), 3: (0.0, 0.0), 4: (1000.0, 0.0), 5: (0.0, -50.0), 6: (1000.0, -50.0)}
    for nid, (x, y) in coords.items():
        fine_g.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (3, 4), (5, 6)):
        ls = LineString([coords[u], coords[v]])
        fine_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        fine_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    coarse_g = nx.MultiDiGraph()
    coarse_g.add_node(10, x=0.0, y=0.0)
    coarse_g.add_node(20, x=1000.0, y=0.0)
    cls = LineString([(0.0, 0.0), (1000.0, 0.0)])
    coarse_g.add_edge(10, 20, key=0, geom=cls, length=cls.length)
    coarse_g.add_edge(20, 10, key=0, geom=LineString(list(reversed(cls.coords))), length=cls.length)

    prov = ProvenanceMap(
        {
            (1, 2, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
            (3, 4, 0): [ProvenanceTarget((10, 20, 0), orientation=-1, overlap_m=1000.0)],
            (5, 6, 0): [ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=1000.0)],
        }
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(name="C", stop_ids=["s3"], station_routes=["301"], x=510.0, y=-50.0, stop_sequence_by_route={"301": 9}),
            StationRecord(name="A / B", stop_ids=["s1", "s2"], station_routes=["301"], x=500.0, y=20.0, merged_names=("A", "B"), stop_sequence_by_route={"301": 2}),
        ),
        _stops_by_key={},
    )
    merged = merge_couplet_stations(catalog, fine_g, coarse_g, prov, marker_len_m=80.0)
    assert len(merged.stations) == 1
    assert merged.stations[0].name == "A / B / C"
    assert merged.stations[0].merged_names == ("A", "B", "C")


def _make_line_graph(nodes_xy: dict[int, tuple[float, float]], edges: list[tuple[int, int]]):
    g = nx.MultiDiGraph()
    for nid, (x, y) in nodes_xy.items():
        g.add_node(nid, x=x, y=y)
    for u, v in edges:
        ls = LineString([nodes_xy[u], nodes_xy[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)
    return g


def test_thin_stations_disabled_populates_sort_key_and_is_hub():
    catalog = StationCatalog(
        stations=(
            StationRecord(name="Mid", stop_ids=["s1"], station_routes=["301"], x=100.0, y=0.0, stop_sequence_by_route={"301": 5}),
            StationRecord(name="Term", stop_ids=["s2"], station_routes=["301"], x=110.0, y=0.0, is_terminus=True, stop_sequence_by_route={"301": 1}),
            StationRecord(name="Hub", stop_ids=["s3"], station_routes=["301"], x=120.0, y=0.0, stop_sequence_by_route={"301": 9}),
            StationRecord(name="Prio", stop_ids=["s4"], station_routes=["301"], x=125.0, y=0.0, stop_sequence_by_route={"301": 8}),
        ),
        _stops_by_key={},
    )
    res = thin_stations(
        catalog,
        None,
        None,
        circular_names=("Hub",),
        priority_names=("Prio",),
    )
    by_name = {s.name: s for s in res.stations}
    assert set(by_name) == {"Mid", "Term", "Hub", "Prio"}
    assert by_name["Hub"].is_hub is True
    assert by_name["Prio"].is_hub is True
    assert by_name["Term"].is_hub is False
    assert by_name["Mid"].is_hub is False
    # Lower sort_key = higher importance: hubs before terminus before mid-line.
    assert max(by_name["Hub"].sort_key, by_name["Prio"].sort_key) < by_name["Term"].sort_key
    assert by_name["Term"].sort_key < by_name["Mid"].sort_key


def test_thin_stations_respects_along_route_distance_and_priority_order():
    # Straight corridor 0..1000 m plus U-shaped loop where two nodes are 80m apart Euclidean
    # but 500m apart along the corridor.
    g = _make_line_graph(
        {1: (0.0, 0.0), 2: (1000.0, 0.0), 3: (1000.0, 210.0), 4: (790.0, 210.0), 5: (790.0, 80.0)},
        [(1, 2), (2, 3), (3, 4), (4, 5)],
    )
    groups = ResolvedRouteGroups.from_metadata(
        {
            "rapid": RouteGroupConfig(routes=("301", "7")),
            "ion": RouteGroupConfig(routes=("301",)),
        },
        {
            "301": {"route_id": "301", "route_short_name": "301", "route_type": 0},
            "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
            "12": {"route_id": "12", "route_short_name": "12", "route_type": 3},
            "99": {"route_id": "99", "route_short_name": "99", "route_type": 3},
        },
    )
    # Cluster A near x=200 (all < 200m apart along route):
    #   Hub1 (circular) and Hub2 (priority) -> BOTH survive!
    # Cluster B near x=500 (all < 200m apart along route):
    #   Interchange (301 + 7 -> weight 4.0 + 2.0 = 6.0, highest matching group wins!)
    #   beats Term (301, weight 4.0, is_terminus=True)
    #   beats SeqEarly (301, seq 2)
    #   beats SeqLate (301, seq 5)
    # Cluster C: Unrelated on route 99 at x=200 (shares NO route with Hub1/Hub2) -> survives!
    # Cluster D: U-loop end at (790, 80) is 80m Euclidean from (790, 0) but > 500m along graph -> survives!
    catalog = StationCatalog(
        stations=(
            StationRecord(name="Hub1", stop_ids=["h1"], station_routes=["301"], x=100.0, y=0.0, stop_sequence_by_route={"301": 10}),
            StationRecord(name="Hub2", stop_ids=["h2"], station_routes=["301"], x=130.0, y=0.0, stop_sequence_by_route={"301": 11}),
            StationRecord(name="NearHub", stop_ids=["nh"], station_routes=["301"], x=150.0, y=0.0, stop_sequence_by_route={"301": 1}),
            StationRecord(name="Unrelated", stop_ids=["u1"], station_routes=["99"], x=105.0, y=0.0),
            StationRecord(name="SeqLate", stop_ids=["sl"], station_routes=["301"], x=500.0, y=0.0, stop_sequence_by_route={"301": 5}),
            StationRecord(name="SeqEarly", stop_ids=["se"], station_routes=["301"], x=510.0, y=0.0, stop_sequence_by_route={"301": 2}),
            StationRecord(name="Term", stop_ids=["tm"], station_routes=["301"], x=520.0, y=0.0, is_terminus=True, stop_sequence_by_route={"301": 9}),
            StationRecord(name="Interchange", stop_ids=["ix"], station_routes=["301", "7"], x=530.0, y=0.0, stop_sequence_by_route={"301": 8}),
            StationRecord(name="LoopBase", stop_ids=["lb"], station_routes=["301"], x=790.0, y=0.0, stop_sequence_by_route={"301": 6}),
            StationRecord(name="LoopTip", stop_ids=["lt"], station_routes=["301"], x=790.0, y=80.0, stop_sequence_by_route={"301": 7}),
        ),
        _stops_by_key={},
    )
    res = thin_stations(
        catalog,
        g,
        min_spacing_m=200.0,
        circular_names=("Hub1",),
        priority_names=("Hub2",),
        route_weights={"rapid": 2.0, "ion": 4.0},
        resolved_groups=groups,
        allowed_routes={"301", "7", "99"},
    )
    kept = {s.name for s in res.stations}
    assert kept == {"Hub1", "Hub2", "Unrelated", "Interchange", "LoopBase", "LoopTip"}


def test_thin_stations_tiebreaks_terminus_then_gtfs_order_and_nests_outward():
    g = _make_line_graph({1: (0.0, 0.0), 2: (1000.0, 0.0)}, [(1, 2)])
    catalog = StationCatalog(
        stations=(
            StationRecord(name="MidLate", stop_ids=["m2"], station_routes=["301"], x=100.0, y=0.0, stop_sequence_by_route={"301": 6}),
            StationRecord(name="MidEarly", stop_ids=["m1"], station_routes=["301"], x=110.0, y=0.0, stop_sequence_by_route={"301": 2}),
            StationRecord(name="TermA", stop_ids=["t1"], station_routes=["301"], x=400.0, y=0.0, is_terminus=True, stop_sequence_by_route={"301": 9}),
            StationRecord(name="MidNearTerm", stop_ids=["mt"], station_routes=["301"], x=410.0, y=0.0, stop_sequence_by_route={"301": 1}),
        ),
        _stops_by_key={},
    )
    res = thin_stations(catalog, g, min_spacing_m=100.0)
    assert {s.name for s in res.stations} == {"MidEarly", "TermA"}

    # Nested outward: merged station A / B qualifies if either constituent survived finer band.
    merged_cat = StationCatalog(
        stations=(
            StationRecord(name="A / B", stop_ids=["a", "b"], station_routes=["301"], x=100.0, y=0.0, merged_names=("A", "B")),
            StationRecord(name="Dropped", stop_ids=["d"], station_routes=["301"], x=500.0, y=0.0),
        ),
        _stops_by_key={},
    )
    nested = thin_stations(merged_cat, g, min_spacing_m=None, prev_band_survivors={"B"})
    assert [s.name for s in nested.stations] == ["A / B"]

    # Manual override bypasses nesting.
    overridden = thin_stations(
        merged_cat,
        g,
        min_spacing_m=None,
        prev_band_survivors={"B"},
        manual_override=True,
    )
    assert {s.name for s in overridden.stations} == {"A / B", "Dropped"}


def test_thin_stations_disconnected_falls_back_to_euclidean():
    g = _make_line_graph(
        {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (50.0, 40.0), 4: (150.0, 40.0)},
        [(1, 2), (3, 4)],
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(name="First", stop_ids=["s1"], station_routes=["301"], x=50.0, y=0.0, stop_sequence_by_route={"301": 1}),
            StationRecord(name="Second", stop_ids=["s2"], station_routes=["301"], x=50.0, y=40.0, stop_sequence_by_route={"301": 2}),
        ),
        _stops_by_key={},
    )
    res = thin_stations(catalog, g, min_spacing_m=100.0)
    assert [s.name for s in res.stations] == ["First"]

