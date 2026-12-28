"""Unit tests for multi-scale Station Catalog visibility, Station Merge, and Station Thinning (#41)."""

from __future__ import annotations

import gtfs_kit as gk
import networkx as nx
import pandas as pd
import pyproj
from shapely.geometry import LineString

from ..config import (
    BandConfig,
    BandStationMarkerOverride,
    BandStyleOverride,
    JarrettConfig,
    StationsConfig,
    StyleConfig,
)
from ..corridors import LayoutConfig
from ..graph import TransitGraph
from ..multiscale import ProvenanceMap, ProvenanceTarget
from ..overlay import build_line_width_expression, build_overlay_spec
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig
from ..scene import StationMarker, build_scene
from ..stations import (
    StationCatalog,
    StationRecord,
    merge_couplet_stations,
    thin_stations,
)
from ..transitmap import SimpleMap, prepare_band_station_catalog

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


def _make_scene_corridor_graph():
    e1 = (0, 1, 0)
    g = nx.Graph()
    g.add_node((0, e1), order=[])
    g.add_node((1, e1), order=[])
    g.add_edge(
        (0, e1),
        (1, e1),
        junction=False,
        geom=LineString([(540000.0, 4810000.0), (541000.0, 4810000.0)]),
        sequence=["301", "7"],
        offsets={"301": -7.0, "7": 7.0},
        width=14.0,
    )
    return g


def test_build_scene_skips_empty_markers_and_attaches_marker_metadata():
    g = _make_scene_corridor_graph()
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.5,
        route_colors={"301": "006BB7", "7": "DC2626"},
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Hidden Only",
                stop_ids=["s0"],
                station_routes=["99"],
                x=540200.0,
                y=4810000.0,
            ),
            StationRecord(
                name="Main Pill",
                stop_ids=["s1", "s2"],
                station_routes=["301", "99"],
                x=540500.0,
                y=4810000.0,
                merged_names=("Main N", "Main S"),
                sort_key=2.0,
                is_hub=False,
            ),
            StationRecord(
                name="Hub A / Hub B",
                stop_ids=["s3"],
                station_routes=["301"],
                x=540800.0,
                y=4810000.0,
                merged_names=("Hub A", "Hub B"),
                sort_key=0.0,
                is_hub=True,
            ),
        ),
        _stops_by_key={
            "main pill": ((540500.0, 4810000.0, ("301", "7", "99")),),
        },
    )
    scene = build_scene(
        g,
        cfg,
        _UTM17,
        station_catalog=catalog,
        stations=StationsConfig(circular=("Hub A",)),
    )
    by_name = {m.name: m for m in scene.stations}
    assert set(by_name) == {"Main Pill", "Hub A / Hub B"}

    pill = by_name["Main Pill"]
    assert pill.station_routes == ["301"]
    assert "99" not in pill.routes
    assert pill.marker_kind == "pill"
    assert pill.corridor_angle_deg == 0.0
    assert pill.pill_half_len_m > 0.0
    assert pill.sort_key == 2.0
    assert pill.is_hub is False
    assert pill.merged_names == ("Main N", "Main S")

    hub = by_name["Hub A / Hub B"]
    assert hub.marker_kind == "circle"
    assert hub.is_hub is True
    assert hub.sort_key == 0.0
    assert hub.pill_half_len_m > 0.0
    assert hub.merged_names == ("Hub A", "Hub B")

    # Backwards-compatible defaults on StationMarker.
    default_marker = StationMarker(
        name="D",
        polygon=pill.polygon,
        stop_ids=["1"],
        station_routes=["301"],
        routes=["301"],
    )
    assert default_marker.marker_kind == "pill"
    assert default_marker.corridor_angle_deg == 0.0
    assert default_marker.pill_half_len_m == 0.0
    assert default_marker.is_hub is False
    assert default_marker.sort_key == 0.0
    assert default_marker.merged_names == ()


def test_build_scene_hidden_station_leaves_zero_geometry_trace():
    # Route 7 terminates 25m past the hidden station (inside overshoot clip range).
    # When hidden (no drawn station matches), route 7 must NOT be clipped.
    e1 = (0, 1, 0)
    e2 = (2, 3, 0)
    g = nx.Graph()
    g.add_node((0, e1), order=[])
    g.add_node((1, e1), order=[])
    g.add_node((2, e2), order=[])
    g.add_node((3, e2), order=[])
    g.add_edge(
        (0, e1),
        (1, e1),
        junction=False,
        geom=LineString([(540000.0, 4810000.0), (541000.0, 4810000.0)]),
        sequence=["301"],
        offsets={"301": 0.0},
        width=14.0,
    )
    g.add_edge(
        (2, e2),
        (3, e2),
        junction=False,
        geom=LineString([(540500.0, 4810200.0), (540500.0, 4809975.0)]),
        sequence=["7"],
        offsets={"7": 0.0},
        width=14.0,
    )
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.5,
        route_colors={"301": "006BB7", "7": "DC2626"},
    )
    baseline = build_scene(g, cfg, _UTM17, station_catalog=None, stations=StationsConfig())
    empty_cat = StationCatalog(
        stations=(
            StationRecord(
                name="Hidden Hub",
                stop_ids=["s1"],
                station_routes=["99"],
                x=540500.0,
                y=4810000.0,
            ),
        ),
        _stops_by_key={"hidden hub": ((540500.0, 4810000.0, ("7", "99")),)},
    )
    with_hidden = build_scene(g, cfg, _UTM17, station_catalog=empty_cat, stations=StationsConfig())

    assert with_hidden.stations == []
    assert [list(s.geometry.coords) for s in with_hidden.strokes] == [
        list(s.geometry.coords) for s in baseline.strokes
    ]
    assert [list(j.geometry.coords) for j in with_hidden.junctions] == [
        list(j.geometry.coords) for j in baseline.junctions
    ]


def _make_simple_map_fixture():
    lat0, lon0 = _to_wgs84(540000.0, 4810000.0)
    lat1, lon1 = _to_wgs84(540300.0, 4810000.0)
    lat2, lon2 = _to_wgs84(541000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s0", "stop_name": "Alpha Station", "stop_lat": lat0, "stop_lon": lon0},
            {"stop_id": "s1", "stop_name": "Beta Station", "stop_lat": lat1, "stop_lon": lon1},
            {"stop_id": "s2", "stop_name": "Gamma Station", "stop_lat": lat2, "stop_lon": lon2},
        ],
        route_ids=[("301", "301", 0)],
        trips_rows=[
            {"route_id": "301", "service_id": "w", "trip_id": "t0", "shape_id": "sh0", "direction_id": 0},
        ],
        stop_times_rows=[
            {"trip_id": "t0", "stop_id": "s0", "stop_sequence": 1, "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t0", "stop_id": "s1", "stop_sequence": 2, "arrival_time": "08:02:00", "departure_time": "08:02:00"},
            {"trip_id": "t0", "stop_id": "s2", "stop_sequence": 3, "arrival_time": "08:06:00", "departure_time": "08:06:00"},
        ],
    )
    g = _make_line_graph({1: (540000.0, 4810000.0), 2: (541000.0, 4810000.0)}, [(1, 2)])
    paths = {"sh0": [(1, 2, 0)]}
    return feed, g, paths


def test_simple_map_exposes_surviving_station_names_and_thins_with_prev_survivors():
    feed, g, paths = _make_simple_map_fixture()
    tg = TransitGraph(g, paths, feed)
    # Alpha (term) and Beta (mid, 300m away); at z=12 (~13.8 m/px), min_spacing=30 px -> ~415 m.
    st_cfg = StationsConfig(routes=("all",), min_spacing=30.0)
    m = SimpleMap(
        tg,
        style=StyleConfig(),
        stations=st_cfg,
        reference_zoom=12.0,
        coarse_graph=g,
        prev_band_survivors=("Alpha Station", "Gamma Station"),
    )
    assert set(m.surviving_station_names) == {"Alpha Station", "Gamma Station"}
    scene = m.build_scene()
    assert {s.name for s in scene.stations} == {"Alpha Station", "Gamma Station"}
    # Both Alpha and Gamma are termini; sort_key is populated deterministically.
    assert sorted(s.sort_key for s in scene.stations) == [0.0, 1.0]


def test_jarrett_main_cascades_station_thinning_outward_and_matches_single_band(tmp_path, monkeypatch):
    import json

    from .. import jarrett as cli_mod
    from ..packager import FakePackager
    from ..util import utm_projector_for_schedule

    # Stations along 2000m corridor:
    #   S0 (x=0, terminus)
    #   S1 (x=250, mid, seq 2)
    #   S2 (x=500, mid, seq 3)
    #   S3 (x=2000, terminus)
    # Finer band (z=14, ~3.47 m/px) with min_spacing=100 px (~347 m):
    #   keeps S0 (term), S3 (term), drops S1 (250m from S0), keeps S2 (500m from S0).
    # Coarser band (z=12, ~13.8 m/px) with min_spacing=5 px (~69 m):
    #   without nesting S1 would pop back in; WITH nesting S1 stays dropped!
    # Manual override band (z=10) sets stations.routes=["all"] explicitly -> bypasses nesting -> S1 returns!
    lat0, lon0 = _to_wgs84(540000.0, 4810000.0)
    lat1, lon1 = _to_wgs84(540250.0, 4810000.0)
    lat2, lon2 = _to_wgs84(540500.0, 4810000.0)
    lat3, lon3 = _to_wgs84(542000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s0", "stop_name": "S0", "stop_lat": lat0, "stop_lon": lon0},
            {"stop_id": "s1", "stop_name": "S1", "stop_lat": lat1, "stop_lon": lon1},
            {"stop_id": "s2", "stop_name": "S2", "stop_lat": lat2, "stop_lon": lon2},
            {"stop_id": "s3", "stop_name": "S3", "stop_lat": lat3, "stop_lon": lon3},
        ],
        route_ids=[("301", "301", 0)],
        trips_rows=[
            {"route_id": "301", "service_id": "w", "trip_id": "t0", "shape_id": "sh0", "direction_id": 0},
        ],
        stop_times_rows=[
            {"trip_id": "t0", "stop_id": "s0", "stop_sequence": 1, "arrival_time": "08:00:00", "departure_time": "08:00:00"},
            {"trip_id": "t0", "stop_id": "s1", "stop_sequence": 2, "arrival_time": "08:01:00", "departure_time": "08:01:00"},
            {"trip_id": "t0", "stop_id": "s2", "stop_sequence": 3, "arrival_time": "08:02:00", "departure_time": "08:02:00"},
            {"trip_id": "t0", "stop_id": "s3", "stop_sequence": 4, "arrival_time": "08:06:00", "departure_time": "08:06:00"},
        ],
    )
    utm = utm_projector_for_schedule(feed)
    p0 = utm(lon0, lat0)
    p3 = utm(lon3, lat3)
    raw_lines = {"sh0": LineString([p0, p3])}
    monkeypatch.setattr(
        cli_mod, "getScheduleAndShapes", lambda **_kwargs: (feed, dict(raw_lines), [], [])
    )

    cfg_path = tmp_path / "cascade.toml"
    pmtiles_path = tmp_path / "out" / "map.pmtiles"
    geojson_path = tmp_path / "out" / "city.geojson"
    cache_dir = tmp_path / "cache"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
geojson = "{geojson_path.as_posix()}"
max_tile_zoom = 15

[cache]
topology_dir = "{cache_dir.as_posix()}"

[stations]
routes = ["all"]

[[bands]]
name = "manual_region"
min_zoom = 9
max_zoom = 11
reference_zoom = 10

[bands.stations]
routes = ["all"]
min_spacing = 1.0

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12

[bands.stations]
min_spacing = 5.0

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14

[bands.stations]
min_spacing = 100.0
""",
        encoding="utf-8",
    )

    packager = FakePackager()
    cli_mod.main(["--config", str(cfg_path), "--band", "city"], packager=packager)
    by_band = {a.band.name: a.scene for a in packager.artifacts}

    assert {s.name for s in by_band["urban"].stations} == {"S0", "S2", "S3"}
    assert {s.name for s in by_band["city"].stations} == {"S0", "S2", "S3"}
    # S1 bypasses nesting in manual_region; at z10 (55.5 m/px) S0's margin-clamped circle
    # overlaps S1 by ~50%, so the rendered overlap merge combines them into "S0 / S1".
    assert {s.name for s in by_band["manual_region"].stations} == {"S0 / S1", "S2", "S3"}

    # Single-band GeoJSON-only run for "city" must match the archive identically!
    single_geo = tmp_path / "out" / "single_city.geojson"
    cli_mod.main(["--config", str(cfg_path), "--output", str(single_geo), "--band", "city"])
    geo = json.loads(single_geo.read_text(encoding="utf-8"))
    geo_stations = {
        f["properties"]["name"]
        for f in geo["features"]
        if f["properties"].get("station")
    }
    assert geo_stations == {"S0", "S2", "S3"}


def test_overlay_station_marker_outline_follows_route_stroke_width_curve():
    cfg = JarrettConfig(
        style=StyleConfig(),
        bands=(
            BandConfig(
                name="city",
                min_zoom=11,
                max_zoom=13,
                reference_zoom=12.0,
                style=BandStyleOverride(
                    station_marker=BandStationMarkerOverride(stroke_width=3.5)
                ),
            ),
            BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
        ),
    )
    resolved = [cfg.resolve_band(b) for b in cfg.bands]
    assert resolved[0].style.station_marker.stroke_width == 3.5
    assert resolved[1].style.station_marker.stroke_width == 2.0
    spec = build_overlay_spec(cfg, resolved, [], None, pmtiles_ref="x.pmtiles")
    outlines = {
        layer["metadata"]["jarrett:band"]: layer
        for layer in spec["layers"]["under_labels"]
        if layer["metadata"]["jarrett:kind"] == "stations-outline"
    }
    assert outlines["city"]["paint"]["line-width"] == build_line_width_expression(
        11, 12.0, 13, is_top=False
    )
    assert outlines["urban"]["paint"]["line-width"] == build_line_width_expression(
        13, 14.0, 17, is_top=True
    )


def test_thin_stations_retains_connecting_routes_for_merged_couplet_station():
    """A merged 'A / B' station must inherit connecting-route weight from constituent names."""
    merged = StationRecord(
        name="Alpha / Beta",
        stop_ids=["s_a", "s_b"],
        station_routes=["301"],
        x=100.0,
        y=0.0,
        merged_names=("Alpha", "Beta"),
        stop_sequence_by_route={"301": 1},
    )
    competitor = StationRecord(
        name="Gamma",
        stop_ids=["s_g"],
        station_routes=["301"],
        x=150.0,
        y=0.0,
        stop_sequence_by_route={"301": 2},
    )
    # Only Alpha has connecting routes; Gamma has none. Without merged_names lookup,
    # Gamma would tie and could win if sequence/name came first — test explicitly via weight.
    catalog = StationCatalog(
        stations=(merged, competitor),
        _stops_by_key={
            "alpha": ((100.0, 0.0, ("301", "7", "8")),),
            "beta": ((100.0, 0.0, ("301",)),),
            "gamma": ((150.0, 0.0, ("301",)),),
        },
    )
    g = nx.MultiDiGraph()
    g.add_node(0, x=0.0, y=0.0)
    g.add_node(1, x=300.0, y=0.0)
    line = LineString([(0.0, 0.0), (300.0, 0.0)])
    g.add_edge(0, 1, key=0, geom=line, length=line.length)
    g.add_edge(1, 0, key=0, geom=LineString(list(reversed(line.coords))), length=line.length)

    thinned = thin_stations(
        catalog,
        g,
        min_spacing_m=100.0,
        route_weights={"7": 5.0, "8": 5.0},
    )
    assert [st.name for st in thinned.stations] == ["Alpha / Beta"]


def test_along_route_station_dropped_for_empty_drawn_routes_leaves_zero_trace():
    """Returning None from _build_along_route_station must restore any mutated line_items."""
    from shapely.geometry import Point

    from ..scene import RouteStroke, _build_along_route_station

    stroke_a = RouteStroke(
        route="301",
        geometry=LineString([(0.0, 0.0), (200.0, 0.0)]),
        stroke_color="#006BB7",
        stroke_width=3.0,
    )
    # Connecting bus tip stops 20 m short of 301 so ray extension mutates stroke_b.geometry.
    stroke_b = RouteStroke(
        route="7",
        geometry=LineString([(100.0, 120.0), (100.0, 20.0)]),
        stroke_color="#009900",
        stroke_width=2.0,
    )
    orig_b = stroke_b.geometry

    g = nx.Graph()
    e_a = (0, 1, 0)
    e_b = (2, 3, 0)
    g.add_node((0, e_a), order=[])
    g.add_node((1, e_a), order=[])
    g.add_node((2, e_b), order=[])
    g.add_node((3, e_b), order=[])
    g.add_edge((0, e_a), (1, e_a), junction=False, sequence=["301"], geom=stroke_a.geometry)
    g.add_edge((2, e_b), (3, e_b), junction=False, sequence=["7"], geom=stroke_b.geometry)

    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Hub",
                stop_ids=["s1"],
                station_routes=["301"],
                x=100.0,
                y=0.0,
            ),
        ),
        _stops_by_key={"hub": ((100.0, 0.0, ("301", "7")),)},
    )
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.47)
    marker, removed = _build_along_route_station(
        g,
        catalog.stations[0],
        Point(100.0, 0.0),
        {"301"},
        base_cap_radius=12.0,
        station_catalog=catalog,
        seg_geoms={(e_a, "301"): stroke_a.geometry, (e_b, "7"): stroke_b.geometry},
        line_items=[stroke_a, stroke_b],
        config=cfg,
        drawn_routes=set(),
    )
    assert marker is None
    assert removed == set()
    assert stroke_b.geometry.equals(orig_b)


def test_build_scene_scales_default_station_snap_dist_at_coarse_zoom():
    """Coarse-zoom bands scale default max_snap_dist with Route Slot width while preserving explicit overrides."""
    import pyproj

    from ..config import StationLabelStyle
    from ..corridors import pixel_size_for_zoom
    from ..scene import build_scene

    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    px = pixel_size_for_zoom(43.7, 8.0)
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=px,
        route_colors={"RAIL": "00853e"},
        route_widths={"RAIL": 6.0},
    )
    # 1,500 m exceeds the legacy 500 m urban floor but sits well inside 6.5 * total_thickness (~5,750 m).
    e_a = (0, 1, 0)
    geom = LineString([(0.0, 0.0), (10_000.0, 0.0)])
    g = nx.Graph()
    g.add_node((0, e_a), order=[])
    g.add_node((1, e_a), order=[])
    g.add_edge(
        (0, e_a),
        (1, e_a),
        junction=False,
        geom=geom,
        sequence=["RAIL"],
        offsets={"RAIL": 0.0},
        width=cfg.route_line_thickness("RAIL") * px,
        routes={"RAIL": [("t1", 1)]},
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Union Station GO",
                stop_ids=["un"],
                station_routes=["RAIL"],
                x=5_000.0,
                y=1_500.0,
                is_terminus=False,
                sort_key=0.0,
            ),
        ),
        _stops_by_key={"union station go": ((5_000.0, 1_500.0, ("RAIL",)),)},
    )

    scene_default = build_scene(
        g,
        cfg,
        utm,
        station_catalog=catalog,
        label_style=StationLabelStyle(),
        label_mode="all",
    )
    assert [st.name for st in scene_default.stations] == ["Union Station GO"]
    assert [lbl.raw_name for lbl in scene_default.labels] == ["Union Station GO"]

    scene_explicit = build_scene(
        g,
        cfg,
        utm,
        station_catalog=catalog,
        max_snap_dist=200.0,
        label_style=StationLabelStyle(),
        label_mode="all",
    )
    assert scene_explicit.stations == []
    assert scene_explicit.labels == []


def test_merge_couplet_stations_rejects_distant_shared_stub_on_unfolded_streets():
    """Unfolded parallel streets sharing only a distant junction stub must not merge stations."""
    fine_g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 100.0),
        2: (400.0, 100.0),
        3: (0.0, -100.0),
        4: (400.0, -100.0),
    }
    for nid, (x, y) in coords.items():
        fine_g.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (3, 4)):
        ls = LineString([coords[u], coords[v]])
        fine_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        fine_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    coarse_g = nx.MultiDiGraph()
    ccoords = {
        10: (0.0, 100.0),
        20: (400.0, 100.0),
        30: (0.0, -100.0),
        40: (400.0, -100.0),
        50: (400.0, 0.0),
        60: (500.0, 0.0),
    }
    for nid, (x, y) in ccoords.items():
        coarse_g.add_node(nid, x=x, y=y)
    for u, v in ((10, 20), (30, 40), (50, 60)):
        ls = LineString([ccoords[u], ccoords[v]])
        coarse_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        coarse_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    # Both fine edges sit near separate unfolded coarse edges, but share tiny stub (50, 60, 0) ~220 m away.
    prov = ProvenanceMap(
        {
            (1, 2, 0): [
                ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=400.0),
                ProvenanceTarget((50, 60, 0), orientation=1, overlap_m=10.0),
            ],
            (3, 4, 0): [
                ProvenanceTarget((30, 40, 0), orientation=-1, overlap_m=400.0),
                ProvenanceTarget((50, 60, 0), orientation=-1, overlap_m=10.0),
            ],
        }
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Waterloo Public Square Station",
                stop_ids=["s1"],
                station_routes=["301"],
                x=200.0,
                y=100.0,
                stop_sequence_by_route={"301": 1},
            ),
            StationRecord(
                name="Willis Way Station",
                stop_ids=["s2"],
                station_routes=["301"],
                x=200.0,
                y=-100.0,
                stop_sequence_by_route={"301": 2},
            ),
        ),
        _stops_by_key={},
    )
    merged = merge_couplet_stations(catalog, fine_g, coarse_g, prov, marker_len_m=100.0)
    assert len(merged.stations) == 2


def test_merge_couplet_stations_allows_folded_couplet_near_coarse_bend_vertex():
    """A genuine folded couplet near a coarse bend vertex still merges when within vertex tolerance."""
    fine_g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 95.0),
        2: (500.0, 95.0),
        3: (0.0, -95.0),
        4: (500.0, -95.0),
    }
    for nid, (x, y) in coords.items():
        fine_g.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (3, 4)):
        ls = LineString([coords[u], coords[v]])
        fine_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        fine_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    coarse_g = nx.MultiDiGraph()
    ccoords = {10: (0.0, 0.0), 20: (250.0, 0.0), 30: (500.0, 0.0)}
    for nid, (x, y) in ccoords.items():
        coarse_g.add_node(nid, x=x, y=y)
    for u, v in ((10, 20), (20, 30)):
        ls = LineString([ccoords[u], ccoords[v]])
        coarse_g.add_edge(u, v, key=0, geom=ls, length=ls.length)
        coarse_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length)

    # Station A sits at (205, 95): 95 m from (10,20,0) and ~105.1 m from shared edge (20,30,0).
    # With marker_len_m = 400, COUPLET_VERTEX_TOL_FACTOR * 400 = 100 m extra tolerance -> still merges!
    prov = ProvenanceMap(
        {
            (1, 2, 0): [
                ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=250.0),
                ProvenanceTarget((20, 30, 0), orientation=1, overlap_m=250.0),
            ],
            (3, 4, 0): [
                ProvenanceTarget((20, 30, 0), orientation=-1, overlap_m=250.0),
            ],
        }
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="North",
                stop_ids=["s1"],
                station_routes=["301"],
                x=205.0,
                y=95.0,
                stop_sequence_by_route={"301": 1},
            ),
            StationRecord(
                name="South",
                stop_ids=["s2"],
                station_routes=["301"],
                x=295.0,
                y=-95.0,
                stop_sequence_by_route={"301": 2},
            ),
        ),
        _stops_by_key={},
    )
    merged = merge_couplet_stations(catalog, fine_g, coarse_g, prov, marker_len_m=400.0)
    assert [st.name for st in merged.stations] == ["North / South"]


def test_merge_couplet_stations_ignores_closer_incidental_stub_with_tiny_overlap():
    """A tiny closer cross-street stub must not evict the dominant folded coarse corridor."""
    from shapely.geometry import Point

    from ..stations import _eligible_coarse_targets

    fine_g = _make_line_graph(
        {1: (0.0, 45.0), 2: (300.0, 45.0), 3: (0.0, -45.0), 4: (300.0, -45.0)},
        [(1, 2), (3, 4)],
    )
    # Folded coarse corridor (10, 20) runs along y=0 (45 m from each station);
    # incidental stub (30, 40) passes only 2 m from North at x=150.
    coarse_g = _make_line_graph(
        {10: (0.0, 0.0), 20: (300.0, 0.0), 30: (150.0, 43.0), 40: (150.0, 60.0)},
        [(10, 20), (30, 40)],
    )
    prov = ProvenanceMap(
        {
            (1, 2, 0): [
                ProvenanceTarget((10, 20, 0), orientation=1, overlap_m=300.0),
                ProvenanceTarget((30, 40, 0), orientation=1, overlap_m=5.0),
            ],
            (3, 4, 0): [
                ProvenanceTarget((10, 20, 0), orientation=-1, overlap_m=300.0),
            ],
        }
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="North",
                stop_ids=["s1"],
                station_routes=["301"],
                x=150.0,
                y=45.0,
                stop_sequence_by_route={"301": 1},
            ),
            StationRecord(
                name="South",
                stop_ids=["s2"],
                station_routes=["301"],
                x=150.0,
                y=-45.0,
                stop_sequence_by_route={"301": 2},
            ),
        ),
        _stops_by_key={},
    )
    merged = merge_couplet_stations(catalog, fine_g, coarse_g, prov, marker_len_m=100.0)
    assert len(merged.stations) == 1
    assert merged.stations[0].name == "North / South"

    # When coarse_geoms is non-empty and targets reference no edge in it, return empty dict.
    coarse_geoms = {(10, 20, 0): LineString([(0.0, 0.0), (100.0, 0.0)])}
    missing = [ProvenanceTarget((99, 100, 0), orientation=1, overlap_m=50.0)]
    assert _eligible_coarse_targets(Point(0.0, 0.0), missing, coarse_geoms, marker_len_m=100.0) == {}





def test_band_thinning_ranks_stations_by_routes_hidden_in_the_band():
    """A rail-only band keeps the busy bus terminal, not its minor terminus neighbour."""
    g = _make_line_graph({1: (0.0, 0.0), 2: (1000.0, 0.0)}, [(1, 2)])
    catalog = StationCatalog(
        stations=(
            StationRecord(name="Minor", stop_ids=["m"], station_routes=["301"], x=100.0, y=0.0, is_terminus=True, stop_sequence_by_route={"301": 1}),
            StationRecord(name="Terminal", stop_ids=["t"], station_routes=["301"], x=150.0, y=0.0, stop_sequence_by_route={"301": 2}),
            StationRecord(name="Shuttle Stop", stop_ids=["s"], station_routes=["301"], x=200.0, y=0.0, stop_sequence_by_route={"301": 3}),
        ),
        _stops_by_key={
            "terminal": ((150.0, 0.0, ("7", "8")),),
            "shuttle stop": ((200.0, 0.0, ("901", "902", "903")),),
        },
    )
    res = prepare_band_station_catalog(
        catalog,
        LayoutConfig.from_style(StyleConfig(), {}, 0.0, reference_zoom=14.0),
        StationsConfig(min_spacing=100.0),
        drawn_routes={"301"},
        coarse_graph=g,
        # 901-903 are drawn in no Zoom Band, so they must not add importance.
        map_routes={"301", "7", "8"},
    )
    assert [st.name for st in res.stations] == ["Terminal"]
    assert res.stations[0].station_routes == ["301"]


def test_interchange_routes_for_merged_station_uses_constituent_positions():
    """Constituents farther than the lookup radius from their mean still count their routes."""
    catalog = StationCatalog(
        stations=(
            StationRecord(name="A", stop_ids=["a"], station_routes=["301"], x=0.0, y=0.0),
            StationRecord(name="B", stop_ids=["b"], station_routes=["301"], x=800.0, y=0.0),
        ),
        _stops_by_key={"a": ((0.0, 0.0, ("7",)),), "b": ((800.0, 0.0, ("8",)),)},
    )
    merged = StationRecord(
        name="A / B", stop_ids=["a", "b"], station_routes=["301"], x=400.0, y=0.0, merged_names=("A", "B")
    )
    assert catalog.interchange_routes_for(merged) == {"301", "7", "8"}


def test_build_scene_merges_overlapping_unfolded_corridor_station_pills():
    """Unfolded parallel-corridor stations whose rendered pills overlap collapse into one merged marker."""
    e_top = (0, 1, 0)
    e_bot = (2, 3, 0)
    g = nx.Graph()
    g.add_node((0, e_top), order=[])
    g.add_node((1, e_top), order=[])
    g.add_node((2, e_bot), order=[])
    g.add_node((3, e_bot), order=[])
    g.add_edge(
        (0, e_top),
        (1, e_top),
        junction=False,
        geom=LineString([(540000.0, 4810020.0), (541000.0, 4810020.0)]),
        sequence=["204", "301", "7"],
        offsets={"204": -45.0, "301": 0.0, "7": 45.0},
        width=90.0,
    )
    g.add_edge(
        (2, e_bot),
        (3, e_bot),
        junction=False,
        geom=LineString([(540000.0, 4809940.0), (541000.0, 4809940.0)]),
        sequence=["301"],
        offsets={"301": 0.0},
        width=0.0,
    )
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=13.87,
        route_colors={"204": "0066CC", "301": "006BB7", "7": "DC2626"},
    )
    # List Station B (seq 7) before Station A (seq 6) to verify GTFS stop-order merging.
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Victoria Park Station",
                stop_ids=["6010"],
                station_routes=["301"],
                x=540480.0,
                y=4809940.0,
                stop_sequence_by_route={"301": 7},
                sort_key=22.0,
            ),
            StationRecord(
                name="Kitchener City Hall Station",
                stop_ids=["6114"],
                station_routes=["301"],
                x=540520.0,
                y=4810020.0,
                stop_sequence_by_route={"301": 6},
                sort_key=14.0,
            ),
        ),
        _stops_by_key={},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog)
    assert len(scene.stations) == 1
    merged = scene.stations[0]
    assert merged.name == "Kitchener City Hall Station / Victoria Park Station"
    assert merged.merged_names == (
        "Kitchener City Hall Station",
        "Victoria Park Station",
    )
    assert merged.stop_ids == ["6010", "6114"]
    assert merged.station_routes == ["301"]
    assert merged.routes == ["204", "301", "7"]
    assert merged.sort_key == 14.0
    assert merged.marker_kind == "pill"
    assert merged.polygon.geom_type == "Polygon"


def test_along_route_station_ignores_distant_junction_crossing_and_anchors_at_cpt():
    """A distant JunctionCurve-only crossing must not pull an along_route station off cpt."""
    from shapely.geometry import Point

    from ..scene import JunctionCurve, RouteStroke, _build_along_route_station

    # Route 301 runs north-south along x=0.
    stroke_301 = RouteStroke(
        route="301",
        geometry=LineString([(0.0, -200.0), (0.0, 250.0)]),
        stroke_color="#006BB7",
        stroke_width=4.5,
    )
    # Route 201's RouteStroke stops ~40 m short of 301 (inside base_cap_radius=76 m),
    # while its JunctionCurve crosses 301 ~140 m north of cpt=(0, 0).
    stroke_201 = RouteStroke(
        route="201",
        geometry=LineString([(40.0, -10.0), (40.0, 120.0)]),
        stroke_color="#DC2626",
        stroke_width=3.0,
    )
    junc_201 = JunctionCurve(
        route="201",
        geometry=LineString([(40.0, 120.0), (-20.0, 140.0)]),
        stroke_color="#DC2626",
        stroke_width=3.0,
    )

    e_301 = (0, 1, 0)
    e_201 = (2, 3, 0)
    g = nx.Graph()
    g.add_node((0, e_301), order=[])
    g.add_node((1, e_301), order=[])
    g.add_node((2, e_201), order=[])
    g.add_node((3, e_201), order=[])
    g.add_edge((0, e_301), (1, e_301), junction=False, sequence=["301"], geom=stroke_301.geometry)
    g.add_edge((2, e_201), (3, e_201), junction=False, sequence=["201"], geom=stroke_201.geometry)

    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="University Of Waterloo Station",
                stop_ids=["6004", "6120"],
                station_routes=["301"],
                x=5.0,
                y=0.0,
            ),
        ),
        _stops_by_key={"university of waterloo station": ((5.0, 0.0, ("301", "201")),)},
    )
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=13.87)
    base_cap_radius = 76.0

    # Case 1: Only distant JunctionCurve crosses r_line -> anchor circle at s_cpt=(0, 0), keep both routes.
    marker_far, removed_far = _build_along_route_station(
        g,
        catalog.stations[0],
        Point(5.0, 0.0),
        {"301"},
        base_cap_radius=base_cap_radius,
        station_catalog=catalog,
        seg_geoms={(e_301, "301"): stroke_301.geometry},
        line_items=[stroke_301, stroke_201, junc_201],
        config=cfg,
        drawn_routes={"301", "201"},
    )
    assert marker_far is not None
    assert removed_far == set()
    assert marker_far.marker_kind == "circle"
    assert abs(marker_far.polygon.centroid.x) < 1.0
    assert abs(marker_far.polygon.centroid.y) < 1.0
    assert marker_far.routes == ["201", "301"]

    # Case 2: Nearby RouteStroke crossings on routes 9 and 13 build a spanning pill preferring RouteStroke.
    stroke_9 = RouteStroke(
        route="9",
        geometry=LineString([(-50.0, 40.0), (50.0, 40.0)]),
        stroke_color="#009900",
        stroke_width=3.0,
    )
    stroke_13 = RouteStroke(
        route="13",
        geometry=LineString([(-50.0, -20.0), (50.0, -20.0)]),
        stroke_color="#FF8800",
        stroke_width=3.0,
    )
    catalog_pill = StationCatalog(
        stations=catalog.stations,
        _stops_by_key={"university of waterloo station": ((5.0, 0.0, ("301", "201", "9", "13")),)},
    )
    marker_pill, _ = _build_along_route_station(
        g,
        catalog_pill.stations[0],
        Point(5.0, 0.0),
        {"301"},
        base_cap_radius=base_cap_radius,
        station_catalog=catalog_pill,
        seg_geoms={(e_301, "301"): stroke_301.geometry},
        line_items=[stroke_301, stroke_201, junc_201, stroke_9, stroke_13],
        config=cfg,
        drawn_routes={"301", "201", "9", "13"},
    )
    assert marker_pill is not None
    assert marker_pill.marker_kind == "pill"
    assert marker_pill.routes == ["13", "201", "301", "9"]
    assert abs(marker_pill.polygon.centroid.y - 10.0) < 1.0


def test_overlapping_markers_of_distant_stations_do_not_merge():
    """A marker covering another whose station is far away must not take on its name."""
    from shapely.geometry import box

    from ..scene import _make_station_marker, _merge_overlapping_station_markers

    records = tuple(
        StationRecord(name=name, stop_ids=[name], station_routes=["MI"], x=x, y=0.0)
        for name, x in (("Union", 0.0), ("Kipling", 12000.0))
    )
    markers = [
        _make_station_marker(
            name=rec.name,
            polygon=box(0.0, 0.0, 100.0, 100.0),
            stop_ids=rec.stop_ids,
            station_routes=["MI"],
            routes=["MI"],
            style=LayoutConfig().station_marker,
            marker_kind="circle",
            corridor_angle_deg=0.0,
            pill_half_len_m=50.0,
            is_hub=False,
            sort_key=0.0,
            merged_names=(),
        )
        for rec in records
    ]
    catalog = StationCatalog(stations=records, _stops_by_key={})

    merged = _merge_overlapping_station_markers(markers, catalog, {}, [])

    assert [m.name for m in merged] == ["Union", "Kipling"]


def test_overlapping_nearby_markers_merge_at_twenty_percent_overlap():
    """Nearby station markers sharing a route merge when overlap reaches ~24% (e.g. Victoria Park / Kitchener City Hall)."""
    from shapely.geometry import box

    from ..scene import _make_station_marker, _merge_overlapping_station_markers

    records = (
        StationRecord(
            name="Victoria Park Station",
            stop_ids=["vp"],
            station_routes=["301"],
            x=0.0,
            y=0.0,
        ),
        StationRecord(
            name="Kitchener City Hall Station",
            stop_ids=["kch"],
            station_routes=["301"],
            x=135.0,
            y=0.0,
        ),
    )
    # Two 100x100 boxes overlapping over a 23x100 strip -> 23% overlap (< 25%, >= 20%).
    boxes = (box(0.0, 0.0, 100.0, 100.0), box(77.0, 0.0, 177.0, 100.0))
    markers = [
        _make_station_marker(
            name=rec.name,
            polygon=poly,
            stop_ids=rec.stop_ids,
            station_routes=["301"],
            routes=["301"],
            style=LayoutConfig().station_marker,
            marker_kind="pill",
            corridor_angle_deg=0.0,
            pill_half_len_m=50.0,
            is_hub=False,
            sort_key=0.0,
            merged_names=(),
        )
        for rec, poly in zip(records, boxes)
    ]
    catalog = StationCatalog(stations=records, _stops_by_key={})

    merged = _merge_overlapping_station_markers(markers, catalog, {}, [])

    assert len(merged) == 1
    assert set(merged[0].merged_names) == {
        "Victoria Park Station",
        "Kitchener City Hall Station",
    }
