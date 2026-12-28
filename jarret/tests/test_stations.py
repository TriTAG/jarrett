"""Unit tests for configurable station rendering in SimpleMap and CLI."""

from __future__ import annotations

import json
import math

import gtfs_kit as gk
import networkx as nx
import pandas as pd
import pyproj
import pytest
from shapely.geometry import LineString, Point

from ..config import (
    ConfigError,
    RouteStyleRule,
    StationsConfig,
    StyleConfig,
    load_config,
)
from ..corridors import LayoutConfig, pixel_size_for_zoom
from ..graph import TransitGraph
from ..gtfs import get_parent_stations, get_route_metadata
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig
from ..scene import (
    JunctionCurve,
    RouteStroke,
    StationMarker,
    _clip_station_dangling_overshoots,
    _turned_station_spine,
    build_scene,
)
from ..stations import (
    StationCatalog,
    StationRecord,
    group_station_stops,
    normalize_station_name,
)
from ..transitmap import SimpleMap

_UTM17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")


def _to_wgs84(x: float, y: float) -> tuple[float, float]:
    lon, lat = _UTM17(x, y, inverse=True)
    return float(lat), float(lon)


def _make_feed(stops_rows, route_ids, trip_stops, shapes_by_route):
    agency = pd.DataFrame([
        {
            "agency_id": "grt",
            "agency_name": "GRT",
            "agency_url": "https://www.grt.ca",
            "agency_timezone": "America/Toronto",
        }
    ])
    stops = pd.DataFrame(stops_rows)
    routes = pd.DataFrame([
        {
            "route_id": rid,
            "agency_id": "grt",
            "route_short_name": rid,
            "route_long_name": f"Route {rid}",
            "route_type": 0 if rid == "301" else 3,
            "route_color": "006bb7" if rid == "301" else "666666",
        }
        for rid in route_ids
    ])
    trips = pd.DataFrame([
        {
            "route_id": rid,
            "service_id": "svc",
            "trip_id": f"t_{rid}",
            "shape_id": f"s_{rid}",
        }
        for rid in route_ids
    ])
    st_rows = []
    for rid, sids in trip_stops.items():
        for seq, sid in enumerate(sids, start=1):
            st_rows.append(
                {
                    "trip_id": f"t_{rid}",
                    "arrival_time": f"08:{seq:02d}:00",
                    "departure_time": f"08:{seq:02d}:00",
                    "stop_id": sid,
                    "stop_sequence": seq,
                }
            )
    stop_times = pd.DataFrame(st_rows)
    shape_rows = []
    for rid, pts in shapes_by_route.items():
        for seq, (x, y) in enumerate(pts, start=1):
            lat, lon = _to_wgs84(x, y)
            shape_rows.append(
                {
                    "shape_id": f"s_{rid}",
                    "shape_pt_lat": lat,
                    "shape_pt_lon": lon,
                    "shape_pt_sequence": seq,
                }
            )
    shapes = pd.DataFrame(shape_rows)
    calendar_dates = pd.DataFrame([{"service_id": "svc", "date": "20261201", "exception_type": 1}])
    return gk.Feed(
        dist_units="m",
        agency=agency,
        stops=stops,
        routes=routes,
        trips=trips,
        stop_times=stop_times,
        shapes=shapes,
        calendar_dates=calendar_dates,
    )


def _scene_route_lines(scene, route: str) -> list[LineString]:
    return [
        item.geometry
        for item in (*scene.strokes, *scene.junctions)
        if item.route == route
    ]


def test_normalize_and_group_station_stops():
    assert normalize_station_name("Allen Station - Northbound") == "Allen Station"
    assert normalize_station_name("Allen Station - Southbound") == "Allen Station"
    assert normalize_station_name("Fairway Station") == "Fairway Station"

    lat1, lon1 = _to_wgs84(540000.0, 4810000.0)
    lat2, lon2 = _to_wgs84(540010.0, 4810005.0)
    lat3, lon3 = _to_wgs84(541000.0, 4810000.0)
    raw = [
        {"stop_id": "6007", "stop_name": "Allen Station - Southbound", "stop_lat": lat1, "stop_lon": lon1, "parent_station": None, "routes": ["301"]},
        {"stop_id": "6117", "stop_name": "Allen Station - Northbound", "stop_lat": lat2, "stop_lon": lon2, "parent_station": None, "routes": ["301"]},
        {"stop_id": "9999", "stop_name": "Allen Station - Northbound", "stop_lat": lat3, "stop_lon": lon3, "parent_station": None, "routes": ["301"]},
    ]
    grouped = group_station_stops(raw, _UTM17, max_cluster_dist=250.0)
    assert len(grouped) == 2
    assert grouped[0]["stop_ids"] == ["6007", "6117"]
    assert grouped[1]["stop_ids"] == ["9999"]


def test_station_catalog_resolves_deduplicates_and_finds_connecting_routes():
    lat_lrt, lon_lrt = _to_wgs84(540000.0, 4810000.0)
    lat_bus, lon_bus = _to_wgs84(539950.0, 4810000.0)
    lat_far, lon_far = _to_wgs84(541000.0, 4810000.0)
    lat_ext, lon_ext = _to_wgs84(540500.0, 4810500.0)
    stops_rows = [
        {"stop_id": "p_rt", "stop_name": "Research and Technology Station", "stop_lat": lat_lrt, "stop_lon": lon_lrt, "location_type": 1, "parent_station": ""},
        {"stop_id": "s_lrt", "stop_name": "Research and Technology Station - Northbound", "stop_lat": lat_lrt, "stop_lon": lon_lrt, "location_type": 0, "parent_station": "p_rt"},
        {"stop_id": "s_bus", "stop_name": "Research & Technology Station", "stop_lat": lat_bus, "stop_lon": lon_bus, "location_type": 0, "parent_station": ""},
        {"stop_id": "s_far", "stop_name": "Research & Technology Station", "stop_lat": lat_far, "stop_lon": lon_far, "location_type": 0, "parent_station": ""},
        {"stop_id": "p_bw", "stop_name": "The Boardwalk Station", "stop_lat": lat_ext, "stop_lon": lon_ext, "location_type": 1, "parent_station": ""},
        {"stop_id": "s_bw", "stop_name": "The Boardwalk Station", "stop_lat": lat_ext, "stop_lon": lon_ext, "location_type": 0, "parent_station": "p_bw"},
    ]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=["301", "9", "99", "20"],
        trip_stops={"301": ["s_lrt"], "9": ["s_bus"], "99": ["s_far"], "20": ["s_bw"]},
        shapes_by_route={
            "301": [(540000.0, 4809900.0), (540000.0, 4810100.0)],
            "9": [(539950.0, 4809900.0), (539950.0, 4810100.0)],
            "99": [(541000.0, 4809900.0), (541000.0, 4810100.0)],
            "20": [(540500.0, 4810400.0), (540500.0, 4810600.0)],
        },
    )

    catalog = StationCatalog.from_schedule(
        feed,
        _UTM17,
        station_routes=["301"],
        extra_stations=["Research and Technology Station", "The Boardwalk Station"],
    )
    # Research & Technology is deduplicated; The Boardwalk is added from extra_stations.
    assert [st.name for st in catalog.stations] == [
        "Research and Technology Station",
        "The Boardwalk Station",
    ]
    rt_st = catalog.stations[0]
    assert rt_st.from_station_routes is True
    assert catalog.stations[1].from_station_routes is False
    # Nearby same-name bus stop (route 9) is found; distant same-name stop (route 99) is excluded.
    assert catalog.connecting_routes_for(rt_st, max_dist=250.0) == {"301", "9"}


def test_station_pill_spans_shared_corridor_and_adjacent_parallel_routes(tmp_path):
    # Corridor A: x in [540000, 540500], y = 4810000 carries 301 and 7
    # Corridor B (parallel, 25m north): y = 4810025 carries route 22
    # Corridor C (far parallel, 100m south): y = 4809900 carries route 99 (should NOT be bridged)
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4810000.0), (540500.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540500.0, 4810000.0), (540000.0, 4810000.0)]))
    G.add_edge(3, 4, key=0, geom=LineString([(540000.0, 4810025.0), (540500.0, 4810025.0)]))
    G.add_edge(4, 3, key=0, geom=LineString([(540500.0, 4810025.0), (540000.0, 4810025.0)]))
    G.add_edge(5, 6, key=0, geom=LineString([(540000.0, 4809900.0), (540500.0, 4809900.0)]))
    G.add_edge(6, 5, key=0, geom=LineString([(540500.0, 4809900.0), (540000.0, 4809900.0)]))

    paths = {
        "s_301": [(1, 2, 0)],
        "s_7": [(1, 2, 0)],
        "s_22": [(3, 4, 0)],
        "s_99": [(5, 6, 0)],
    }

    lat_nb, lon_nb = _to_wgs84(540250.0, 4810002.0)
    lat_sb, lon_sb = _to_wgs84(540255.0, 4809998.0)
    stops_rows = [
        {"stop_id": "s_nb", "stop_name": "Central Station - Northbound", "stop_lat": lat_nb, "stop_lon": lon_nb},
        {"stop_id": "s_sb", "stop_name": "Central Station - Southbound", "stop_lat": lat_sb, "stop_lon": lon_sb},
    ]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=["301", "7", "22", "99"],
        trip_stops={"301": ["s_nb", "s_sb"], "7": ["s_nb"], "22": ["s_nb"], "99": ["s_nb"]},
        shapes_by_route={
            "301": [(540000.0, 4810000.0), (540500.0, 4810000.0)],
            "7": [(540000.0, 4810000.0), (540500.0, 4810000.0)],
            "22": [(540000.0, 4810025.0), (540500.0, 4810025.0)],
            "99": [(540000.0, 4809900.0), (540500.0, 4809900.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    # Disabled by default
    scene_off = SimpleMap(tg).build_scene()
    assert scene_off.stations == []

    # Enabled for route 301
    m_on = SimpleMap(tg, stationRoutes=["301"])
    scene_on = m_on.build_scene()
    assert len(scene_on.stations) == 1
    st = scene_on.stations[0]
    assert st.name == "Central Station"
    assert st.station_routes == ["301"]
    assert st.routes == ["22", "301", "7"]
    assert "99" not in st.routes
    assert st.fill_color == "#ffffff"
    assert st.polygon.is_valid
    minx, miny, maxx, maxy = st.polygon.bounds
    # Pill should be elongated perpendicular (y-span > x-span) across the east-west lines
    assert (maxy - miny) > (maxx - minx)

    # Outer GeoJSON export seam (renderAsJson -> file)
    out_on = tmp_path / "on.geojson"
    m_on.renderAsJson(str(out_on))
    data_on = json.loads(out_on.read_text(encoding="utf-8"))
    st_feats = [f for f in data_on["features"] if f["properties"].get("station")]
    assert len(st_feats) == 1
    assert st_feats[0]["geometry"]["type"] == "Polygon"
    assert st_feats[0]["properties"]["name"] == "Central Station"
    assert st_feats[0]["properties"]["routes"] == ["22", "301", "7"]
    assert st_feats[0]["properties"]["fill"] == "#ffffff"


def test_single_route_station_renders_circular_marker():
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4810000.0), (540400.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540400.0, 4810000.0), (540000.0, 4810000.0)]))
    paths = {"s_301": [(1, 2, 0)]}

    lat, lon = _to_wgs84(540200.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s1", "stop_name": "Laurier Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301"],
        trip_stops={"301": ["s1"]},
        shapes_by_route={"301": [(540000.0, 4810000.0), (540400.0, 4810000.0)]},
    )

    tg = TransitGraph(G, paths, feed)
    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))},
        {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}},
    )
    grt_style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("ion",), width_multiplier=2.0),)
    )
    scene = SimpleMap(
        tg, stationRoutes=["301"], style=grt_style, route_groups=groups
    ).build_scene()
    assert len(scene.stations) == 1
    minx, miny, maxx, maxy = scene.stations[0].polygon.bounds
    # Single-line station should be circular (x-span ~= y-span)
    assert abs((maxx - minx) - (maxy - miny)) < 1.0


def test_dead_end_terminal_station_snaps_to_stub_tip():
    # Approach edge (1 -> 2) turns onto a 70m dead-end terminal stub (2 -> 3)
    # where all routes terminate at node 3. Stop coordinates sit near node 2,
    # yet the rendered station pill must snap to the tip at node 3 so lines
    # do not overshoot past the station.
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4809800.0), (540000.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540000.0, 4810000.0), (540000.0, 4809800.0)]))
    G.add_edge(2, 3, key=0, geom=LineString([(540000.0, 4810000.0), (540070.0, 4810000.0)]))
    G.add_edge(3, 2, key=0, geom=LineString([(540070.0, 4810000.0), (540000.0, 4810000.0)]))

    paths = {
        "s_302": [(1, 2, 0), (2, 3, 0)],
        "s_51": [(1, 2, 0), (2, 3, 0)],
    }

    lat, lon = _to_wgs84(540005.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s_cc", "stop_name": "Cambridge Centre Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["302", "51"],
        trip_stops={"302": ["s_cc"], "51": ["s_cc"]},
        shapes_by_route={
            "302": [(540000.0, 4809800.0), (540000.0, 4810000.0), (540070.0, 4810000.0)],
            "51": [(540000.0, 4809800.0), (540000.0, 4810000.0), (540070.0, 4810000.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["302"]).build_scene()
    assert len(scene.stations) == 1
    cx, _ = scene.stations[0].polygon.centroid.coords[0]
    # Pill centroid x should sit at the dead-end tip x = 540070.0, not at x = 540005.0
    assert abs(cx - 540070.0) < 2.0


def test_head_to_head_terminal_hub_bridges_both_opposing_bundles():
    # Mated platform W (1) -- M (2) -- E (3):
    # Routes 301, 6, 7 arrive from W and terminate at M;
    # Routes 302, 1, 8 arrive from E and terminate at M;
    # Route 14 passes straight through W -> M -> E.
    # Station stop sits near W, yet the pill must center at M and cover ALL routes
    # from both opposing bundles.
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4810000.0), (540060.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540060.0, 4810000.0), (540000.0, 4810000.0)]))
    G.add_edge(2, 3, key=0, geom=LineString([(540060.0, 4810000.0), (540120.0, 4810000.0)]))
    G.add_edge(3, 2, key=0, geom=LineString([(540120.0, 4810000.0), (540060.0, 4810000.0)]))

    paths = {
        "s_301": [(1, 2, 0)],
        "s_6": [(1, 2, 0)],
        "s_7": [(1, 2, 0)],
        "s_302": [(3, 2, 0)],
        "s_1": [(3, 2, 0)],
        "s_8": [(3, 2, 0)],
        "s_14": [(1, 2, 0), (2, 3, 0)],
    }

    lat, lon = _to_wgs84(540010.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s_hub", "stop_name": "Fairway Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301", "6", "7", "302", "1", "8", "14"],
        trip_stops={
            "301": ["s_hub"],
            "6": ["s_hub"],
            "7": ["s_hub"],
            "302": ["s_hub"],
            "1": ["s_hub"],
            "8": ["s_hub"],
            "14": ["s_hub"],
        },
        shapes_by_route={
            "301": [(540000.0, 4810000.0), (540060.0, 4810000.0)],
            "6": [(540000.0, 4810000.0), (540060.0, 4810000.0)],
            "7": [(540000.0, 4810000.0), (540060.0, 4810000.0)],
            "302": [(540120.0, 4810000.0), (540060.0, 4810000.0)],
            "1": [(540120.0, 4810000.0), (540060.0, 4810000.0)],
            "8": [(540120.0, 4810000.0), (540060.0, 4810000.0)],
            "14": [(540000.0, 4810000.0), (540060.0, 4810000.0), (540120.0, 4810000.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["301", "302"]).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"1", "14", "301", "302", "6", "7", "8"}
    cx, _ = st.polygon.centroid.coords[0]
    # Pill centroid x should sit at the central hub M (x = 540060.0), not at x = 540010.0
    assert abs(cx - 540060.0) < 2.0


def test_single_route_spur_promotes_to_adjacent_corridor_at_corner():
    # King St (1 -> 2 -> 3) carries 301, 7, 16; LRT spur (2 -> 4) carries only 301.
    # Stop sits 2m west of corner 2 on the spur, yet the pill should anchor on King St
    # perpendicular to King St to span 301, 7, and 16.
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4809800.0), (540000.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540000.0, 4810000.0), (540000.0, 4809800.0)]))
    G.add_edge(2, 3, key=0, geom=LineString([(540000.0, 4810000.0), (540000.0, 4810200.0)]))
    G.add_edge(3, 2, key=0, geom=LineString([(540000.0, 4810200.0), (540000.0, 4810000.0)]))
    G.add_edge(2, 4, key=0, geom=LineString([(540000.0, 4810000.0), (539800.0, 4810000.0)]))
    G.add_edge(4, 2, key=0, geom=LineString([(539800.0, 4810000.0), (540000.0, 4810000.0)]))

    paths = {
        "s_301": [(1, 2, 0), (2, 4, 0)],
        "s_7": [(1, 2, 0), (2, 3, 0)],
        "s_16": [(1, 2, 0), (2, 3, 0)],
    }

    lat, lon = _to_wgs84(539998.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s_wps", "stop_name": "Waterloo Public Square Station - Northbound", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301", "7", "16"],
        trip_stops={"301": ["s_wps"], "7": ["s_wps"], "16": ["s_wps"]},
        shapes_by_route={
            "301": [(540000.0, 4809800.0), (540000.0, 4810000.0), (539800.0, 4810000.0)],
            "7": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "16": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))},
        {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}},
    )
    grt_style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("ion",), width_multiplier=2.0),)
    )
    scene = SimpleMap(
        tg, stationRoutes=["301"], style=grt_style, route_groups=groups
    ).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"16", "301", "7"}
    # Pill should be elongated E-W (perpendicular to N-S King St)
    minx, miny, maxx, maxy = st.polygon.bounds
    assert (maxx - minx) > (maxy - miny)


def test_single_route_spur_does_not_promote_across_a_long_junction_curve():
    """A stop must stay put when the wider corridor past its junction is far away."""
    e_spur = (0, 1, 0)
    e_trunk = (2, 3, 0)
    g = nx.Graph()
    g.add_node((0, e_spur), order=[])
    g.add_node((1, e_spur), order=[(2, e_trunk)])
    g.add_node((2, e_trunk), order=[(1, e_spur)])
    g.add_node((3, e_trunk), order=[])
    g.add_edge(
        (0, e_spur),
        (1, e_spur),
        junction=False,
        geom=LineString([(530000.0, 4810000.0), (531000.0, 4810000.0)]),
        sequence=["MI"],
        offsets={"MI": 0.0},
        width=0.0,
    )
    g.add_edge(
        (2, e_trunk),
        (3, e_trunk),
        junction=False,
        geom=LineString([(541000.0, 4810000.0), (542000.0, 4810000.0)]),
        sequence=["MI", "LW"],
        offsets={"MI": -8.0, "LW": 8.0},
        width=16.0,
    )
    stop = Point(531000.0, 4810000.0)
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Kipling", stop_ids=["KP"], station_routes=["MI"], x=stop.x, y=stop.y
            ),
        ),
        _stops_by_key={},
    )
    scene = build_scene(
        g, LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=10.0), _UTM17, station_catalog=catalog
    )

    assert len(scene.stations) == 1
    assert scene.stations[0].polygon.distance(stop) < 100.0


def test_circular_station_encompasses_four_way_intersection():
    # 4-way intersection at (540000, 4810000): E-W carries 301 & 7; N-S carries 20 & 34.
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (539800.0, 4810000.0), (540000.0, 4810000.0)),
        (2, 3, (540000.0, 4810000.0), (540200.0, 4810000.0)),
        (4, 2, (540000.0, 4809800.0), (540000.0, 4810000.0)),
        (2, 5, (540000.0, 4810000.0), (540000.0, 4810200.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {
        "s_301": [(1, 2, 0), (2, 3, 0)],
        "s_7": [(1, 2, 0), (2, 3, 0)],
        "s_20": [(4, 2, 0), (2, 5, 0)],
        "s_34": [(4, 2, 0), (2, 5, 0)],
    }

    lat, lon = _to_wgs84(539970.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s_cen", "stop_name": "Central Station - Northbound", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301", "7", "20", "34"],
        trip_stops={"301": ["s_cen"], "7": ["s_cen"], "20": ["s_cen"], "34": ["s_cen"]},
        shapes_by_route={
            "301": [(539800.0, 4810000.0), (540200.0, 4810000.0)],
            "7": [(539800.0, 4810000.0), (540200.0, 4810000.0)],
            "20": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "34": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["301"], circularStations=["Central Station"]).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"20", "301", "34", "7"}
    minx, miny, maxx, maxy = st.polygon.bounds
    # Must be circular (equal width and height) and centered near the intersection
    assert abs((maxx - minx) - (maxy - miny)) < 1.0
    cx, cy = st.polygon.centroid.coords[0]
    assert abs(cx - 540000.0) < 5.0
    assert abs(cy - 4810000.0) < 5.0


def test_same_name_gtfs_bus_stops_bridge_separated_bus_corridor():
    # Route 301 runs N-S at x = 540000; connecting bus routes 9 and 91 run N-S 60m west
    # (too far for generic adjacency, but GTFS names their stop "Research & Technology Station").
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4809800.0), (540000.0, 4810200.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540000.0, 4810200.0), (540000.0, 4809800.0)]))
    G.add_edge(3, 4, key=0, geom=LineString([(539940.0, 4809800.0), (539940.0, 4810200.0)]))
    G.add_edge(4, 3, key=0, geom=LineString([(539940.0, 4810200.0), (539940.0, 4809800.0)]))

    paths = {
        "s_301": [(1, 2, 0)],
        "s_9": [(3, 4, 0)],
        "s_91": [(3, 4, 0)],
    }

    lat_lrt, lon_lrt = _to_wgs84(540000.0, 4810000.0)
    lat_bus, lon_bus = _to_wgs84(539940.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_lrt", "stop_name": "Research and Technology Station - Northbound", "stop_lat": lat_lrt, "stop_lon": lon_lrt},
            {"stop_id": "s_bus", "stop_name": "Research & Technology Station", "stop_lat": lat_bus, "stop_lon": lon_bus},
        ],
        route_ids=["301", "9", "91"],
        trip_stops={"301": ["s_lrt"], "9": ["s_bus"], "91": ["s_bus"]},
        shapes_by_route={
            "301": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "9": [(539940.0, 4809800.0), (539940.0, 4810200.0)],
            "91": [(539940.0, 4809800.0), (539940.0, 4810200.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))},
        {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}},
    )
    grt_style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("ion",), width_multiplier=2.0),)
    )
    scene = SimpleMap(
        tg, stationRoutes=["301"], style=grt_style, route_groups=groups
    ).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"301", "9", "91"}
    minx, miny, maxx, maxy = st.polygon.bounds
    assert (maxx - minx) > (maxy - miny)


def test_along_route_station_crosses_perpendicular_buses_and_adjusts_terminals():
    # Route 301 runs N-S along x = 540000.
    # Perpendicular E-W bus corridors cross 301 at y = 4810000 (route 201, through)
    # and y = 4809970 (route 30, crosses 301 then overshoots 100m east to a dead end).
    # Route 9 runs E-W at y = 4810030 from x = 540150 to x = 540060 (stops 60m short of 301).
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (540000.0, 4809850.0), (540000.0, 4810150.0)),
        (3, 4, (539850.0, 4810000.0), (540150.0, 4810000.0)),
        (5, 6, (539600.0, 4809970.0), (540005.0, 4809970.0)),
        (6, 7, (540005.0, 4809970.0), (540110.0, 4809970.0)),
        (8, 9, (540150.0, 4810030.0), (540060.0, 4810030.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {
        "s_301": [(1, 2, 0)],
        "s_201": [(3, 4, 0)],
        "s_30": [(5, 6, 0), (6, 7, 0)],
        "s_9": [(8, 9, 0)],
    }

    lat_uw, lon_uw = _to_wgs84(540000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_uw_lrt", "stop_name": "University Of Waterloo Station - Northbound", "stop_lat": lat_uw, "stop_lon": lon_uw},
            {"stop_id": "s_uw_bus", "stop_name": "University Of Waterloo Station", "stop_lat": lat_uw, "stop_lon": lon_uw},
        ],
        route_ids=["301", "201", "30", "9"],
        trip_stops={"301": ["s_uw_lrt"], "201": ["s_uw_bus"], "30": ["s_uw_bus"], "9": ["s_uw_bus"]},
        shapes_by_route={
            "301": [(540000.0, 4809850.0), (540000.0, 4810150.0)],
            "201": [(539850.0, 4810000.0), (540150.0, 4810000.0)],
            "30": [(539850.0, 4809970.0), (540110.0, 4809970.0)],
            "9": [(540150.0, 4810030.0), (540060.0, 4810030.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(
        tg, stationRoutes=["301"], alongRouteStations=["University Of Waterloo Station"]
    ).build_scene()

    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"201", "30", "301", "9"}
    poly = st.polygon
    minx, miny, maxx, maxy = poly.bounds
    # Pill runs N-S along 301 across all 3 perpendicular bus corridors
    assert (maxy - miny) > (maxx - minx)

    # Route 9 should have been extended westward into the pill
    r9_lines = _scene_route_lines(scene, "9")
    assert any(ls.intersects(poly) for ls in r9_lines)

    # Route 30's east dead-end overshoot (reaching x = 540110) should be trimmed back
    r30_max_x = max(
        x for ls in _scene_route_lines(scene, "30") for x, _ in ls.coords
    )
    assert r30_max_x < 540025.0


def test_dangling_route_overshoot_past_station_is_clipped_into_pill():
    # Corridor A: route 301 runs N-S along x = 540000 from y = 4809800 to 4810200.
    # Corridor B (25m east): route 26 arrives from south, passes Block Line Station
    # at y = 4810000, and overshoots 50m north to a dead end at y = 4810050.
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (540000.0, 4809800.0), (540000.0, 4810200.0)),
        (3, 4, (540025.0, 4809700.0), (540025.0, 4809900.0)),
        (4, 5, (540025.0, 4809900.0), (540025.0, 4810050.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {"s_301": [(1, 2, 0)], "s_26": [(3, 4, 0), (4, 5, 0)]}
    lat, lon = _to_wgs84(540000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s_bl", "stop_name": "Block Line Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301", "26"],
        trip_stops={"301": ["s_bl"], "26": ["s_bl"]},
        shapes_by_route={
            "301": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "26": [(540025.0, 4809700.0), (540025.0, 4810050.0)],
        },
    )

    tg = TransitGraph(G, paths, feed)
    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))},
        {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}},
    )
    grt_style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("ion",), width_multiplier=2.0),)
    )
    scene = SimpleMap(
        tg, stationRoutes=["301"], style=grt_style, route_groups=groups
    ).build_scene()

    assert len(scene.stations) == 1
    poly = scene.stations[0].polygon
    r26_max_y = max(
        y for ls in _scene_route_lines(scene, "26") for _, y in ls.coords
    )
    # Route 26's north overshoot to y = 4810050 should be clipped cleanly back into the pill (~4810000)
    assert r26_max_y <= poly.bounds[3] + 1.0


def test_extra_parent_station_renders_pill_and_ignores_distant_child():
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4810000.0), (540400.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540400.0, 4810000.0), (540000.0, 4810000.0)]))
    paths = {"s_20": [(1, 2, 0)], "s_202": [(1, 2, 0)]}

    lat_p, lon_p = _to_wgs84(540200.0, 4810000.0)
    lat_c1, lon_c1 = _to_wgs84(540205.0, 4810005.0)
    lat_far, lon_far = _to_wgs84(541000.0, 4810000.0)
    stops_rows = [
        {
            "stop_id": "place_TBW",
            "stop_name": "The Boardwalk Station",
            "stop_lat": lat_p,
            "stop_lon": lon_p,
            "location_type": 1,
            "parent_station": "",
        },
        {
            "stop_id": "4001",
            "stop_name": "The Boardwalk Station",
            "stop_lat": lat_c1,
            "stop_lon": lon_c1,
            "location_type": 0,
            "parent_station": "place_TBW",
        },
        {
            "stop_id": "9999",
            "stop_name": "Distant Mis-tagged Stop",
            "stop_lat": lat_far,
            "stop_lon": lon_far,
            "location_type": 0,
            "parent_station": "place_TBW",
        },
    ]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=["20", "202", "99"],
        trip_stops={"20": ["4001"], "202": ["4001"], "99": ["9999"]},
        shapes_by_route={
            "20": [(540000.0, 4810000.0), (540400.0, 4810000.0)],
            "202": [(540000.0, 4810000.0), (540400.0, 4810000.0)],
            "99": [(540900.0, 4810000.0), (541100.0, 4810000.0)],
        },
    )

    pstations = get_parent_stations(feed, ["The Boardwalk Station"])
    assert len(pstations) == 1
    assert pstations[0]["stop_id"] == "place_TBW"
    assert pstations[0]["child_stop_ids"] == ["4001"]
    assert pstations[0]["routes"] == ["20", "202"]

    # Also matches by parent stop_id
    assert len(get_parent_stations(feed, ["place_TBW"])) == 1

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, extraStations=["The Boardwalk Station"]).build_scene()
    assert len(scene.stations) == 1
    assert scene.stations[0].name == "The Boardwalk Station"
    assert scene.stations[0].routes == ["20", "202"]

    # Deduplication when also covered by stationRoutes
    scene_dup = SimpleMap(
        tg, stationRoutes=["20"], extraStations=["The Boardwalk Station"]
    ).build_scene()
    assert len(scene_dup.stations) == 1


def test_terminal_arrival_edge_preserved_so_terminating_route_reaches_pill():
    # Geometry mimicking Sunrise Centre:
    # Approach edge (1 -> 2) turns sharply onto short arrival edge (2 -> 3, 42m) carrying
    # continuing routes (3, 22, 35, 205) plus route 33 which terminates at hub node 3,
    # while the continuing routes proceed along collinear edge (3 -> 4, 42m) to node 4.
    G = nx.MultiDiGraph()
    edges = [
        (1, 2, LineString([(540000.0, 4809900.0), (540000.0, 4810000.0)])),
        (2, 3, LineString([(540000.0, 4810000.0), (540045.0, 4810000.0)])),
        (3, 4, LineString([(540045.0, 4810000.0), (540090.0, 4810000.0)])),
        (4, 5, LineString([(540090.0, 4810000.0), (540090.0, 4809900.0)])),
    ]
    for u, v, geom in edges:
        G.add_edge(u, v, key=0, geom=geom)
        G.add_edge(v, u, key=0, geom=LineString(list(reversed(geom.coords))))

    cont_routes = ["3", "22", "35", "205"]
    paths = {f"s_{r}": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0)] for r in cont_routes}
    paths["s_33"] = [(1, 2, 0), (2, 3, 0)]

    lat_p, lon_p = _to_wgs84(540045.0, 4810000.0)
    stops_rows = [
        {
            "stop_id": "place_SRC",
            "stop_name": "Sunrise Centre",
            "stop_lat": lat_p,
            "stop_lon": lon_p,
            "location_type": 1,
            "parent_station": "",
        },
        {
            "stop_id": "1672",
            "stop_name": "Sunrise Centre Station",
            "stop_lat": lat_p,
            "stop_lon": lon_p,
            "location_type": 0,
            "parent_station": "place_SRC",
        },
    ]
    all_routes = cont_routes + ["33"]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=all_routes,
        trip_stops={r: ["1672"] for r in all_routes},
        shapes_by_route={
            **{
                r: [
                    (540000.0, 4809900.0),
                    (540000.0, 4810000.0),
                    (540045.0, 4810000.0),
                    (540090.0, 4810000.0),
                    (540090.0, 4809900.0),
                ]
                for r in cont_routes
            },
            "33": [
                (540000.0, 4809900.0),
                (540000.0, 4810000.0),
                (540045.0, 4810000.0),
            ],
        },
    )

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, extraStations=["Sunrise Centre"]).build_scene()

    assert len(scene.stations) == 1
    poly = scene.stations[0].polygon
    r33_lines = _scene_route_lines(scene, "33")
    assert r33_lines
    assert min(ls.distance(poly) for ls in r33_lines) == 0.0


def test_clip_station_overshoots_keeps_branch_joining_sibling_curve_midway():
    # Where a route forks just past a station, the branch fillet leaves its sibling junction
    # curve partway along instead of at an endpoint. That tip is attached, so clipping must not
    # sever the branch between the station and the fork.
    fork = (0.0, 0.0)
    midway = (20.0, 20.0)
    branch_start = (20.0, 60.0)
    station_pt = (20.0, 100.0)

    def _items():
        return [
            RouteStroke("301", LineString([(0.0, -200.0), fork]), "#006bb7", 3.0),
            JunctionCurve("301", LineString([fork, midway, (60.0, 30.0)]), "#006bb7", 3.0),
            RouteStroke("301", LineString([(60.0, 30.0), (300.0, 30.0)]), "#006bb7", 3.0),
            JunctionCurve("301", LineString([midway, branch_start]), "#006bb7", 3.0),
            RouteStroke("301", LineString([branch_start, (20.0, 300.0)]), "#006bb7", 3.0),
        ]

    station = StationMarker(
        name="Frederick Station",
        polygon=Point(station_pt).buffer(5.0),
        stop_ids=["6113"],
        station_routes=["301"],
        routes=["301"],
    )
    config = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=1.0)

    line_items = _items()
    _clip_station_dangling_overshoots(line_items, [station], config)
    assert [item.geometry.wkt for item in line_items] == [
        item.geometry.wkt for item in _items()
    ]

    # Without the sibling curve the same tip really is loose, and is still clipped to the pill.
    loose_items = _items()[3:]
    _clip_station_dangling_overshoots(loose_items, [station], config)
    assert len(loose_items) == 1
    assert Point(loose_items[0].geometry.coords[0]).within(station.polygon)


def test_clip_station_overshoots_keeps_round_cap_inside_far_side():
    # Route 203 ends at Sportsworld Station a hair inside the pill's far side, so the round cap of
    # its wide stroke stuck out past the marker. A route that has only just entered must stay put.
    pixel_size = 2.0
    pill = LineString([(0.0, -40.0), (0.0, 40.0)]).buffer(12.0)
    far_tip, near_tip = (-11.9, 0.0), (11.0, 20.0)
    line_items = [
        RouteStroke("203", LineString([far_tip, (100.0, 0.0)]), "#8a5a00", 6.0),
        RouteStroke("67", LineString([(100.0, 20.0), near_tip]), "#00843d", 3.0),
    ]
    station = StationMarker(
        name="Sportsworld Station",
        polygon=pill,
        stop_ids=["6017"],
        station_routes=["203"],
        routes=["203", "67"],
    )
    config = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=pixel_size, route_widths={"203": 6.0}
    )

    _clip_station_dangling_overshoots(line_items, [station], config)

    cap = Point(line_items[0].geometry.coords[0]).buffer(0.5 * 6.0 * pixel_size)
    assert pill.contains(cap)
    assert line_items[0].geometry.coords[-1] == (100.0, 0.0)
    assert line_items[1].geometry.coords[-1] == near_tip


def test_clip_station_overshoots_shifts_nearby_interline_into_pill():
    # Route 3 runs through Frederick Station pill and hands off to Route 4 just north of the pill.
    # _clip_station_dangling_overshoots must shift the 3<->4 handoff into the pill rather than
    # severing Route 3 and leaving Route 4 disconnected outside the pill.
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4809900.0), (540000.0, 4810030.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540000.0, 4810030.0), (540000.0, 4809900.0)]))
    G.add_edge(2, 3, key=0, geom=LineString([(540000.0, 4810030.0), (540000.0, 4810200.0)]))
    G.add_edge(3, 2, key=0, geom=LineString([(540000.0, 4810200.0), (540000.0, 4810030.0)]))
    paths = {
        "s_301": [(1, 2, 0), (2, 3, 0)],
        "s_3": [(1, 2, 0)],
        "s_4": [(2, 3, 0)],
    }

    lat, lon = _to_wgs84(540000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "6113", "stop_name": "Frederick Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301", "3", "4"],
        trip_stops={"301": ["6113"], "3": ["6113"], "4": ["6113"]},
        shapes_by_route={
            "301": [(540000.0, 4809900.0), (540000.0, 4810030.0), (540000.0, 4810200.0)],
            "3": [(540000.0, 4809900.0), (540000.0, 4810030.0)],
            "4": [(540000.0, 4810030.0), (540000.0, 4810200.0)],
        },
    )
    feed.trips["block_id"] = ["blk_301", "blk_34", "blk_34"]
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_3", "arrival_time"] = "08:00:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_3", "departure_time"] = "08:00:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_4", "arrival_time"] = "08:10:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_4", "departure_time"] = "08:10:00"

    tg = TransitGraph(G, paths, feed)
    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))},
        {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}},
    )
    grt_style = StyleConfig(
        route_rules=(RouteStyleRule(groups=("ion",), width_multiplier=2.0),)
    )
    scene = SimpleMap(
        tg, stationRoutes=["301"], style=grt_style, route_groups=groups
    ).build_scene()

    assert len(scene.stations) == 1
    assert "4" in scene.stations[0].routes
    poly = scene.stations[0].polygon
    r4_lines = _scene_route_lines(scene, "4")
    r3_lines = _scene_route_lines(scene, "3")
    assert r4_lines and r3_lines
    assert min(ls.distance(poly) for ls in r4_lines) == 0.0
    assert min(ls.distance(poly) for ls in r3_lines) == 0.0


def test_circular_station_shifts_nearby_interline_handoff_into_hub():
    # Mimics King/University: 4-way intersection at node 2 (540200, 4810000),
    # route 7 north-south, route 12 west up to node 1 (540110, 4810000),
    # route 8 interlining with 12 at node 1 and continuing east through node 2 to node 3.
    G = nx.MultiDiGraph()
    edges = [
        (0, 1, LineString([(539950.0, 4810000.0), (540110.0, 4810000.0)])),
        (1, 2, LineString([(540110.0, 4810000.0), (540200.0, 4810000.0)])),
        (2, 3, LineString([(540200.0, 4810000.0), (540400.0, 4810000.0)])),
        (4, 2, LineString([(540200.0, 4809850.0), (540200.0, 4810000.0)])),
        (2, 5, LineString([(540200.0, 4810000.0), (540200.0, 4810150.0)])),
    ]
    for u, v, geom in edges:
        G.add_edge(u, v, key=0, geom=geom)
        G.add_edge(v, u, key=0, geom=LineString(list(reversed(geom.coords))))

    paths = {
        "s_12": [(0, 1, 0)],
        "s_8": [(1, 2, 0), (2, 3, 0)],
        "s_7": [(4, 2, 0), (2, 5, 0)],
    }

    lat_p, lon_p = _to_wgs84(540200.0, 4810000.0)
    stops_rows = [
        {
            "stop_id": "place_KUN",
            "stop_name": "King/University",
            "stop_lat": lat_p,
            "stop_lon": lon_p,
            "location_type": 1,
            "parent_station": "",
        },
        {
            "stop_id": "2785",
            "stop_name": "University Ave. / King",
            "stop_lat": lat_p,
            "stop_lon": lon_p,
            "location_type": 0,
            "parent_station": "place_KUN",
        },
    ]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=["12", "8", "7"],
        trip_stops={"12": ["2785"], "8": ["2785"], "7": ["2785"]},
        shapes_by_route={
            "12": [(539950.0, 4810000.0), (540110.0, 4810000.0)],
            "8": [(540110.0, 4810000.0), (540200.0, 4810000.0), (540400.0, 4810000.0)],
            "7": [(540200.0, 4809850.0), (540200.0, 4810000.0), (540200.0, 4810150.0)],
        },
    )
    feed.trips["block_id"] = ["blk_128", "blk_128", "blk_7"]
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_12", "arrival_time"] = "08:00:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_12", "departure_time"] = "08:00:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_8", "arrival_time"] = "08:10:00"
    feed.stop_times.loc[feed.stop_times["trip_id"] == "t_8", "departure_time"] = "08:10:00"

    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(
        tg, extraStations=["King/University"], circularStations=["King/University"]
    ).build_scene()

    assert len(scene.stations) == 1
    poly = scene.stations[0].polygon
    r12_lines = _scene_route_lines(scene, "12")
    r8_lines = _scene_route_lines(scene, "8")
    assert r12_lines and r8_lines
    assert min(ls.distance(poly) for ls in r12_lines) == 0.0
    assert min(ls.distance(poly) for ls in r8_lines) == 0.0


def test_station_config_from_toml_and_custom_directional_suffix(tmp_path):
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text(
        r"""
[inputs]
feeds = ["feed.zip"]

[route_groups.ion]
routes = ["301", "302"]

[stations]
routes = ["ion"]
extra = ["The Boardwalk Station", "King/University"]
circular = ["Central Station", "King/University"]
along_route = ["University Of Waterloo Station"]
directional_suffix_pattern = '\s*\((?:nord|sud)\)\s*$'
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.stations.routes == ("ion",)
    assert cfg.stations.extra == ("The Boardwalk Station", "King/University")
    assert cfg.stations.circular == ("Central Station", "King/University")
    assert cfg.stations.along_route == ("University Of Waterloo Station",)
    assert normalize_station_name("Gare Centrale (Nord)", cfg.stations.directional_suffix_pattern) == "Gare Centrale"

    # Custom directional suffix pattern must also be preserved for connecting_routes_for lookup.
    lat_a, lon_a = _to_wgs84(540000.0, 4810000.0)
    lat_b, lon_b = _to_wgs84(540020.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_rail", "stop_name": "Gare Centrale (Nord)", "stop_lat": lat_a, "stop_lon": lon_a, "location_type": 0, "parent_station": ""},
            {"stop_id": "s_bus", "stop_name": "Gare Centrale (Sud)", "stop_lat": lat_b, "stop_lon": lon_b, "location_type": 0, "parent_station": ""},
        ],
        route_ids=["301", "7"],
        trip_stops={"301": ["s_rail"], "7": ["s_bus"]},
        shapes_by_route={
            "301": [(539900.0, 4810000.0), (540100.0, 4810000.0)],
            "7": [(539900.0, 4810000.0), (540100.0, 4810000.0)],
        },
    )
    groups = ResolvedRouteGroups.from_metadata(cfg.route_groups, get_route_metadata(feed))
    catalog = StationCatalog.from_config(feed, _UTM17, cfg.stations, route_groups=groups)
    assert len(catalog.stations) == 1
    assert catalog.stations[0].name == "Gare Centrale"
    assert catalog.connecting_routes_for(catalog.stations[0]) == {"301", "7"}


def test_build_scene_directly_from_laid_out_graph():
    """MapScene can be built directly from a laid-out graph, LayoutConfig, and StationCatalog."""
    e = (0, 1, 0)
    n0, n1 = (0, e), (1, e)
    g = nx.Graph()
    g.add_node(n0, order=[])
    g.add_node(n1, order=[])
    g.add_edge(
        n0,
        n1,
        junction=False,
        geom=LineString([(540000.0, 4810000.0), (540200.0, 4810000.0)]),
        sequence=["301"],
        offsets={"301": 0.0},
        width=10.0,
    )
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=2.0,
        route_widths={"301": 6.0},
        route_colors={"301": "006BB7"},
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Direct Station",
                stop_ids=["s1"],
                station_routes=["301"],
                x=540100.0,
                y=4810000.0,
            ),
        ),
        _stops_by_key={},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.strokes) == 1
    assert scene.strokes[0].stroke_color == "#006BB7"
    assert scene.strokes[0].stroke_width == 6.0
    assert len(scene.stations) == 1
    assert scene.stations[0].name == "Direct Station"
    # build_scene must not mutate graph node attributes.
    assert "points" not in g.nodes[n0]
    assert "dir" not in g.nodes[n0]


def test_station_catalog_matches_go_bus_terminal_up_express_and_parenthesized_stops():
    lat_un, lon_un = _to_wgs84(630606.0, 4833741.0)
    lat_un_up, lon_un_up = _to_wgs84(630370.0, 4833630.0)  # ~260m
    lat_un_bus, lon_un_bus = _to_wgs84(630900.0, 4833870.0)  # ~321m
    lat_pa, lon_pa = _to_wgs84(611796.0, 4837565.0)
    lat_pa_bus, lon_pa_bus = _to_wgs84(611850.0, 4837595.0)  # ~62m
    lat_br, lon_br = _to_wgs84(599707.0, 4837843.0)
    lat_mr, lon_mr = _to_wgs84(639580.0, 4860311.0)
    lat_mr_bus, lon_mr_bus = _to_wgs84(639620.0, 4860336.0)  # ~47m
    lat_bm, lon_bm = _to_wgs84(605653.0, 4839640.0)
    lat_bm_bus, lon_bm_bus = _to_wgs84(605750.0, 4839670.0)  # ~101m
    lat_et, lon_et = _to_wgs84(615737.0, 4840241.0)
    lat_et_pass, lon_et_pass = _to_wgs84(615800.0, 4840280.0)  # ~74m, no station tag

    stops_rows = [
        {"stop_id": "0_UN", "stop_name": "Union Station GO", "stop_lat": lat_un, "stop_lon": lon_un, "location_type": 0, "parent_station": ""},
        {"stop_id": "1_UN", "stop_name": "UP Express Union Station", "stop_lat": lat_un_up, "stop_lon": lon_un_up, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_UNB", "stop_name": "Union Station Bus Terminal", "stop_lat": lat_un_bus, "stop_lon": lon_un_bus, "location_type": 0, "parent_station": ""},
        {"stop_id": "1_PA", "stop_name": "UP Express Pearson Airport", "stop_lat": lat_pa, "stop_lon": lon_pa, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_PA", "stop_name": "Pearson Airport Terminal 1", "stop_lat": lat_pa_bus, "stop_lon": lon_pa_bus, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_BR", "stop_name": "Brampton Innovation District GO", "stop_lat": lat_br, "stop_lon": lon_br, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_BRB", "stop_name": "Brampton Bus Terminal", "stop_lat": lat_br, "stop_lon": lon_br, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_MR", "stop_name": "Markham GO", "stop_lat": lat_mr, "stop_lon": lon_mr, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_MRB", "stop_name": "Main St. N. @ Station St. (Markham GO)", "stop_lat": lat_mr_bus, "stop_lon": lon_mr_bus, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_BE", "stop_name": "Bramalea GO", "stop_lat": lat_bm, "stop_lon": lon_bm, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_BEB", "stop_name": "Bramalea GO Bus", "stop_lat": lat_bm_bus, "stop_lon": lon_bm_bus, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_ET", "stop_name": "Etobicoke North GO", "stop_lat": lat_et, "stop_lon": lon_et, "location_type": 0, "parent_station": ""},
        {"stop_id": "0_ET_PASS", "stop_name": "Hwy 27 @ Belfield Rd.", "stop_lat": lat_et_pass, "stop_lon": lon_et_pass, "location_type": 0, "parent_station": ""},
    ]
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=["LW", "GT", "ST", "UP", "21", "94", "33", "71", "36", "19"],
        trip_stops={
            "LW": ["0_UN"],
            "GT": ["0_BR", "0_BE", "0_ET"],
            "ST": ["0_MR"],
            "UP": ["1_UN", "1_PA"],
            "21": ["0_UNB"],
            "94": ["0_PA"],
            "33": ["0_BRB"],
            "71": ["0_MRB"],
            "36": ["0_BEB"],
            "19": ["0_ET_PASS"],
        },
        shapes_by_route={
            rid: [(600000.0, 4830000.0), (600100.0, 4830000.0)]
            for rid in ["LW", "GT", "ST", "UP", "21", "94", "33", "71", "36", "19"]
        },
    )

    catalog = StationCatalog.from_schedule(
        feed,
        _UTM17,
        station_routes=["LW", "GT", "ST", "UP"],
    )
    by_name = {st.name: st for st in catalog.stations}

    assert catalog.connecting_routes_for(by_name["Union Station GO"], max_dist=360.0) == {"LW", "UP", "21"}
    assert catalog.connecting_routes_for(by_name["UP Express Pearson Airport"], max_dist=250.0) == {"UP", "94"}
    assert catalog.connecting_routes_for(by_name["Brampton Innovation District GO"], max_dist=250.0) == {"GT", "33"}
    assert catalog.connecting_routes_for(by_name["Markham GO"], max_dist=250.0) == {"ST", "71"}
    assert catalog.connecting_routes_for(by_name["Bramalea GO"], max_dist=250.0) == {"GT", "36"}
    # Passing highway bus route near Etobicoke North GO without a station stop must NOT match.
    assert catalog.connecting_routes_for(by_name["Etobicoke North GO"], max_dist=360.0) == {"GT"}


def test_custom_connecting_bus_suffix_pattern_from_toml(tmp_path):
    cfg_file = tmp_path / "bus_suffix.toml"
    cfg_file.write_text(
        r"""
[inputs]
feeds = ["feed.zip"]

[route_groups.ion]
routes = ["301"]

[stations]
routes = ["ion"]
connecting_bus_suffix_pattern = '\s+(?:Shuttle|Coach)\s*$'
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    lat_a, lon_a = _to_wgs84(540000.0, 4810000.0)
    lat_b, lon_b = _to_wgs84(540030.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_rail", "stop_name": "Harbour Station", "stop_lat": lat_a, "stop_lon": lon_a, "location_type": 0, "parent_station": ""},
            {"stop_id": "s_bus", "stop_name": "Harbour Station Shuttle", "stop_lat": lat_b, "stop_lon": lon_b, "location_type": 0, "parent_station": ""},
        ],
        route_ids=["301", "8"],
        trip_stops={"301": ["s_rail"], "8": ["s_bus"]},
        shapes_by_route={
            "301": [(539900.0, 4810000.0), (540100.0, 4810000.0)],
            "8": [(539900.0, 4810000.0), (540100.0, 4810000.0)],
        },
    )
    groups = ResolvedRouteGroups.from_metadata(cfg.route_groups, get_route_metadata(feed))
    catalog = StationCatalog.from_config(feed, _UTM17, cfg.stations, route_groups=groups)
    assert len(catalog.stations) == 1
    assert catalog.connecting_routes_for(catalog.stations[0]) == {"301", "8"}


def test_station_catalog_strict_route_groups_and_scene_band_metadata():
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, key=0, geom=LineString([(540000.0, 4810000.0), (540400.0, 4810000.0)]))
    G.add_edge(2, 1, key=0, geom=LineString([(540400.0, 4810000.0), (540000.0, 4810000.0)]))
    paths = {"s_301": [(1, 2, 0)]}
    lat, lon = _to_wgs84(540200.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[{"stop_id": "s1", "stop_name": "Laurier Station", "stop_lat": lat, "stop_lon": lon}],
        route_ids=["301"],
        trip_stops={"301": ["s1"]},
        shapes_by_route={"301": [(540000.0, 4810000.0), (540400.0, 4810000.0)]},
    )

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        StationCatalog.from_config(feed, _UTM17, StationsConfig(routes=("301",)))

    groups = ResolvedRouteGroups.from_metadata(
        {"ion": RouteGroupConfig(routes=("301",))}, get_route_metadata(feed)
    )
    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(
        tg,
        stations=StationsConfig(routes=("ion",)),
        route_groups=groups,
        reference_zoom=12.0,
        band_name="city",
    ).build_scene()
    geojson = scene.to_geojson()
    assert geojson["jarrett"]["version"] == 1
    assert geojson["jarrett"]["band"] == "city"
    assert geojson["jarrett"]["reference_zoom"] == 12.0
    assert abs(geojson["jarrett"]["pixel_size"] - pixel_size_for_zoom(lat, 12.0)) < 1e-6


def _make_direct_bus_station_catalog(
    station_x: float,
    station_y: float,
    bus_stops: list[tuple[str, str, float, float]],
    station_routes: list[str],
    trip_stops: dict[str, list[str]],
):
    lat_s, lon_s = _to_wgs84(station_x, station_y)
    stops_rows = [
        {
            "stop_id": "s_rail",
            "stop_name": "Harbour Station GO",
            "stop_lat": lat_s,
            "stop_lon": lon_s,
            "location_type": 0,
            "parent_station": "",
        }
    ]
    for sid, sname, x, y in bus_stops:
        lat_b, lon_b = _to_wgs84(x, y)
        stops_rows.append(
            {
                "stop_id": sid,
                "stop_name": sname,
                "stop_lat": lat_b,
                "stop_lon": lon_b,
                "location_type": 0,
                "parent_station": "",
            }
        )
    route_ids = list(trip_stops)
    feed = _make_feed(
        stops_rows=stops_rows,
        route_ids=route_ids,
        trip_stops=trip_stops,
        shapes_by_route={
            rid: [(station_x - 100.0, station_y), (station_x + 100.0, station_y)]
            for rid in route_ids
        },
    )
    return StationCatalog.from_schedule(feed, _UTM17, station_routes=station_routes)


def test_wide_parallel_bus_corridor_bridged_when_anchor_has_other_routes_and_large_scale():
    # total_thickness = 50m -> max_adjacent_gap = 75m, parallel_bridge_dist = 325m.
    cfg = LayoutConfig(thickness=4.0, spacing=1.0, pixel_size=10.0)
    g = nx.Graph()
    for u, v, y0, seq, offs, width in (
        (0, 1, 4830000.0, ["LW", "12"], {"LW": -25.0, "12": 25.0}, 100.0),
        (2, 3, 4830240.0, ["18"], {"18": 0.0}, 50.0),
        (4, 5, 4829600.0, ["99"], {"99": 0.0}, 50.0),
    ):
        e = (u, v, 0)
        g.add_node((u, e), order=[])
        g.add_node((v, e), order=[])
        g.add_edge(
            (u, e),
            (v, e),
            junction=False,
            geom=LineString([(600000.0, y0), (600600.0, y0)]),
            sequence=seq,
            offsets=offs,
            width=width,
        )

    catalog = _make_direct_bus_station_catalog(
        600300.0,
        4830000.0,
        [("s_bus", "Harbour Station Bus Terminal", 600300.0, 4830200.0)],
        station_routes=["LW"],
        trip_stops={"LW": ["s_rail"], "12": ["s_bus"], "18": ["s_bus"], "99": ["s_bus"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    # Corridor A already includes "12" (so connected_routes is not <= {"LW"}),
    # yet parallel "18" at 215m beyond "12" (<= 325m) is bridged while "99" at 375m is not.
    assert set(st.routes) == {"12", "18", "LW"}
    assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, "18")) == 0.0
    assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, "99")) > 100.0


def test_perpendicular_cross_street_not_bridged_past_station_pill():
    # GRT scale (total_thickness = 14m). N-S rail station at (540200, 4810000);
    # E-W passing bus route "67" passes perpendicularly 45m north past the stub end.
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)
    g = nx.Graph()
    for u, v, coords, seq, offs, width in (
        (0, 1, [(540200.0, 4809800.0), (540200.0, 4810000.0)], ["302", "51"], {"302": -7.0, "51": 7.0}, 28.0),
        (2, 3, [(539900.0, 4810045.0), (540500.0, 4810045.0)], ["67"], {"67": 0.0}, 14.0),
    ):
        e = (u, v, 0)
        g.add_node((u, e), order=[])
        g.add_node((v, e), order=[])
        g.add_edge(
            (u, e),
            (v, e),
            junction=False,
            geom=LineString(coords),
            sequence=seq,
            offsets=offs,
            width=width,
        )

    catalog = _make_direct_bus_station_catalog(
        540200.0,
        4810000.0,
        [("s_bus", "Harbour Station GO Bus", 540200.0, 4810045.0)],
        station_routes=["302"],
        trip_stops={"302": ["s_rail"], "51": ["s_bus"], "67": ["s_bus"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"302", "51"}
    assert "67" not in st.routes


def test_circular_station_encompasses_adjacent_terminating_bus_bundle():
    # 4-way intersection at (540000, 4810000) plus a nearby parallel dead-end bus spur
    # terminating at (540000, 4810045) carrying GTFS-connected route "21".
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (539800.0, 4810000.0), (540000.0, 4810000.0)),
        (2, 3, (540000.0, 4810000.0), (540200.0, 4810000.0)),
        (4, 2, (540000.0, 4809800.0), (540000.0, 4810000.0)),
        (2, 5, (540000.0, 4810000.0), (540000.0, 4810200.0)),
        (6, 7, (539800.0, 4810045.0), (540000.0, 4810045.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {
        "s_301": [(1, 2, 0), (2, 3, 0)],
        "s_7": [(1, 2, 0), (2, 3, 0)],
        "s_20": [(4, 2, 0), (2, 5, 0)],
        "s_21": [(6, 7, 0)],
    }
    lat_r, lon_r = _to_wgs84(539970.0, 4810000.0)
    lat_b, lon_b = _to_wgs84(539995.0, 4810045.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_rail", "stop_name": "Central Station - Northbound", "stop_lat": lat_r, "stop_lon": lon_r},
            {"stop_id": "s_bus", "stop_name": "Central Station Bus Terminal", "stop_lat": lat_b, "stop_lon": lon_b},
        ],
        route_ids=["301", "7", "20", "21"],
        trip_stops={"301": ["s_rail"], "7": ["s_rail"], "20": ["s_rail"], "21": ["s_bus"]},
        shapes_by_route={
            "301": [(539800.0, 4810000.0), (540200.0, 4810000.0)],
            "7": [(539800.0, 4810000.0), (540200.0, 4810000.0)],
            "20": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "21": [(539800.0, 4810045.0), (540000.0, 4810045.0)],
        },
    )
    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["301"], circularStations=["Central Station"]).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"20", "21", "301", "7"}
    minx, miny, maxx, maxy = st.polygon.bounds
    assert abs((maxx - minx) - (maxy - miny)) < 1.0
    assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, "21")) == 0.0


def test_short_stopping_dangling_bus_tip_snaps_into_station_pill():
    # N-S rail at x=540000; GTFS-connected bus "38" stops 90m east head-on;
    # non-GTFS bus "99" stops 90m west and must NOT be pulled into the station.
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)
    g = nx.Graph()
    for u, v, coords, seq, offs, width in (
        (0, 1, [(540000.0, 4809800.0), (540000.0, 4810200.0)], ["301"], {"301": 0.0}, 14.0),
        (2, 3, [(540300.0, 4810000.0), (540090.0, 4810000.0)], ["38"], {"38": 0.0}, 14.0),
        (4, 5, [(539700.0, 4810000.0), (539910.0, 4810000.0)], ["99"], {"99": 0.0}, 14.0),
    ):
        e = (u, v, 0)
        g.add_node((u, e), order=[])
        g.add_node((v, e), order=[])
        g.add_edge(
            (u, e),
            (v, e),
            junction=False,
            geom=LineString(coords),
            sequence=seq,
            offsets=offs,
            width=width,
        )

    catalog = _make_direct_bus_station_catalog(
        540000.0,
        4810000.0,
        [("s_bus", "Harbour Station GO Bus", 540050.0, 4810000.0)],
        station_routes=["301"],
        trip_stops={"301": ["s_rail"], "38": ["s_bus"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"301", "38"}
    assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, "38")) == 0.0
    assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, "99")) > 50.0


def test_multi_segment_dead_end_overshoot_clipped_at_station_pill():
    # Rail "301" and bus "21" share the south approach through the station at (540000, 4809980);
    # bus "21" continues past node 2 along a 2-edge dead-end overshoot (edges 2->4 and 4->5)
    # and should be trimmed back cleanly to the station pill boundary.
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (540000.0, 4809800.0), (540000.0, 4810000.0)),
        (2, 3, (540000.0, 4810000.0), (540000.0, 4810200.0)),
        (2, 4, (540000.0, 4810000.0), (540040.0, 4810000.0)),
        (4, 5, (540040.0, 4810000.0), (540070.0, 4810030.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {
        "s_301": [(1, 2, 0), (2, 3, 0)],
        "s_21": [(1, 2, 0), (2, 4, 0), (4, 5, 0)],
    }
    lat_r, lon_r = _to_wgs84(540000.0, 4809980.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_st", "stop_name": "Harbour Station - Northbound", "stop_lat": lat_r, "stop_lon": lon_r},
        ],
        route_ids=["301", "21"],
        trip_stops={"301": ["s_st"], "21": ["s_st"]},
        shapes_by_route={
            "301": [(540000.0, 4809800.0), (540000.0, 4810200.0)],
            "21": [(540000.0, 4809800.0), (540000.0, 4810000.0), (540040.0, 4810000.0), (540070.0, 4810030.0)],
        },
    )
    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["301"]).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"21", "301"}
    r21_lines = _scene_route_lines(scene, "21")
    assert r21_lines
    assert min(ls.distance(st.polygon) for ls in r21_lines) == 0.0
    max_x = max(max(x for x, _ in ls.coords) for ls in r21_lines)
    assert max_x <= st.polygon.bounds[2] + 1e-6


def test_along_route_station_curved_dangling_prefers_non_crossing_end():
    """Curved dangling tips at an along-route station pick the end that avoids crossing other routes."""
    G = nx.MultiDiGraph()
    for u, v, p1, p2 in (
        (1, 2, (540100.0, 4809850.0), (539900.0, 4810150.0)),
        (3, 4, (539880.0, 4809970.0), (540120.0, 4810050.0)),
        (5, 6, (539880.0, 4809950.0), (540120.0, 4810030.0)),
        (7, 8, (540030.0, 4809800.0), (539955.0, 4809965.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {
        "s_301": [(1, 2, 0)],
        "s_201": [(3, 4, 0)],
        "s_31": [(5, 6, 0)],
        "s_30": [(7, 8, 0)],
    }
    lat_uw, lon_uw = _to_wgs84(540000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_uw_lrt", "stop_name": "University Of Waterloo Station - Northbound", "stop_lat": lat_uw, "stop_lon": lon_uw},
            {"stop_id": "s_uw_bus", "stop_name": "University Of Waterloo Station", "stop_lat": lat_uw, "stop_lon": lon_uw},
        ],
        route_ids=["301", "201", "31", "30"],
        trip_stops={"301": ["s_uw_lrt"], "201": ["s_uw_bus"], "31": ["s_uw_bus"], "30": ["s_uw_bus"]},
        shapes_by_route={
            "301": [(540100.0, 4809850.0), (539900.0, 4810150.0)],
            "201": [(539880.0, 4809970.0), (540120.0, 4810050.0)],
            "31": [(539880.0, 4809950.0), (540120.0, 4810030.0)],
            "30": [(540030.0, 4809800.0), (539955.0, 4809965.0)],
        },
    )
    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(
        tg, stationRoutes=["301"], alongRouteStations=["University Of Waterloo Station"]
    ).build_scene()
    assert len(scene.stations) == 1
    r30_lines = _scene_route_lines(scene, "30")
    other_lines = _scene_route_lines(scene, "201") + _scene_route_lines(scene, "31")
    assert r30_lines
    assert all(not r30.intersects(o) for r30 in r30_lines for o in other_lines)


def test_station_pill_bridges_angled_bus_corridor_at_nearest_point():
    """When a connecting bus corridor meets a station at ~50 deg, bridge to its nearest point instead of shooting skewed along the rail normal."""
    G = nx.MultiDiGraph()
    # Rail 301 runs SE->NW through (540200, 4810000); bus 205 runs N-S ~90m west.
    for u, v, p1, p2 in (
        (1, 2, (540350.0, 4809820.0), (540050.0, 4810180.0)),
        (3, 4, (540090.0, 4809800.0), (540130.0, 4810200.0)),
    ):
        G.add_edge(u, v, key=0, geom=LineString([p1, p2]))
        G.add_edge(v, u, key=0, geom=LineString([p2, p1]))

    paths = {"s_301": [(1, 2, 0)], "s_205": [(3, 4, 0)]}
    lat_m, lon_m = _to_wgs84(540200.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": "s_mill", "stop_name": "Mill Station - Northbound", "stop_lat": lat_m, "stop_lon": lon_m},
        ],
        route_ids=["301", "205"],
        trip_stops={"301": ["s_mill"], "205": ["s_mill"]},
        shapes_by_route={
            "301": [(540350.0, 4809820.0), (540050.0, 4810180.0)],
            "205": [(540090.0, 4809800.0), (540130.0, 4810200.0)],
        },
    )
    tg = TransitGraph(G, paths, feed)
    scene = SimpleMap(tg, stationRoutes=["301"]).build_scene()
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"205", "301"}
    # Without the fix, the skewed rail normal shoots SW to y ~ 4809915;
    # bridging to the nearest point keeps min_y near 4809980.
    assert st.polygon.bounds[1] >= 4809970.0, f"Pill stretched too far south: {st.polygon.bounds}"


def test_head_to_head_hub_snaps_across_wide_interline_gap():
    """A head-to-head terminal hub trimmed to ~42m for an interline S-curve still centers the station pill."""
    e_west = (1, 2, 0)
    e_east = (2, 3, 0)
    n1, n2w = (1, e_west), (2, e_west)
    n2e, n3 = (2, e_east), (3, e_east)

    g = nx.Graph()
    g.add_node(n1, order=[], trim=0.0)
    g.add_node(n2w, order=[n2e], trim=0.0)
    g.add_node(n2e, order=[n2w], trim=0.0)
    g.add_node(n3, order=[], trim=0.0)

    # Gap between trimmed endpoints is 42m (> 40m old limit, < 65m new limit).
    g.add_edge(
        n1, n2w, junction=False,
        geom=LineString([(545140.0, 4807820.0), (545180.0, 4807820.0)]),
        sequence=["10", "28", "301"], offsets={"10": -20.0, "28": 0.0, "301": 20.0},
        width=60.0, routes={"10": [("t0", 1)], "28": [("t1", 1)], "301": [("t2", 1)]},
    )
    g.add_edge(
        n2e, n3, junction=False,
        geom=LineString([(545222.0, 4807820.0), (545275.0, 4807820.0)]),
        sequence=["27", "206", "302"], offsets={"27": -20.0, "206": 0.0, "302": 20.0},
        width=60.0, routes={"27": [("t3", 1)], "206": [("t4", 1)], "302": [("t5", 1)]},
    )
    g.add_edge(
        n2w, n2e, junction=True,
        routes={},
        interlines={
            ((n2w, "28"), (n2e, "27")): [("il1", 1)],
            ((n2w, "301"), (n2e, "302")): [("il2", 1)],
        },
    )

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0,
        route_colors={"10": "333333", "27": "444444", "28": "555555", "206": "009933", "301": "006bb7", "302": "006bb7"},
    )
    catalog = _make_direct_bus_station_catalog(
        545135.0,
        4807860.0,
        [("s_fw", "Fairway Station", 545200.0, 4807820.0)],
        station_routes=["301", "302"],
        trip_stops={r: ["s_fw"] for r in ("10", "27", "28", "206", "301", "302")},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"10", "206", "27", "28", "301", "302"}
    # Pill should be centered at the hub midpoint x = 545201, not back on the west edge at 545140.
    cx = 0.5 * (st.polygon.bounds[0] + st.polygon.bounds[2])
    assert 545190.0 <= cx <= 545212.0, f"Expected pill centered on hub (~545201), got cx={cx:.1f}"


def test_circular_station_centers_on_arm_ray_intersection_despite_asymmetric_trim():
    """A heavily trimmed arm at a 5-way circular hub must not pull the circle off the intersection."""
    e_n = (1, 2, 0)
    e_s = (1, 3, 0)
    e_e = (1, 4, 0)
    e_w = (1, 5, 0)
    e_se = (1, 6, 0)
    n_n, n_s, n_e, n_w, n_se = (1, e_n), (1, e_s), (1, e_e), (1, e_w), (1, e_se)

    g = nx.Graph()
    arms = [
        (n_n, (2, e_n), LineString([(540000.0, 4810015.0), (540000.0, 4810150.0)]), ["302"]),
        (n_s, (3, e_s), LineString([(540000.0, 4809985.0), (540000.0, 4809850.0)]), ["206"]),
        (n_e, (4, e_e), LineString([(540015.0, 4810000.0), (540150.0, 4810000.0)]), ["302"]),
        # West arm heavily trimmed back by 90m
        (n_w, (5, e_w), LineString([(539910.0, 4810000.0), (539800.0, 4810000.0)]), ["206"]),
        (n_se, (6, e_se), LineString([(540012.0, 4809988.0), (540100.0, 4809900.0)]), ["302"]),
    ]
    all_hub = [a[0] for a in arms]
    for u, v, geom, seq in arms:
        g.add_node(u, order=[x for x in all_hub if x != u], trim=0.0)
        g.add_node(v, order=[], trim=0.0)
        g.add_edge(
            u, v, junction=False, geom=geom,
            sequence=seq, offsets={r: 0.0 for r in seq},
            width=24.3, routes={r: [("t", 1)] for r in seq},
        )
    g.add_edge(n_n, n_e, junction=True, routes={"302": [("t", 1)]})
    g.add_edge(n_s, n_w, junction=True, routes={"206": [("t", 1)]})

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0,
        route_colors={"206": "009933", "302": "006bb7"},
    )
    catalog = _make_direct_bus_station_catalog(
        540000.0, 4810000.0,
        [("s_sw", "Sportsworld Station", 540000.0, 4810000.0)],
        station_routes=["302"],
        trip_stops={"302": ["s_sw"], "206": ["s_sw"]},
    )
    scene = build_scene(
        g, cfg, _UTM17, station_catalog=catalog,
        stations=StationsConfig(circular=("Sportsworld Station",)),
    )
    assert len(scene.stations) == 1
    st = scene.stations[0]
    cx = 0.5 * (st.polygon.bounds[0] + st.polygon.bounds[2])
    cy = 0.5 * (st.polygon.bounds[1] + st.polygon.bounds[3])
    # Arm-ray intersection stays right at (540000, 4810000) instead of being dragged west to ~539987.
    assert abs(cx - 540000.0) <= 3.0 and abs(cy - 4810000.0) <= 3.0, f"Off-center hub: ({cx:.1f}, {cy:.1f})"


def test_snap_station_dangling_tip_avoids_crossing_adjacent_route():
    """Snapping a dangling bus tip into a station pill steers around an adjacent route instead of crossing it."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    poly = LineString([(540000.0, 4809940.0), (540000.0, 4810060.0)]).buffer(15.0)
    st = StationMarker(
        name="Ainslie Terminal",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["302"],
        routes=["302", "55", "63"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Route 55 curves diagonally SW from (540060, 4810020) into the pill at (540005, 4809980).
    # Route 63 curves diagonally SW below it from (540065, 4809992) into (540005, 4809955).
    # Route 57 terminates between them at (540062, 4810006); snapping straight west would cross 55.
    s55 = RouteStroke("55", LineString([(540100.0, 4810025.0), (540060.0, 4810020.0), (540005.0, 4809980.0)]), "#ff0000", 3.0)
    s63 = RouteStroke("63", LineString([(540100.0, 4809997.0), (540065.0, 4809992.0), (540005.0, 4809955.0)]), "#00aa00", 3.0)
    s57 = RouteStroke("57", LineString([(540100.0, 4810011.0), (540062.0, 4810006.0)]), "#0000ff", 3.0)

    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.467)
    _snap_station_dangling_tips(
        [s55, s63, s57],
        [st],
        {"Ainslie Terminal": {"55", "57", "63"}},
        cfg,
        max_snap_gap=120.0,
    )
    assert s57.geometry.intersects(poly)
    assert not s57.geometry.crosses(s55.geometry), "Route 57 crossed route 55 when snapping into station"
    assert not s57.geometry.crosses(s63.geometry), "Route 57 crossed route 63 when snapping into station"


def test_standard_pill_slides_to_junction_end_to_capture_missing_connecting_route():
    """When a GTFS-connected bus route meets the anchor corridor at a nearby junction end, slide the pill there."""
    e_main = (1, 2, 0)
    e_cross = (1, 3, 0)
    n1_m, n2_m = (1, e_main), (2, e_main)
    n1_c, n3_c = (1, e_cross), (3, e_cross)

    g = nx.Graph()
    g.add_node(n1_m, order=[n1_c], trim=0.0)
    g.add_node(n2_m, order=[], trim=0.0)
    g.add_node(n1_c, order=[n1_m], trim=0.0)
    g.add_node(n3_c, order=[], trim=0.0)

    # Main corridor runs S->N from y=4810000 to y=4810150; bus 206 meets at y=4810000.
    g.add_edge(
        n1_m, n2_m, junction=False,
        geom=LineString([(540000.0, 4810000.0), (540000.0, 4810150.0)]),
        sequence=["203", "302"], offsets={"203": -12.0, "302": 12.0},
        width=48.0, routes={"203": [("t1", 1)], "302": [("t2", 1)]},
    )
    g.add_edge(
        n1_c, n3_c, junction=False,
        geom=LineString([(540000.0, 4810000.0), (539850.0, 4810000.0)]),
        sequence=["206"], offsets={"206": 0.0},
        width=24.0, routes={"206": [("t3", 1)]},
    )
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.467, min_radius=10.0,
        route_colors={"203": "009933", "206": "00aa44", "302": "006bb7"},
    )
    # Station stop centroid is 70m north of the intersection along the main corridor.
    catalog = _make_direct_bus_station_catalog(
        540000.0, 4810070.0,
        [("s_sw", "Sportsworld Station", 540000.0, 4810070.0)],
        station_routes=["302"],
        trip_stops={"302": ["s_sw"], "203": ["s_sw"], "206": ["s_sw"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"203", "206", "302"}
    # Pill slid south to y=4810000 so it aligns with the cross-street and connects 206.
    cy = 0.5 * (st.polygon.bounds[1] + st.polygon.bounds[3])
    assert abs(cy - 4810000.0) <= 5.0, f"Expected pill slid to junction y=4810000, got cy={cy:.1f}"


def test_snap_station_dangling_tip_extends_straight_along_corridor_into_pill():
    """A dangling route approaching a tall station pill perpendicularly extends straight into the pill without bending toward the centroid."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    poly = LineString([(540000.0, 4809940.0), (540000.0, 4810060.0)]).buffer(14.0)
    st = StationMarker(
        name="Fairway Station",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["301"],
        routes=["301"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Route 10 approaches near the bottom of the 120m pill, heading straight east at y=4809950.
    s10 = RouteStroke("10", LineString([(539900.0, 4809950.0), (539978.0, 4809950.0)]), "#ff6600", 3.0)
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.467)
    _snap_station_dangling_tips(
        [s10],
        [st],
        {"Fairway Station": {"10"}},
        cfg,
        max_snap_gap=80.0,
    )
    assert s10.geometry.intersects(poly)
    # Every vertex must stay on y = 4809950.0 (no dog-leg bend toward pill centroid y = 4810000).
    assert all(abs(y - 4809950.0) < 1e-3 for _, y in s10.geometry.coords), (
        f"Route 10 bent toward centroid: {list(s10.geometry.coords)}"
    )


def test_straighten_station_interline_approaches_enters_pill_straight():
    """Interline S-curves spanning a station pill enter straight along the corridor tangent and bend inside the pill."""
    from ..scene import (
        JunctionCurve,
        RouteStroke,
        StationMarker,
        _snap_station_dangling_tips,
        _straighten_station_interline_approaches,
    )

    poly = LineString([(540000.0, 4809940.0), (540000.0, 4810060.0)]).buffer(14.0)
    st = StationMarker(
        name="Fairway Station",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["301"],
        routes=["301", "302"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Route 28 approaches east at y=4810010, ending 8m west of pill (x=539978 vs pill west edge x=539986).
    s28 = RouteStroke("28", LineString([(539900.0, 4810010.0), (539978.0, 4810010.0)]), "#006633", 3.0)
    # Interline S-curve starts bending south immediately outside the pill toward handoff at (540000, 4809995).
    j28 = JunctionCurve(
        "28",
        LineString([(539978.0, 4810010.0), (539984.0, 4810007.0), (539992.0, 4810001.0), (540000.0, 4809995.0)]),
        "#006633",
        3.0,
        interline=("28", "27"),
    )
    # Route 6 approaches east at y=4809996 (14m south of route 28, right across from j28's interior handoff).
    s6 = RouteStroke("6", LineString([(539900.0, 4809996.0), (539978.0, 4809996.0)]), "#9933cc", 3.0)
    items = [s28, j28, s6]
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.467)

    _straighten_station_interline_approaches(items, [st], max_gap=40.0)
    # The visible exterior part of j28 must stay dead-straight on y = 4810010.0 up to the pill boundary.
    ext_j28 = j28.geometry.difference(poly)
    assert not ext_j28.is_empty
    assert all(abs(y - 4810010.0) < 1e-3 for _, y in ext_j28.coords), (
        f"Interline approach still bent outside pill: {list(ext_j28.coords)}"
    )

    # Snapping route 6 must ignore j28's interior bend and stay dead-straight on y = 4809996.0.
    _snap_station_dangling_tips(items, [st], {"Fairway Station": {"6"}}, cfg, max_snap_gap=40.0)
    assert s6.geometry.intersects(poly)
    assert all(abs(y - 4809996.0) < 1e-3 for _, y in s6.geometry.coords), (
        f"Route 6 steered around interior interline bend: {list(s6.geometry.coords)}"
    )


def test_snap_station_dangling_tip_uses_s_curve_for_moderate_lateral_shift():
    """Steered dangling snaps with a ~20-deg lateral shift must use a smooth C1 S-curve, not a hard cusp."""
    import math

    import numpy as np

    from ..junctions import _min_polyline_dot
    from ..scene import (
        JunctionCurve,
        RouteStroke,
        StationMarker,
        _snap_station_dangling_tips,
    )
    from ..util import cubic_bezier_points

    poly = LineString([(555640.0, 4800665.0), (555640.0, 4800780.0)]).buffer(14.0)
    st = StationMarker(
        name="Ainslie Terminal",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["55", "57", "63"],
        routes=["55", "63"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Routes 55 and 63 approach west-southwest and S-curve ~22m south into the pill,
    # with dangling Route 57 in between them.
    s55 = RouteStroke("55", LineString([(555740.0, 4800752.0), (555705.0, 4800746.0)]), "#666666", 3.0)
    s57 = RouteStroke("57", LineString([(555742.0, 4800738.0), (555707.0, 4800732.0)]), "#666666", 3.0)
    s63 = RouteStroke("63", LineString([(555745.0, 4800724.0), (555710.0, 4800718.0)]), "#666666", 3.0)

    d = np.array([-35.0, -6.0])
    d = d / np.linalg.norm(d)
    p55_a, p55_b = np.array([555705.0, 4800746.0]), np.array([555650.0, 4800717.0])
    p63_a, p63_b = np.array([555710.0, 4800718.0]), np.array([555655.0, 4800689.0])
    h55 = 0.35 * float(np.linalg.norm(p55_b - p55_a))
    h63 = 0.35 * float(np.linalg.norm(p63_b - p63_a))
    j55 = JunctionCurve(
        "55",
        LineString(cubic_bezier_points(p55_a, p55_a + h55 * d, p55_b - h55 * d, p55_b)),
        "#666666",
        3.0,
    )
    j63 = JunctionCurve(
        "63",
        LineString(cubic_bezier_points(p63_a, p63_a + h63 * d, p63_b - h63 * d, p63_b)),
        "#666666",
        3.0,
    )
    items = [s55, s57, s63, j55, j63]
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.467)

    _snap_station_dangling_tips(items, [st], {"Ainslie Terminal": {"57"}}, cfg, max_snap_gap=80.0)
    assert s57.geometry.intersects(poly)
    assert len(s57.geometry.coords) > 3, "Expected smooth S-curve extension rather than a straight dog-leg"
    assert _min_polyline_dot(list(s57.geometry.coords)) >= math.cos(math.radians(8.0)), (
        f"Unwanted cusp on Route 57 snap: min_dot={_min_polyline_dot(list(s57.geometry.coords)):.4f}"
    )


def _assert_station_approaches_aligned(
    scene,
    station_name: str,
    *,
    max_angle_deg: float = 10.0,
    min_entry_spacing: float = 8.0,
):
    """Guardrail helper asserting clean, perpendicular, non-pinched approaches to a station pill."""
    import math

    import numpy as np
    from shapely.geometry import Point

    st = next(s for s in scene.stations if s.name == station_name)
    poly = st.polygon
    mrr = poly.minimum_rotated_rectangle
    mc = list(mrr.exterior.coords)[:4]
    e0 = np.array(mc[1]) - np.array(mc[0])
    e1 = np.array(mc[2]) - np.array(mc[1])
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    axis = (e0 / l0) if l0 >= l1 else (e1 / l1)
    normal = np.array([-axis[1], axis[0]])

    entries = []
    for item in list(scene.strokes) + list(scene.junctions):
        g = item.geometry
        if not g.intersects(poly):
            continue
        ext = g.difference(poly)
        if ext.is_empty:
            continue
        parts = list(ext.geoms) if hasattr(ext, "geoms") else [ext]
        for part in parts:
            if part.geom_type != "LineString" or part.length < 3.0:
                continue
            pts = [np.array(c) for c in part.coords]
            for end_i in (0, -1):
                p_end = pts[end_i]
                if poly.boundary.distance(Point(p_end)) > 1.0:
                    continue
                s_far = min(15.0, part.length) if end_i == 0 else max(0.0, part.length - 15.0)
                p_far = np.array(part.interpolate(s_far).coords[0])
                v = p_far - p_end
                vn = float(np.linalg.norm(v))
                if vn < 1e-3:
                    continue
                v /= vn
                ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(v, normal))))))
                assert ang <= max_angle_deg, (
                    f"{station_name} route {item.route} enters at {ang:.1f} deg from perpendicular "
                    f"(limit {max_angle_deg} deg)"
                )
                entries.append((item.route, p_end, v))

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            r1, p1, v1 = entries[i]
            r2, p2, v2 = entries[j]
            if r1 == r2:
                continue
            if float(np.dot(v1, v2)) > 0.5:
                d = float(np.linalg.norm(p1 - p2))
                assert d >= min_entry_spacing, (
                    f"{station_name} routes {r1} and {r2} pinched at pill boundary (dist={d:.1f}m < {min_entry_spacing}m)"
                )


def test_two_sided_hub_with_lateral_shift_straightens_all_approaches():
    """A two-sided terminal hub with a >50m lateral-shift gap (Boardwalk pattern) centers the pill on the hub and keeps all approaches straight and perpendicular."""
    # North edge: routes [13, 202, 4, 204] heading south, ending at y=4810026.
    # South edge: routes [77, 1, 202, 204] heading south, starting at y=4809974 (52m gap > 50m).
    # Routes 13, 4 terminate from north; 77, 1 terminate from south; 202, 204 continue with a lateral shift.
    e_n = (0, 1, 0)
    e_s = (1, 2, 0)
    n_top, n_mid_n = (0, e_n), (1, e_n)
    n_mid_s, n_bot = (1, e_s), (2, e_s)

    g = nx.Graph()
    g.add_node(n_top, order=[])
    g.add_node(n_mid_n, order=[n_mid_s])
    g.add_node(n_mid_s, order=[n_mid_n])
    g.add_node(n_bot, order=[])

    # 14m lane spacing (thickness=3, spacing=1, pixel_size=3.5 -> total_thickness=14.0)
    g.add_edge(
        n_top,
        n_mid_n,
        junction=False,
        geom=LineString([(540000.0, 4810140.0), (540000.0, 4810026.0)]),
        sequence=["13", "202", "4", "204"],
        offsets={"13": -21.0, "202": -7.0, "4": 7.0, "204": 21.0},
        width=56.0,
    )
    g.add_edge(
        n_mid_s,
        n_bot,
        junction=False,
        geom=LineString([(540000.0, 4809974.0), (540000.0, 4809860.0)]),
        sequence=["77", "1", "202", "204"],
        offsets={"77": -21.0, "1": -7.0, "202": 7.0, "204": 21.0},
        width=56.0,
    )
    g.add_edge(n_mid_n, n_mid_s, junction=True, routes=[("202", "202"), ("204", "204")])

    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.5,
        min_radius=10.0,
        route_colors={r: "336699" for r in ("13", "202", "4", "204", "77", "1")},
    )
    # Station centroid sits right in the middle of the 52m hub gap.
    catalog = _make_direct_bus_station_catalog(
        540000.0,
        4810000.0,
        [("s_bw", "The Boardwalk Station", 540000.0, 4810000.0)],
        station_routes=["202", "204"],
        trip_stops={r: ["s_bw"] for r in ("13", "202", "4", "204", "77", "1")},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"13", "202", "4", "204", "77", "1"}
    # Pill centered on the hub gap y = 4810000.
    cy = 0.5 * (st.polygon.bounds[1] + st.polygon.bounds[3])
    assert abs(cy - 4810000.0) <= 5.0, f"Expected pill centered on hub y=4810000, got cy={cy:.1f}"
    # Every approach on both north and south sides must be straight, perpendicular, and non-pinched.
    _assert_station_approaches_aligned(scene, "The Boardwalk Station", max_angle_deg=3.0, min_entry_spacing=10.0)


def test_straighten_station_junction_approaches_preserves_turns_and_straightens_s_curves():
    """Full colinear same-route S-curves are straightened outside pills, while 90-degree turning curves are untouched."""
    from ..scene import (
        JunctionCurve,
        RouteStroke,
        StationMarker,
        _straighten_station_junction_approaches,
    )

    poly = LineString([(540000.0, 4809940.0), (540000.0, 4810060.0)]).buffer(14.0)
    st = StationMarker(
        name="Hub Station",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["202"],
        routes=["202", "99"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Colinear same-route S-curve (Route 202) shifting from y=4810000 (west) to y=4810020 (east).
    s202_w = RouteStroke("202", LineString([(539900.0, 4810000.0), (539972.0, 4810000.0)]), "#0066cc", 3.0)
    s202_e = RouteStroke("202", LineString([(540028.0, 4810020.0), (540100.0, 4810020.0)]), "#0066cc", 3.0)
    j202 = JunctionCurve(
        "202",
        LineString([
            (539972.0, 4810000.0),
            (539986.0, 4810004.0),
            (540000.0, 4810010.0),
            (540014.0, 4810016.0),
            (540028.0, 4810020.0),
        ]),
        "#0066cc",
        3.0,
    )
    # 90-degree turn (Route 99) entering from west and turning north — must NOT be flattened.
    s99_w = RouteStroke("99", LineString([(539900.0, 4809960.0), (539978.0, 4809960.0)]), "#cc3300", 3.0)
    s99_n = RouteStroke("99", LineString([(540000.0, 4810082.0), (540000.0, 4810150.0)]), "#cc3300", 3.0)
    orig_turn = LineString([
        (539978.0, 4809960.0),
        (539995.0, 4809980.0),
        (540000.0, 4810082.0),
    ])
    j99 = JunctionCurve("99", orig_turn, "#cc3300", 3.0)

    _straighten_station_junction_approaches([s202_w, s202_e, j202, s99_w, s99_n, j99], [st], max_gap=40.0)

    # Route 202 exterior approaches on both sides must be flat on y=4810000 (west) and y=4810020 (east).
    ext_202 = j202.geometry.difference(poly)
    parts = list(ext_202.geoms) if hasattr(ext_202, "geoms") else [ext_202]
    assert len(parts) == 2
    for part in parts:
        ys = [y for _, y in part.coords]
        assert max(ys) - min(ys) < 1e-3, f"Same-route S-curve still bent outside pill: {list(part.coords)}"

    # Route 99 90-degree turn must remain unchanged.
    assert list(j99.geometry.coords) == list(orig_turn.coords)


def test_sliding_station_pill_centers_on_colinear_intersection_gap():
    """When sliding a pill to a junction end to capture a cross-street route (Sportsworld pattern), center it on the colinear intersection gap."""
    # North arm [203, 302] ends at y=4810011; south colinear arm [203, 206] starts at y=4809989 (22m gap);
    # west cross-street [206] enters at y=4810000; east cross-street [302] exits at y=4810000.
    e_n = (0, 1, 0)
    e_s = (1, 2, 0)
    e_w = (1, 3, 0)
    e_e = (1, 4, 0)
    n0, n1_n = (0, e_n), (1, e_n)
    n1_s, n2 = (1, e_s), (2, e_s)
    n1_w, n3 = (1, e_w), (3, e_w)
    n1_e, n4 = (1, e_e), (4, e_e)

    g = nx.Graph()
    g.add_node(n0, order=[])
    g.add_node(n2, order=[])
    g.add_node(n3, order=[])
    g.add_node(n4, order=[])
    g.add_node(n1_n, order=[n1_e, n1_s, n1_w])
    g.add_node(n1_e, order=[n1_s, n1_w, n1_n])
    g.add_node(n1_s, order=[n1_w, n1_n, n1_e])
    g.add_node(n1_w, order=[n1_n, n1_e, n1_s])

    g.add_edge(
        n0, n1_n, junction=False,
        geom=LineString([(540000.0, 4810140.0), (540000.0, 4810008.0)]),
        sequence=["203", "302"], offsets={"203": -7.0, "302": 7.0}, width=28.0,
    )
    g.add_edge(
        n1_s, n2, junction=False,
        geom=LineString([(540000.0, 4809992.0), (540000.0, 4809860.0)]),
        sequence=["203", "206"], offsets={"203": -7.0, "206": 7.0}, width=28.0,
    )
    g.add_edge(
        n1_w, n3, junction=False,
        geom=LineString([(539975.0, 4810000.0), (539880.0, 4810000.0)]),
        sequence=["206"], offsets={"206": 0.0}, width=14.0,
    )
    g.add_edge(
        n1_e, n4, junction=False,
        geom=LineString([(540025.0, 4810000.0), (540120.0, 4810000.0)]),
        sequence=["302"], offsets={"302": 0.0}, width=14.0,
    )
    g.add_edge(n1_n, n1_s, junction=True, routes=[("203", "203")])
    g.add_edge(n1_n, n1_e, junction=True, routes=[("302", "302")])
    g.add_edge(n1_w, n1_s, junction=True, routes=[("206", "206")])

    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0,
        route_colors={"203": "009933", "206": "00aa44", "302": "006bb7"},
    )
    catalog = _make_direct_bus_station_catalog(
        540000.0, 4810050.0,
        [("s_sw", "Sportsworld Station", 540000.0, 4810050.0)],
        station_routes=["302"],
        trip_stops={"302": ["s_sw"], "203": ["s_sw"], "206": ["s_sw"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"203", "206", "302"}
    # Pill must be centered on the intersection midpoint y = 4810000 (not stuck at y = 4810011).
    cy = 0.5 * (st.polygon.bounds[1] + st.polygon.bounds[3])
    assert abs(cy - 4810000.0) <= 3.0, f"Expected pill centered on intersection y=4810000, got cy={cy:.1f}"


def test_shift_nearby_interlines_shifts_non_station_partner_behind_pill():
    """Interline handoff on a JunctionCurve outside a station pill shifts behind the pill
    even when the partner route is not in station_routes (e.g. 4<->3 at Frederick Station)."""
    from ..scene import (
        JunctionCurve,
        LayoutConfig,
        RouteStroke,
        StationMarker,
        _shift_nearby_interlines_to_stations,
    )

    poly = LineString([(541465.0, 4810855.0), (541495.0, 4810855.0)]).buffer(10.0)
    st = StationMarker(
        name="Frederick Station",
        polygon=poly,
        stop_ids=["6113"],
        station_routes=["301"],
        routes=["3", "301"],
    )
    items = [
        RouteStroke(
            route="3",
            geometry=LineString([(541485.0, 4810820.0), (541485.0, 4810885.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
        ),
        JunctionCurve(
            route="3",
            geometry=LineString([(541485.0, 4810885.0), (541485.0, 4810888.5)]),
            stroke_color="#666666",
            stroke_width=3.0,
            angles="bezier",
            interline=("4", "3"),
        ),
        JunctionCurve(
            route="4",
            geometry=LineString([(541485.0, 4810888.5), (541485.0, 4810892.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
            angles="bezier",
            interline=("4", "3"),
        ),
        RouteStroke(
            route="4",
            geometry=LineString([(541485.0, 4810892.0), (541485.0, 4810940.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
        ),
    ]
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)

    _shift_nearby_interlines_to_stations(items, [st], cfg)

    assert "4" in st.routes
    r3_geoms = [it.geometry for it in items if it.route == "3"]
    r4_geoms = [it.geometry for it in items if it.route == "4"]
    assert any(g.intersects(poly) for g in r3_geoms)
    assert any(g.intersects(poly) for g in r4_geoms)
    # Every meeting point between route 3 and route 4 must lie inside the station pill.
    for g3 in r3_geoms:
        for ep3 in (g3.coords[0], g3.coords[-1]):
            for g4 in r4_geoms:
                for ep4 in (g4.coords[0], g4.coords[-1]):
                    if Point(ep3).distance(Point(ep4)) <= 1.0:
                        assert poly.contains(Point(ep3)), (
                            f"3<->4 handoff {ep3} remained outside Frederick Station pill"
                        )


def test_shift_nearby_interlines_relabels_tiny_sub_1m_interline_curve():
    """A sub-1m interline half-curve (e.g. 8<->12 at King/University) is relabeled too,
    never left stranded outside the station as an orphaned r_near speck."""
    from ..scene import (
        JunctionCurve,
        LayoutConfig,
        RouteStroke,
        StationMarker,
        _shift_nearby_interlines_to_stations,
    )

    poly = Point(538420.0, 4813805.0).buffer(15.0)
    st = StationMarker(
        name="King/University",
        polygon=poly,
        stop_ids=["2785"],
        station_routes=["8", "12"],
        routes=["8", "12"],
    )
    items = [
        RouteStroke(
            route="8",
            geometry=LineString([(538420.0, 4813805.0), (538326.4, 4813805.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
        ),
        JunctionCurve(
            route="8",
            geometry=LineString([(538326.4, 4813805.0), (538326.3, 4813805.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
            angles="bezier",
            interline=("8", "12"),
        ),
        JunctionCurve(
            route="12",
            geometry=LineString([(538326.3, 4813805.0), (538326.2, 4813805.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
            angles="bezier",
            interline=("8", "12"),
        ),
        RouteStroke(
            route="12",
            geometry=LineString([(538326.2, 4813805.0), (538200.0, 4813805.0)]),
            stroke_color="#666666",
            stroke_width=3.0,
        ),
    ]
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)

    _shift_nearby_interlines_to_stations(items, [st], cfg)

    # The 0.1m junction curve must be relabeled to route 12, not left behind as route 8.
    assert items[1].route == "12"
    r8_outside = [it for it in items if it.route == "8" and not it.geometry.intersects(poly)]
    assert not r8_outside


def test_shift_nearby_interlines_does_not_cross_other_station():
    """A farther station must not steal an interline handoff across an intervening station."""
    from ..scene import (
        JunctionCurve,
        LayoutConfig,
        RouteStroke,
        StationMarker,
        _shift_nearby_interlines_to_stations,
    )

    far_poly = Point(540000.0, 4810000.0).buffer(8.0)
    near_poly = Point(540000.0, 4810050.0).buffer(8.0)
    st_far = StationMarker(
        name="Far Station", polygon=far_poly, stop_ids=["1"], station_routes=["301"], routes=["3", "301"]
    )
    st_near = StationMarker(
        name="Near Station", polygon=near_poly, stop_ids=["2"], station_routes=["301"], routes=["3", "301"]
    )
    items = [
        RouteStroke(route="3", geometry=LineString([(540000.0, 4809980.0), (540000.0, 4810025.0)]), stroke_color="#666666", stroke_width=3.0),
        RouteStroke(route="3", geometry=LineString([(540000.0, 4810025.0), (540000.0, 4810075.0)]), stroke_color="#666666", stroke_width=3.0),
        JunctionCurve(route="3", geometry=LineString([(540000.0, 4810075.0), (540000.0, 4810078.0)]), stroke_color="#666666", stroke_width=3.0, angles="bezier", interline=("4", "3")),
        JunctionCurve(route="4", geometry=LineString([(540000.0, 4810078.0), (540000.0, 4810081.0)]), stroke_color="#666666", stroke_width=3.0, angles="bezier", interline=("4", "3")),
        RouteStroke(route="4", geometry=LineString([(540000.0, 4810081.0), (540000.0, 4810120.0)]), stroke_color="#666666", stroke_width=3.0),
    ]
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)

    # Put st_far first to ensure st_far does not claim the handoff across st_near.
    _shift_nearby_interlines_to_stations(items, [st_far, st_near], cfg)

    assert "4" not in st_far.routes
    assert "4" in st_near.routes
    assert any(it.route == "4" and it.geometry.intersects(near_poly) for it in items)
    assert not any(it.route == "4" and it.geometry.intersects(far_poly) for it in items)


def test_build_scene_keeps_gtfs_conn_dist_fixed_at_250m_on_coarse_band():
    """Coarse-band total_thickness must not inflate the 250m GTFS connecting-stop search radius."""
    e1 = (0, 1, 0)
    e2 = (2, 3, 0)
    g = nx.Graph()
    g.add_node((0, e1), order=[])
    g.add_node((1, e1), order=[])
    g.add_node((2, e2), order=[])
    g.add_node((3, e2), order=[])
    g.add_edge(
        (0, e1), (1, e1),
        junction=False,
        geom=LineString([(540000.0, 4810000.0), (542000.0, 4810000.0)]),
        sequence=["301"],
        offsets={"301": 0.0},
        width=200.0,
    )
    g.add_edge(
        (2, e2), (3, e2),
        junction=False,
        geom=LineString([(540000.0, 4810600.0), (542000.0, 4810600.0)]),
        sequence=["R_far"],
        offsets={"R_far": 0.0},
        width=200.0,
    )
    # pixel_size=50.0 -> total_thickness=200.0 -> 6.5*S = 1300m, far beyond 250m real-world radius.
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=50.0,
        route_colors={"301": "006BB7", "R_far": "DC2626"},
    )
    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Regional Hub",
                stop_ids=["s1"],
                station_routes=["301"],
                x=541000.0,
                y=4810000.0,
            ),
        ),
        _stops_by_key={
            "regional hub": ((541000.0, 4810600.0, ("R_far",)),),
        },
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    assert "R_far" not in scene.stations[0].routes


def test_station_scene_tip_snap_penetration_scales_with_slot_width():
    """Doubling pixel_size and station/tip coordinates doubles snapped penetration proportionally."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    def _run_snap(scale: float) -> tuple[float, float]:
        px = 3.47 * scale
        cfg = LayoutConfig(thickness=1.0, spacing=0.0, pixel_size=px)
        poly = Point(0.0, 0.0).buffer(10.0 * scale, quad_segs=32)
        st = StationMarker(
            name="Hub",
            polygon=poly,
            stop_ids=["s1"],
            station_routes=["301"],
            routes=["301"],
        )
        stroke = RouteStroke(
            route="7",
            geometry=LineString([(50.0 * scale, 0.0), (15.0 * scale, 0.0)]),
            stroke_color="#666666",
            stroke_width=1.0,
        )
        _snap_station_dangling_tips(
            [stroke], [st], {"Hub": {"7"}}, cfg, max_snap_gap=8.5 * cfg.total_thickness
        )
        return tuple(float(c) for c in stroke.geometry.coords[-1])

    p1 = _run_snap(1.0)
    p2 = _run_snap(2.0)
    assert p1[0] < 10.0
    assert p2[0] == pytest.approx(2.0 * p1[0], abs=1e-6)
    assert p2[1] == pytest.approx(2.0 * p1[1], abs=1e-6)



def _is_straight_pill(poly, cap_radius: float) -> bool:
    """A straight pill's area is fully determined by its cap radius and long side."""
    a, b, c = poly.minimum_rotated_rectangle.exterior.coords[:3]
    short_side, long_side = sorted((math.dist(a, b), math.dist(b, c)))
    expected = math.pi * cap_radius**2 + 2.0 * cap_radius * (long_side - 2.0 * cap_radius)
    return (
        short_side == pytest.approx(2.0 * cap_radius, rel=0.02)
        and poly.area == pytest.approx(expected, rel=0.02)
    )


def test_station_interline_hub_with_third_arm_centers_pill_between_handoff_routes():
    """A bus arm joining a 301/302 handoff must not push the pill off the hub or stretch it.

    Geometry follows Fairway Station in the GRT city band, relative to its GTFS location:
    301 arrives from the west, 206 and 302 from the east, and 7 comes down from the north.
    """
    x0, y0 = 545134.8, 4807871.0
    slot = 55.5
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=slot / 4.0, min_radius=40.0)
    e_east, e_west, e_north, e_mall = (1, 2, 0), (2, 3, 0), (4, 2, 0), (4, 5, 0)
    east, west, north = (2, e_east), (2, e_west), (2, e_north)
    turn_a, turn_b = (4, e_north), (4, e_mall)

    g = nx.Graph()
    for node, order in (
        ((1, e_east), []),
        (east, [north, west]),
        (west, [east, north]),
        ((3, e_west), []),
        (north, [west, east]),
        (turn_a, [turn_b]),
        (turn_b, [turn_a]),
        ((5, e_mall), []),
    ):
        g.add_node(node, order=order, trim=0.0)
    for a, b, coords, offsets in (
        ((1, e_east), east, [(604, -50), (204, -50), (58, -43)], {"206": -slot / 2, "302": slot / 2}),
        (west, (3, e_west), [(-50, -36), (-550, -151)], {"301": 0.0}),
        (turn_a, north, [(77, 203), (-28, -49)], {"7": 0.0}),
        (turn_b, (5, e_mall), [(54, 256), (-252, 372)], {"7": 0.0}),
    ):
        g.add_edge(
            a, b, junction=False,
            geom=LineString([(x0 + x, y0 + y) for x, y in coords]),
            sequence=list(offsets), offsets=offsets, width=slot * len(offsets),
            routes={r: [("t", 1)] for r in offsets},
        )
    g.add_edge(turn_a, turn_b, junction=True, routes={"7": [("t", 1)]}, interlines={})
    g.add_edge(
        east, west, junction=True, routes={},
        interlines={((east, "302"), (west, "301")): [("il", 1)]},
    )
    g.add_edge(east, north, junction=True, routes={}, interlines={})
    g.add_edge(west, north, junction=True, routes={}, interlines={})

    catalog = _make_direct_bus_station_catalog(
        x0, y0, [("s_bus", "Harbour Station GO Bus", x0 + 60.0, y0)],
        station_routes=["301", "302"],
        trip_stops={"301": ["s_rail"], "302": ["s_rail"], "206": ["s_bus"], "7": ["s_bus"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"206", "301", "302", "7"}
    assert _is_straight_pill(st.polygon, (cfg.thickness / 2.0 + cfg.spacing) * cfg.pixel_size)
    # Centred between the ends of 301 (x = -50) and 206/302 (x = 58).
    assert st.polygon.centroid.x - x0 == pytest.approx(4.0, abs=slot / 4)
    # Route 7 comes down to the pill; the pill does not reach up to 7's turn at y = 203.
    assert st.polygon.bounds[3] - y0 < 100.0
    # 301 is the only route showing west of the pill and 302 never pokes out on that side.
    pill_west = st.polygon.bounds[0]
    assert all(ls.bounds[0] > pill_west for ls in _scene_route_lines(scene, "302"))
    for route in ("206", "301", "302", "7"):
        assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, route)) == 0.0


def test_pill_reaching_off_axis_bus_corridor_stays_straight():
    """Bridging to a bus corridor off the pill's cross-section must not bend the marker."""
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5)
    g = nx.Graph()
    for u, v, coords, offs, width in (
        (0, 1, [(540000.0, 4810000.0), (540400.0, 4810000.0)], {"302": -7.0, "51": 7.0}, 28.0),
        (2, 3, [(540230.0, 4809960.0), (540400.0, 4809790.0)], {"67": 0.0}, 14.0),
    ):
        e = (u, v, 0)
        g.add_node((u, e), order=[])
        g.add_node((v, e), order=[])
        g.add_edge(
            (u, e), (v, e), junction=False, geom=LineString(coords),
            sequence=list(offs), offsets=offs, width=width,
        )
    catalog = _make_direct_bus_station_catalog(
        540200.0, 4810000.0,
        [("s_bus", "Harbour Station GO Bus", 540200.0, 4809960.0)],
        station_routes=["302"],
        trip_stops={"302": ["s_rail"], "51": ["s_bus"], "67": ["s_bus"]},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"302", "51", "67"}
    assert _is_straight_pill(st.polygon, (cfg.thickness / 2.0 + cfg.spacing) * cfg.pixel_size)
    for route in ("302", "51", "67"):
        assert min(ls.distance(st.polygon) for ls in _scene_route_lines(scene, route)) == 0.0


def _direction_split_scene(stop_xy, directions, branch_bus=False):
    """Build a scene where 301 splits at x=540600 into one-way north and south branches."""
    e_t, e_n, e_s = (0, 1, 0), (1, 2, 0), (1, 3, 0)
    t0, t1 = (0, e_t), (1, e_t)
    n1, n2 = (1, e_n), (2, e_n)
    s1, s3 = (1, e_s), (3, e_s)
    out, back = ("out", 1), ("back", -1)

    g = nx.Graph()
    for node, order in ((t0, []), (n2, []), (s3, []), (t1, [n1, s1]), (n1, [s1, t1]), (s1, [t1, n1])):
        g.add_node(node, order=order)
    g.add_edge(
        t0, t1, junction=False,
        geom=LineString([(540000.0, 4810000.0), (540600.0, 4810000.0)]),
        sequence=["301"], offsets={"301": 0.0}, width=14.0, routes={"301": [out, back]},
    )
    n_routes = {"301": [out]}
    if branch_bus:
        n_routes["205"] = [("bus", 1)]
    g.add_edge(
        n1, n2, junction=False,
        geom=LineString([(540605.0, 4810005.0), (540900.0, 4810300.0)]),
        sequence=list(n_routes),
        offsets={"301": -7.0, "205": 7.0} if branch_bus else {"301": 0.0},
        width=14.0 * len(n_routes), routes=n_routes,
    )
    g.add_edge(
        s1, s3, junction=False,
        geom=LineString([(540605.0, 4809995.0), (540900.0, 4809700.0)]),
        sequence=["301"], offsets={"301": 0.0}, width=14.0, routes={"301": [back]},
    )
    g.add_edge(t1, n1, junction=True, routes={"301": [out]}, interlines={})
    g.add_edge(t1, s1, junction=True, routes={"301": [back]}, interlines={})
    g.add_edge(n1, s1, junction=True, routes={}, interlines={})

    x, y = stop_xy
    conn = ("205", "301") if branch_bus else ("301",)
    catalog = StationCatalog(
        stations=(StationRecord("Split Station", ["s"], ["301"], x, y),),
        _stops_by_key={"split station": ((x, y, conn),)},
        _stop_route_directions={("s", "301"): frozenset(directions)},
    )
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0,
        route_colors={"205": "666666", "301": "006bb7"},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    return scene.stations[0]


def test_two_way_station_at_direction_split_sits_on_trunk():
    """A station serving both directions sits before the split even when a branch is nearer (Borden pattern)."""
    stop = (540607.0, 4810005.0)
    both = _direction_split_scene(stop, {0, 1})
    assert both.polygon.bounds[2] <= 540601.0, f"Marker reaches a branch: {both.polygon.bounds}"
    # A station serving one direction stays on its own branch.
    one = _direction_split_scene(stop, {0})
    assert one.polygon.centroid.x > 540601.0


def test_two_way_station_on_trunk_not_moved_to_branch_for_connecting_bus():
    """A connecting bus found only along a one-way branch does not pull the station off the trunk (Mill pattern)."""
    st = _direction_split_scene((540500.0, 4810000.0), {0, 1}, branch_bus=True)
    assert st.polygon.bounds[2] <= 540600.0, f"Marker reaches a branch: {st.polygon.bounds}"
    assert st.polygon.distance(Point(540500.0, 4810000.0)) <= 1.0


@pytest.mark.parametrize("connecting_7", [False, True])
def test_station_in_junction_stays_on_curve_instead_of_wider_corridor(connecting_7):
    """A stop beside a Junction Curve is not promoted to a wider corridor farther away (Frederick pattern)."""
    e_a, e_b, e_c, e_d = (0, 1, 0), (1, 2, 0), (1, 3, 0), (3, 4, 0)
    e_7 = (5, 1, 0)
    a0, a1 = (0, e_a), (1, e_a)
    x5, x1 = (5, e_7), (1, e_7)
    b1, b2 = (1, e_b), (2, e_b)
    c1, c3 = (1, e_c), (3, e_c)
    d3, d4 = (3, e_d), (4, e_d)
    g = nx.Graph()
    for node, order in ((a0, []), (b2, []), (c3, [d3]), (d3, [c3]), (d4, []), (a1, [b1, c1]), (b1, [c1, a1]), (c1, [a1, b1])):
        g.add_node(node, order=order)
    # Route 7 runs beside the A-B curve through the junction gap.
    g.add_node(x5, order=[])
    g.add_node(x1, order=[])
    g.add_edge(
        x5, x1, junction=False,
        geom=LineString([(539900.0, 4810010.0), (540080.0, 4810090.0)]),
        sequence=["7"], offsets={"7": 0.0}, width=14.0, routes={"7": [("t2", 1)]},
    )
    # Junction trims leave a wide gap around (540000, 4810000); the stop sits on the A-B curve.
    g.add_edge(
        a0, a1, junction=False,
        geom=LineString([(539500.0, 4810000.0), (539940.0, 4810000.0)]),
        sequence=["301"], offsets={"301": 0.0}, width=14.0, routes={"301": [("t0", 1), ("t1", -1)]},
    )
    g.add_edge(
        b1, b2, junction=False,
        geom=LineString([(540100.0, 4810080.0), (540400.0, 4810320.0)]),
        sequence=["7", "301"], offsets={"7": -7.0, "301": 7.0}, width=28.0,
        routes={"7": [("t2", 1)], "301": [("t0", 1)]},
    )
    g.add_edge(
        c1, c3, junction=False,
        geom=LineString([(539950.0, 4809990.0), (539940.0, 4809600.0)]),
        sequence=["301"], offsets={"301": 0.0}, width=14.0, routes={"301": [("t1", -1)]},
    )
    g.add_edge(
        d3, d4, junction=False,
        geom=LineString([(539940.0, 4809590.0), (539930.0, 4809200.0)]),
        sequence=["301"], offsets={"301": 0.0}, width=14.0, routes={"301": [("t1", -1)]},
    )
    g.add_edge(c3, d3, junction=True, routes={"301": [("t1", -1)]}, interlines={})
    g.add_edge(a1, b1, junction=True, routes={"301": [("t0", 1)]}, interlines={})
    g.add_edge(a1, c1, junction=True, routes={"301": [("t1", -1)]}, interlines={})
    g.add_edge(b1, c1, junction=True, routes={}, interlines={})

    stop = Point(540010.0, 4810020.0)
    catalog = StationCatalog(
        stations=(StationRecord("Curve Station", ["s"], ["301"], stop.x, stop.y),),
        _stops_by_key={"curve station": ((stop.x, stop.y, ("301", "7") if connecting_7 else ("301",)),)},
        _stop_route_directions={("s", "301"): frozenset({0})},
    )
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0,
        route_colors={"7": "666666", "301": "006bb7"},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    offset = st.polygon.distance(stop)
    assert offset <= 10.0, f"Marker is {offset:.0f} m from its stop"
    if connecting_7:
        assert set(st.routes) == {"301", "7"}
        for route in ("301", "7"):
            assert any(
                item.geometry.intersects(st.polygon)
                for item in scene.strokes + scene.junctions
                if item.route == route
            ), f"Marker does not reach route {route}"


def test_connecting_routes_match_station_stops_named_with_street_corner():
    """'Frederick Station (Frederick / King)' is a stop of Frederick Station; an unrelated corner is not."""
    lat, lon = _to_wgs84(540000.0, 4810000.0)
    feed = _make_feed(
        stops_rows=[
            {"stop_id": sid, "stop_name": name, "stop_lat": lat, "stop_lon": lon}
            for sid, name in (
                ("rail", "Frederick Station - Northbound"),
                ("bus", "Frederick Station (Frederick / King)"),
                ("other", "Queen Station (Charles / Benton)"),
            )
        ],
        route_ids=["301", "204", "6"],
        trip_stops={"301": ["rail"], "204": ["bus"], "6": ["other"]},
        shapes_by_route={r: [(540000.0, 4810000.0), (540100.0, 4810000.0)] for r in ("301", "204", "6")},
    )
    catalog = StationCatalog.from_schedule(feed, _UTM17, station_routes=["301"])
    (station,) = catalog.stations
    assert catalog.connecting_routes_for(station) == {"204", "301"}


def test_station_pill_turns_to_reach_connection_just_past_its_cross_section():
    """A pill across 301 and 204 turns to also reach 7 crossing nearby, but not a distant street."""
    slot, cap = 55.5, 55.5
    rail = RouteStroke("301", LineString([(0.0, -40.0), (0.0, 40.0)]), "", 1.0)
    bus = RouteStroke("204", LineString([(100.0, -100.0), (100.0, 200.0)]), "", 1.0)
    pill = LineString([(0.0, 0.0), (100.0, 0.0)]).buffer(cap)

    def turned(cross_y):
        cross = RouteStroke("7", LineString([(-200.0, cross_y), (300.0, cross_y)]), "", 1.0)
        return _turned_station_spine(
            pill, 100.0, {"301"}, {"301", "204"}, {"7"}, [rail, bus, cross], cap, slot
        )

    spine = turned(80.0)
    assert spine is not None
    assert spine.length <= 100.0 + slot
    for route_geom in (rail.geometry, bus.geometry, LineString([(-200.0, 80.0), (300.0, 80.0)])):
        assert route_geom.distance(spine) <= 0.5 * cap + 1e-6
    assert turned(400.0) is None


def test_station_pill_joins_points_where_station_and_connection_split():
    """When 301 and 205 both split at the station's junction, the pill joins their forks (Borden pattern).

    Route 7 on the next street is not a connection, so the pill must not reach for it.
    """
    e_w, e_n, e_s, e_e = (0, 1, 0), (2, 1, 0), (1, 3, 0), (1, 4, 0)
    e_7 = (5, 6, 0)
    west, north, south, east = (1, e_w), (1, e_n), (1, e_s), (1, e_e)
    out, back = ("out", 1), ("back", -1)
    g = nx.Graph()
    for node in ((0, e_w), (2, e_n), (3, e_s), (4, e_e), (5, e_7), (6, e_7)):
        g.add_node(node, order=[])
    arms = [west, north, east, south]
    for node in arms:
        g.add_node(node, order=[a for a in arms if a != node])
    for far, near, coords, routes in (
        ((0, e_w), west, [(-300.0, 0.0), (-40.0, 0.0)], {"301": [out, back]}),
        ((2, e_n), north, [(0.0, 60.0), (0.0, 40.0)], {"205": [out, back]}),
        ((3, e_s), south, [(0.0, -40.0), (0.0, -400.0)], {"301": [out], "205": [out]}),
        ((4, e_e), east, [(40.0, 0.0), (400.0, 0.0)], {"301": [back], "205": [back]}),
        ((5, e_7), (6, e_7), [(-300.0, 25.0), (-60.0, 25.0)], {"7": [out, back]}),
    ):
        g.add_edge(
            far, near, junction=False,
            geom=LineString([(540000.0 + x, 4810000.0 + y) for x, y in coords]),
            sequence=list(routes), width=14.0 * len(routes), routes=routes,
            offsets=dict(zip(routes, (-7.0, 7.0) if len(routes) == 2 else (0.0,))),
        )
    for a, b, routes in (
        (west, south, {"301": [out]}), (west, east, {"301": [back]}),
        (north, south, {"205": [out]}), (north, east, {"205": [back]}),
        (west, north, {}), (south, east, {}),
    ):
        g.add_edge(a, b, junction=True, routes=routes, interlines={})

    x, y = 539995.0, 4810000.0
    catalog = StationCatalog(
        stations=(StationRecord("Fork Station", ["s"], ["301"], x, y),),
        _stops_by_key={"fork station": ((x, y, ("205", "301")),)},
        _stop_route_directions={("s", "301"): frozenset({0, 1})},
    )
    cfg = LayoutConfig(
        thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0,
        route_colors={"7": "666666", "205": "666666", "301": "006bb7"},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    (st,) = scene.stations
    assert set(st.routes) == {"205", "301"}
    assert st.marker_kind == "pill"
    # Both directions of each route leave from the pill.
    for route in ("205", "301"):
        curves = [j.geometry for j in scene.junctions if j.route == route]
        assert len(curves) == 2
        assert all(curve.intersects(st.polygon) for curve in curves), route
    assert max(abs(v) for v in (st.polygon.bounds[0] - x, st.polygon.bounds[1] - y)) <= 80.0


@pytest.mark.parametrize(("bend", "expect_at_join"), [(0.0, True), (400.0, False)])
def test_station_sits_at_join_of_corridors_only_when_they_run_straight_on(bend, expect_at_join):
    """A stop at the join of two in-line corridors is not pushed back (Cambridge Centre)."""
    e1, e2 = (0, 1, 0), (1, 2, 0)
    a0, a1, b1, b2 = (0, e1), (1, e1), (1, e2), (2, e2)
    join = (540600.0, 4810000.0)
    g = nx.Graph()
    for node, order in ((a0, []), (a1, [b1]), (b1, [a1]), (b2, [])):
        g.add_node(node, order=order)
    trips = [("out", 1), ("back", -1)]
    for ends, coords in (
        ((a0, a1), [(540000.0, 4810000.0), join]),
        ((b1, b2), [join, (541200.0, 4810000.0 + bend)]),
    ):
        g.add_edge(
            *ends, junction=False, geom=LineString(coords), sequence=["203", "302"],
            offsets={"203": -7.0, "302": 7.0}, width=28.0, routes={"203": trips, "302": trips},
        )
    g.add_edge(a1, b1, junction=True, routes={"203": trips, "302": trips}, interlines={})
    catalog = StationCatalog(
        stations=(StationRecord("Join Station", ["s"], ["302"], *join),),
        _stops_by_key={"join station": ((*join, ("302",)),)},
    )
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=3.5, min_radius=10.0)
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    distance = scene.stations[0].polygon.centroid.distance(Point(join))
    assert (distance < 1.0) == expect_at_join


def test_head_to_head_interline_hub_centers_pill_even_when_stop_sits_near_one_arm():
    """A trimmed colinear interline handoff hub still centers the pill when the GTFS stop lies closer to one arm.

    Mirrors Fairway Station in the GRT urban band: the west bundle (10, 28, 301, 7)
    meets the east bundle (27, 23, 1, 8, 302, 206) across a ~66 m trim gap driven by
    the 28<->27 lateral lane shift, while the GTFS stop sits west of the west edge.
    """
    e_west, e_east = (1, 2, 0), (2, 3, 0)
    n1, n2w, n2e, n3 = (1, e_west), (2, e_west), (2, e_east), (3, e_east)
    y0 = 4807820.0
    g = nx.Graph()
    for node, order in ((n1, []), (n2w, [n2e]), (n2e, [n2w]), (n3, [])):
        g.add_node(node, order=order, trim=0.0)
    g.add_edge(
        n1,
        n2w,
        junction=False,
        geom=LineString([(545160.0, y0), (545210.0, y0)]),
        sequence=["10", "28", "301", "7"],
        offsets={"10": -45.0, "28": 0.0, "301": 24.0, "7": 48.0},
        width=120.0,
        routes={r: [("t", 1)] for r in ("10", "28", "301", "7")},
    )
    g.add_edge(
        n2e,
        n3,
        junction=False,
        geom=LineString([(545276.4, y0), (545340.0, y0)]),
        sequence=["27", "23", "1", "8", "302", "206"],
        offsets={"27": -48.0, "23": -34.0, "1": -20.0, "8": -2.0, "302": 24.0, "206": 48.0},
        width=120.0,
        routes={r: [("t", 1)] for r in ("27", "23", "1", "8", "302", "206")},
    )
    g.add_edge(
        n2w,
        n2e,
        junction=True,
        routes={},
        interlines={
            ((n2w, "28"), (n2e, "27")): [("il1", 1)],
            ((n2w, "301"), (n2e, "302")): [("il2", 1)],
        },
    )
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=3.467,
        min_radius=10.0,
        route_colors={r: "333333" for r in ("10", "28", "301", "7", "27", "23", "1", "8", "302", "206")},
    )
    # GTFS stop sits west of n1 (545160) so the hub midpoint (545243.2) is farther than d_anchor + two_sided_tol.
    catalog = _make_direct_bus_station_catalog(
        545105.0,
        y0,
        [("s_fw", "Fairway Station", 545105.0, y0)],
        station_routes=["301", "302"],
        trip_stops={r: ["s_fw"] for r in ("10", "28", "301", "7", "27", "23", "1", "8", "302", "206")},
    )
    scene = build_scene(g, cfg, _UTM17, station_catalog=catalog, stations=StationsConfig())
    assert len(scene.stations) == 1
    st = scene.stations[0]
    assert set(st.routes) == {"10", "28", "301", "7", "27", "23", "1", "8", "302", "206"}
    assert st.polygon.centroid.x == pytest.approx(545243.2, abs=2.0)
    _assert_station_approaches_aligned(scene, "Fairway Station", max_angle_deg=5.0, min_entry_spacing=12.0)


def test_snap_station_dangling_tip_uses_pairwise_width_clearance():
    """Snapping a medium route beside a wide route enforces pairwise half-width + spacing clearance, not standard_slot."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    px = 3.467
    poly = LineString([(545000.0, 4807760.0), (545000.0, 4807880.0)]).buffer(16.0)
    st = StationMarker(
        name="Fairway Station",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["302"],
        routes=["302"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    # Wide route 302 (9.0 px = 31.2 m) enters straight along y = 4807820.
    # Medium route 8 (6.0 px = 20.8 m) stops 18 m south of 302 (clear of standard_slot=13.9 m,
    # but overlapping 302 since combined half-widths + spacing = 8.5 px = 29.5 m!).
    s302 = RouteStroke("302", LineString([(545000.0, 4807820.0), (545100.0, 4807820.0)]), "#006bb7", 9.0)
    s8 = RouteStroke("8", LineString([(545060.0, 4807802.0), (545100.0, 4807802.0)]), "#cc2222", 6.0)
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=px)
    _snap_station_dangling_tips([s302, s8], [st], {"Fairway Station": {"8"}}, cfg, max_snap_gap=80.0)
    vis8 = s8.geometry.difference(poly)
    # Must steer south so its pill-boundary entry clears the wide route's real half-width.
    entry_y = min(c[1] for c in vis8.coords)
    assert abs(4807820.0 - entry_y) > 0.5 * (9.0 + 6.0) * px


def _blocked_station_items(px, *, with_terminating_routes=True):
    """Through route "14" shifts from the top lane to the bottom one in the gap beside a pill.

    Mirrors Conestoga Station in the GRT street band, where 31, 29 and 7 end across that gap.
    """
    from ..scene import JunctionCurve, RouteStroke, StationMarker

    x0, y0 = 545000.0, 4807800.0

    def _ls(*pts):
        return LineString([(x0 + x, y0 + y) for x, y in pts])

    routes = ["14", "31", "29", "7"] if with_terminating_routes else ["14"]
    station = StationMarker(
        name="Conestoga Station",
        polygon=_ls((0.0, -26.0), (0.0, 26.0)).buffer(10.0),
        stop_ids=["s1"],
        station_routes=["14"],
        routes=["14"],
    )
    items = [
        RouteStroke("14", _ls((-80.0, -26.0), (5.0, -26.0)), "#000000", 2.5),
        RouteStroke("14", _ls((60.0, 20.0), (120.0, 20.0)), "#000000", 2.5),
        JunctionCurve("14", _ls((60.0, 20.0), (40.0, 18.0), (20.0, -20.0), (5.0, -26.0)), "#000000", 2.5),
    ]
    if with_terminating_routes:
        for route, y in (("31", 12.0), ("29", 4.0), ("7", -6.0)):
            items.append(RouteStroke(route, _ls((60.0, y), (120.0, y)), "#000000", 3.5))
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=px)
    return items, station, set(routes), cfg


def test_lane_shift_moves_inside_pill_when_it_blocks_routes_ending_there():
    from ..scene import _hide_blocking_lane_shifts, _snap_station_dangling_tips

    items, station, wanted, cfg = _blocked_station_items(px=1.7)
    connecting = {station.name: wanted}
    _hide_blocking_lane_shifts(items, [station], connecting, cfg, max_gap=66.0)
    _snap_station_dangling_tips(items, [station], connecting, cfg, max_snap_gap=66.0)

    entries = {}
    for item in items[2:]:
        visible = item.geometry.difference(station.polygon)
        assert visible.geom_type == "LineString"
        ys = [c[1] - 4807800.0 for c in visible.coords]
        # Every route runs straight in, keeping the lane it already had.
        assert max(ys) - min(ys) < 0.01
        entries[item.route] = ys[0]
    assert entries == pytest.approx({"14": 20.0, "31": 12.0, "29": 4.0, "7": -6.0})
    # The shift still joins both halves of the through route, well inside the pill.
    shift = items[2].geometry
    assert shift.distance(items[0].geometry) < 0.01
    assert shift.distance(items[1].geometry) < 0.01


def test_lane_shift_stays_visible_when_no_route_needs_the_space():
    from ..scene import _hide_blocking_lane_shifts

    items, station, wanted, cfg = _blocked_station_items(px=1.7, with_terminating_routes=False)
    before = items[2].geometry
    _hide_blocking_lane_shifts(items, [station], {station.name: wanted}, cfg, max_gap=66.0)
    assert items[2].geometry.equals(before)


def test_snap_shares_a_tight_gap_by_what_each_neighbour_needs():
    """A route squeezed between a wide and a narrow neighbour must not land on the narrow one."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    x0, y0 = 545000.0, 4807800.0
    station = StationMarker(
        name="Tight",
        polygon=LineString([(x0, y0 - 20.0), (x0, y0 + 20.0)]).buffer(10.0),
        stop_ids=["s1"],
        station_routes=["A"],
        routes=["wide", "narrow"],
    )

    def _converging(route, side, width):
        """Return a stroke that closes in on the pill's middle from *side* (1 or -1)."""
        ends = [(x0, y0 + side), (x0 + 80.0, y0 + 60.0 * side)]
        return RouteStroke(route, LineString(ends), "#000000", width)

    wide, narrow = _converging("wide", 1, 30.0), _converging("narrow", -1, 1.0)
    loose = RouteStroke("A", LineString([(x0 + 45.0, y0), (x0 + 75.0, y0)]), "#000000", 3.0)
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=1.0)
    _snap_station_dangling_tips([wide, narrow, loose], [station], {}, cfg, max_snap_gap=60.0)

    visible = loose.geometry.difference(station.polygon)
    share = {
        other.route: visible.distance(other.geometry.difference(station.polygon))
        / (0.5 * (3.0 + other.stroke_width) + 1.0)
        for other in (wide, narrow)
    }
    assert min(share.values()) >= 0.6, share


def test_snap_ignores_tangent_opposite_side_boundary_sliver():
    """A ~1e-9 m sliver on the pill's opposite tangent edge must not deflect a straight snap."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    px = 1.7336
    x0, y0 = 545000.0, 4807800.0
    cap_r = 10.0
    # Pill spans x = [-cap_r, +cap_r] along its flat faces at y = [-26, +26].
    poly = LineString([(x0, y0 - 26.0), (x0, y0 + 26.0)]).buffer(cap_r)
    st = StationMarker(
        name="Conestoga Station",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["202"],
        routes=["202"],
    )
    # Route 202 approaches from the west and stops 1e-9 m outside the east flat face (y0 + 12.6),
    # leaving a microscopic floating-point sliver inside `item.geometry.difference(poly)`.
    sliver_x = x0 + cap_r + 1e-9
    r202 = RouteStroke("202", LineString([(x0 - 80.0, y0 + 10.0), (sliver_x, y0 + 10.0)]), "#000", 6.0)
    # Route 29 is spaced 7.80 m south of Route 31 on the east approach.
    r29 = RouteStroke("29", LineString([(x0 + 60.0, y0 + 2.2), (x0 + 120.0, y0 + 2.2)]), "#000", 3.5)
    r31 = RouteStroke("31", LineString([(x0 + 60.0, y0 + 10.0), (x0 + 120.0, y0 + 10.0)]), "#000", 3.5)
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=px)
    _snap_station_dangling_tips(
        [r202, r29, r31],
        [st],
        {"Conestoga Station": {"29", "31"}},
        cfg,
        max_snap_gap=80.0,
    )
    vis31 = r31.geometry.difference(poly)
    assert vis31.geom_type == "LineString"
    ys = [c[1] - (y0 + 10.0) for c in vis31.coords]
    assert max(abs(y) for y in ys) < 1e-3


def test_snap_fallback_never_cuts_through_pill_to_far_side():
    """The 32-point boundary fallback must never land on a far-side point occluded by the pill."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    x0, y0 = 545000.0, 4807800.0
    poly = LineString([(x0, y0 - 20.0), (x0, y0 + 20.0)]).buffer(10.0)
    st = StationMarker(
        name="Blocked",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["A"],
        routes=["B"],
    )
    # Route B crowds the east approach, so the 32-point fallback search runs and, without the
    # chord check, prefers a landing point on the west side. Each tuple is (start x, y, width).
    blockers = [
        RouteStroke("B", LineString([(x0 + xa, y0 + y), (x0 + 100.0, y0 + y)]), "#000", width)
        for xa, y, width in ((20.0, 20.0, 12.0), (10.0, 26.0, 6.0), (10.0, -14.0, 30.0))
    ]
    loose = RouteStroke(
        "A", LineString([(x0 + 15.0, y0 + 15.0), (x0 + 65.0, y0 + 15.0)]), "#000", 3.5
    )
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=1.7)
    _snap_station_dangling_tips([*blockers, loose], [st], {}, cfg, max_snap_gap=80.0)

    # The snapped stroke must stay on the east (near) side rather than crossing the pill.
    assert min(x for x, _ in loose.geometry.coords) >= x0


def test_snap_parallel_dangling_tips_slide_together_without_crowding():
    """Parallel side-by-side dangling tips slide together when one is blocked."""
    from ..scene import RouteStroke, StationMarker, _snap_station_dangling_tips

    x0, y0 = 545000.0, 4807800.0
    # Wide horizontal pill with room on the left of the blocker for both routes.
    poly = LineString([(x0 - 80.0, y0), (x0 + 80.0, y0)]).buffer(10.0)
    st = StationMarker(
        name="Terminal",
        polygon=poly,
        stop_ids=["s1"],
        station_routes=["A", "B"],
        routes=["C"],
    )
    # Two parallel routes approaching from the south, 12 m apart.
    route_a = RouteStroke(
        "A", LineString([(x0 - 6.0, y0 - 100.0), (x0 - 6.0, y0 - 40.0)]), "#000", 3.0
    )
    route_b = RouteStroke(
        "B", LineString([(x0 + 6.0, y0 - 100.0), (x0 + 6.0, y0 - 40.0)]), "#000", 3.0
    )
    # Route C blocks route B's straight-ahead path into the pill.
    blocker = RouteStroke(
        "C", LineString([(x0 + 2.0, y0 - 20.0), (x0 + 60.0, y0 - 20.0)]), "#000", 2.0
    )
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=2.0)
    _snap_station_dangling_tips([route_a, route_b, blocker], [st], {}, cfg, max_snap_gap=80.0)

    assert route_a.geometry.intersects(poly)
    assert route_b.geometry.intersects(poly)
    end_a = route_a.geometry.coords[-1]
    end_b = route_b.geometry.coords[-1]
    # Both routes enter the pill side-by-side without crowding each other or crossing C.
    assert not route_b.geometry.difference(poly).crosses(blocker.geometry)
    assert end_a[0] < end_b[0]
    assert ((end_b[0] - end_a[0]) ** 2 + (end_b[1] - end_a[1]) ** 2) ** 0.5 >= 8.0


def test_connecting_stop_ids_for_matches_station_and_bus_stops():
    """connecting_stop_ids_for returns own, same-name, and connecting bus stops within radius."""
    x, y = 540000.0, 4810000.0
    st = StationRecord("Fairway Station", ["ion_nb", "ion_sb"], ["301"], x, y)
    catalog = StationCatalog(
        stations=(st,),
        _stops_by_key={"fairway station": ((x, y, ("301",)),)},
        _stop_ids_by_key={
            "fairway station": (
                ("ion_nb", x, y, ("301",)),
                ("bus_near", x + 200.0, y, ("201",)),
                ("bus_far", x + 300.0, y, ("201",)),
            )
        },
        _connecting_stop_ids_by_key={
            "fairway station": (("bus_corner", x + 150.0, y, ("202",), True),),
            "fairway": (("bus_prefix", x + 120.0, y, ("203",), True),),
        },
    )
    assert catalog.connecting_stop_ids_for(st, max_dist=250.0) == {
        "ion_nb",
        "ion_sb",
        "bus_near",
        "bus_corner",
        "bus_prefix",
    }
    filtered = catalog.filter_for_band({"201", "202"})
    assert filtered.connecting_stop_ids_for(st, max_dist=250.0) == {
        "ion_nb",
        "ion_sb",
        "bus_near",
        "bus_corner",
    }
