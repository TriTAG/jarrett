"""Unit tests for configurable station rendering in SimpleMap and CLI."""

from __future__ import annotations

import json

import gtfs_kit as gk
import networkx as nx
import pandas as pd
import pyproj
from shapely.geometry import LineString, Polygon

from ..graph import TransitGraph
from ..gtfs import get_parent_stations
from ..jarrett import parse_args
from ..transitmap import SimpleMap, _group_station_stops, _normalize_station_name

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


def test_normalize_and_group_station_stops():
    assert _normalize_station_name("Allen Station - Northbound") == "Allen Station"
    assert _normalize_station_name("Allen Station - Southbound") == "Allen Station"
    assert _normalize_station_name("Fairway Station") == "Fairway Station"

    lat1, lon1 = _to_wgs84(540000.0, 4810000.0)
    lat2, lon2 = _to_wgs84(540010.0, 4810005.0)
    lat3, lon3 = _to_wgs84(541000.0, 4810000.0)
    raw = [
        {"stop_id": "6007", "stop_name": "Allen Station - Southbound", "stop_lat": lat1, "stop_lon": lon1, "parent_station": None, "routes": ["301"]},
        {"stop_id": "6117", "stop_name": "Allen Station - Northbound", "stop_lat": lat2, "stop_lon": lon2, "parent_station": None, "routes": ["301"]},
        {"stop_id": "9999", "stop_name": "Allen Station - Northbound", "stop_lat": lat3, "stop_lon": lon3, "parent_station": None, "routes": ["301"]},
    ]
    grouped = _group_station_stops(raw, _UTM17, max_cluster_dist=250.0)
    assert len(grouped) == 2
    assert grouped[0]["stop_ids"] == ["6007", "6117"]
    assert grouped[1]["stop_ids"] == ["9999"]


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
    m_off = SimpleMap(tg)
    out_off = tmp_path / "off.geojson"
    m_off.renderAsJson(str(out_off))
    data_off = json.loads(out_off.read_text(encoding="utf-8"))
    assert [f for f in data_off["features"] if f["properties"].get("station")] == []

    # Enabled for route 301
    m_on = SimpleMap(tg, stationRoutes=["301"])
    out_on = tmp_path / "on.geojson"
    m_on.renderAsJson(str(out_on))
    data_on = json.loads(out_on.read_text(encoding="utf-8"))
    stations = [f for f in data_on["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert st["geometry"]["type"] == "Polygon"
    assert st["properties"]["name"] == "Central Station"
    assert st["properties"]["station_routes"] == ["301"]
    assert st["properties"]["routes"] == ["22", "301", "7"]
    assert "99" not in st["properties"]["routes"]
    assert st["properties"]["fill"] == "#ffffff"

    # Pill should be elongated perpendicular (y-span > x-span) across the east-west lines
    ring_utm = [_UTM17(lon, lat) for lon, lat in st["geometry"]["coordinates"][0]]
    poly = Polygon(ring_utm)
    assert poly.is_valid
    minx, miny, maxx, maxy = poly.bounds
    assert (maxy - miny) > (maxx - minx)


def test_single_route_station_renders_circular_marker(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"])
    out = tmp_path / "single.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]]
    minx, miny, maxx, maxy = Polygon(ring_utm).bounds
    # Single-line station should be circular (x-span ~= y-span)
    assert abs((maxx - minx) - (maxy - miny)) < 1.0


def test_dead_end_terminal_station_snaps_to_stub_tip(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["302"])
    out = tmp_path / "terminal.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]]
    cx, _ = Polygon(ring_utm).centroid.coords[0]
    # Pill centroid x should sit at the dead-end tip x = 540070.0, not at x = 540005.0
    assert abs(cx - 540070.0) < 2.0


def test_head_to_head_terminal_hub_bridges_both_opposing_bundles(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301", "302"])
    out = tmp_path / "hub.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert set(st["properties"]["routes"]) == {"1", "14", "301", "302", "6", "7", "8"}
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in st["geometry"]["coordinates"][0]]
    cx, _ = Polygon(ring_utm).centroid.coords[0]
    # Pill centroid x should sit at the central hub M (x = 540060.0), not at x = 540010.0
    assert abs(cx - 540060.0) < 2.0


def test_single_route_spur_promotes_to_adjacent_corridor_at_corner(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"])
    out = tmp_path / "wps.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert set(st["properties"]["routes"]) == {"16", "301", "7"}
    # Pill should be elongated E-W (perpendicular to N-S King St)
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in st["geometry"]["coordinates"][0]]
    minx, miny, maxx, maxy = Polygon(ring_utm).bounds
    assert (maxx - minx) > (maxy - miny)


def test_circular_station_encompasses_four_way_intersection(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"], circularStations=["Central Station"])
    out = tmp_path / "central.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert set(st["properties"]["routes"]) == {"20", "301", "34", "7"}
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in st["geometry"]["coordinates"][0]]
    poly = Polygon(ring_utm)
    minx, miny, maxx, maxy = poly.bounds
    # Must be circular (equal width and height) and centered near the intersection
    assert abs((maxx - minx) - (maxy - miny)) < 1.0
    cx, cy = poly.centroid.coords[0]
    assert abs(cx - 540000.0) < 5.0
    assert abs(cy - 4810000.0) < 5.0


def test_same_name_gtfs_bus_stops_bridge_separated_bus_corridor(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"])
    out = tmp_path / "rt.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert set(st["properties"]["routes"]) == {"301", "9", "91"}
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in st["geometry"]["coordinates"][0]]
    minx, miny, maxx, maxy = Polygon(ring_utm).bounds
    assert (maxx - minx) > (maxy - miny)


def test_along_route_station_crosses_perpendicular_buses_and_adjusts_terminals(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"], alongRouteStations=["University Of Waterloo Station"])
    out = tmp_path / "uw.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))

    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    st = stations[0]
    assert set(st["properties"]["routes"]) == {"201", "30", "301", "9"}
    ring_utm = [_UTM17(lon_c, lat_c) for lon_c, lat_c in st["geometry"]["coordinates"][0]]
    poly = Polygon(ring_utm)
    minx, miny, maxx, maxy = poly.bounds
    # Pill runs N-S along 301 across all 3 perpendicular bus corridors
    assert (maxy - miny) > (maxx - minx)

    # Route 9 should have been extended westward into the pill
    r9_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "9"
    ]
    assert any(ls.intersects(poly) for ls in r9_lines)

    # Route 30's east dead-end overshoot (reaching x = 540110) should be trimmed back
    r30_max_x = max(
        _UTM17(lon_c, lat_c)[0]
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "30"
        for lon_c, lat_c in f["geometry"]["coordinates"]
    )
    assert r30_max_x < 540025.0


def test_dangling_route_overshoot_past_station_is_clipped_into_pill(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"])
    out = tmp_path / "blockline.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))

    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    poly = Polygon([_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]])
    r26_max_y = max(
        _UTM17(lon_c, lat_c)[1]
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "26"
        for lon_c, lat_c in f["geometry"]["coordinates"]
    )
    # Route 26's north overshoot to y = 4810050 should be clipped cleanly back into the pill (~4810000)
    assert r26_max_y <= poly.bounds[3] + 1.0


def test_extra_parent_station_renders_pill_and_ignores_distant_child(tmp_path):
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
    m = SimpleMap(tg, extraStations=["The Boardwalk Station"])
    out = tmp_path / "extra.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    assert stations[0]["properties"]["name"] == "The Boardwalk Station"
    assert stations[0]["properties"]["routes"] == ["20", "202"]

    # Deduplication when also covered by stationRoutes
    m_dup = SimpleMap(tg, stationRoutes=["20"], extraStations=["The Boardwalk Station"])
    out_dup = tmp_path / "extra_dup.geojson"
    m_dup.renderAsJson(str(out_dup))
    data_dup = json.loads(out_dup.read_text(encoding="utf-8"))
    stations_dup = [f for f in data_dup["features"] if f["properties"].get("station")]
    assert len(stations_dup) == 1


def test_terminal_arrival_edge_preserved_so_terminating_route_reaches_pill(tmp_path):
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
    m = SimpleMap(tg, extraStations=["Sunrise Centre"])
    out = tmp_path / "sunrise.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))

    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    poly = Polygon([_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]])
    r33_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "33"
    ]
    assert r33_lines
    assert min(ls.distance(poly) for ls in r33_lines) == 0.0


def test_clip_station_overshoots_shifts_nearby_interline_into_pill(tmp_path):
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
    m = SimpleMap(tg, stationRoutes=["301"])
    out = tmp_path / "frederick.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))

    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    assert "4" in stations[0]["properties"]["routes"]
    poly = Polygon([_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]])
    r4_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "4"
    ]
    r3_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "3"
    ]
    assert r4_lines and r3_lines
    assert min(ls.distance(poly) for ls in r4_lines) == 0.0
    assert min(ls.distance(poly) for ls in r3_lines) == 0.0


def test_circular_station_shifts_nearby_interline_handoff_into_hub(tmp_path):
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
    m = SimpleMap(tg, extraStations=["King/University"], circularStations=["King/University"])
    out = tmp_path / "ku.geojson"
    m.renderAsJson(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))

    stations = [f for f in data["features"] if f["properties"].get("station")]
    assert len(stations) == 1
    poly = Polygon([_UTM17(lon_c, lat_c) for lon_c, lat_c in stations[0]["geometry"]["coordinates"][0]])
    r12_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "12"
    ]
    r8_lines = [
        LineString([_UTM17(lon_c, lat_c) for lon_c, lat_c in f["geometry"]["coordinates"]])
        for f in data["features"]
        if f["geometry"]["type"] == "LineString" and f["properties"].get("route") == "8"
    ]
    assert r12_lines and r8_lines
    assert min(ls.distance(poly) for ls in r12_lines) == 0.0
    assert min(ls.distance(poly) for ls in r8_lines) == 0.0


def test_parse_args_station_routes_default_and_override():
    args_default = parse_args([])
    assert args_default.station_routes == ["301", "302"]
    assert args_default.extra_stations == [
        "The Boardwalk Station",
        "Conestoga College Doon",
        "Sunrise Centre",
        "Stanley Park",
        "King/University",
    ]
    assert args_default.circular_stations == ["Central Station", "King/University"]
    assert args_default.along_route_stations == ["University Of Waterloo Station"]

    args_custom = parse_args([
        "--station-routes", "7", "201",
        "--extra-stations", "place_TBW",
        "--circular-stations", "Fairway Station",
    ])
    assert args_custom.station_routes == ["7", "201"]
    assert args_custom.extra_stations == ["place_TBW"]
    assert args_custom.circular_stations == ["Fairway Station"]

    args_empty = parse_args(["--station-routes", "--extra-stations", "--circular-stations"])
    assert args_empty.station_routes == []
    assert args_empty.extra_stations == []
    assert args_empty.circular_stations == []
