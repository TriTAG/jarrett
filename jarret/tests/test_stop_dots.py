"""Unit tests for Limited Stop Express Stop Dot generation and GeoJSON export."""

from __future__ import annotations

import pyproj
import pytest
from shapely.geometry import LineString, Point, Polygon

from jarret.scene import JunctionCurve, MapScene, RouteStroke, StationMarker
from jarret.stations import StationCatalog, StationRecord
from jarret.stop_dots import (
    STOP_DOT_MERGE_RADIUS_M,
    STOP_DOT_OPPOSITE_DIR_MERGE_RADIUS_M,
    STOP_DOT_SNAP_DIST_M,
    StopRecord,
    build_stop_dots,
    excluded_stop_ids_for_stations,
    format_merged_stop_name,
)

_UTM17 = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")


def _stroke(
    route: str,
    coords: list[tuple[float, float]],
    *,
    width: float = 6.0,
    color: str = "#c8102e",
    color_dark: str | None = None,
    service_level: str | None = "frequent",
    stopping_pattern: str | None = "limited-stop-express",
    agency: str | None = "GRT",
) -> RouteStroke:
    return RouteStroke(
        geometry=LineString(coords),
        route=route,
        stroke_width=width,
        stroke_color=color,
        stroke_color_dark=color_dark,
        stroke_opacity=1.0,
        service_level=service_level,
        stopping_pattern=stopping_pattern,
        agency=agency,
    )


def test_only_limited_stop_express_routes_get_dots():
    items = [
        _stroke("201", [(0.0, 0.0), (1000.0, 0.0)], stopping_pattern="limited-stop-express"),
        _stroke("7", [(0.0, 20.0), (1000.0, 20.0)], stopping_pattern="conventional"),
        _stroke("GO", [(0.0, 40.0), (1000.0, 40.0)], stopping_pattern="inter-city"),
    ]
    stops = [
        StopRecord("s201", "Main / King", 500.0, 5.0, ("201",)),
        StopRecord("s7", "Main / King", 500.0, 20.0, ("7",)),
        StopRecord("sgo", "Main / King", 500.0, 40.0, ("GO",)),
    ]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"201": "limited-stop-express", "7": "conventional", "GO": "inter-city"},
        band_name="street",
    )
    assert [d.route for d in dots] == ["201"]
    assert dots[0].stop_name == "Main / King"
    assert dots[0].band == "street"
    assert dots[0].point.x == pytest.approx(500.0)
    assert dots[0].point.y == pytest.approx(0.0)


def test_multiple_express_routes_get_own_dot_and_style():
    items = [
        _stroke("201", [(0.0, 0.0), (1000.0, 0.0)], width=6.0, color="#c8102e"),
        _stroke(
            "202",
            [(0.0, 30.0), (1000.0, 30.0)],
            width=2.5,
            color="#7a5195",
            service_level="peak-only",
        ),
        _stroke(
            "203",
            [(0.0, 60.0), (1000.0, 60.0)],
            width=1.5,
            color="#b3b7bc",
            color_dark="#454c57",
            service_level="infrequent",
        ),
    ]
    stops = [StopRecord("s1", "University / Weber", 400.0, 15.0, ("201", "202", "203"))]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {
            "201": "limited-stop-express",
            "202": "limited-stop-express",
            "203": "limited-stop-express",
        },
        band_name="street",
        pixel_size=1.7336,
    )
    by_route = {d.route: d for d in dots}
    assert set(by_route) == {"201", "202", "203"}

    assert by_route["201"].point.y == pytest.approx(0.0)
    assert by_route["201"].line_width == 6.0
    assert by_route["201"].stroke_color == "#c8102e"
    assert by_route["201"].stroke_color_dark is None

    assert by_route["202"].point.y == pytest.approx(30.0)
    assert by_route["202"].line_width == 2.5
    assert by_route["202"].stroke_color == "#7a5195"
    assert by_route["202"].service_level == "peak-only"

    # Faded infrequent line carries faded stroke in both light and dark themes.
    assert by_route["203"].point.y == pytest.approx(60.0)
    assert by_route["203"].line_width == 1.5
    assert by_route["203"].stroke_color == "#b3b7bc"
    assert by_route["203"].stroke_color_dark == "#454c57"


def test_snaps_to_junction_curve_and_respects_local_width():
    items = [
        _stroke("201", [(0.0, 0.0), (400.0, 0.0)], width=6.0, color="#c8102e"),
        JunctionCurve(
            geometry=LineString([(400.0, 0.0), (500.0, 50.0)]),
            route="201",
            stroke_width=3.5,
            stroke_color="#00857c",
            stroke_color_dark=None,
            stroke_opacity=1.0,
            angles="turn",
            service_level="all-day",
            stopping_pattern="limited-stop-express",
        ),
    ]
    stops = [StopRecord("s_j", "Corner Stop", 460.0, 20.0, ("201",))]
    dots = build_stop_dots(
        items, [], None, stops, {"201": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 1
    assert dots[0].line_width == 3.5
    assert dots[0].stroke_color == "#00857c"
    assert dots[0].point.distance(items[1].geometry) == pytest.approx(0.0, abs=1e-6)


def test_opposite_direction_merge_and_radius_cutoff():
    line = _stroke("201", [(0.0, 0.0), (2000.0, 0.0)])
    stops = [
        # Same normalized name within 250 m -> merged into one dot centered at x=500.
        StopRecord("s_nb", "King / Victoria - Northbound", 420.0, 10.0, ("201",)),
        StopRecord("s_sb", "King / Victoria - Southbound", 580.0, -10.0, ("201",)),
        # One-way stop -> still gets a dot.
        StopRecord("s_ow", "One Way Stop - Eastbound", 900.0, 5.0, ("201",)),
        # Same normalized name > 250 m apart -> stay separate.
        StopRecord("s_f1", "Long Street - Northbound", 1200.0, 0.0, ("201",)),
        StopRecord(
            "s_f2",
            "Long Street - Southbound",
            1200.0 + STOP_DOT_MERGE_RADIUS_M + 10.0,
            0.0,
            ("201",),
        ),
    ]
    dots = build_stop_dots(
        [line], [], None, stops, {"201": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 4
    by_name: dict[str, list[float]] = {}
    for d in dots:
        by_name.setdefault(d.stop_name, []).append(d.point.x)
    assert by_name["King / Victoria"] == [pytest.approx(500.0)]
    assert by_name["One Way Stop"] == [pytest.approx(900.0)]
    assert sorted(by_name["Long Street"]) == [
        pytest.approx(1200.0),
        pytest.approx(1200.0 + STOP_DOT_MERGE_RADIUS_M + 10.0),
    ]


def test_drawn_station_excludes_stops_even_outside_polygon_and_thinned_station_shows_dots():
    line = _stroke("201", [(0.0, 0.0), (1500.0, 0.0)])
    drawn_st = StationRecord("Fairway Station", ["ion_fairway"], ["301"], 200.0, 0.0)
    thinned_st = StationRecord("Mill Station", ["ion_mill"], ["301"], 1000.0, 0.0)
    # Only drawn_st survives Station Thinning in this band's catalog/markers.
    catalog = StationCatalog(
        stations=(drawn_st,),
        _stops_by_key={"fairway station": ((200.0, 0.0, ("301",)),)},
        _stop_ids_by_key={
            "fairway station": (
                ("ion_fairway", 200.0, 0.0, ("301",)),
                # 210 m from station center, far outside the tiny 10 m polygon!
                ("bus_fairway_far", 410.0, 0.0, ("201",)),
            )
        },
        _connecting_stop_ids_by_key={
            "fairway station": (("bus_fairway_conn", 380.0, 0.0, ("201",), True),)
        },
    )
    drawn_marker = StationMarker(
        name="Fairway Station",
        polygon=Polygon([(190, -10), (210, -10), (210, 10), (190, 10)]),
        stop_ids=["ion_fairway"],
        station_routes=["301"],
        routes=["301"],
    )
    stops = [
        StopRecord("ion_fairway", "Fairway Station", 200.0, 0.0, ("201",)),
        StopRecord("bus_fairway_far", "Fairway Station - Eastbound", 410.0, 0.0, ("201",)),
        StopRecord("bus_fairway_conn", "Fairway Station (Bus)", 380.0, 0.0, ("201",)),
        # Thinned station stop: NOT in drawn_stations -> DOES get a dot!
        StopRecord("bus_mill", "Mill Station", thinned_st.x, thinned_st.y, ("201",)),
    ]
    assert excluded_stop_ids_for_stations([drawn_marker], catalog) == {
        "ion_fairway",
        "bus_fairway_far",
        "bus_fairway_conn",
    }
    dots = build_stop_dots(
        [line],
        [drawn_marker],
        catalog,
        stops,
        {"201": "limited-stop-express"},
        band_name="street",
    )
    assert [d.stop_name for d in dots] == ["Mill Station"]
    assert dots[0].point.x == pytest.approx(1000.0)


def test_map_scene_geojson_serializes_stop_dots():
    x, y = _UTM17(-80.5, 43.45)
    scene = MapScene(
        strokes=[],
        junctions=[],
        stations=[],
        utm=_UTM17,
        band_name="street",
        reference_zoom=15.0,
        pixel_size=1.73,
    )
    from jarret.stop_dots import StopDot

    scene.stop_dots = [
        StopDot(
            point=Point(x, y),
            route="201",
            stop_name="King / University",
            line_width=6.0,
            stroke_color="#c8102e",
            band="street",
            service_level="frequent",
            stopping_pattern="limited-stop-express",
            agency="GRT",
            routes=("201", "202"),
        ),
        StopDot(
            point=Point(x + 50.0, y),
            route="203",
            stop_name="Weber / Northfield",
            line_width=1.5,
            stroke_color="#b3b7bc",
            stroke_color_dark="#454c57",
            band="street",
            service_level="infrequent",
            stopping_pattern="limited-stop-express",
            agency="GRT",
            routes=("203", "206"),
            pill_line=LineString([(x + 50.0, y - 4.0), (x + 50.0, y + 4.0)]),
        ),
    ]
    fc = scene.to_geojson()
    assert len(fc["features"]) == 2
    f1, f2 = fc["features"]
    assert f1["geometry"]["type"] == "Point"
    assert f1["properties"] == {
        "kind": "stop_dot",
        "band": "street",
        "route": "201",
        "routes_pipe": "|201|202|",
        "routes_json": '["201","202"]',
        "stop_name": "King / University",
        "line_width": 6.0,
        "stroke": "#c8102e",
        "service_level": "frequent",
        "stopping_pattern": "limited-stop-express",
        "agency": "GRT",
    }
    assert "stroke_dark" not in f1["properties"]
    assert f2["geometry"]["type"] == "LineString"
    assert len(f2["geometry"]["coordinates"]) == 2
    assert f2["properties"]["routes_pipe"] == "|203|206|"
    assert f2["properties"]["routes_json"] == '["203","206"]'
    assert f2["properties"]["stroke_dark"] == "#454c57"
    assert f2["properties"]["line_width"] == 1.5


def test_parallel_split_street_stops_keep_separate_dots():
    """Same-name stops on two parallel lines 150 m apart (Split Street) get one dot each."""
    lines = [
        _stroke("201", [(0.0, 0.0), (1000.0, 0.0)]),
        _stroke("201", [(0.0, 150.0), (1000.0, 150.0)]),
    ]
    stops = [
        StopRecord("s_eb", "King / Main - Eastbound", 500.0, 0.0, ("201",)),
        StopRecord("s_wb", "King / Main - Westbound", 500.0, 150.0, ("201",)),
    ]
    dots = build_stop_dots(
        lines, [], None, stops, {"201": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 2
    assert sorted(d.point.y for d in dots) == [pytest.approx(0.0), pytest.approx(150.0)]
    assert all(d.point.x == pytest.approx(500.0) for d in dots)


def test_connected_split_street_stops_do_not_merge_across_cross_street():
    """Parallel lines 100 m apart joined by a short cross-street still keep one dot per line."""
    lines = [
        _stroke("201", [(0.0, 0.0), (540.0, 0.0)]),
        _stroke("201", [(540.0, 0.0), (540.0, 100.0)]),
        _stroke("201", [(0.0, 100.0), (540.0, 100.0)]),
    ]
    stops = [
        StopRecord("s_eb", "King / Main - Eastbound", 500.0, 0.0, ("201",)),
        StopRecord("s_wb", "King / Main - Westbound", 500.0, 100.0, ("201",)),
    ]
    dots = build_stop_dots(
        lines, [], None, stops, {"201": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 2
    assert sorted(d.point.y for d in dots) == [pytest.approx(0.0), pytest.approx(100.0)]


def test_same_line_stops_across_adjacent_segments_merge_into_one_dot():
    """Opposite-direction stops on two touching segments of one continuous street share a dot."""
    lines = [
        _stroke("201", [(0.0, 0.0), (500.0, 0.0)]),
        _stroke("201", [(500.0, 0.0), (1000.0, 0.0)]),
    ]
    stops = [
        StopRecord("s_eb", "King / Main - Eastbound", 440.0, 5.0, ("201",)),
        StopRecord("s_wb", "King / Main - Westbound", 560.0, -5.0, ("201",)),
    ]
    dots = build_stop_dots(
        lines, [], None, stops, {"201": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 1
    assert dots[0].point.x == pytest.approx(500.0)
    assert dots[0].point.y == pytest.approx(0.0)


def test_default_snap_dist_keeps_186m_stop_and_drops_300m_stop():
    """Default 250 m cap keeps campus spur stops (186 m) and drops distant un-drawn stops (300 m)."""
    line = _stroke("203", [(0.0, 0.0), (500.0, 0.0)])
    stops = [
        StopRecord("s_near", "Cambridge Campus", 250.0, 186.0, ("203",)),
        StopRecord("s_far", "Far Undrawn Stop", 250.0, 300.0, ("203",)),
    ]
    assert STOP_DOT_SNAP_DIST_M == 250.0
    dots = build_stop_dots(
        [line], [], None, stops, {"203": "limited-stop-express"}, band_name="street"
    )
    assert [d.stop_name for d in dots] == ["Cambridge Campus"]
    assert dots[0].point.x == pytest.approx(250.0)
    assert dots[0].point.y == pytest.approx(0.0)


def test_format_merged_stop_name_variants():
    # Shared first street
    assert (
        format_merged_stop_name([(0, "Wellington / Main"), (1, "Wellington / Dickson")])
        == "Wellington / Main - Dickson"
    )
    # Shared second/swapped street
    assert (
        format_merged_stop_name([(0, "Woodside / Cedar"), (1, "Cedar / Southgate")])
        == "Cedar / Woodside - Southgate"
    )
    # Reversed A / B and B / A
    assert (
        format_merged_stop_name([(0, "King / Columbia"), (1, "Columbia / King")])
        == "King / Columbia"
    )
    # Trailing parenthetical collapses to base name
    assert (
        format_merged_stop_name(
            [(0, "Maple Grove / Fountain (East Side)"), (1, "Maple Grove / Fountain")]
        )
        == "Maple Grove / Fountain"
    )
    # Unrelated fallback
    assert (
        format_merged_stop_name([(0, "Alpha Station"), (1, "Beta Plaza")])
        == "Alpha Station - Beta Plaza"
    )


def test_opposite_dir_different_names_merge_within_150m():
    line = _stroke("206", [(0.0, 0.0), (1000.0, 0.0)])
    stops = [
        StopRecord(
            "1605",
            "Wellington / Main",
            200.0,
            5.0,
            ("206",),
            {"206": frozenset({0})},
        ),
        StopRecord(
            "3536",
            "Wellington / Dickson",
            277.0,
            -5.0,
            ("206",),
            {"206": frozenset({1})},
        ),
        # Same direction within 150 m -> must NOT merge
        StopRecord(
            "s_same_1",
            "Queen / First",
            500.0,
            5.0,
            ("206",),
            {"206": frozenset({0})},
        ),
        StopRecord(
            "s_same_2",
            "Queen / Second",
            600.0,
            5.0,
            ("206",),
            {"206": frozenset({0})},
        ),
        # Opposite direction > 150 m apart -> must NOT merge
        StopRecord(
            "s_far_1",
            "Courtland / Borden",
            750.0,
            5.0,
            ("206",),
            {"206": frozenset({0})},
        ),
        StopRecord(
            "s_far_2",
            "Ottawa / Courtland",
            750.0 + STOP_DOT_OPPOSITE_DIR_MERGE_RADIUS_M + 9.0,
            -5.0,
            ("206",),
            {"206": frozenset({1})},
        ),
    ]
    assert STOP_DOT_OPPOSITE_DIR_MERGE_RADIUS_M == 150.0
    dots = build_stop_dots(
        [line], [], None, stops, {"206": "limited-stop-express"}, band_name="street"
    )
    by_name = {d.stop_name: d for d in dots}
    assert set(by_name) == {
        "Wellington / Main - Dickson",
        "Queen / First",
        "Queen / Second",
        "Courtland / Borden",
        "Ottawa / Courtland",
    }
    assert by_name["Wellington / Main - Dickson"].point.x == pytest.approx(238.5)
    assert by_name["Wellington / Main - Dickson"].point.y == pytest.approx(0.0)


def test_same_name_priority_prevents_cross_pairing_adjacent_stops():
    """Two nearby bidirectional stops pair by name first and never steal each other's opposite."""
    line = _stroke("202", [(0.0, 0.0), (1000.0, 0.0)])
    stops = [
        StopRecord("2785", "University Ave. / King", 200.0, 5.0, ("202",), {"202": frozenset({0})}),
        StopRecord("1166", "University Ave. / King", 230.0, -5.0, ("202",), {"202": frozenset({1})}),
        StopRecord(
            "3620",
            "University Ave. / WLU",
            360.0,
            5.0,
            ("202",),
            {"202": frozenset({0})},
        ),
        StopRecord(
            "3619",
            "University Ave. / WLU",
            390.0,
            -5.0,
            ("202",),
            {"202": frozenset({1})},
        ),
    ]
    dots = build_stop_dots(
        [line], [], None, stops, {"202": "limited-stop-express"}, band_name="street"
    )
    by_name = {d.stop_name: d for d in dots}
    assert set(by_name) == {"University Ave. / King", "University Ave. / WLU"}
    assert by_name["University Ave. / King"].point.x == pytest.approx(215.0)
    assert by_name["University Ave. / WLU"].point.x == pytest.approx(375.0)


def test_staggered_opposite_dir_cluster_pairs_only_mnn_without_chaining():
    """Mirror GRT 203 Franklin/Adam/Tannery/Shamrock: only mutual nearest neighbors merge."""
    line = _stroke("203", [(0.0, 0.0), (1000.0, 0.0)])
    stops = [
        # d=0: 1299 at 300, 1281 at 492
        StopRecord("1299", "Tannery / Queen", 300.0, 5.0, ("203",), {"203": frozenset({0})}),
        StopRecord("1281", "Franklin / Adam", 492.0, 5.0, ("203",), {"203": frozenset({0})}),
        # d=1: 1309 at 410 (82 m from 1281, 110 m from 1299), 1310 at 590 (98 m from 1281)
        StopRecord("1309", "Adam / Tannery", 410.0, -5.0, ("203",), {"203": frozenset({1})}),
        StopRecord("1310", "Franklin / Shamrock", 590.0, -5.0, ("203",), {"203": frozenset({1})}),
    ]
    dots = build_stop_dots(
        [line], [], None, stops, {"203": "limited-stop-express"}, band_name="street"
    )
    by_name = {d.stop_name: d for d in dots}
    assert set(by_name) == {
        "Adam / Franklin - Tannery",
        "Tannery / Queen",
        "Franklin / Shamrock",
    }
    assert by_name["Adam / Franklin - Tannery"].point.x == pytest.approx(451.0)


def test_opposite_dir_different_names_on_split_street_stay_separate():
    lines = [
        _stroke("206", [(0.0, 0.0), (1000.0, 0.0)]),
        _stroke("206", [(0.0, 100.0), (1000.0, 100.0)]),
    ]
    stops = [
        StopRecord("2134", "Woodside / Victoria", 500.0, 0.0, ("206",), {"206": frozenset({0})}),
        StopRecord(
            "2249",
            "Cedar / Westgate Centre",
            500.0,
            100.0,
            ("206",),
            {"206": frozenset({1})},
        ),
    ]
    dots = build_stop_dots(
        lines, [], None, stops, {"206": "limited-stop-express"}, band_name="street"
    )
    assert len(dots) == 2
    assert sorted(d.point.y for d in dots) == [pytest.approx(0.0), pytest.approx(100.0)]


def test_cross_route_crossing_reversed_names_snap_to_intersection():
    """Intersecting routes with reversed A / B vs B / A names merge at the exact crossing."""
    items = [
        _stroke("201", [(500.0, 0.0), (500.0, 1000.0)], width=6.0, color="#c8102e"),
        _stroke("202", [(0.0, 500.0), (1000.0, 500.0)], width=6.0, color="#c8102e"),
    ]
    stops = [
        StopRecord("1972", "Fischer-Hallman / Erb", 495.0, 520.0, ("201",)),
        StopRecord("1994", "Erb / Fischer-Hallman", 525.0, 495.0, ("202",)),
    ]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"201": "limited-stop-express", "202": "limited-stop-express"},
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 1
    assert dots[0].pill_line is None
    assert dots[0].routes == ("201", "202")
    assert dots[0].stop_name == "Fischer-Hallman / Erb"
    assert dots[0].point.x == pytest.approx(500.0)
    assert dots[0].point.y == pytest.approx(500.0)


def test_cross_route_handoff_shared_stop_snaps_to_shared_endpoint():
    """Head-to-head handoff routes sharing stop_ids merge into one dot at the shared endpoint."""
    items = [
        _stroke("204", [(0.0, 0.0), (500.0, 0.0)], width=6.0, color="#c8102e"),
        _stroke("205", [(500.0, 0.0), (1000.0, 0.0)], width=6.0, color="#c8102e"),
    ]
    stops = [
        StopRecord("1057", "Ottawa / Lackner", 485.0, 5.0, ("204", "205")),
        StopRecord("1277", "Ottawa / Lackner", 520.0, -5.0, ("204", "205")),
    ]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"204": "limited-stop-express", "205": "limited-stop-express"},
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 1
    assert dots[0].pill_line is None
    assert dots[0].routes == ("204", "205")
    assert dots[0].stop_name == "Ottawa / Lackner"
    assert dots[0].point.x == pytest.approx(500.0)
    assert dots[0].point.y == pytest.approx(0.0)


def test_adjacent_parallel_shared_stop_becomes_mini_pill():
    """Adjacent parallel express routes with zero intervening routes emit a transverse mini-pill."""
    items = [
        _stroke("203", [(0.0, 0.0), (1000.0, 0.0)], width=3.5, color="#00857c"),
        _stroke("206", [(0.0, 7.8), (1000.0, 7.8)], width=3.5, color="#00857c"),
    ]
    stops = [
        StopRecord("1573", "Gateway Park / Sportsworld", 500.0, 3.9, ("203", "206")),
    ]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"203": "limited-stop-express", "206": "limited-stop-express"},
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 1
    dot = dots[0]
    assert dot.routes == ("203", "206")
    assert dot.pill_line is not None
    assert dot.pill_line.length == pytest.approx(7.8)
    ys = sorted(c[1] for c in dot.pill_line.coords)
    assert ys == [pytest.approx(0.0), pytest.approx(7.8)]
    assert all(c[0] == pytest.approx(500.0) for c in dot.pill_line.coords)


def test_parallel_shared_stop_with_intervening_route_stays_separate():
    """Even within adjacent slot distance, an intervening conventional route blocks mini-pill merge."""
    items = [
        _stroke("201", [(0.0, 0.0), (1000.0, 0.0)], width=3.5, color="#c8102e"),
        _stroke(
            "16",
            [(0.0, 4.0), (1000.0, 4.0)],
            width=3.5,
            color="#00857c",
            stopping_pattern="conventional",
        ),
        _stroke("203", [(0.0, 8.0), (1000.0, 8.0)], width=3.5, color="#00857c"),
    ]
    stops = [
        StopRecord("1728", "Conestoga College Blvd. / Homer Watson", 500.0, 4.0, ("201", "203")),
    ]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {
            "201": "limited-stop-express",
            "16": "conventional",
            "203": "limited-stop-express",
        },
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 2
    assert {d.route for d in dots} == {"201", "203"}
    assert all(d.pill_line is None for d in dots)


@pytest.mark.parametrize("gap", [8.0, 20.0])
def test_parallel_stop_with_intervening_route_stays_separate_despite_later_crossing(gap):
    """Lines swapping sides further on must not merge a pair that has a route between it."""
    items = [
        _stroke("a", [(0.0, 0.0), (100.0, 0.0), (120.0, gap), (300.0, gap)], width=3.5),
        _stroke(
            "x",
            [(0.0, gap / 2), (90.0, gap / 2)],
            width=3.5,
            stopping_pattern="conventional",
        ),
        _stroke("b", [(0.0, gap), (100.0, gap), (120.0, 0.0), (300.0, 0.0)], width=3.5),
    ]
    stops = [StopRecord("s", "King / Main", 30.0, gap / 2, ("a", "b"))]
    patterns = {"a": "limited-stop-express", "b": "limited-stop-express", "x": "conventional"}
    dots = build_stop_dots(items, [], None, stops, patterns, pixel_size=1.7336)
    assert sorted(d.routes for d in dots) == [("a",), ("b",)]


def test_routes_crossing_in_different_places_keep_every_dot_on_its_routes():
    """A route that misses the chosen crossing gets its own dot instead of being listed there."""
    items = [
        _stroke("a", [(-200.0, 0.0), (200.0, 0.0)]),
        _stroke("b", [(0.0, -200.0), (0.0, 200.0)]),
        _stroke("c", [(-200.0, -160.0), (200.0, 240.0)]),
    ]
    stops = [StopRecord("s", "King / Main", 0.0, 10.0, ("a", "b", "c"))]
    patterns = dict.fromkeys("abc", "limited-stop-express")
    dots = build_stop_dots(items, [], None, stops, patterns)
    assert sorted(r for d in dots for r in d.routes) == ["a", "b", "c"]
    geometry = {item.route: item.geometry for item in items}
    for dot in dots:
        assert all(geometry[r].distance(dot.point) <= 1.0 for r in dot.routes)


def test_three_adjacent_express_routes_share_one_mini_pill():
    """The middle route is not an obstacle to the outer two when it shares the stop."""
    items = [
        _stroke(route, [(0.0, y), (1000.0, y)], width=3.5)
        for route, y in (("a", 0.0), ("b", 7.8), ("c", 15.6))
    ]
    stops = [StopRecord("s", "King / Main", 500.0, 7.8, ("a", "b", "c"))]
    patterns = dict.fromkeys("abc", "limited-stop-express")
    dots = build_stop_dots(items, [], None, stops, patterns, pixel_size=1.7336)
    assert [d.routes for d in dots] == [("a", "b", "c")]
    assert dots[0].pill_line is not None


def test_coincident_parallel_shared_stop_collapses_to_point():
    """Two routes sharing the exact same drawn centerline emit a Point dot instead of a zero-length pill."""
    items = [
        _stroke("203", [(0.0, 0.0), (1000.0, 0.0)], width=3.5, color="#00857c"),
        _stroke("206", [(0.0, 0.0), (1000.0, 0.0)], width=3.5, color="#00857c"),
    ]
    stops = [StopRecord("1573", "Gateway Park / Sportsworld", 500.0, 0.0, ("203", "206"))]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"203": "limited-stop-express", "206": "limited-stop-express"},
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 1
    assert dots[0].pill_line is None
    assert dots[0].routes == ("203", "206")


def test_adjacent_parallel_stop_near_junction_stays_mini_pill():
    """A parallel stop 50 m from a lane-swap junction stays a mini-pill instead of snapping to the corner."""
    items = [
        _stroke("203", [(0.0, 0.0), (1000.0, 0.0)], width=3.5, color="#00857c"),
        _stroke("206", [(0.0, 7.8), (1000.0, 7.8)], width=3.5, color="#00857c"),
        # Lane-swap / crossing junction 50 m away at x=450.
        JunctionCurve(
            geometry=LineString([(450.0, 0.0), (450.0, 100.0)]),
            route="203",
            stroke_width=3.5,
            stroke_color="#00857c",
            stroke_color_dark=None,
            stroke_opacity=1.0,
            angles="turn",
            service_level="all-day",
            stopping_pattern="limited-stop-express",
        ),
        JunctionCurve(
            geometry=LineString([(442.0, 7.8), (458.0, 7.8)]),
            route="206",
            stroke_width=3.5,
            stroke_color="#00857c",
            stroke_color_dark=None,
            stroke_opacity=1.0,
            angles="turn",
            service_level="all-day",
            stopping_pattern="limited-stop-express",
        ),
    ]
    stops = [StopRecord("4223", "King / Limerick", 500.0, 3.9, ("203", "206"))]
    dots = build_stop_dots(
        items,
        [],
        None,
        stops,
        {"203": "limited-stop-express", "206": "limited-stop-express"},
        band_name="street",
        pixel_size=1.7336,
    )
    assert len(dots) == 1
    dot = dots[0]
    assert dot.routes == ("203", "206")
    assert dot.pill_line is not None
    assert dot.point.x == pytest.approx(500.0)
    assert sorted(c[1] for c in dot.pill_line.coords) == [pytest.approx(0.0), pytest.approx(7.8)]

