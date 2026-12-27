"""Unit tests for station label formatting and placement beside Station Markers."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from ..config import StationLabelStyle
from ..labels import (
    LABEL_GAP_PX,
    StationLabel,
    build_station_labels,
    format_station_label,
)
from ..scene import StationMarker


def _pill_poly(cx: float = 540000.0, cy: float = 4810000.0, hw: float = 10.0, hh: float = 30.0) -> Polygon:
    return Polygon(
        [
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh),
            (cx - hw, cy + hh),
            (cx - hw, cy - hh),
        ]
    )


def test_format_station_label_defaults_verbatim_and_applies_overrides_first():
    assert format_station_label("Central Station") == "Central Station"
    assert (
        format_station_label(
            "Central Station",
            strip_patterns=(r"\bStation\b",),
            name_overrides={"Central Station": "Central Hub"},
        )
        == "Central Hub"
    )
    assert (
        format_station_label(
            "central station",
            strip_patterns=(r"\bStation\b",),
            name_overrides={"Central Station": "Central Hub"},
        )
        == "Central Hub"
    )


def test_format_station_label_strip_patterns_and_non_empty_guardrail():
    assert (
        format_station_label(
            "Fairway Terminal",
            strip_patterns=(r"\b(?:Station|Terminal)\b",),
        )
        == "Fairway"
    )
    assert (
        format_station_label(
            "King Station North",
            strip_patterns=(r"\bStation\b",),
        )
        == "King North"
    )
    # Stripping must never turn a label empty.
    assert (
        format_station_label(
            "Terminal",
            strip_patterns=(r"\bTerminal\b",),
        )
        == "Terminal"
    )
    # Sequential patterns cannot erase the entire name either.
    assert (
        format_station_label(
            "Bus Terminal",
            strip_patterns=(r"\bBus\b", r"\bTerminal\b"),
        )
        == "Terminal"
    )


def test_format_station_label_station_merge_dedupes_suffix_and_wraps_slash():
    assert (
        format_station_label(
            "King Station / Queen Station",
            merged_names=("King Station", "Queen Station"),
        )
        == "King /\nQueen Station"
    )
    assert (
        format_station_label(
            "King St Station / Queen St Station",
            merged_names=("King St Station", "Queen St Station"),
        )
        == "King /\nQueen St Station"
    )
    assert (
        format_station_label(
            "King Station / Queen Station",
            merged_names=("King Station", "Queen Station"),
            strip_patterns=(r"\bStation\b",),
        )
        == "King /\nQueen"
    )
    assert (
        format_station_label(
            "Alpha North / Alpha South",
            merged_names=("Alpha North", "Alpha South"),
        )
        == "Alpha North /\nAlpha South"
    )
    # Do not strip the entire first half when it is itself the shared suffix.
    assert (
        format_station_label(
            "Park / Victoria Park",
            merged_names=("Park", "Victoria Park"),
        )
        == "Park /\nVictoria Park"
    )
    # Explicit override on the merged raw name wins over automatic formatting.
    assert (
        format_station_label(
            "King Station / Queen Station",
            merged_names=("King Station", "Queen Station"),
            name_overrides={"King Station / Queen Station": "King–Queen"},
        )
        == "King–Queen"
    )


def test_build_station_labels_sides_mode_and_sort_key():
    style = StationLabelStyle(
        strip_patterns=(r"\bStation\b",),
        name_overrides={"Special Hub": "Union"},
    )
    markers = [
        StationMarker(
            name="EW Station",
            polygon=_pill_poly(540000.0, 4810000.0),
            stop_ids=["s1"],
            station_routes=["7"],
            routes=["7", "301"],
            marker_kind="pill",
            corridor_angle_deg=5.0,
            pill_half_len_m=60.0,
            is_hub=False,
            sort_key=3.0,
        ),
        StationMarker(
            name="NE Station",
            polygon=_pill_poly(541000.0, 4810000.0),
            stop_ids=["s2"],
            station_routes=["7"],
            routes=["7"],
            marker_kind="pill",
            corridor_angle_deg=45.0,
            pill_half_len_m=8.0,
            is_hub=True,
            sort_key=1.0,
        ),
        StationMarker(
            name="NS Station",
            polygon=_pill_poly(542000.0, 4810000.0),
            stop_ids=["s3"],
            station_routes=["301"],
            routes=["301"],
            marker_kind="pill",
            corridor_angle_deg=92.0,
            pill_half_len_m=40.0,
            is_hub=False,
            sort_key=4.0,
        ),
        StationMarker(
            name="NW Station",
            polygon=_pill_poly(543000.0, 4810000.0),
            stop_ids=["s4"],
            station_routes=["301"],
            routes=["301"],
            marker_kind="pill",
            corridor_angle_deg=135.0,
            pill_half_len_m=40.0,
            is_hub=False,
            sort_key=5.0,
        ),
        StationMarker(
            name="EW Wrap",
            polygon=_pill_poly(544000.0, 4810000.0),
            stop_ids=["s5"],
            station_routes=["7"],
            routes=["7"],
            marker_kind="pill",
            corridor_angle_deg=175.0,
            pill_half_len_m=40.0,
            is_hub=False,
            sort_key=6.0,
        ),
        StationMarker(
            name="Special Hub",
            polygon=_pill_poly(545000.0, 4810000.0, hw=20.0, hh=20.0),
            stop_ids=["s6"],
            station_routes=["301"],
            routes=["301", "7"],
            marker_kind="circle",
            corridor_angle_deg=42.0,
            pill_half_len_m=20.0,
            is_hub=True,
            sort_key=0.0,
        ),
    ]

    all_labels = build_station_labels(markers, style, "all", pixel_size=4.0, band_name="urban")
    assert len(all_labels) == len(markers)
    by_raw = {lbl.raw_name: lbl for lbl in all_labels}

    assert isinstance(by_raw["EW Station"], StationLabel)
    assert by_raw["EW Station"].name == "EW"
    # East-west corridor: the label goes above, on the pill's outline (half height plus
    # half the 2 px outline at 4 m per pixel).
    assert by_raw["EW Station"].side == "n"
    assert (by_raw["EW Station"].point.x, by_raw["EW Station"].point.y) == pytest.approx(
        (540000.0, 4810034.0)
    )
    assert by_raw["EW Station"].routes == ("7", "301")
    assert by_raw["EW Station"].band == "urban"
    assert by_raw["EW Station"].sort_key == 3.0

    assert by_raw["NE Station"].side == "nw"
    assert by_raw["NE Station"].is_hub is True
    assert by_raw["NS Station"].side == "e"
    assert by_raw["NW Station"].side == "ne"
    assert by_raw["EW Wrap"].side == "n"

    assert by_raw["Special Hub"].name == "Union"
    assert by_raw["Special Hub"].side == "n"
    assert by_raw["Special Hub"].sort_key == 0.0
    assert all(lbl.sort_key < 10000.0 for lbl in all_labels)

    priority_labels = build_station_labels(markers, style, "priority", pixel_size=4.0, band_name="metro")
    assert [lbl.raw_name for lbl in priority_labels] == ["NE Station", "Special Hub"]
    assert all(lbl.band == "metro" for lbl in priority_labels)

    assert build_station_labels(markers, style, "none", pixel_size=4.0, band_name="region") == []

    with pytest.raises(ValueError, match="label mode"):
        build_station_labels(markers, style, "bogus", pixel_size=4.0, band_name="urban")


def _marker(name, polygon, angle=0.0, sort_key=0.0):
    return StationMarker(
        name=name,
        polygon=polygon,
        stop_ids=[name],
        station_routes=["7"],
        routes=["7"],
        marker_kind="pill",
        corridor_angle_deg=angle,
        sort_key=sort_key,
    )


def _only_label(markers, name, **kwargs):
    labels = build_station_labels(
        markers, StationLabelStyle(), "all", pixel_size=4.0, band_name="urban", **kwargs
    )
    return next(label for label in labels if label.raw_name == name)


def test_label_side_avoids_a_neighbouring_marker_and_route_strokes():
    from shapely.geometry import LineString

    from ..scene import RouteStroke

    here = _marker("Here", _pill_poly())
    assert _only_label([here], "Here").side == "n"
    # A neighbour just to the north would make a label above read as the neighbour's.
    north = _marker("North", _pill_poly(540000.0, 4810100.0), sort_key=1.0)
    assert _only_label([here, north], "Here").side == "s"
    stroke = RouteStroke(
        route="7",
        geometry=LineString([(539800.0, 4810060.0), (540200.0, 4810060.0)]),
        stroke_color="#000000",
        stroke_width=8.0,
    )
    assert _only_label([here], "Here", strokes=[stroke]).side == "s"


def test_label_keeps_the_side_another_band_chose_unless_it_is_blocked():
    here = _marker("Here", _pill_poly())
    assert _only_label([here], "Here", preferred_sides={"Here": "w"}).side == "w"
    west = _marker("West", _pill_poly(539940.0, 4810000.0), sort_key=1.0)
    assert _only_label([here, west], "Here", preferred_sides={"Here": "w"}).side != "w"


def test_label_point_on_a_slanted_pill_is_at_its_end():
    from shapely.geometry import LineString

    centre_x, centre_y = 540000.0, 4810000.0
    spine = LineString([(centre_x - 60.0, centre_y - 60.0), (centre_x + 60.0, centre_y + 60.0)])
    pill = _marker("Slant", spine.buffer(10.0), angle=135.0)
    label = _only_label([pill], "Slant", preferred_sides={"Slant": "n"})
    # Above the pill's north-east end, not above the middle of it.
    assert label.point.x > centre_x + 50.0
    assert pill.polygon.distance(label.point) < LABEL_GAP_PX * 4.0


def test_build_station_labels_formats_merged_couplet_marker():
    style = StationLabelStyle()
    marker = StationMarker(
        name="King Station / Queen Station",
        polygon=_pill_poly(540000.0, 4810000.0),
        stop_ids=["s1", "s2"],
        station_routes=["301"],
        routes=["301"],
        marker_kind="pill",
        corridor_angle_deg=0.0,
        pill_half_len_m=32.0,
        is_hub=False,
        sort_key=2.0,
        merged_names=("King Station", "Queen Station"),
    )
    labels = build_station_labels([marker], style, "all", pixel_size=4.0, band_name="city")
    assert len(labels) == 1
    assert labels[0].raw_name == "King Station / Queen Station"
    assert labels[0].name == "King /\nQueen Station"


def test_build_scene_and_simple_map_emit_label_points_in_geojson():
    import json

    import pyproj

    from ..config import StationsConfig, StyleConfig
    from ..corridors import LayoutConfig
    from ..scene import build_scene
    from ..stations import StationCatalog, StationRecord
    from ..tests.test_multiscale_stations import (
        _make_scene_corridor_graph,
        _make_simple_map_fixture,
    )

    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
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
                name="Main Station",
                stop_ids=["s1"],
                station_routes=["301"],
                x=540400.0,
                y=4810000.0,
                sort_key=2.0,
                is_hub=False,
            ),
            StationRecord(
                name="Central Hub",
                stop_ids=["s2"],
                station_routes=["301"],
                x=540700.0,
                y=4810000.0,
                sort_key=0.0,
                is_hub=True,
            ),
        ),
        _stops_by_key={},
    )
    label_style = StationLabelStyle(strip_patterns=(r"\bStation\b",))

    scene = build_scene(
        g,
        cfg,
        utm,
        station_catalog=catalog,
        stations=StationsConfig(),
        label_style=label_style,
        label_mode="all",
        band_name="urban",
    )
    assert len(scene.labels) == len(scene.stations) == 2
    by_raw = {lbl.raw_name: lbl for lbl in scene.labels}
    assert by_raw["Main Station"].name == "Main"
    assert by_raw["Main Station"].side == "n"
    assert by_raw["Central Hub"].is_hub is True

    scene.reference_zoom = 14.0
    scene.pixel_size = 3.5
    geojson = scene.to_geojson()
    label_feats = [
        f
        for f in geojson["features"]
        if f["geometry"]["type"] == "Point" and f["properties"].get("kind") == "station"
    ]
    assert len(label_feats) == 2
    main_props = next(f["properties"] for f in label_feats if f["properties"]["raw_name"] == "Main Station")
    assert main_props["name"] == "Main"
    assert main_props["band"] == "urban"
    assert main_props["is_hub"] is False
    assert main_props["label_side"] == "n"
    assert main_props["sort_key"] == 2.0
    assert main_props["routes"] == ["301", "7"]
    assert main_props["routes_pipe"] == "|301|7|"
    assert json.loads(main_props["routes_json"]) == ["301", "7"]

    # Priority mode filters non-hub labels without dropping Station Marker polygons.
    prio_scene = build_scene(
        g,
        cfg,
        utm,
        station_catalog=catalog,
        stations=StationsConfig(),
        label_style=label_style,
        label_mode="priority",
        band_name="metro",
    )
    assert len(prio_scene.stations) == 2
    assert [lbl.raw_name for lbl in prio_scene.labels] == ["Central Hub"]

    # SimpleMap forwards labels mode and style.station_label.
    from ..graph import TransitGraph
    from ..transitmap import SimpleMap

    feed, g_sm, paths = _make_simple_map_fixture()
    tg = TransitGraph(g_sm, paths, feed)
    sm = SimpleMap(
        tg,
        style=StyleConfig(station_label=StationLabelStyle(strip_patterns=(r"\bStation\b",))),
        stations=StationsConfig(routes=("all",)),
        reference_zoom=14.0,
        band_name="urban",
        labels="all",
    )
    sm_scene = sm.build_scene()
    assert len(sm_scene.labels) == len(sm_scene.stations) > 0
    assert all("Station" not in lbl.name for lbl in sm_scene.labels)
    sm_none = SimpleMap(
        tg,
        style=StyleConfig(),
        stations=StationsConfig(routes=("all",)),
        reference_zoom=14.0,
        band_name="region",
        labels="none",
    ).build_scene()
    assert sm_none.labels == []


def test_map_scene_to_geojson_emits_kind_on_all_feature_types():
    import pyproj
    from shapely.geometry import LineString, Point

    from ..scene import JunctionCurve, MapScene, RouteStroke
    from ..shields import RouteShield

    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    cx, cy = 540000.0, 4810000.0
    line = LineString([(cx - 50.0, cy), (cx + 50.0, cy)])

    scene = MapScene(
        strokes=[RouteStroke(route="7", geometry=line, stroke_color="#0055aa", stroke_width=3.0)],
        junctions=[
            JunctionCurve(
                route="7",
                geometry=line,
                stroke_color="#0055aa",
                stroke_width=3.0,
                angles="0->90",
                interline=("7", "301"),
            )
        ],
        stations=[
            StationMarker(
                name="Central",
                polygon=_pill_poly(cx, cy),
                stop_ids=["s1"],
                station_routes=["7"],
                routes=["7", "301"],
            )
        ],
        shields=[
            RouteShield(
                route="7",
                label="7",
                geometry=line,
                color="#0055aa",
                text_color="#ffffff",
                stroke_width=3.0,
                sort_key=1.0,
                band="urban",
            )
        ],
        labels=[
            StationLabel(
                name="Central",
                raw_name="Central Station",
                point=Point(cx, cy),
                sort_key=0.0,
                is_hub=True,
                side="n",
                routes=("7", "301"),
                band="urban",
            )
        ],
        utm=utm,
    )

    geojson = scene.to_geojson()
    by_shape = [
        (f["geometry"]["type"], f["properties"].get("kind"), f["properties"])
        for f in geojson["features"]
    ]
    assert [(g, k) for g, k, _ in by_shape] == [
        ("LineString", "stroke"),
        ("LineString", "junction"),
        ("Polygon", "station"),
        ("LineString", "shield"),
        ("Point", "station"),
    ]
    assert by_shape[0][2]["route"] == "7"
    assert by_shape[1][2]["junction"] is True
    assert by_shape[1][2]["interline"] == "7<->301"
    assert by_shape[2][2]["station"] is True
    assert by_shape[2][2]["stop_ids"] == ["s1"]
    assert by_shape[2][2]["station_routes"] == ["7"]
    assert by_shape[2][2]["routes"] == ["7", "301"]
    assert by_shape[3][2]["label"] == "7"
    assert by_shape[4][2]["raw_name"] == "Central Station"
