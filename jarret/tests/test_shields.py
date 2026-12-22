"""Unit tests for Route Shield geometry, contrast, staggering, and prioritization."""

from __future__ import annotations

import pytest
from shapely.geometry import LineString, Polygon

from ..config import RouteShieldStyle, parse_config
from ..corridors import LayoutConfig
from ..scene import JunctionCurve, RouteStroke, StationMarker
from ..shields import RouteShield, build_route_shields, wcag_text_color


def _relative_luminance(hex_color: str) -> float:
    raw = hex_color.lstrip("#")
    channels = [int(raw[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_wcag_text_color_guarantees_aa_contrast_across_colors():
    assert wcag_text_color("#000000") == "#ffffff"
    assert wcag_text_color("#0055aa") == "#ffffff"
    assert wcag_text_color("ffffff") == "#000000"
    assert wcag_text_color("#facc15") == "#000000"

    # Boundary around L = 0.17912878 (#767676 has L ~ 0.1812 -> black, #757575 has L ~ 0.1779 -> white).
    assert wcag_text_color("#767676") == "#000000"
    assert wcag_text_color("#757575") == "#ffffff"

    # Sweep RGB cube samples to confirm >= 4.58:1 everywhere.
    for r in range(0, 256, 51):
        for g in range(0, 256, 51):
            for b in range(0, 256, 51):
                bg = f"#{r:02x}{g:02x}{b:02x}"
                fg = wcag_text_color(bg)
                assert fg in ("#000000", "#ffffff")
                assert _contrast_ratio(fg, bg) >= 4.58

    with pytest.raises(ValueError, match="hex color"):
        wcag_text_color("not-a-color")


def test_build_route_shields_chains_continuing_segments_and_stops_at_branches_and_interlines():
    # Route r1: stroke(0->100) + same-route junction(100->120) + stroke(120->220) -> 1 chain (220 m),
    # then a degree-3 branch at (220, 0) splitting east(220->320) and north(220->220,100).
    # Route r2: stroke(0->100) stops at an Interline handoff (100->120) shared with r3(120->220).
    strokes = [
        RouteStroke("r1", LineString([(0, 0), (100, 0)]), "#0055aa", 3.0),
        RouteStroke("r1", LineString([(120, 0), (220, 0)]), "#0055aa", 3.0),
        RouteStroke("r1", LineString([(220, 0), (320, 0)]), "#0055aa", 3.0),
        RouteStroke("r1", LineString([(220, 0), (220, 100)]), "#0055aa", 3.0),
        RouteStroke("r2", LineString([(0, 50), (100, 50)]), "#cc0000", 3.0),
        RouteStroke("r3", LineString([(120, 50), (220, 50)]), "#00aa44", 3.0),
    ]
    junctions = [
        JunctionCurve("r1", LineString([(100, 0), (120, 0)]), "#0055aa", 3.0),
        JunctionCurve("r2", LineString([(100, 50), (110, 50)]), "#cc0000", 3.0, interline=("r2", "r3")),
        JunctionCurve("r3", LineString([(110, 50), (120, 50)]), "#00aa44", 3.0, interline=("r2", "r3")),
    ]
    cfg = LayoutConfig(
        pixel_size=1.0,
        route_colors={"r1": "0055aa", "r2": "cc0000", "r3": "00aa44"},
    )
    meta = {
        "r1": {"route_short_name": "7"},
        "r2": {"route_short_name": "12"},
        "r3": {"route_short_name": "8"},
    }
    style = RouteShieldStyle(spacing=0.0, station_clearance_px=0.0)

    shields = build_route_shields(
        strokes, junctions, [], cfg, meta, allowed_routes=None, shield_style=style, band_name="urban"
    )
    assert all(isinstance(s, RouteShield) for s in shields)

    r1_lengths = sorted(round(s.geometry.length, 2) for s in shields if s.route == "r1")
    assert r1_lengths == [100.0, 100.0, 220.0]

    r2_shields = [s for s in shields if s.route == "r2"]
    r3_shields = [s for s in shields if s.route == "r3"]
    assert [round(s.geometry.length, 2) for s in r2_shields] == [100.0]
    assert [round(s.geometry.length, 2) for s in r3_shields] == [100.0]
    assert {s.band for s in shields} == {"urban"}


def test_build_route_shields_handles_closed_cycle_and_reverse_segment_order():
    # Isolated square loop built with mixed segment orientations.
    strokes = [
        RouteStroke("loop", LineString([(0, 0), (100, 0)]), "#222222", 3.0),
        RouteStroke("loop", LineString([(100, 100), (100, 0)]), "#222222", 3.0),
        RouteStroke("loop", LineString([(100, 100), (0, 100)]), "#222222", 3.0),
    ]
    junctions = [
        JunctionCurve("loop", LineString([(0, 0), (0, 100)]), "#222222", 3.0),
    ]
    cfg = LayoutConfig(pixel_size=1.0, route_colors={"loop": "222222"})
    shields = build_route_shields(
        strokes,
        junctions,
        [],
        cfg,
        {"loop": {"route_short_name": "99"}},
        allowed_routes=None,
        shield_style=RouteShieldStyle(spacing=0.0),
        band_name="urban",
    )
    assert len(shields) == 1
    assert shields[0].geometry.length == pytest.approx(400.0)


def test_build_route_shields_clips_stations_with_px_clearance():
    cfg_parsed = parse_config({"style": {"route_shield": {"station_clearance_px": 5.0}}})
    assert cfg_parsed.style.route_shield.station_clearance_px == 5.0

    # 500 m line along y = 0; station covers [240, 260] x [-10, 10].
    # With pixel_size=2.0 and station_clearance_px=5.0, buffer is 10 m -> clips [230, 270].
    stroke = RouteStroke("r1", LineString([(0, 0), (500, 0)]), "#0055aa", 3.0)
    station = StationMarker(
        name="Mid",
        polygon=Polygon([(240, -10), (260, -10), (260, 10), (240, 10), (240, -10)]),
        stop_ids=["1"],
        station_routes=["r1"],
        routes=["r1"],
    )
    cfg = LayoutConfig(pixel_size=2.0, route_colors={"r1": "0055aa"})
    style = RouteShieldStyle(spacing=0.0, station_clearance_px=5.0)
    shields = build_route_shields(
        [stroke], [], [station], cfg, {"r1": {"route_short_name": "1"}}, None, style, "city"
    )
    assert len(shields) == 2
    lengths = sorted(round(s.geometry.length, 1) for s in shields)
    assert lengths == [230.0, 230.0]
    clearance_zone = station.polygon.buffer(10.0)
    assert all(not s.geometry.crosses(clearance_zone) and not clearance_zone.contains(s.geometry) for s in shields)


def test_build_route_shields_staggers_by_slot_order_and_caps_short_runs():
    # Two parallel routes sharing a long run (1000 m) and a short run (100 m).
    strokes = [
        RouteStroke("a", LineString([(0, 0), (1000, 0)]), "#0055aa", 3.0),
        RouteStroke("b", LineString([(0, 10), (1000, 10)]), "#facc15", 3.0),
        RouteStroke("a", LineString([(2000, 0), (2100, 0)]), "#0055aa", 3.0),
        RouteStroke("b", LineString([(2000, 10), (2100, 10)]), "#facc15", 3.0),
    ]
    cfg = LayoutConfig(pixel_size=1.0, route_colors={"a": "0055aa", "b": "facc15"})
    style = RouteShieldStyle(spacing=300.0, station_clearance_px=0.0)
    meta = {"a": {"route_short_name": "1"}, "b": {"route_short_name": "2"}}

    run1 = build_route_shields(strokes, [], [], cfg, meta, None, style, "urban")
    run2 = build_route_shields(strokes, [], [], cfg, meta, None, style, "urban")
    assert [(s.route, list(s.geometry.coords)) for s in run1] == [
        (s.route, list(s.geometry.coords)) for s in run2
    ]

    a_long = max((s for s in run1 if s.route == "a"), key=lambda s: s.geometry.length)
    b_long = max((s for s in run1 if s.route == "b"), key=lambda s: s.geometry.length)
    assert a_long.geometry.coords[0][0] == pytest.approx(0.0)
    assert 0.0 < b_long.geometry.coords[0][0] < 300.0

    # On the 100 m run, phase trim is capped at <= 35% so >= 65 m remains.
    b_short = min((s for s in run1 if s.route == "b"), key=lambda s: s.geometry.length)
    assert b_short.geometry.length >= 65.0
    assert b_short.geometry.coords[0][0] == pytest.approx(2035.0)


def test_build_route_shields_labels_filtering_contrast_and_sort_priority():
    strokes = [
        RouteStroke("local_b", LineString([(0, 0), (200, 0)]), "#facc15", 3.0),
        RouteStroke("local_a", LineString([(0, 10), (200, 10)]), "#0055aa", 3.0),
        RouteStroke("rail_id", LineString([(0, 20), (200, 20)]), "#111827", 6.0),
        RouteStroke("hidden", LineString([(0, 30), (200, 30)]), "#999999", 8.0),
    ]
    cfg = LayoutConfig(
        pixel_size=1.0,
        route_widths={"local_b": 3.0, "local_a": 3.0, "rail_id": 6.0, "hidden": 8.0},
        route_colors={
            "local_b": "facc15",
            "local_a": "0055aa",
            "rail_id": "111827",
            "hidden": "999999",
        },
    )
    meta = {
        "local_b": {"route_short_name": "20"},
        "local_a": {"route_short_name": "10"},
        "rail_id": {"route_short_name": ""},
        "hidden": {"route_short_name": "99"},
    }
    style = RouteShieldStyle(
        label_overrides={"rail_id": "ION", "20": "20X"},
        spacing=0.0,
    )

    shields = build_route_shields(
        strokes,
        [],
        [],
        cfg,
        meta,
        allowed_routes={"local_b", "local_a", "rail_id"},
        shield_style=style,
        band_name="urban",
    )
    by_route = {s.route: s for s in shields}
    assert set(by_route.keys()) == {"local_b", "local_a", "rail_id"}
    assert by_route["rail_id"].label == "ION"
    assert by_route["local_b"].label == "20X"
    assert by_route["local_a"].label == "10"

    assert by_route["local_b"].color == "#facc15"
    assert by_route["local_b"].text_color == "#000000"
    assert by_route["local_a"].text_color == "#ffffff"
    assert by_route["rail_id"].text_color == "#ffffff"

    # Thicker routes win (smaller MapLibre symbol-sort-key); ties break by route_short_name.
    assert by_route["rail_id"].sort_key < by_route["local_a"].sort_key < by_route["local_b"].sort_key

    # Empty allowed_routes yields zero shields.
    assert (
        build_route_shields(strokes, [], [], cfg, meta, frozenset(), style, "urban") == []
    )
    # Empty route_short_name falls back to route_id when not overridden.
    no_override = build_route_shields(
        [strokes[2]], [], [], cfg, meta, {"rail_id"}, RouteShieldStyle(spacing=0.0), "urban"
    )
    assert no_override[0].label == "rail_id"
