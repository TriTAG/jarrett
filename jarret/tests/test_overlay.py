"""Unit tests for MapLibre overlay spec generation."""

from __future__ import annotations

import json
import math

import pytest

from ..config import (
    BandConfig,
    JarrettConfig,
    OutputConfig,
    OverlayConfig,
    parse_config,
)
from ..overlay import (
    DEFAULT_BASEMAP_URL,
    DEFAULT_GLYPHS_FALLBACK,
    build_line_width_expression,
    build_overlay_spec,
    build_route_catalog,
    default_overlay_path,
    resolve_basemap_url,
    write_overlay_spec,
)

_ANCHOR_CLASSES = ("ew", "ns", "ne", "nw", "circle")


def _anchor_offsets(match_expr, anchor_class, clearance_px):
    """Evaluate one zoom stop's ``anchor_class`` match and linear ``clearance_px`` interpolation."""
    assert match_expr[:2] == ["match", ["get", "anchor_class"]]
    branches = dict(zip(match_expr[2:-1:2], match_expr[3:-1:2]))
    interp = branches.get(anchor_class, match_expr[-1])
    assert interp[:2] == ["interpolate", ["linear"]]
    lo, (_, lo_pairs), hi, (_, hi_pairs) = interp[3:]
    assert lo_pairs[::2] == hi_pairs[::2]
    t = min(1.0, max(0.0, (clearance_px - lo) / (hi - lo)))
    return {
        anchor: tuple(a + t * (b - a) for a, b in zip(v_lo, v_hi))
        for anchor, v_lo, v_hi in zip(lo_pairs[::2], lo_pairs[1::2], hi_pairs[1::2])
    }


def test_build_overlay_spec_emits_half_open_bands_and_shared_source_layers():
    cfg = parse_config(
        {
            "output": {
                "pmtiles": "out/grt.pmtiles",
                "max_tile_zoom": 15,
                "overlay": {
                    "before_layer": "place_label",
                    "hide_basemap_transit": False,
                },
            },
            "bands": [
                {"name": "metro", "min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
                {"name": "city", "min_zoom": 11, "max_zoom": 13, "reference_zoom": 12},
                {"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14},
            ],
        }
    )
    resolved_bands = [cfg.resolve_band(b) for b in cfg.bands]
    catalog = [
        {"route_id": "7", "route_short_name": "7", "color": "#0055aa"},
        {"route_id": "301", "route_short_name": "301", "color": "#00a651"},
    ]
    bounds = (-80.6, 43.4, -80.4, 43.55)

    spec = build_overlay_spec(cfg, resolved_bands, catalog, bounds)

    assert spec["version"] == 1
    assert spec["pmtiles"] == "grt.pmtiles"
    assert spec["bounds"] == [-80.6, 43.4, -80.4, 43.55]
    assert spec["default_basemap"] == DEFAULT_BASEMAP_URL
    assert spec["default_basemap"] == "https://tiles.openfreemap.org/styles/positron"
    assert spec["glyphs_fallback"] == DEFAULT_GLYPHS_FALLBACK
    assert spec["interleave"] == {
        "before_layer": "place_label",
        "hide_basemap_transit": False,
        "hide_basemap_road_shields": True,
        "street_names_below_overlay": True,
    }
    assert spec["routes"] == catalog
    assert [b["name"] for b in spec["bands"]] == ["metro", "city", "urban"]
    assert spec["bands"][-1]["tile_max_zoom"] == 15
    assert spec["bands"][-1]["overzoom"] is True
    assert spec["bands"][0]["overzoom"] is False

    under = spec["layers"]["under_labels"]
    over = spec["layers"]["over_labels"]
    assert [layer["source-layer"] for layer in over] == [
        "shields",
        "shields",
        "shields",
        *(["labels"] * (3 * 2)),
    ]
    expected_label_ids = [
        f"jarrett-labels-{band_name}{hub_suffix}"
        for band_name in ("metro", "city", "urban")
        for hub_suffix in ("", "-hub")
    ]
    assert [layer["id"] for layer in over] == [
        "jarrett-shields-metro",
        "jarrett-shields-city",
        "jarrett-shields-urban",
        *expected_label_ids,
    ]
    shields_by_band = {
        layer["metadata"]["jarrett:band"]: layer
        for layer in over
        if layer["source-layer"] == "shields"
    }
    labels_by_id = {
        layer["id"]: layer
        for layer in over
        if layer["source-layer"] == "labels"
    }
    expected_first_anchors = {
        "ew": ["bottom", "top"],
        "ns": ["left", "right"],
        "ne": ["bottom-right", "top-left"],
        "nw": ["bottom-left", "top-right"],
        "circle": ["bottom", "top", "left", "right"],
    }
    over_ids = [layer["id"] for layer in over]
    for band_name, min_z, max_z, end_z in (
        ("metro", 9, 11, 11),
        ("city", 11, 13, 13),
        ("urban", 13, None, 18),
    ):
        sh = shields_by_band[band_name]
        assert sh["type"] == "symbol"
        assert sh["source"] == "jarrett"
        assert sh["source-layer"] == "shields"
        assert sh["filter"] == ["==", ["get", "band"], band_name]
        assert sh["metadata"] == {"jarrett:kind": "shields", "jarrett:band": band_name}
        assert sh["minzoom"] == min_z
        if max_z is None:
            assert "maxzoom" not in sh
        else:
            assert sh["maxzoom"] == max_z
        layout = sh["layout"]
        paint = sh["paint"]
        assert layout["symbol-placement"] == "line"
        assert layout["symbol-sort-key"] == ["get", "sort_key"]
        assert layout["icon-image"] == "jarrett-shield-pill"
        assert layout["icon-text-fit"] == "both"
        assert layout["icon-rotation-alignment"] == "map"
        assert layout["icon-keep-upright"] is True
        assert layout["text-rotation-alignment"] == "map"
        assert layout["text-keep-upright"] is True
        assert layout["icon-allow-overlap"] is False
        assert layout["text-allow-overlap"] is False
        assert layout["text-field"] == ["get", "label"]
        assert layout["text-size"][0] == "interpolate"
        assert layout["text-size"][3] < layout["text-size"][5]
        assert paint["icon-color"] == ["get", "color"]
        assert paint["icon-halo-color"] == "#ffffff"
        assert paint["text-color"] == ["get", "text_color"]

        # The hub layer must come after the non-hub layer so hub labels always win MapLibre
        # reverse-order symbol collisions.
        assert over_ids.index(f"jarrett-labels-{band_name}-hub") > over_ids.index(
            f"jarrett-labels-{band_name}"
        )

        for is_hub, hub_suffix, expected_font, expected_font_size in (
            (False, "", ["Noto Sans Regular"], 11.0),
            (True, "-hub", ["Noto Sans Bold"], 13.0),
        ):
            expected_hub_filter = (
                ["==", ["get", "is_hub"], True]
                if is_hub
                else ["!=", ["get", "is_hub"], True]
            )
            lbl = labels_by_id[f"jarrett-labels-{band_name}{hub_suffix}"]
            assert lbl["type"] == "symbol"
            assert lbl["source"] == "jarrett"
            assert lbl["source-layer"] == "labels"
            assert lbl["filter"] == [
                "all",
                ["==", ["get", "band"], band_name],
                expected_hub_filter,
            ]
            assert lbl["metadata"] == {"jarrett:kind": "labels", "jarrett:band": band_name}
            assert lbl["minzoom"] == min_z
            if max_z is None:
                assert "maxzoom" not in lbl
            else:
                assert lbl["maxzoom"] == max_z
            lbl_layout = lbl["layout"]
            lbl_paint = lbl["paint"]
            assert lbl_layout["symbol-placement"] == "point"
            assert lbl_layout["symbol-sort-key"] == ["get", "sort_key"]
            assert lbl_layout["text-field"] == ["get", "name"]
            assert lbl_layout["text-font"] == expected_font
            assert lbl_layout["text-size"][0] == "interpolate"
            assert lbl_layout["text-size"][3] < lbl_layout["text-size"][5]
            assert lbl_layout["text-size"][4] == round(expected_font_size * 0.9, 2)
            assert lbl_layout["text-size"][6] == expected_font_size
            assert lbl_layout["text-max-width"] == 10.0
            assert lbl_layout["text-justify"] == "auto"
            assert lbl_layout["text-allow-overlap"] is False
            assert lbl_layout["text-ignore-placement"] is False
            # One layer holds every anchor class so symbol-sort-key ranks stations across classes.
            offset_expr = lbl_layout["text-variable-anchor-offset"]
            assert offset_expr[:3] == ["interpolate", ["exponential", 2], ["zoom"]]
            assert offset_expr[3] == min_z
            # Top multi-zoom band uses 3 stops: min_z, band max_zoom, overzoom end_z.
            assert offset_expr[3::2] == ([min_z, 17, end_z] if max_z is None else [min_z, end_z])
            for cls_name in _ANCHOR_CLASSES:
                offsets = _anchor_offsets(offset_expr[4], cls_name, 12.0)
                expected_first = expected_first_anchors[cls_name]
                assert list(offsets)[: len(expected_first)] == expected_first
                assert len(offsets) == 8
            assert lbl_paint["text-color"] == "#1e293b"
            assert lbl_paint["text-halo-color"] == "#ffffff"
            assert lbl_paint["text-halo-width"] == 1.5
    assert [layer["source-layer"] for layer in under] == [
        "routes",
        "routes",
        "routes",
        "stations",
        "stations",
        "stations",
        "stations",
        "stations",
        "stations",
    ]
    assert [layer["id"] for layer in under[:3]] == [
        "jarrett-routes-metro",
        "jarrett-routes-city",
        "jarrett-routes-urban",
    ]

    # Non-top bands carry half-open [minzoom, maxzoom); top band omits maxzoom for overzoom.
    routes_by_band = {layer["metadata"]["jarrett:band"]: layer for layer in under[:3]}
    assert routes_by_band["metro"]["minzoom"] == 9
    assert routes_by_band["metro"]["maxzoom"] == 11
    assert routes_by_band["city"]["minzoom"] == 11
    assert routes_by_band["city"]["maxzoom"] == 13
    assert routes_by_band["urban"]["minzoom"] == 13
    assert "maxzoom" not in routes_by_band["urban"]

    # Station outlines share the exact same width curve as Route Strokes.
    outlines_by_band = {
        layer["metadata"]["jarrett:band"]: layer
        for layer in under
        if layer["metadata"]["jarrett:kind"] == "stations-outline"
    }
    for band_name in ("metro", "city", "urban"):
        assert (
            outlines_by_band[band_name]["paint"]["line-width"]
            == routes_by_band[band_name]["paint"]["line-width"]
        )
        assert routes_by_band[band_name]["filter"] == ["==", ["get", "band"], band_name]
        assert outlines_by_band[band_name]["filter"] == ["==", ["get", "band"], band_name]
        if band_name == "urban":
            assert "maxzoom" not in outlines_by_band[band_name]
        else:
            assert outlines_by_band[band_name]["maxzoom"] == routes_by_band[band_name]["maxzoom"]

    assert set(spec["theme_overrides"].keys()) == {"light", "dark"}
    assert "stations-fill" in spec["theme_overrides"]["light"]
    assert "stations-outline" in spec["theme_overrides"]["light"]
    assert "stations-fill" in spec["theme_overrides"]["dark"]
    assert "stations-outline" in spec["theme_overrides"]["dark"]
    assert (
        spec["theme_overrides"]["light"]["stations-fill"]["fill-color"]
        != spec["theme_overrides"]["dark"]["stations-fill"]["fill-color"]
    )


def _eval_line_width(expr, zoom: float, stroke_width: float) -> float:
    """Evaluate a MapLibre ``line-width`` expression emitted by ``build_line_width_expression``."""
    if expr == ["get", "stroke-width"]:
        return stroke_width
    if expr[0] == "*":
        assert expr[1] == ["get", "stroke-width"]
        return stroke_width * expr[2]
    assert expr[:3] == ["interpolate", ["exponential", 2], ["zoom"]]
    z0, out0, z1, out1 = expr[3:]
    assert z0 < z1
    v0 = _eval_line_width(out0, z0, stroke_width)
    v1 = _eval_line_width(out1, z1, stroke_width)
    if zoom <= z0:
        return v0
    if zoom >= z1:
        return v1
    t = (2.0 ** (zoom - z0) - 1.0) / (2.0 ** (z1 - z0) - 1.0)
    return v0 + t * (v1 - v0)


def test_line_width_expression_avoids_degenerate_stops_at_reference_zoom():
    # Top band doubles up to zoom 17 and holds above it.
    top_expr = build_line_width_expression(15, 15.0, 18, is_top=True)
    assert top_expr == [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        15,
        ["get", "stroke-width"],
        17.0,
        ["*", ["get", "stroke-width"], 4.0],
    ]
    assert _eval_line_width(top_expr, 15.0, 3.0) == pytest.approx(3.0)
    assert _eval_line_width(top_expr, 16.0, 3.0) == pytest.approx(6.0)
    assert _eval_line_width(top_expr, 17.0, 3.0) == pytest.approx(12.0)
    assert _eval_line_width(top_expr, 18.0, 3.0) == pytest.approx(12.0)
    assert build_line_width_expression(15, 15.0, None, is_top=False) == top_expr

    # A top band ending below zoom 17 stops at its max_zoom; a later reference_zoom still counts.
    low = build_line_width_expression(7, 8.0, 9, is_top=True)
    assert _eval_line_width(low, 9.0, 4.0) == pytest.approx(8.0)
    assert _eval_line_width(low, 12.0, 4.0) == pytest.approx(8.0)
    high = build_line_width_expression(15, 18.0, 19, is_top=True)
    assert _eval_line_width(high, 18.0, 4.0) == pytest.approx(4.0)

    # A top band starting at or above the stop zoom has one flat width.
    assert build_line_width_expression(17, 17.0, 19, is_top=True) == ["get", "stroke-width"]
    assert build_line_width_expression(18, 15.0, 20, is_top=True) == ["*", ["get", "stroke-width"], 4.0]

    # Non-top band doubles across [min_zoom, max_zoom], keeping real-world size above reference_zoom.
    mid_expr = build_line_width_expression(9, 10.0, 11, is_top=False)
    assert mid_expr == [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        9,
        ["*", ["get", "stroke-width"], 0.5],
        11,
        ["*", ["get", "stroke-width"], 2.0],
    ]
    assert _eval_line_width(mid_expr, 9.0, 4.0) == pytest.approx(2.0)
    assert _eval_line_width(mid_expr, 10.0, 4.0) == pytest.approx(4.0)
    assert _eval_line_width(mid_expr, 11.0, 4.0) == pytest.approx(8.0)

    # Non-top boundary cases: reference_zoom == min_zoom and reference_zoom == max_zoom.
    at_min = build_line_width_expression(9, 9.0, 11, is_top=False)
    assert at_min == [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        9,
        ["get", "stroke-width"],
        11,
        ["*", ["get", "stroke-width"], 4.0],
    ]
    assert _eval_line_width(at_min, 9.0, 3.0) == pytest.approx(3.0)
    assert _eval_line_width(at_min, 10.0, 3.0) == pytest.approx(6.0)
    assert _eval_line_width(at_min, 11.0, 3.0) == pytest.approx(12.0)

    at_max = build_line_width_expression(9, 11.0, 11, is_top=False)
    assert at_max == [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        9,
        ["*", ["get", "stroke-width"], 0.25],
        11,
        ["get", "stroke-width"],
    ]
    assert _eval_line_width(at_max, 9.0, 4.0) == pytest.approx(1.0)
    assert _eval_line_width(at_max, 10.0, 4.0) == pytest.approx(2.0)
    assert _eval_line_width(at_max, 11.0, 4.0) == pytest.approx(4.0)

    # Non-top single-zoom bands omit the degenerate interpolate expression.
    assert build_line_width_expression(10, 10.0, 10, is_top=False) == ["get", "stroke-width"]
    assert build_line_width_expression(9, 10.0, 9, is_top=False) == [
        "*",
        ["get", "stroke-width"],
        0.5,
    ]

    cfg = JarrettConfig(
        output=OutputConfig(pmtiles="map.pmtiles", max_tile_zoom=17),
        bands=(BandConfig(name="flat", min_zoom=17, max_zoom=19, reference_zoom=17.0),),
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band("flat")], [], (-80.5, 43.4, -80.4, 43.5))
    for layer in spec["layers"]["under_labels"]:
        if "line-width" in layer["paint"]:
            assert layer["paint"]["line-width"] == ["get", "stroke-width"]


def test_build_overlay_spec_scales_every_band_and_stops_top_band_at_zoom_17():
    cfg = JarrettConfig(
        output=OutputConfig(pmtiles="map.pmtiles", max_tile_zoom=15),
        bands=(
            BandConfig(name="metro", min_zoom=9, max_zoom=11, reference_zoom=10.0),
            BandConfig(name="city", min_zoom=11, max_zoom=13, reference_zoom=11.0),
            BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
        ),
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band(b) for b in cfg.bands], [], None)
    by_id = {layer["id"]: layer for layer in spec["layers"]["under_labels"]}

    metro_w = by_id["jarrett-routes-metro"]["paint"]["line-width"]
    assert _eval_line_width(metro_w, 9.0, 4.0) == pytest.approx(2.0)
    assert _eval_line_width(metro_w, 10.0, 4.0) == pytest.approx(4.0)
    assert _eval_line_width(metro_w, 11.0, 4.0) == pytest.approx(8.0)

    city_w = by_id["jarrett-routes-city"]["paint"]["line-width"]
    assert _eval_line_width(city_w, 11.0, 4.0) == pytest.approx(4.0)
    assert _eval_line_width(city_w, 12.0, 4.0) == pytest.approx(8.0)
    assert _eval_line_width(city_w, 13.0, 4.0) == pytest.approx(16.0)

    urban_w = by_id["jarrett-routes-urban"]["paint"]["line-width"]
    assert _eval_line_width(urban_w, 13.0, 4.0) == pytest.approx(2.0)
    assert _eval_line_width(urban_w, 14.0, 4.0) == pytest.approx(4.0)
    assert _eval_line_width(urban_w, 16.0, 4.0) == pytest.approx(16.0)
    assert _eval_line_width(urban_w, 18.0, 4.0) == pytest.approx(32.0)

    for band_name in ("metro", "city", "urban"):
        assert (
            by_id[f"jarrett-stations-outline-{band_name}"]["paint"]["line-width"]
            == by_id[f"jarrett-routes-{band_name}"]["paint"]["line-width"]
        )


def test_basemap_resolution_overlay_path_catalog_and_write(tmp_path):
    assert resolve_basemap_url("positron") == "https://tiles.openfreemap.org/styles/positron"
    assert resolve_basemap_url("dark") == "https://tiles.openfreemap.org/styles/dark"
    assert resolve_basemap_url("liberty") == "https://tiles.openfreemap.org/styles/liberty"
    assert resolve_basemap_url("osm") == "osm"
    assert resolve_basemap_url("https://example.com/custom.json") == "https://example.com/custom.json"

    assert default_overlay_path("out/map.pmtiles", OverlayConfig()).name == "map.overlay.json"
    assert str(default_overlay_path("out/map.pmtiles", OverlayConfig(path="custom/ov.json"))) == "custom/ov.json"

    catalog = build_route_catalog(
        {
            "r1": {"route_id": "r1", "route_short_name": "7"},
            "r2": {"route_id": "r2", "route_short_name": "301"},
            "r3": {"route_id": "r3", "route_short_name": "99"},
        },
        {"r1": "0055aa", "r2": "#00a651", "r3": "666666"},
        allowed_routes={"r1", "r2"},
    )
    assert catalog == [
        {"route_id": "r1", "route_short_name": "7", "color": "#0055aa"},
        {"route_id": "r2", "route_short_name": "301", "color": "#00a651"},
    ]

    out_path = tmp_path / "nested" / "map.overlay.json"
    spec = {"version": 1, "pmtiles": "map.pmtiles"}
    written = write_overlay_spec(spec, out_path)
    assert written == out_path
    assert json.loads(out_path.read_text(encoding="utf-8")) == spec


def test_overlay_skips_shield_layer_when_band_shields_is_none():
    cfg = parse_config(
        {
            "route_groups": {"rail": {"route_types": [2]}},
            "style": {
                "route_shield": {
                    "font_size": 10.5,
                    "spacing": 240.0,
                    "casing_color": "#f8fafc",
                    "casing_width": 1.5,
                    "padding": 3.0,
                }
            },
            "bands": [
                {"name": "region", "min_zoom": 7, "max_zoom": 10, "reference_zoom": 8, "shields": "none"},
                {"name": "metro", "min_zoom": 10, "max_zoom": 13, "reference_zoom": 12, "shields": ["rail"]},
                {"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "shields": "all"},
            ],
        }
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band(b) for b in cfg.bands], [], None)
    over = spec["layers"]["over_labels"]
    assert [layer["id"] for layer in over] == [
        "jarrett-shields-metro",
        "jarrett-shields-urban",
        *(
            f"jarrett-labels-{band_name}{hub_suffix}"
            for band_name in ("region", "metro", "urban")
            for hub_suffix in ("", "-hub")
        ),
    ]
    metro = over[0]
    assert metro["layout"]["symbol-spacing"] == 240.0
    assert metro["layout"]["icon-padding"] == 3.0
    assert metro["paint"]["icon-halo-color"] == "#f8fafc"
    assert metro["paint"]["icon-halo-width"] == 1.5


def test_overlay_skips_label_layer_when_band_labels_is_none():
    cfg = parse_config(
        {
            "style": {
                "station_label": {
                    "font_size": 10.5,
                    "hub_font_size": 14.0,
                    "text_color": "#0f172a",
                    "halo_color": "#fefefe",
                    "halo_width": 2.0,
                    "max_width": 8.0,
                }
            },
            "bands": [
                {"name": "region", "min_zoom": 7, "max_zoom": 10, "reference_zoom": 8, "labels": "none", "shields": "none"},
                {"name": "metro", "min_zoom": 10, "max_zoom": 13, "reference_zoom": 12, "labels": "priority", "shields": "none"},
                {"name": "urban", "min_zoom": 13, "max_zoom": 14, "reference_zoom": 13.5, "labels": "all", "shields": "none"},
            ],
        }
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band(b) for b in cfg.bands], [], None)
    over = spec["layers"]["over_labels"]
    assert [layer["id"] for layer in over] == [
        "jarrett-labels-metro-hub",
        "jarrett-labels-urban",
        "jarrett-labels-urban-hub",
    ]
    urban = over[1]
    assert urban["layout"]["text-variable-anchor-offset"][0] == "interpolate"
    assert urban["layout"]["text-max-width"] == 8.0
    assert urban["paint"]["text-color"] == "#0f172a"
    assert urban["paint"]["text-halo-color"] == "#fefefe"
    assert urban["paint"]["text-halo-width"] == 2.0


def test_overlay_single_zoom_band_omits_degenerate_text_size_interpolate():
    from ..config import BandConfig, JarrettConfig
    from ..overlay import build_label_anchor_offset_expression

    cfg = JarrettConfig(
        bands=(
            BandConfig(
                name="single",
                min_zoom=14,
                max_zoom=14,
                reference_zoom=14.0,
                labels="all",
                shields="all",
            ),
        )
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band(b) for b in cfg.bands], [], None)
    by_id = {layer["id"]: layer for layer in spec["layers"]["over_labels"]}
    shield_size = by_id["jarrett-shields-single"]["layout"]["text-size"]
    label_layout = by_id["jarrett-labels-single"]["layout"]
    hub_layout = by_id["jarrett-labels-single-hub"]["layout"]
    assert isinstance(shield_size, float)
    assert label_layout["text-size"] == 11.0
    assert hub_layout["text-size"] == 13.0
    label_offset = label_layout["text-variable-anchor-offset"]
    hub_offset = hub_layout["text-variable-anchor-offset"]
    assert label_offset[0] == "interpolate"
    assert label_offset[3::2] == [14, 18]
    # 12 px clearance less the 1 px trim, in ems of each tier's own font size.
    assert _anchor_offsets(label_offset[4], "ew", 12.0)["top"] == pytest.approx((0.0, 1.0), abs=1e-3)
    assert _anchor_offsets(hub_offset[4], "ew", 12.0)["top"] == pytest.approx(
        (0.0, 11.0 / 13.0), abs=1e-3
    )
    # Overzoom keeps the offset locked to the marker's ground size: 2^(18 - 14) = 16x.
    assert _anchor_offsets(label_offset[6], "ew", 12.0)["top"] == pytest.approx(
        (0.0, 16.0), abs=1e-3
    )
    # Top band respects max_tile_zoom above default overzoom max zoom (18).
    over_max = build_label_anchor_offset_expression(
        cfg.bands[0], 11.0, is_top=True, max_tile_zoom=19
    )
    assert over_max[5] == 19
    # Non-top single-zoom band omits the degenerate zoom interpolate.
    non_top = build_label_anchor_offset_expression(cfg.bands[0], 11.0, is_top=False)
    offsets = _anchor_offsets(non_top, "circle", 23.0)
    assert offsets["bottom"] == pytest.approx((0.0, -2.0), abs=1e-3)
    # Diagonal anchors keep the same radial distance, and small clearances hold the 6 px minimum.
    assert math.hypot(*offsets["top-left"]) == pytest.approx(2.0, abs=1e-3)
    assert _anchor_offsets(non_top, "circle", 0.0)["left"] == pytest.approx((6.0 / 11.0, 0.0), abs=1e-3)
    # Non-top single-zoom band with reference_zoom != min_zoom scales offsets directly.
    shifted_band = BandConfig(name="shifted", min_zoom=13, max_zoom=13, reference_zoom=14.0)
    shifted = build_label_anchor_offset_expression(shifted_band, 11.0, is_top=False)
    assert _anchor_offsets(shifted, "circle", 23.0)["bottom"] == pytest.approx((0.0, -1.0), abs=1e-3)


@pytest.mark.parametrize(("rotate", "alignment"), [(True, "map"), (False, "viewport")])
def test_route_shield_rotate_setting(rotate, alignment):
    cfg = parse_config(
        {
            "bands": [{"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
            "style": {"route_shield": {"rotate": rotate}},
        }
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band("urban")], [], (-80.5, 43.4, -80.4, 43.5))
    shields = [
        layer
        for layer in spec["layers"]["over_labels"]
        if layer["metadata"]["jarrett:kind"] == "shields"
    ]
    assert shields
    for layer in shields:
        layout = layer["layout"]
        assert layout["icon-rotation-alignment"] == alignment
        assert layout["text-rotation-alignment"] == alignment
        assert layout["icon-keep-upright"] is rotate
