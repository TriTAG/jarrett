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

_SIDES = ("n", "s", "e", "w", "ne", "nw", "se", "sw")


def _anchor_offsets(match_expr, side):
    """Evaluate the ``label_side`` match into ``{anchor: (x, y)}``."""
    assert match_expr[:2] == ["match", ["get", "label_side"]]
    branches = dict(zip(match_expr[2:-1:2], match_expr[3:-1:2]))
    _, pairs = branches.get(side, match_expr[-1])
    return dict(zip(pairs[::2], map(tuple, pairs[1::2])))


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
        "n": "bottom",
        "s": "top",
        "e": "left",
        "w": "right",
        "ne": "bottom-left",
        "nw": "bottom-right",
        "se": "top-left",
        "sw": "top-right",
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
            # One layer holds every side so symbol-sort-key ranks stations across sides, and the
            # offsets never depend on zoom.
            offset_expr = lbl_layout["text-variable-anchor-offset"]
            assert "zoom" not in json.dumps(offset_expr)
            for side in _SIDES:
                offsets = _anchor_offsets(offset_expr, side)
                assert list(offsets)[0] == expected_first_anchors[side]
                assert len(offsets) == 3
            assert lbl_paint["text-color"] == "#1e293b"
            assert lbl_paint["text-halo-color"] == "#ffffff"
            assert lbl_paint["text-halo-width"] == 1.5
    assert [layer["source-layer"] for layer in under] == [
        *(["routes"] * 6),
        *(["stop_dots"] * 3),
        *(["stations"] * 6),
    ]
    assert [layer["id"] for layer in under[:6]] == [
        "jarrett-routes-metro-peak-only",
        "jarrett-routes-metro",
        "jarrett-routes-city-peak-only",
        "jarrett-routes-city",
        "jarrett-routes-urban-peak-only",
        "jarrett-routes-urban",
    ]

    # Non-top bands carry half-open [minzoom, maxzoom); top band omits maxzoom for overzoom.
    routes_by_id = {layer["id"]: layer for layer in under[:6]}
    routes_by_band = {band: routes_by_id[f"jarrett-routes-{band}"] for band in ("metro", "city", "urban")}
    dashed_by_band = {
        band: routes_by_id[f"jarrett-routes-{band}-peak-only"] for band in ("metro", "city", "urban")
    }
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
        solid = routes_by_band[band_name]
        dashed = dashed_by_band[band_name]
        assert (
            outlines_by_band[band_name]["paint"]["line-width"]
            == solid["paint"]["line-width"]
        )
        assert solid["layout"]["line-cap"] == "round"
        assert solid["filter"] == [
            "all",
            ["==", ["get", "band"], band_name],
            [
                "any",
                ["==", ["get", "taper"], True],
                ["!", ["in", ["coalesce", ["get", "service_level"], ""], ["literal", ["peak-only"]]]],
            ],
        ]
        assert dashed["layout"] == {
            "line-cap": "butt",
            "line-join": "round",
            "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
        }
        assert dashed["paint"]["line-dasharray"] == [2.6, 1.4]
        assert dashed["paint"]["line-width"] == solid["paint"]["line-width"]
        assert dashed["paint"]["line-color"] == ["get", "stroke"]
        assert dashed["paint"]["line-opacity"] == ["get", "stroke-opacity"]
        assert dashed["metadata"] == {"jarrett:kind": "routes", "jarrett:band": band_name}
        assert dashed["filter"] == [
            "all",
            ["==", ["get", "band"], band_name],
            ["==", ["get", "service_level"], "peak-only"],
            ["!=", ["get", "taper"], True],
        ]
        assert dashed["minzoom"] == solid["minzoom"]
        assert outlines_by_band[band_name]["filter"] == ["==", ["get", "band"], band_name]
        if band_name == "urban":
            assert "maxzoom" not in outlines_by_band[band_name]
            assert "maxzoom" not in dashed
        else:
            assert outlines_by_band[band_name]["maxzoom"] == solid["maxzoom"]
            assert dashed["maxzoom"] == solid["maxzoom"]

    assert set(spec["theme_overrides"].keys()) == {"light", "dark"}
    assert spec["theme_overrides"]["light"]["routes"] == {"line-color": ["get", "stroke"]}
    assert spec["theme_overrides"]["dark"]["routes"] == {
        "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]]
    }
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
            if layer["metadata"]["jarrett:kind"] == "stop_dots-outline":
                assert layer["paint"]["line-width"] == ["+", ["get", "line_width"], 4.0]
            elif layer["metadata"]["jarrett:kind"] == "stop_dots-fill":
                assert layer["paint"]["line-width"] == ["+", ["get", "line_width"], 1.2]
            else:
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
    assert urban["layout"]["text-variable-anchor-offset"][0] == "match"
    assert urban["layout"]["text-max-width"] == 8.0
    assert urban["paint"]["text-color"] == "#0f172a"
    assert urban["paint"]["text-halo-color"] == "#fefefe"
    assert urban["paint"]["text-halo-width"] == 2.0


def test_overlay_single_zoom_band_omits_degenerate_text_size_interpolate():
    from ..config import BandConfig, JarrettConfig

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
    # A fixed 3 px gap, in ems of each tier's own font size.
    label_offsets = _anchor_offsets(label_layout["text-variable-anchor-offset"], "n")
    hub_offsets = _anchor_offsets(hub_layout["text-variable-anchor-offset"], "n")
    assert label_offsets["bottom"] == pytest.approx((0.0, -3.0 / 11.0), abs=1e-3)
    assert hub_offsets["bottom"] == pytest.approx((0.0, -3.0 / 13.0), abs=1e-3)
    # Diagonal anchors sit at the same radial distance.
    assert math.hypot(*label_offsets["bottom-left"]) == pytest.approx(3.0 / 11.0, abs=1e-3)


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


def test_overlay_dashed_layers_respect_custom_levels_and_classification_disabled():
    cfg_disabled = parse_config(
        {
            "classification": {"enabled": False},
            "bands": [{"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
        }
    )
    spec_disabled = build_overlay_spec(
        cfg_disabled, [cfg_disabled.resolve_band("urban")], [], None
    )
    disabled_routes = [
        layer
        for layer in spec_disabled["layers"]["under_labels"]
        if layer["metadata"]["jarrett:kind"] == "routes"
    ]
    assert [layer["id"] for layer in disabled_routes] == ["jarrett-routes-urban"]
    assert disabled_routes[0]["filter"] == ["==", ["get", "band"], "urban"]


def _eval_stop_dot_expr(expr, line_width: float, zoom: float) -> float:
    """Evaluate a restricted MapLibre numeric expression used for Stop Dot sizing."""
    if isinstance(expr, (int, float)):
        return float(expr)
    op = expr[0]
    if op == "get":
        assert expr[1] == "line_width"
        return float(line_width)
    if op == "+":
        return _eval_stop_dot_expr(expr[1], line_width, zoom) + _eval_stop_dot_expr(
            expr[2], line_width, zoom
        )
    if op == "/":
        return _eval_stop_dot_expr(expr[1], line_width, zoom) / _eval_stop_dot_expr(
            expr[2], line_width, zoom
        )
    if op == "*":
        return _eval_stop_dot_expr(expr[1], line_width, zoom) * _eval_stop_dot_expr(
            expr[2], line_width, zoom
        )
    if op == "interpolate":
        assert expr[1] == ["exponential", 2] and expr[2] == ["zoom"]
        z0, v0, z1, v1 = expr[3], expr[4], expr[5], expr[6]
        val0 = _eval_stop_dot_expr(v0, line_width, zoom)
        val1 = _eval_stop_dot_expr(v1, line_width, zoom)
        if zoom <= z0:
            return val0
        if zoom >= z1:
            return val1
        t = (2.0 ** (zoom - z0) - 1.0) / (2.0 ** (z1 - z0) - 1.0)
        return val0 + (val1 - val0) * t
    raise AssertionError(f"Unexpected expression: {expr!r}")


def test_overlay_stop_dots_sizing_z_order_gating_and_themes():
    cfg = parse_config(
        {
            "bands": [
                {"name": "city", "min_zoom": 11, "max_zoom": 13, "reference_zoom": 12},
                {"name": "urban", "min_zoom": 13, "max_zoom": 15, "reference_zoom": 14},
                {"name": "street", "min_zoom": 15, "max_zoom": 18, "reference_zoom": 15},
            ]
        }
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band(b) for b in cfg.bands], [], None)
    under = spec["layers"]["under_labels"]
    ids = [layer["id"] for layer in under]

    # Default: stop_dots only emitted for the most zoomed-in band (street).
    assert "jarrett-stop-dots-city" not in ids
    assert "jarrett-stop-dots-urban" not in ids
    assert "jarrett-stop-dots-street" in ids

    # Z-order: after all route layers (dashed and solid), before all station layers.
    last_route_idx = max(
        i for i, layer in enumerate(under) if layer["metadata"]["jarrett:kind"] == "routes"
    )
    stop_dot_idx = ids.index("jarrett-stop-dots-street")
    pill_outline_idx = ids.index("jarrett-stop-dots-pills-outline-street")
    pill_fill_idx = ids.index("jarrett-stop-dots-pills-fill-street")
    first_station_idx = min(
        i
        for i, layer in enumerate(under)
        if layer["metadata"]["jarrett:kind"].startswith("stations")
    )
    assert last_route_idx < stop_dot_idx < pill_outline_idx < pill_fill_idx < first_station_idx

    dot_layer = under[stop_dot_idx]
    assert dot_layer["type"] == "circle"
    assert dot_layer["source-layer"] == "stop_dots"
    assert dot_layer["filter"] == [
        "all",
        ["==", ["get", "band"], "street"],
        ["==", ["geometry-type"], "Point"],
    ]
    assert dot_layer["minzoom"] == 15
    assert "maxzoom" not in dot_layer
    assert dot_layer["paint"]["circle-color"] == "#ffffff"
    assert dot_layer["paint"]["circle-stroke-color"] == ["get", "stroke"]

    pill_outline = under[pill_outline_idx]
    pill_fill = under[pill_fill_idx]
    assert pill_outline["type"] == "line"
    assert pill_fill["type"] == "line"
    assert pill_outline["source-layer"] == "stop_dots"
    assert pill_fill["source-layer"] == "stop_dots"
    assert pill_outline["filter"] == [
        "all",
        ["==", ["get", "band"], "street"],
        ["==", ["geometry-type"], "LineString"],
    ]
    assert pill_fill["filter"] == pill_outline["filter"]
    assert pill_outline["layout"]["line-cap"] == "round"
    assert pill_fill["layout"]["line-cap"] == "round"
    assert pill_outline["metadata"]["jarrett:kind"] == "stop_dots-outline"
    assert pill_fill["metadata"]["jarrett:kind"] == "stop_dots-fill"
    pill_outer_expr = pill_outline["paint"]["line-width"]
    pill_inner_expr = pill_fill["paint"]["line-width"]
    for line_w in (6.0, 3.5, 2.5, 1.5):
        outer_w = _eval_stop_dot_expr(pill_outer_expr, line_w, 15.0)
        inner_w = _eval_stop_dot_expr(pill_inner_expr, line_w, 15.0)
        assert outer_w == pytest.approx(line_w + 4.0)
        assert inner_w == pytest.approx(line_w + 1.2)
        assert (outer_w - inner_w) / 2.0 == pytest.approx(1.4)
    assert _eval_stop_dot_expr(pill_outer_expr, 6.0, 17.0) == pytest.approx(40.0)
    assert _eval_stop_dot_expr(pill_outer_expr, 6.0, 18.0) == pytest.approx(40.0)
    assert _eval_stop_dot_expr(pill_inner_expr, 6.0, 17.0) == pytest.approx(28.8)
    assert _eval_stop_dot_expr(pill_inner_expr, 6.0, 18.0) == pytest.approx(28.8)

    radius_expr = dot_layer["paint"]["circle-radius"]
    stroke_expr = dot_layer["paint"]["circle-stroke-width"]

    # At Reference Zoom (15): outer_diameter = 2 * radius + stroke_width = line_width + 4.0 px.
    for line_w, expected_outer in ((6.0, 10.0), (3.5, 7.5), (2.5, 6.5), (1.5, 5.5)):
        r = _eval_stop_dot_expr(radius_expr, line_w, 15.0)
        sw = _eval_stop_dot_expr(stroke_expr, line_w, 15.0)
        assert sw == pytest.approx(1.4)
        assert 2.0 * r + sw == pytest.approx(expected_outer)

    # Doubles with zoom up to zoom 17, then clamps above 17 on the top band.
    r16 = _eval_stop_dot_expr(radius_expr, 6.0, 16.0)
    sw16 = _eval_stop_dot_expr(stroke_expr, 6.0, 16.0)
    assert sw16 == pytest.approx(2.8)
    assert 2.0 * r16 + sw16 == pytest.approx(20.0)

    r17 = _eval_stop_dot_expr(radius_expr, 6.0, 17.0)
    sw17 = _eval_stop_dot_expr(stroke_expr, 6.0, 17.0)
    r18 = _eval_stop_dot_expr(radius_expr, 6.0, 18.0)
    sw18 = _eval_stop_dot_expr(stroke_expr, 6.0, 18.0)
    assert 2.0 * r17 + sw17 == pytest.approx(40.0)
    assert r18 == pytest.approx(r17)
    assert sw18 == pytest.approx(sw17)

    # Light & dark theme overrides.
    assert spec["theme_overrides"]["light"]["stop_dots"] == {
        "circle-color": "#ffffff",
        "circle-stroke-color": ["get", "stroke"],
    }
    assert spec["theme_overrides"]["light"]["stop_dots-outline"] == {
        "line-color": ["get", "stroke"],
    }
    assert spec["theme_overrides"]["light"]["stop_dots-fill"] == {
        "line-color": "#ffffff",
    }
    assert spec["theme_overrides"]["dark"]["stop_dots"] == {
        "circle-color": "#0f172a",
        "circle-stroke-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
    }
    assert spec["theme_overrides"]["dark"]["stop_dots-outline"] == {
        "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
    }
    assert spec["theme_overrides"]["dark"]["stop_dots-fill"] == {
        "line-color": "#0f172a",
    }

    # Explicit stop_dots overrides work per band.
    cfg_override = parse_config(
        {
            "bands": [
                {
                    "name": "urban",
                    "min_zoom": 13,
                    "max_zoom": 15,
                    "reference_zoom": 14,
                    "stop_dots": True,
                },
                {
                    "name": "street",
                    "min_zoom": 15,
                    "max_zoom": 18,
                    "reference_zoom": 15,
                    "stop_dots": False,
                },
            ]
        }
    )
    override_spec = build_overlay_spec(
        cfg_override, [cfg_override.resolve_band(b) for b in cfg_override.bands], [], None
    )
    override_ids = [layer["id"] for layer in override_spec["layers"]["under_labels"]]
    assert "jarrett-stop-dots-urban" in override_ids
    assert "jarrett-stop-dots-street" not in override_ids
    # Non-top band scales smoothly across [min_zoom, max_zoom] (0.5x at 13, 1x at 14, 2x at 15).
    urban_dot = next(
        layer for layer in override_spec["layers"]["under_labels"] if layer["id"] == "jarrett-stop-dots-urban"
    )
    assert urban_dot["maxzoom"] == 15
    ur13 = _eval_stop_dot_expr(urban_dot["paint"]["circle-radius"], 6.0, 13.0)
    usw13 = _eval_stop_dot_expr(urban_dot["paint"]["circle-stroke-width"], 6.0, 13.0)
    assert 2.0 * ur13 + usw13 == pytest.approx(5.0)
    ur15 = _eval_stop_dot_expr(urban_dot["paint"]["circle-radius"], 6.0, 15.0)
    usw15 = _eval_stop_dot_expr(urban_dot["paint"]["circle-stroke-width"], 6.0, 15.0)
    assert 2.0 * ur15 + usw15 == pytest.approx(20.0)

    cfg_custom = parse_config(
        {
            "service_levels": [
                {
                    "name": "express-rush",
                    "max_headway": 15.0,
                    "width": 4.0,
                    "color": "123456",
                    "dash": [4.0, 2.0],
                },
                {
                    "name": "peak-only",
                    "dash": [2.0, 1.0, 0.5, 1.0],
                },
            ],
            "bands": [{"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
        }
    )
    spec_custom = build_overlay_spec(
        cfg_custom, [cfg_custom.resolve_band("urban")], [], None
    )
    custom_routes = {
        layer["id"]: layer
        for layer in spec_custom["layers"]["under_labels"]
        if layer["metadata"]["jarrett:kind"] == "routes"
    }
    assert list(custom_routes.keys()) == [
        "jarrett-routes-urban-express-rush",
        "jarrett-routes-urban-peak-only",
        "jarrett-routes-urban",
    ]
    assert custom_routes["jarrett-routes-urban"]["filter"] == [
        "all",
        ["==", ["get", "band"], "urban"],
        [
            "any",
            ["==", ["get", "taper"], True],
            [
                "!",
                [
                    "in",
                    ["coalesce", ["get", "service_level"], ""],
                    ["literal", ["express-rush", "peak-only"]],
                ],
            ],
        ],
    ]
    assert custom_routes["jarrett-routes-urban-express-rush"]["layout"]["line-cap"] == "butt"
    assert custom_routes["jarrett-routes-urban-express-rush"]["layout"]["line-sort-key"] == [
        "coalesce",
        ["get", "sort_key"],
        0,
    ]
    assert custom_routes["jarrett-routes-urban"]["layout"]["line-sort-key"] == [
        "coalesce",
        ["get", "sort_key"],
        0,
    ]
    assert custom_routes["jarrett-routes-urban-express-rush"]["paint"]["line-dasharray"] == [
        4.0,
        2.0,
    ]
    assert custom_routes["jarrett-routes-urban-peak-only"]["layout"]["line-cap"] == "butt"
    assert custom_routes["jarrett-routes-urban-peak-only"]["paint"]["line-dasharray"] == [
        2.0,
        1.0,
        0.5,
        1.0,
    ]

    # Setting dash = [] makes peak-only solid and drops all dashed layers.
    cfg_solid = parse_config(
        {
            "service_levels": [{"name": "peak-only", "dash": []}],
            "bands": [{"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
        }
    )
    spec_solid = build_overlay_spec(
        cfg_solid, [cfg_solid.resolve_band("urban")], [], None
    )
    solid_routes = [
        layer
        for layer in spec_solid["layers"]["under_labels"]
        if layer["metadata"]["jarrett:kind"] == "routes"
    ]
    assert [layer["id"] for layer in solid_routes] == ["jarrett-routes-urban"]
    assert solid_routes[0]["filter"] == ["==", ["get", "band"], "urban"]
