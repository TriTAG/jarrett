"""Unit tests for MapLibre overlay spec generation."""

from __future__ import annotations

import json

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
        *(["labels"] * (3 * 2 * len(_ANCHOR_CLASSES))),
    ]
    expected_label_ids = [
        f"jarrett-labels-{band_name}{hub_suffix}-{cls}"
        for band_name in ("metro", "city", "urban")
        for hub_suffix in ("", "-hub")
        for cls in _ANCHOR_CLASSES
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
        assert layout["icon-rotation-alignment"] == "viewport"
        assert layout["text-rotation-alignment"] == "viewport"
        assert layout["icon-allow-overlap"] is False
        assert layout["text-allow-overlap"] is False
        assert layout["text-field"] == ["get", "label"]
        assert layout["text-size"][0] == "interpolate"
        assert layout["text-size"][3] < layout["text-size"][5]
        assert paint["icon-color"] == ["get", "color"]
        assert paint["icon-halo-color"] == "#ffffff"
        assert paint["text-color"] == ["get", "text_color"]

        # Every hub layer must come after every non-hub layer (including non-hub circle stops)
        # so hub labels always win MapLibre reverse-order symbol collisions.
        max_non_hub_idx = max(
            over_ids.index(f"jarrett-labels-{band_name}-{c}") for c in _ANCHOR_CLASSES
        )
        min_hub_idx = min(
            over_ids.index(f"jarrett-labels-{band_name}-hub-{c}") for c in _ANCHOR_CLASSES
        )
        assert min_hub_idx > max_non_hub_idx

        for is_hub, hub_suffix, expected_font, expected_font_size in (
            (False, "", ["Noto Sans Regular"], 11.0),
            (True, "-hub", ["Noto Sans Bold"], 13.0),
        ):
            expected_hub_filter = (
                ["==", ["get", "is_hub"], True]
                if is_hub
                else ["!=", ["get", "is_hub"], True]
            )
            for cls_name in _ANCHOR_CLASSES:
                lbl = labels_by_id[f"jarrett-labels-{band_name}{hub_suffix}-{cls_name}"]
                assert lbl["type"] == "symbol"
                assert lbl["source"] == "jarrett"
                assert lbl["source-layer"] == "labels"
                assert lbl["filter"] == [
                    "all",
                    ["==", ["get", "band"], band_name],
                    expected_hub_filter,
                    ["==", ["coalesce", ["get", "anchor_class"], "circle"], cls_name],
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
                assert "text-variable-anchor-offset" not in lbl_layout
                expected_first = expected_first_anchors[cls_name]
                assert lbl_layout["text-variable-anchor"][: len(expected_first)] == expected_first
                assert len(lbl_layout["text-variable-anchor"]) == 8
                radial = lbl_layout["text-radial-offset"]
                assert radial[0] == "interpolate"
                assert radial[1] == ["exponential", 2]
                assert radial[2] == ["zoom"]
                assert radial[3] == min_z
                assert radial[4][2] == round(expected_font_size * 0.9, 2)
                if max_z is None:
                    # Top multi-zoom band uses 3 stops: min_z, band max_zoom, overzoom end_z.
                    assert len(radial) == 9
                    assert radial[5] == 17
                    assert radial[6][2] == expected_font_size
                    assert radial[7] == end_z
                    assert radial[8][2] == expected_font_size
                else:
                    assert len(radial) == 7
                    assert radial[5] == end_z
                    assert radial[6][2] == expected_font_size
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


def test_line_width_expression_avoids_degenerate_stops_at_reference_zoom():
    assert build_line_width_expression(13, 14.0) == [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        13,
        ["*", ["get", "stroke-width"], 0.5],
        14.0,
        ["get", "stroke-width"],
    ]
    assert build_line_width_expression(13, 13.0) == ["get", "stroke-width"]
    assert build_line_width_expression(15, 14.0) == ["get", "stroke-width"]

    cfg = JarrettConfig(
        output=OutputConfig(pmtiles="map.pmtiles", max_tile_zoom=15),
        bands=(BandConfig(name="flat", min_zoom=14, max_zoom=17, reference_zoom=14.0),),
    )
    spec = build_overlay_spec(cfg, [cfg.resolve_band("flat")], [], (-80.5, 43.4, -80.4, 43.5))
    for layer in spec["layers"]["under_labels"]:
        if "line-width" in layer["paint"]:
            assert layer["paint"]["line-width"] == ["get", "stroke-width"]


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
            f"jarrett-labels-{band_name}{hub_suffix}-{cls}"
            for band_name in ("region", "metro", "urban")
            for hub_suffix in ("", "-hub")
            for cls in _ANCHOR_CLASSES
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
        *(f"jarrett-labels-metro-hub-{cls}" for cls in _ANCHOR_CLASSES),
        *(
            f"jarrett-labels-urban{hub_suffix}-{cls}"
            for hub_suffix in ("", "-hub")
            for cls in _ANCHOR_CLASSES
        ),
    ]
    urban = over[len(_ANCHOR_CLASSES)]
    assert urban["id"] == "jarrett-labels-urban-ew"
    assert urban["layout"]["text-radial-offset"][0] == "interpolate"
    assert urban["layout"]["text-max-width"] == 8.0
    assert urban["paint"]["text-color"] == "#0f172a"
    assert urban["paint"]["text-halo-color"] == "#fefefe"
    assert urban["paint"]["text-halo-width"] == 2.0


def test_overlay_single_zoom_band_omits_degenerate_text_size_interpolate():
    from ..config import BandConfig, JarrettConfig
    from ..overlay import build_label_radial_offset_expression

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
    label_layout = by_id["jarrett-labels-single-ew"]["layout"]
    hub_layout = by_id["jarrett-labels-single-hub-ew"]["layout"]
    assert isinstance(shield_size, float)
    assert label_layout["text-size"] == 11.0
    assert hub_layout["text-size"] == 13.0
    assert label_layout["text-radial-offset"][0] == "interpolate"
    assert label_layout["text-radial-offset"][3] == 14
    assert label_layout["text-radial-offset"][5] == 18
    assert label_layout["text-radial-offset"][4][2] == 11.0
    assert hub_layout["text-radial-offset"][4][2] == 13.0
    # Top band respects max_tile_zoom above default overzoom max zoom (18).
    over_max = build_label_radial_offset_expression(
        cfg.bands[0], 11.0, is_top=True, max_tile_zoom=19
    )
    assert over_max[5] == 19
    # Non-top single-zoom band with reference_zoom == min_zoom omits degenerate interpolate.
    non_top_radial = build_label_radial_offset_expression(
        cfg.bands[0], 11.0, is_top=False
    )
    assert non_top_radial[0] == "/"
    assert non_top_radial[2] == 11.0
    # Non-top single-zoom band with reference_zoom != min_zoom scales base_px directly.
    shifted_band = BandConfig(name="shifted", min_zoom=13, max_zoom=13, reference_zoom=14.0)
    shifted_radial = build_label_radial_offset_expression(shifted_band, 11.0, is_top=False)
    assert shifted_radial[0] == "/"
    assert shifted_radial[1][0] == "*"
    assert shifted_radial[1][2] == 0.5
    assert shifted_radial[2] == 11.0
