"""Unit tests for jarret.config TOML schema, validation, and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ..config import (
    DEFAULT_BANDS,
    DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN,
    BandConfig,
    ConfigError,
    Dimension,
    JarrettConfig,
    OverlayConfig,
    PackagerConfig,
    RoundaboutFilter,
    RouteShieldStyle,
    RouteStyleRule,
    StationLabelStyle,
    TopologyConfig,
    load_config,
    parse_config,
)
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig


def test_parse_empty_config_uses_defaults():
    cfg = parse_config({})
    assert cfg == JarrettConfig()
    assert cfg.inputs.feeds == ()
    assert cfg.inputs.roads is None
    assert cfg.output.geojson is None
    assert cfg.style.thickness == 3.0
    assert cfg.style.min_radius == 3.0
    assert cfg.style.route_rules == ()


def test_load_config_resolves_relative_paths_against_config_dir(tmp_path):
    sub = tmp_path / "cities" / "grt"
    sub.mkdir(parents=True)
    cfg_file = sub / "jarrett.toml"
    cfg_file.write_text(
        """
[inputs]
feeds = ["https://example.com/feed.zip", "local/gtfs.zip"]
roads = "data/Roads.geojson.json"

[output]
geojson = "out/map.geojson"

[cache]
topology_dir = "cache/topo"
gtfs_dir = "cache/gtfs"
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.inputs.feeds == (
        "https://example.com/feed.zip",
        os.path.normpath(str(sub / "local/gtfs.zip")),
    )
    assert cfg.inputs.roads == os.path.normpath(str(sub / "data/Roads.geojson.json"))
    assert cfg.output.geojson == os.path.normpath(str(sub / "out/map.geojson"))
    assert cfg.cache.topology_dir == os.path.normpath(str(sub / "cache/topo"))
    assert cfg.cache.gtfs_dir == os.path.normpath(str(sub / "cache/gtfs"))


def test_roundabout_filter_include_and_exclude():
    rf = RoundaboutFilter(
        include=({"Roundabout": "Yes"}, {"CartoClass": "Roundabout"}),
        exclude=({"LifeStatus": "Retired"},),
    )
    assert rf.matches({"Roundabout": "Yes"})
    assert rf.matches({"CartoClass": "Roundabout"})
    assert not rf.matches({"Roundabout": "Yes", "LifeStatus": "Retired"})
    assert not rf.matches({"CartoClass": "Arterial"})

    # No include rules -> everything not excluded matches.
    rf_open = RoundaboutFilter(exclude=({"Retired": True},))
    assert rf_open.matches({"name": "Any"})
    assert not rf_open.matches({"Retired": True})


def test_legacy_keys_raise_descriptive_migration_errors():
    with pytest.raises(ConfigError, match=r"\[\[bands\]\].*reference_zoom = 14"):
        parse_config({"style": {"zoom": 15}})

    with pytest.raises(ConfigError, match=r"cache\.topology_dir"):
        parse_config({"cache": {"topology_file": "jarret.pickle"}})

    with pytest.raises(ConfigError, match=r"route_groups"):
        parse_config({"style": {"route_rules": [{"routes": ["7"], "width": 6}]}})

    with pytest.raises(ConfigError, match=r"route_groups"):
        parse_config({"style": {"route_rules": [{"route_types": [2], "width": 6}]}})


def test_strict_validation_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"unknown_section": {}})

    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"style": {"bogus": 1}})

    with pytest.raises(ConfigError, match="both 'width' and 'width_multiplier'"):
        parse_config(
            {
                "route_groups": {"rapid": {"routes": ["7"]}},
                "style": {
                    "route_rules": [{"groups": ["rapid"], "width": 6, "width_multiplier": 2}]
                },
            }
        )

    with pytest.raises(ConfigError, match="must set at least one"):
        parse_config(
            {
                "route_groups": {"rapid": {"routes": ["7"]}},
                "style": {"route_rules": [{"groups": ["rapid"]}]},
            }
        )

    with pytest.raises(ConfigError, match="Invalid numeric range"):
        parse_config({"route_groups": {"bad": {"routes": ["299-200"]}}})

    with pytest.raises(ConfigError, match="Expected a number"):
        parse_config({"style": {"thickness": True}})

    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"stations": {"directional_suffix_pattern": "["}})

    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"stations": {"connecting_bus_suffix_pattern": "["}})

    with pytest.raises(ConfigError, match="Expected a string"):
        parse_config({"stations": {"connecting_bus_suffix_pattern": 123}})


def test_connecting_bus_suffix_pattern_default_and_override():
    default_cfg = parse_config({})
    assert (
        default_cfg.stations.connecting_bus_suffix_pattern
        == DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN
    )

    custom_cfg = parse_config(
        {"stations": {"connecting_bus_suffix_pattern": r"\s+Shuttle\s*$"}}
    )
    assert custom_cfg.stations.connecting_bus_suffix_pattern == r"\s+Shuttle\s*$"

    with pytest.raises(ConfigError, match="2-element list"):
        parse_config({"graph": {"manual_interlines": [["301"]]}})


def test_inputs_service_date_validation_and_toml_date():
    import datetime

    assert parse_config({}).inputs.service_date is None
    assert parse_config({"inputs": {"service_date": "2026-12-14"}}).inputs.service_date == "2026-12-14"
    assert (
        parse_config({"inputs": {"service_date": datetime.date(2027, 1, 11)}}).inputs.service_date
        == "2027-01-11"
    )
    for bad in (
        "2026-02-30",
        "20261214",
        "2026-W51-1",
        "bad-date",
        datetime.datetime(2026, 12, 14, 9, 0),
        True,
        20261214,
    ):
        with pytest.raises(ConfigError, match="inputs.service_date"):
            parse_config({"inputs": {"service_date": bad}})


def test_config_module_does_not_import_gtfs_or_gtfs_kit():
    import ast

    cfg_path = Path(__file__).resolve().parents[1] / "config.py"
    tree = ast.parse(cfg_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "gtfs_kit"
                assert not alias.name.endswith(".gtfs")
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in {"gtfs", "gtfs_kit"}


def test_checked_in_grt_jarrett_toml_loads_cleanly():
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "jarrett.toml")
    assert len(cfg.inputs.feeds) == 2
    assert cfg.graph.manual_interlines == (("301", "302"),)
    assert cfg.stations.routes == ("ion",)
    assert cfg.style.min_radius == 2.9
    assert len(cfg.style.route_rules) == 1
    assert cfg.style.route_rules[0] == RouteStyleRule(
        groups=("rapid",), width_multiplier=2.0
    )


def test_dimension_validation_and_to_metres():
    assert Dimension(2.5, "px").to_metres(4.0) == 10.0
    assert Dimension(50.0, "m").to_metres(4.0) == 50.0
    with pytest.raises(ConfigError, match="unit"):
        Dimension(1.0, "km")
    with pytest.raises(ConfigError, match="finite"):
        Dimension(float("nan"), "px")


def test_output_packager_overlay_and_cache_topology_dir(tmp_path):
    default_cfg = parse_config({})
    assert default_cfg.output.pmtiles is None
    assert default_cfg.output.geojson is None
    assert default_cfg.output.max_tile_zoom == 15
    assert default_cfg.output.packager == PackagerConfig(detail=12)
    assert default_cfg.output.overlay == OverlayConfig()
    assert default_cfg.cache.topology_dir == ".topology_cache"

    pmtiles_only = parse_config({"output": {"pmtiles": "out/map.pmtiles"}})
    assert pmtiles_only.output.pmtiles == "out/map.pmtiles"
    assert pmtiles_only.output.geojson is None

    sub = tmp_path / "run"
    sub.mkdir()
    cfg_file = sub / "jarrett.toml"
    cfg_file.write_text(
        """
[output]
pmtiles = "out/map.pmtiles"
geojson = "out/map.geojson"
max_tile_zoom = 14

[output.packager]
detail = 13

[output.overlay]
path = "out/map.overlay.json"
basemap = "dark"
glyphs_fallback = "https://fonts.example.com/{fontstack}/{range}.pbf"
before_layer = "place_label"
hide_basemap_transit = false
hide_basemap_road_shields = false
street_names_below_overlay = false

[cache]
topology_dir = "cache/topo"
gtfs_dir = "cache/gtfs"
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.output.pmtiles == os.path.normpath(str(sub / "out/map.pmtiles"))
    assert cfg.output.geojson == os.path.normpath(str(sub / "out/map.geojson"))
    assert cfg.output.max_tile_zoom == 14
    assert cfg.output.packager == PackagerConfig(detail=13)
    assert cfg.output.overlay == OverlayConfig(
        path=os.path.normpath(str(sub / "out/map.overlay.json")),
        basemap="dark",
        glyphs_fallback="https://fonts.example.com/{fontstack}/{range}.pbf",
        before_layer="place_label",
        hide_basemap_transit=False,
        hide_basemap_road_shields=False,
        street_names_below_overlay=False,
    )
    assert cfg.cache.topology_dir == os.path.normpath(str(sub / "cache/topo"))

    with pytest.raises(ConfigError, match="detail"):
        parse_config({"output": {"packager": {"detail": 0}}})
    with pytest.raises(ConfigError, match="non-negative"):
        parse_config({"output": {"max_tile_zoom": -1}})
    with pytest.raises(ConfigError, match="boolean"):
        parse_config({"output": {"overlay": {"hide_basemap_transit": "yes"}}})
    with pytest.raises(ConfigError, match="boolean"):
        parse_config({"output": {"overlay": {"hide_basemap_road_shields": "yes"}}})
    with pytest.raises(ConfigError, match="boolean"):
        parse_config({"output": {"overlay": {"street_names_below_overlay": "yes"}}})


def test_topology_dimensions_mutual_exclusion_and_px_defaults():
    assert parse_config({}).topology == TopologyConfig(
        thickness=Dimension(2.3, "px"),
        min_inner_perimeter=Dimension(43.0, "px"),
        turn_threshold=10.0,
        scope=Dimension(10.0, "px"),
        merge_gap=Dimension(5.8, "px"),
        increment=Dimension(14.5, "px"),
        carriageway_gap=Dimension(50.0, "m"),
    )

    cfg = parse_config(
        {
            "topology": {
                "thickness": 2.3,
                "min_inner_perimeter_m": 150.0,
                "turn_threshold": 12.0,
                "scope": 10.0,
                "merge_gap": 0.0,
                "increment_m": 50.0,
            }
        }
    )
    assert cfg.topology == TopologyConfig(
        thickness=Dimension(2.3, "px"),
        min_inner_perimeter=Dimension(150.0, "m"),
        turn_threshold=12.0,
        scope=Dimension(10.0, "px"),
        merge_gap=Dimension(0.0, "px"),
        increment=Dimension(50.0, "m"),
    )
    resolved = cfg.topology.resolve_metres(pixel_size=4.0)
    assert resolved.thickness == pytest.approx(9.2)
    assert resolved.min_inner_perimeter == 150.0
    assert resolved.turn_threshold == 12.0
    assert resolved.scope == 40.0
    assert resolved.merge_gap == 0.0
    assert resolved.increment == 50.0

    assert resolved.carriageway_gap == 50.0
    assert resolved.base_scope == pytest.approx(54.6)

    off = parse_config({"topology": {"carriageway_gap": 0.0}})
    assert off.topology.resolve_metres(pixel_size=4.0).base_scope == 40.0
    in_px = parse_config({"topology": {"carriageway_gap": 10.0}})
    assert in_px.topology.resolve_metres(pixel_size=4.0).carriageway_gap == 40.0
    with pytest.raises(ConfigError, match="carriageway_gap"):
        parse_config(
            {
                "bands": [
                    {
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "topology": {"carriageway_gap": 10.0},
                    }
                ]
            }
        )

    with pytest.raises(ConfigError, match="Cannot specify both 'thickness' and 'thickness_m'"):
        parse_config({"topology": {"thickness": 2.3, "thickness_m": 8.0}})

    repo_root = Path(__file__).resolve().parents[2]
    grt = load_config(repo_root / "jarrett.toml")
    assert grt.topology.thickness == Dimension(2.3, "px")
    assert grt.topology.resolve_metres(pixel_size=4.0).thickness == pytest.approx(9.2)
    grt_meta = {
        "301": {"route_id": "301", "route_short_name": "301", "route_type": 0},
        "302": {"route_id": "302", "route_short_name": "302", "route_type": 3},
        "3011": {"route_id": "3011", "route_short_name": "3011", "route_type": 3},
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
        "201": {"route_id": "201", "route_short_name": "201", "route_type": 3},
        "299": {"route_id": "299", "route_short_name": "299", "route_type": 3},
        "6": {"route_id": "6", "route_short_name": "6", "route_type": 3},
    }
    grt_resolved = ResolvedRouteGroups.from_metadata(grt.route_groups, grt_meta)
    assert grt_resolved.members(("ion",)) == frozenset({"301", "302"})
    assert grt_resolved.members(("regular",)) == frozenset({"301", "302", "7", "201", "299", "6"})
    assert grt_resolved.members(("rapid",)) == frozenset({"301", "302", "7", "201", "299"})
    assert grt.output.max_tile_zoom == 16
    grt_bands = {b.name: b for b in grt.bands}
    assert (grt_bands["urban"].min_zoom, grt_bands["urban"].max_zoom, grt_bands["urban"].reference_zoom) == (13, 15, 14)
    assert (grt_bands["street"].min_zoom, grt_bands["street"].max_zoom, grt_bands["street"].reference_zoom) == (15, 18, 15)
    assert grt_bands["street"].topology_from == "urban"

    ml = load_config(repo_root / "examples" / "metrolinx.toml")
    assert ml.topology.thickness == Dimension(3.6, "px")
    ml_meta = {
        "LW": {"route_id": "LW", "route_short_name": "LW", "route_type": 2},
        "UP": {"route_id": "UP", "route_short_name": "UP", "route_type": 2},
        "40": {"route_id": "40", "route_short_name": "40", "route_type": 3},
    }
    ml_resolved = ResolvedRouteGroups.from_metadata(ml.route_groups, ml_meta)
    assert ml_resolved.members(("rail",)) == frozenset({"LW", "UP"})
    assert ml.output.max_tile_zoom == 16
    ml_bands = {b.name: b for b in ml.bands}
    assert (ml_bands["urban"].min_zoom, ml_bands["urban"].max_zoom, ml_bands["urban"].reference_zoom) == (13, 15, 14)
    assert (ml_bands["street"].min_zoom, ml_bands["street"].max_zoom, ml_bands["street"].reference_zoom) == (15, 18, 15)
    assert ml_bands["street"].topology_from == "urban"


def test_route_groups_station_label_shield_and_route_rule_groups():
    cfg = parse_config(
        {
            "route_groups": {
                "ion": {"routes": ["301", "302"]},
                "rail_all": {"route_types": [2]},
                "up": {"routes": ["UP"]},
                "not_up": {"none_of": ["up"]},
                "rail": {"all_of": ["rail_all", "not_up"]},
                "go": {"agencies": ["GO"]},
                "rapid": {"any_of": ["ion", "rail"]},
            },
            "stations": {
                "routes": ["ion"],
                "min_spacing": 48.0,
                "priority": ["Central Station"],
                "route_weights": {"rapid": 3.0},
            },
            "style": {
                "station_label": {
                    "strip_patterns": [r"\s+Station$"],
                    "name_overrides": {"Central Station": "Central"},
                    "font_size": 12.0,
                    "hub_font_size": 14.0,
                    "text_color": "0f172a",
                    "halo_color": "#f8fafc",
                    "halo_width": 2.0,
                    "max_width": 12.0,
                },
                "route_shield": {
                    "label_overrides": {"301": "ION"},
                    "font_size": 9.5,
                    "spacing": 250.0,
                    "casing_color": "ffffff",
                    "casing_width": 1.5,
                    "padding": 2.5,
                },
                "route_rules": [
                    {"groups": ["rapid"], "width_multiplier": 2.0},
                    {"groups": ["ion"], "color": "0070cc"},
                ],
            },
        }
    )
    assert cfg.route_groups == {
        "ion": RouteGroupConfig(routes=("301", "302")),
        "rail_all": RouteGroupConfig(route_types=(2,)),
        "up": RouteGroupConfig(routes=("UP",)),
        "not_up": RouteGroupConfig(none_of=("up",)),
        "rail": RouteGroupConfig(all_of=("rail_all", "not_up")),
        "go": RouteGroupConfig(agencies=("GO",)),
        "rapid": RouteGroupConfig(any_of=("ion", "rail")),
    }
    assert cfg.stations.min_spacing == 48.0
    assert cfg.stations.priority == ("Central Station",)
    assert cfg.stations.route_weights == {"rapid": 3.0}
    assert cfg.style.station_label == StationLabelStyle(
        strip_patterns=(r"\s+Station$",),
        name_overrides={"Central Station": "Central"},
        font_size=12.0,
        hub_font_size=14.0,
        text_color="#0f172a",
        halo_color="#f8fafc",
        halo_width=2.0,
        max_width=12.0,
    )
    assert cfg.style.route_shield == RouteShieldStyle(
        label_overrides={"301": "ION"},
        font_size=9.5,
        spacing=250.0,
        casing_color="#ffffff",
        casing_width=1.5,
        padding=2.5,
    )
    assert cfg.style.route_rules == (
        RouteStyleRule(groups=("rapid",), width_multiplier=2.0),
        RouteStyleRule(groups=("ion",), color="0070cc"),
    )

    with pytest.raises(ConfigError, match="Cannot redefine reserved"):
        parse_config({"route_groups": {"all": {"routes": ["1"]}}})
    with pytest.raises(ConfigError, match="exactly one selector key"):
        parse_config({"route_groups": {"empty": {}}})
    with pytest.raises(ConfigError, match="only one selector key"):
        parse_config({"route_groups": {"multi": {"routes": ["1"], "agencies": ["GO"]}}})
    for key in ("routes", "route_types", "agencies", "any_of", "all_of", "none_of"):
        with pytest.raises(ConfigError, match="non-empty list"):
            parse_config({"route_groups": {"bad": {key: []}}})
    with pytest.raises(ConfigError, match="any_of"):
        parse_config({"route_groups": {"bad": {"include": ["a"]}}})
    with pytest.raises(ConfigError, match="none_of"):
        parse_config({"route_groups": {"bad": {"exclude": ["a"]}}})
    with pytest.raises(ConfigError, match="none_of"):
        parse_config({"route_groups": {"bad": {"exclude_routes": ["1"]}}})
    with pytest.raises(ConfigError, match="none_of"):
        parse_config({"route_groups": {"bad": {"exclude_route_types": [3]}}})
    with pytest.raises(ConfigError, match="cycle"):
        parse_config(
            {"route_groups": {"a": {"any_of": ["b"]}, "b": {"any_of": ["a"]}}}
        )
    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"style": {"station_label": {"strip_patterns": ["["]}}})
    with pytest.raises(ConfigError, match="non-empty list"):
        parse_config({"style": {"route_rules": [{"groups": [], "width": 5.0}]}})
    with pytest.raises(ConfigError, match="groups"):
        parse_config({"style": {"route_rules": [{"width": 5.0}]}})
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"style": {"route_rules": [{"groups": ["nope"], "width": 5.0}]}})
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"stations": {"route_weights": {"nope": 2.0}}})
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"stations": {"routes": ["nope"]}})


def test_default_bands_and_validation_rules():
    assert [(b.min_zoom, b.max_zoom, b.reference_zoom) for b in parse_config({}).bands] == [
        (7, 9, 8),
        (9, 11, 10),
        (11, 13, 12),
        (13, 17, 14),
    ]
    assert parse_config({}).bands == DEFAULT_BANDS
    assert all(isinstance(b, BandConfig) for b in DEFAULT_BANDS)

    ordered = parse_config(
        {
            "bands": [
                {"min_zoom": 11, "max_zoom": 15, "reference_zoom": 12},
                {"min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
            ]
        }
    )
    assert [b.name for b in ordered.bands] == ["z9-11", "z11-15"]

    bad_cases = [
        ({"bands": []}, "at least one band"),
        ({"bands": [{"min_zoom": 11, "max_zoom": 11, "reference_zoom": 11}]}, "min_zoom < max_zoom"),
        ({"bands": [{"min_zoom": 9, "max_zoom": 11, "reference_zoom": 12}]}, "reference_zoom"),
        (
            {
                "bands": [
                    {"name": "dup", "min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
                    {"name": "dup", "min_zoom": 11, "max_zoom": 13, "reference_zoom": 12},
                ]
            },
            "Duplicate band name",
        ),
        (
            {
                "bands": [
                    {"min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
                    {"min_zoom": 12, "max_zoom": 14, "reference_zoom": 13},
                ]
            },
            "contiguous",
        ),
        (
            {
                "output": {"max_tile_zoom": 12},
                "bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
            },
            "max_tile_zoom",
        ),
        (
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "labels": "some"}]},
            "labels",
        ),
        (
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "shields": "some"}]},
            "shields",
        ),
    ]
    for data, pattern in bad_cases:
        with pytest.raises(ConfigError, match=pattern):
            parse_config(data)


def test_per_band_overrides_resolve_band_and_group_validation():
    cfg = parse_config(
        {
            "route_groups": {"ion": {"routes": ["301", "302"]}, "rail": {"route_types": [2]}},
            "topology": {"thickness": 2.3, "min_inner_perimeter_m": 150.0, "scope": 10.0},
            "stations": {"routes": ["ion"], "extra": ["Central"], "route_weights": {"ion": 3.0}},
            "style": {"thickness": 3.0, "spacing": 1.0, "station_marker": {"stroke_width": 2.0}},
            "bands": [
                {
                    "name": "regional",
                    "min_zoom": 9,
                    "max_zoom": 11,
                    "reference_zoom": 10,
                    "routes": ["ion"],
                    "labels": "priority",
                    "shields": ["rail"],
                    "style": {"thickness": 4.0, "station_marker": {"stroke_width": 1.5}},
                    "stations": {"min_spacing": 48.0, "route_weights": {"rail": 5.0}},
                    "topology": {"thickness_m": 50.0, "min_inner_perimeter": 40.0},
                },
                {"name": "urban", "min_zoom": 11, "max_zoom": 17, "reference_zoom": 14},
            ],
        }
    )
    reg = cfg.resolve_band("regional")
    assert reg.style.thickness == 4.0
    assert reg.style.spacing == 1.0
    assert reg.style.station_marker.stroke_width == 1.5
    assert reg.stations.extra == ("Central",)
    assert reg.stations.min_spacing == 48.0
    assert reg.stations.route_weights == {"rail": 5.0}
    assert reg.topology.thickness == Dimension(50.0, "m")
    assert reg.topology.min_inner_perimeter == Dimension(40.0, "px")
    assert reg.topology.resolve_metres(4.0).min_inner_perimeter == 160.0
    assert cfg.resolve_band(cfg.bands[1]).topology.min_inner_perimeter == Dimension(150.0, "m")

    with pytest.raises(ConfigError, match="Unknown band"):
        cfg.resolve_band("missing")
    with pytest.raises(ConfigError, match="Cannot specify both 'scope' and 'scope_m'"):
        parse_config(
            {
                "bands": [
                    {
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "topology": {"scope": 10.0, "scope_m": 35.0},
                    }
                ]
            }
        )
    for band_patch in (
        {"routes": ["nope"]},
        {"shields": ["nope"]},
        {"stations": {"routes": ["nope"]}},
        {"stations": {"route_weights": {"nope": 2.0}}},
    ):
        with pytest.raises(ConfigError, match="Unknown Route Group"):
            parse_config({"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, **band_patch}]})


def test_band_topology_from_parsing_and_validation():
    cfg = parse_config(
        {
            "output": {"max_tile_zoom": 16},
            "bands": [
                {
                    "name": "urban",
                    "min_zoom": 13,
                    "max_zoom": 15,
                    "reference_zoom": 14,
                },
                {
                    "name": "street",
                    "min_zoom": 15,
                    "max_zoom": 17,
                    "reference_zoom": 16,
                    "topology_from": "urban",
                },
            ],
        }
    )
    by_name = {b.name: b for b in cfg.bands}
    assert by_name["urban"].topology_from is None
    assert by_name["street"].topology_from == "urban"

    bad_cases = [
        (
            {
                "bands": [
                    {
                        "name": "urban",
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "topology_from": "   ",
                    }
                ]
            },
            "must be non-empty",
        ),
        (
            {
                "output": {"max_tile_zoom": 16},
                "bands": [
                    {"name": "urban", "min_zoom": 13, "max_zoom": 15, "reference_zoom": 14},
                    {
                        "name": "street",
                        "min_zoom": 15,
                        "max_zoom": 17,
                        "reference_zoom": 16,
                        "topology_from": "missing",
                    },
                ],
            },
            r"unknown band 'missing'.*urban, street",
        ),
        (
            {
                "bands": [
                    {
                        "name": "urban",
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "topology_from": "urban",
                    }
                ]
            },
            "cannot reference itself",
        ),
        (
            {
                "output": {"max_tile_zoom": 16},
                "bands": [
                    {"name": "a", "min_zoom": 11, "max_zoom": 13, "reference_zoom": 12},
                    {
                        "name": "b",
                        "min_zoom": 13,
                        "max_zoom": 15,
                        "reference_zoom": 14,
                        "topology_from": "a",
                    },
                    {
                        "name": "c",
                        "min_zoom": 15,
                        "max_zoom": 17,
                        "reference_zoom": 16,
                        "topology_from": "b",
                    },
                ],
            },
            r"cannot chain topology_from='b'",
        ),
        (
            {
                "output": {"max_tile_zoom": 16},
                "bands": [
                    {"name": "urban", "min_zoom": 13, "max_zoom": 15, "reference_zoom": 14},
                    {
                        "name": "street",
                        "min_zoom": 15,
                        "max_zoom": 17,
                        "reference_zoom": 16,
                        "topology_from": "urban",
                        "topology": {"scope": 12.0},
                    },
                ],
            },
            r"cannot specify both 'topology_from' and \[bands\.topology\]",
        ),
    ]
    for data, pattern in bad_cases:
        with pytest.raises(ConfigError, match=pattern):
            parse_config(data)
