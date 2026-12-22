"""Unit tests for jarret.config multi-zoom TOML schema, validation, and migrations."""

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
    RoundaboutFilter,
    RouteStyleRule,
    load_config,
    parse_config,
)


def test_parse_empty_config_uses_defaults_and_four_band_ladder():
    cfg = parse_config({})
    assert cfg == JarrettConfig()
    assert cfg.inputs.feeds == ()
    assert cfg.inputs.roads is None
    assert cfg.output.pmtiles is None
    assert cfg.output.geojson is None
    assert cfg.output.max_tile_zoom == 15
    assert cfg.cache.topology_dir == ".topology_cache"
    assert cfg.cache.gtfs_dir == ".gtfs_cache"
    assert cfg.style.thickness == 3.0
    assert cfg.style.min_radius == 3.0
    assert cfg.style.route_rules == ()
    assert cfg.route_groups == {}
    assert cfg.bands == DEFAULT_BANDS
    assert [(b.min_zoom, b.max_zoom, b.reference_zoom) for b in cfg.bands] == [
        (7, 9, 8),
        (9, 11, 10),
        (11, 13, 12),
        (13, 17, 14),
    ]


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
pmtiles = "out/map.pmtiles"
geojson = "out/map.geojson"

[output.overlay]
path = "out/map.overlay.json"
basemap = "dark"
before_layer = "place_label"
hide_basemap_transit = false

[output.packager]
detail = 13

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
    assert cfg.output.pmtiles == os.path.normpath(str(sub / "out/map.pmtiles"))
    assert cfg.output.geojson == os.path.normpath(str(sub / "out/map.geojson"))
    assert cfg.output.overlay.path == os.path.normpath(str(sub / "out/map.overlay.json"))
    assert cfg.output.overlay.basemap == "dark"
    assert cfg.output.overlay.before_layer == "place_label"
    assert cfg.output.overlay.hide_basemap_transit is False
    assert cfg.output.packager.detail == 13
    assert cfg.cache.topology_dir == os.path.normpath(str(sub / "cache/topo"))
    assert cfg.cache.gtfs_dir == os.path.normpath(str(sub / "cache/gtfs"))


def test_legacy_keys_raise_descriptive_migration_errors():
    with pytest.raises(ConfigError, match=r"\[\[bands\]\]"):
        parse_config({"style": {"zoom": 15}})

    with pytest.raises(ConfigError, match=r"cache\.topology_dir"):
        parse_config({"cache": {"topology_file": "jarret.pickle"}})

    with pytest.raises(ConfigError, match=r"route_groups"):
        parse_config({"style": {"route_rules": [{"routes": ["7"], "width": 6}]}})

    with pytest.raises(ConfigError, match=r"route_groups"):
        parse_config({"style": {"route_rules": [{"route_types": [2], "width": 6}]}})


def test_bands_validation_contiguity_names_and_max_tile_zoom():
    # Default names generated as z<min>-<max> and sorted by min_zoom.
    cfg = parse_config(
        {
            "bands": [
                {"min_zoom": 11, "max_zoom": 15, "reference_zoom": 12},
                {"min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
            ]
        }
    )
    assert [b.name for b in cfg.bands] == ["z9-11", "z11-15"]

    with pytest.raises(ConfigError, match="must contain at least one band"):
        parse_config({"bands": []})

    with pytest.raises(ConfigError, match="min_zoom < max_zoom"):
        parse_config({"bands": [{"min_zoom": 11, "max_zoom": 11, "reference_zoom": 11}]})

    with pytest.raises(ConfigError, match="reference_zoom"):
        parse_config({"bands": [{"min_zoom": 9, "max_zoom": 11, "reference_zoom": 12}]})

    with pytest.raises(ConfigError, match="Duplicate band name"):
        parse_config(
            {
                "bands": [
                    {"name": "dup", "min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
                    {"name": "dup", "min_zoom": 11, "max_zoom": 13, "reference_zoom": 12},
                ]
            }
        )

    with pytest.raises(ConfigError, match="contiguous"):
        parse_config(
            {
                "bands": [
                    {"min_zoom": 9, "max_zoom": 11, "reference_zoom": 10},
                    {"min_zoom": 12, "max_zoom": 14, "reference_zoom": 13},
                ]
            }
        )

    with pytest.raises(ConfigError, match="contiguous"):
        parse_config(
            {
                "bands": [
                    {"min_zoom": 9, "max_zoom": 12, "reference_zoom": 10},
                    {"min_zoom": 11, "max_zoom": 14, "reference_zoom": 13},
                ]
            }
        )

    with pytest.raises(ConfigError, match="max_tile_zoom"):
        parse_config(
            {
                "output": {"max_tile_zoom": 12},
                "bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14}],
            }
        )


def test_per_band_overrides_inherit_and_enforce_unit_mutual_exclusion():
    cfg = parse_config(
        {
            "route_groups": {
                "ion": {"routes": ["301", "302"]},
                "rail": {"route_types": [2]},
            },
            "topology": {
                "thickness": 2.3,
                "min_inner_perimeter_m": 150.0,
                "turn_threshold": 10.0,
                "scope": 10.0,
                "merge_gap": 5.8,
                "increment": 14.5,
            },
            "stations": {
                "routes": ["ion"],
                "extra": ["Central"],
                "route_weights": {"ion": 3.0},
            },
            "style": {
                "thickness": 3.0,
                "spacing": 1.0,
                "min_radius": 3.0,
                "max_angle": 20.0,
                "station_marker": {"stroke_width": 2.0, "fill_color": "#ffffff"},
                "station_label": {"strip_patterns": [r"\s+Station$"]},
                "route_shield": {"label_overrides": {"301": "ION"}},
            },
            "bands": [
                {
                    "name": "regional",
                    "min_zoom": 9,
                    "max_zoom": 11,
                    "reference_zoom": 10,
                    "routes": ["ion"],
                    "labels": "priority",
                    "shields": ["rail"],
                    "style": {
                        "thickness": 4.0,
                        "station_marker": {"stroke_width": 1.5},
                    },
                    "stations": {
                        "min_spacing": 48.0,
                        "route_weights": {"rail": 5.0},
                    },
                    "topology": {
                        "thickness_m": 50.0,
                        "min_inner_perimeter": 40.0,
                    },
                },
                {
                    "name": "urban",
                    "min_zoom": 11,
                    "max_zoom": 17,
                    "reference_zoom": 14,
                },
            ],
        }
    )

    reg = cfg.resolve_band("regional")
    assert reg.band.name == "regional"
    assert reg.style.thickness == 4.0
    assert reg.style.spacing == 1.0
    assert reg.style.station_marker.stroke_width == 1.5
    assert reg.style.station_marker.fill_color == "#ffffff"
    assert reg.style.station_label.strip_patterns == (r"\s+Station$",)
    assert reg.style.route_shield.label_overrides == {"301": "ION"}
    assert reg.stations.routes == ("ion",)
    assert reg.stations.extra == ("Central",)
    assert reg.stations.min_spacing == 48.0
    assert reg.stations.route_weights == {"rail": 5.0}
    # Cross-unit overrides replace cleanly from band subtable.
    assert reg.topology.thickness == Dimension(50.0, "m")
    assert reg.topology.min_inner_perimeter == Dimension(40.0, "px")
    assert reg.topology.scope == Dimension(10.0, "px")
    resolved_m = reg.topology.resolve_metres(pixel_size=4.0)
    assert resolved_m.thickness == 50.0
    assert resolved_m.min_inner_perimeter == 160.0
    assert resolved_m.scope == 40.0

    urb = cfg.resolve_band(cfg.bands[1])
    assert urb.style.thickness == 3.0
    assert urb.stations.min_spacing is None
    assert urb.stations.route_weights == {"ion": 3.0}
    assert urb.topology.thickness == Dimension(2.3, "px")
    assert urb.topology.min_inner_perimeter == Dimension(150.0, "m")

    with pytest.raises(ConfigError, match="Cannot specify both 'thickness' and 'thickness_m'"):
        parse_config({"topology": {"thickness": 2.3, "thickness_m": 8.0}})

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

    with pytest.raises(ConfigError, match="Unknown band"):
        cfg.resolve_band("missing")


def test_strict_route_group_references_across_all_consumers():
    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config(
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "routes": ["nope"]}]}
        )

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config(
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "shields": ["nope"]}]}
        )

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"style": {"route_rules": [{"groups": ["nope"], "width": 5.0}]}})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"stations": {"routes": ["nope"]}})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config({"stations": {"route_weights": {"nope": 2.0}}})

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config(
            {
                "bands": [
                    {
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "stations": {"routes": ["nope"]},
                    }
                ]
            }
        )

    with pytest.raises(ConfigError, match="Unknown Route Group"):
        parse_config(
            {
                "bands": [
                    {
                        "min_zoom": 13,
                        "max_zoom": 17,
                        "reference_zoom": 14,
                        "stations": {"route_weights": {"nope": 2.0}},
                    }
                ]
            }
        )


def test_roundabout_filter_include_and_exclude():
    rf = RoundaboutFilter(
        include=({"Roundabout": "Yes"}, {"CartoClass": "Roundabout"}),
        exclude=({"LifeStatus": "Retired"},),
    )
    assert rf.matches({"Roundabout": "Yes"})
    assert rf.matches({"CartoClass": "Roundabout"})
    assert not rf.matches({"Roundabout": "Yes", "LifeStatus": "Retired"})
    assert not rf.matches({"CartoClass": "Arterial"})

    rf_open = RoundaboutFilter(exclude=({"Retired": True},))
    assert rf_open.matches({"name": "Any"})
    assert not rf_open.matches({"Retired": True})


def test_strict_validation_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"unknown_section": {}})

    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"style": {"bogus": 1}})

    with pytest.raises(ConfigError, match="both 'width' and 'width_multiplier'"):
        parse_config(
            {"style": {"route_rules": [{"groups": ["all"], "width": 6, "width_multiplier": 2}]}}
        )

    with pytest.raises(ConfigError, match="must set at least one"):
        parse_config({"style": {"route_rules": [{"groups": ["all"]}]}})

    with pytest.raises(ConfigError, match="groups"):
        parse_config({"style": {"route_rules": [{"width": 5}]}})

    with pytest.raises(ConfigError, match="Expected a number"):
        parse_config({"style": {"thickness": True}})

    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"stations": {"directional_suffix_pattern": "["}})

    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"stations": {"connecting_bus_suffix_pattern": "["}})

    with pytest.raises(ConfigError, match="Invalid regex"):
        parse_config({"style": {"station_label": {"strip_patterns": ["["]}}})

    with pytest.raises(ConfigError, match="labels"):
        parse_config(
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "labels": "some"}]}
        )

    with pytest.raises(ConfigError, match="shields"):
        parse_config(
            {"bands": [{"min_zoom": 13, "max_zoom": 17, "reference_zoom": 14, "shields": "some"}]}
        )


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


def test_checked_in_grt_and_metrolinx_configs_load_cleanly():
    repo_root = Path(__file__).resolve().parents[2]
    grt = load_config(repo_root / "jarrett.toml")
    assert len(grt.inputs.feeds) == 2
    assert grt.graph.manual_interlines == (("301", "302"),)
    assert set(grt.route_groups) == {"ion", "rapid"}
    assert grt.stations.routes == ("ion",)
    assert grt.stations.route_weights == {"rapid": 3.0}
    assert grt.style.min_radius == 3.0
    assert grt.style.route_rules == (RouteStyleRule(groups=("rapid",), width_multiplier=2.0),)
    assert [b.name for b in grt.bands] == ["regional", "city", "urban"]
    assert all(isinstance(b, BandConfig) for b in grt.bands)

    ml = load_config(repo_root / "examples" / "metrolinx.toml")
    assert len(ml.inputs.feeds) == 2
    assert set(ml.route_groups) == {"rail"}
    assert ml.stations.routes == ("rail",)
    assert ml.stations.route_weights == {"rail": 4.0}
    assert ml.style.min_radius == 8.7
    assert ml.style.route_rules == (RouteStyleRule(groups=("rail",), width_multiplier=2.0),)
    assert [b.name for b in ml.bands] == ["region", "metro", "corridor", "urban"]
    assert ml.bands[2].shields == ("rail",)
