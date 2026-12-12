"""Unit tests for jarret.config TOML schema, validation, and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ..config import (
    DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN,
    ConfigError,
    JarrettConfig,
    RoundaboutFilter,
    RouteStyleRule,
    load_config,
    parse_config,
)


def test_parse_empty_config_uses_defaults():
    cfg = parse_config({})
    assert cfg == JarrettConfig()
    assert cfg.inputs.feeds == ()
    assert cfg.inputs.roads is None
    assert cfg.style.thickness == 3.0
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
topology_file = "cache/topo.pickle"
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
    assert cfg.cache.topology_file == os.path.normpath(str(sub / "cache/topo.pickle"))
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


def test_route_style_rule_matching_and_ranges():
    rule = RouteStyleRule(routes=("7", "200-299"), width_multiplier=2.0)
    assert rule.matches(["7"])
    assert rule.matches(["202"])
    assert rule.matches(["200"])
    assert rule.matches(["299"])
    assert not rule.matches(["199"])
    assert not rule.matches(["300"])
    assert not rule.matches(["7A"])

    # Matches against either route_short_name or route_id.
    assert rule.matches(["201", "opaque_66210"])

    # Combined routes + route_types predicates are ANDed.
    rail_rule = RouteStyleRule(routes=("301", "302"), route_types=(0, 1, 2), color="e11d48")
    assert rail_rule.matches(["301"], route_type=0)
    assert not rail_rule.matches(["302"], route_type=3)
    assert not rail_rule.matches(["301"], route_type=None)


def test_strict_validation_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"unknown_section": {}})

    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"style": {"bogus": 1}})

    with pytest.raises(ConfigError, match="both 'width' and 'width_multiplier'"):
        parse_config(
            {"style": {"route_rules": [{"routes": ["7"], "width": 6, "width_multiplier": 2}]}}
        )

    with pytest.raises(ConfigError, match="must set at least one"):
        parse_config({"style": {"route_rules": [{"routes": ["7"]}]}})

    with pytest.raises(ConfigError, match="Invalid numeric range"):
        parse_config(
            {"style": {"route_rules": [{"routes": ["299-200"], "width": 5}]}}
        )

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


def test_checked_in_grt_jarrett_toml_loads_cleanly():
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "jarrett.toml")
    assert len(cfg.inputs.feeds) == 2
    assert cfg.graph.manual_interlines == (("301", "302"),)
    assert cfg.stations.routes == ("301", "302")
    assert len(cfg.style.route_rules) == 1
    assert cfg.style.route_rules[0].matches(["7"])
    assert cfg.style.route_rules[0].matches(["204"])
    assert cfg.style.route_rules[0].matches(["301"])
    assert not cfg.style.route_rules[0].matches(["6"])
