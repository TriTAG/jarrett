"""Unit tests for reversal pruning and CLI utilities in jarret.jarrett."""

from __future__ import annotations

import math
from types import SimpleNamespace

import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString

from ..config import ConfigError
from ..jarrett import parse_args, resolve_runtime_config
from ..topology import (
    collapseMultiPortalTerminals,
    collapseParallelTransitBypasses,
    collapseRoundabouts,
    collapseTerminalStations,
    mergeColinearPassthroughs,
    normalize_topology,
    prunePathEndDefects,
    pruneShapeEndDefects,
    pruneSpuriousReversals,
    unpinchParallelCorridorBridges,
)


def _build_test_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 0.0),
        2: (500.0, 0.0),
        3: (1000.0, 0.0),
        4: (500.0, 300.0),   # spurious side spur (far from straight shape)
        5: (500.0, 40.0),    # short stub bounce (< 80m)
        6: (1200.0, 0.0),    # genuine out-and-back turnaround (200m, on shape)
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (2, 4), (2, 5), (3, 6)]:
        ls = LineString([coords[u], coords[v]])
        g.add_edge(u, v, geom=ls, length=ls.length, terminal=False)
        rev = LineString([coords[v], coords[u]])
        g.add_edge(v, u, geom=rev, length=rev.length, terminal=False)
    return g


def test_prune_spurious_reversals_keeps_real_turnaround():
    g = _build_test_graph()
    shape_line = LineString([(0.0, 0.0), (1200.0, 0.0)])
    paths = {
        "s1": [
            (1, 2, 0),
            (2, 4, 0), (4, 2, 0),  # spurious 300m bounce away from shape
            (2, 5, 0), (5, 2, 0),  # short 40m jitter bounce
            (2, 3, 0),
            (3, 6, 0), (6, 3, 0),  # real 200m turnaround on shape
        ]
    }
    cleaned = pruneSpuriousReversals(paths, g, {"s1": shape_line})
    assert cleaned["s1"] == [(1, 2, 0), (2, 3, 0), (3, 6, 0), (6, 3, 0)]


def test_resolve_runtime_config_auto_discovery_and_cli_overrides(tmp_path):
    cfg_file = tmp_path / "jarrett.toml"
    cfg_file.write_text(
        """
[inputs]
feeds = ["https://example.com/feed1.zip"]
roads = "roads.geojson"
exclude_shapes = ["260006", "123"]

[output]
pmtiles = "from_config.pmtiles"
geojson = "from_config.geojson"

[cache]
topology_dir = "topo_cache"
gtfs_dir = "gtfs_cache"

[[bands]]
name = "regional"
min_zoom = 9
max_zoom = 11
reference_zoom = 10

[[bands]]
name = "urban"
min_zoom = 11
max_zoom = 17
reference_zoom = 14
""",
        encoding="utf-8",
    )

    # Auto-discovers ./jarrett.toml in cwd and applies CLI overrides on top.
    args = parse_args(
        [
            "--output",
            "override.geojson",
            "--feeds",
            "https://example.com/cli.zip",
            "--cache-dir",
            "custom_cache",
            "--band",
            "regional",
        ]
    )
    cfg = resolve_runtime_config(args, cwd=tmp_path)
    assert cfg.inputs.feeds == ("https://example.com/cli.zip",)
    assert cfg.inputs.exclude_shapes == ("260006", "123")
    assert cfg.output.geojson == "override.geojson"
    assert cfg.output.pmtiles is None
    assert cfg.cache.topology_dir == "custom_cache"
    assert cfg.inputs.roads == str(tmp_path / "roads.geojson")

    # --output with .pmtiles infers PMTiles-only output.
    pm_cfg = resolve_runtime_config(parse_args(["--output", "out.pmtiles"]), cwd=tmp_path)
    assert pm_cfg.output.pmtiles == "out.pmtiles"
    assert pm_cfg.output.geojson is None

    # Unsupported extension or unknown band raises ConfigError.
    with pytest.raises(ConfigError, match="Unsupported output extension"):
        resolve_runtime_config(parse_args(["--output", "out.svg"]), cwd=tmp_path)
    with pytest.raises(ConfigError, match="Unknown band"):
        resolve_runtime_config(parse_args(["--band", "missing"]), cwd=tmp_path)

    # Without config file and without --feeds, raises ConfigError.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ConfigError, match="No GTFS feeds configured"):
        resolve_runtime_config(parse_args([]), cwd=empty_dir)

    # CLI-only run with --feeds works without any config file.
    cli_only = resolve_runtime_config(parse_args(["--feeds", "local.zip"]), cwd=empty_dir)
    assert cli_only.inputs.feeds == ("local.zip",)
    assert cli_only.inputs.roads is None


def _make_tiny_feed():
    import gtfs_kit as gk
    import pandas as pd

    return gk.Feed(
        dist_units="m",
        agency=pd.DataFrame(
            [{"agency_id": "a1", "agency_name": "Test", "agency_url": "https://example.com", "agency_timezone": "America/Toronto"}]
        ),
        routes=pd.DataFrame(
            [
                {"route_id": "r7", "route_short_name": "7", "route_type": 3, "route_color": "0055AA"},
                {"route_id": "r301", "route_short_name": "301", "route_type": 0, "route_color": "00A651"},
            ]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "r7", "service_id": "s1", "trip_id": "t7", "shape_id": "sh7", "direction_id": 0},
                {"route_id": "r301", "service_id": "s1", "trip_id": "t301", "shape_id": "sh301", "direction_id": 0},
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "st1", "stop_name": "Stop 1", "stop_lat": 43.45, "stop_lon": -80.50},
                {"stop_id": "st2", "stop_name": "Stop 2", "stop_lat": 43.46, "stop_lon": -80.49},
            ]
        ),
        stop_times=pd.DataFrame(
            [
                {"trip_id": "t7", "arrival_time": "08:00:00", "departure_time": "08:00:00", "stop_id": "st1", "stop_sequence": 1},
                {"trip_id": "t7", "arrival_time": "08:05:00", "departure_time": "08:05:00", "stop_id": "st2", "stop_sequence": 2},
                {"trip_id": "t301", "arrival_time": "08:00:00", "departure_time": "08:00:00", "stop_id": "st1", "stop_sequence": 1},
                {"trip_id": "t301", "arrival_time": "08:05:00", "departure_time": "08:05:00", "stop_id": "st2", "stop_sequence": 2},
            ]
        ),
        shapes=pd.DataFrame(
            [
                {"shape_id": "sh7", "shape_pt_lat": 43.45, "shape_pt_lon": -80.50, "shape_pt_sequence": 1},
                {"shape_id": "sh7", "shape_pt_lat": 43.46, "shape_pt_lon": -80.49, "shape_pt_sequence": 2},
                {"shape_id": "sh301", "shape_pt_lat": 43.45, "shape_pt_lon": -80.50, "shape_pt_sequence": 1},
                {"shape_id": "sh301", "shape_pt_lat": 43.46, "shape_pt_lon": -80.49, "shape_pt_sequence": 2},
            ]
        ),
    )


def _stub_pipeline_io(monkeypatch, tmp_path):
    import network_topology as nt

    from .. import jarrett as cli_mod
    from ..util import utm_projector_for_schedule

    feed = _make_tiny_feed()
    utm = utm_projector_for_schedule(feed)
    p1 = utm(-80.50, 43.45)
    p2 = utm(-80.49, 43.46)
    ls = LineString([p1, p2])
    raw_lines = {"sh7": ls, "sh301": ls}

    topo_calls: list[float] = []
    real_get_topo = nt.getNetworkTopology

    def fake_get_schedule_and_shapes(**_kwargs):
        return feed, dict(raw_lines), [], []

    def spy_get_network_topology(*args, **kwargs):
        topo_calls.append(kwargs.get("thickness"))
        return real_get_topo(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", fake_get_schedule_and_shapes)
    monkeypatch.setattr(nt, "getNetworkTopology", spy_get_network_topology)
    return topo_calls


def test_main_audit_stations_checks_every_band_and_fails_on_crammed_approaches(
    tmp_path, monkeypatch, capsys
):
    from .. import jarrett
    from ..jarrett import main

    _stub_pipeline_io(monkeypatch, tmp_path)
    cfg_path = tmp_path / "jarrett.toml"
    pmtiles_path = tmp_path / "out" / "map.pmtiles"
    geojson_path = tmp_path / "out" / "map.geojson"
    cache_dir = tmp_path / "cache"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
geojson = "{geojson_path.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.rail]
route_types = [0]

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["rail"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    # Without --output, the audit covers both bands and leaves the configured files alone.
    main(["--config", str(cfg_path), "--audit-stations"])
    out = capsys.readouterr().out
    assert "Station audit, city:" in out
    assert "Station audit, urban:" in out
    assert not pmtiles_path.exists()
    assert not geojson_path.exists()

    finding = "crammed_station_approach(1,2 0.0m/10.0m at Hub)"
    monkeypatch.setattr(
        jarrett, "audit_geojson_data", lambda data: {"anomalies": [{"reasons": (finding,)}]}
    )
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(cfg_path), "--audit-stations"])
    assert exc.value.code == 1
    assert finding in capsys.readouterr().out


def test_main_supports_pmtiles_only_geojson_only_dual_and_extension_inference(tmp_path, monkeypatch):
    import json

    from ..jarrett import main
    from ..packager import FakePackager

    topo_calls = _stub_pipeline_io(monkeypatch, tmp_path)
    cfg_path = tmp_path / "jarrett.toml"
    pmtiles_path = tmp_path / "out" / "map.pmtiles"
    geojson_path = tmp_path / "out" / "map.geojson"
    cache_dir = tmp_path / "cache"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
geojson = "{geojson_path.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.rail]
route_types = [0]

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["rail"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    # 1. Dual output: writes PMTiles (via FakePackager), .overlay.json, and GeoJSON.
    dual_packager = FakePackager()
    main(["--config", str(cfg_path), "--band", "city"], packager=dual_packager)

    assert dual_packager.output_path == pmtiles_path
    assert [a.band.name for a in dual_packager.artifacts] == ["city", "urban"]
    assert len(topo_calls) == 2
    assert {s.route for s in dual_packager.artifacts[0].scene.strokes} == {"r301"}
    assert {s.route for s in dual_packager.artifacts[1].scene.strokes} == {"r301", "r7"}
    assert [(a.tile_min_zoom, a.tile_max_zoom) for a in dual_packager.artifacts] == [
        (11, 12),
        (13, 14),
    ]
    assert dual_packager.metadata.bounds == (-80.50, 43.45, -80.49, 43.46)
    assert [r["route_id"] for r in dual_packager.metadata.routes] == ["r301", "r7"]

    overlay_path = pmtiles_path.with_suffix(".overlay.json")
    assert overlay_path.exists()
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    assert overlay["pmtiles"] == "map.pmtiles"
    assert overlay["bounds"] == [-80.50, 43.45, -80.49, 43.46]
    assert [b["name"] for b in overlay["bands"]] == ["city", "urban"]

    assert geojson_path.exists()
    geo = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert geo["jarrett"]["band"] == "city"

    # 2. Extension-inferred --output .pmtiles writes PMTiles + overlay only.
    geojson_path.unlink()
    pm_only_out = tmp_path / "only" / "net.pmtiles"
    pm_packager = FakePackager()
    main(["--config", str(cfg_path), "--output", str(pm_only_out)], packager=pm_packager)
    assert pm_packager.output_path == pm_only_out
    assert pm_only_out.with_suffix(".overlay.json").exists()
    assert not geojson_path.exists()

    # 3. Extension-inferred --output .geojson writes GeoJSON only (no packager or overlay).
    geo_only_out = tmp_path / "only" / "single.geojson"
    geo_packager = FakePackager()
    main(["--config", str(cfg_path), "--output", str(geo_only_out)], packager=geo_packager)
    assert geo_packager.calls == []
    assert geo_only_out.exists()
    assert not geo_only_out.with_suffix(".overlay.json").exists()
    single_geo = json.loads(geo_only_out.read_text(encoding="utf-8"))
    assert single_geo["jarrett"]["band"] == "urban"


def test_service_date_cli_override_and_default_next_weekday(tmp_path, monkeypatch):
    from .. import jarrett as cli_mod
    from ..gtfs import next_weekday
    from ..jarrett import main

    calls: list[tuple[str | None, bool]] = []
    _stub_pipeline_io(monkeypatch, tmp_path)
    orig_get = cli_mod.getScheduleAndShapes

    def spy_get(*args, **kwargs):
        calls.append((kwargs.get("serviceDate"), kwargs.get("fallbackToNearestWeekday")))
        return orig_get(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", spy_get)

    cfg_path = tmp_path / "jarrett.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
geojson = "{(tmp_path / 'out.geojson').as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache').as_posix()}"
""",
        encoding="utf-8",
    )

    # Without service_date, defaults to next_weekday() with fallback enabled.
    main(["--config", str(cfg_path)])
    assert calls[-1] == (next_weekday().isoformat(), True)

    # Explicit --service-date disables fallback and passes exact ISO date.
    main(["--config", str(cfg_path), "--service-date", "2026-12-14"])
    assert calls[-1] == ("2026-12-14", False)

    # Invalid --service-date raises ConfigError in resolve_runtime_config.
    with pytest.raises(ConfigError, match="service-date"):
        resolve_runtime_config(parse_args(["--config", str(cfg_path), "--service-date", "2026-99-99"]))


def test_main_catches_service_date_error_but_propagates_other_value_errors(tmp_path, monkeypatch):
    from .. import jarrett as cli_mod
    from ..gtfs import ServiceDateError
    from ..jarrett import main

    cfg_path = tmp_path / "jarrett.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
geojson = "{(tmp_path / 'out.geojson').as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache').as_posix()}"
""",
        encoding="utf-8",
    )

    def raise_service_date(*args, **kwargs):
        raise ServiceDateError("no active trips")

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", raise_service_date)
    with pytest.raises(SystemExit) as exc_info:
        main(["--config", str(cfg_path), "--service-date", "2026-12-14"])
    assert exc_info.value.code == 2

    def raise_other_value_error(*args, **kwargs):
        raise ValueError("unrelated bug")

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", raise_other_value_error)
    with pytest.raises(ValueError, match="unrelated bug"):
        main(["--config", str(cfg_path), "--service-date", "2026-12-14"])


def test_main_filters_route_shields_per_band_and_emits_geojson_features(tmp_path, monkeypatch):
    import json

    from ..jarrett import main
    from ..packager import FakePackager

    _stub_pipeline_io(monkeypatch, tmp_path)
    cfg_path = tmp_path / "shields.toml"
    pmtiles_path = tmp_path / "out" / "shields.pmtiles"
    geojson_path = tmp_path / "out" / "shields.geojson"
    cache_dir = tmp_path / "cache"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
geojson = "{geojson_path.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.rail]
route_types = [0]

[[bands]]
name = "quiet"
min_zoom = 9
max_zoom = 11
reference_zoom = 10
routes = ["all"]
shields = "none"

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["all"]
shields = ["rail"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
shields = "all"
""",
        encoding="utf-8",
    )

    packager = FakePackager()
    main(["--config", str(cfg_path), "--band", "city"], packager=packager)

    by_band = {a.band.name: a.scene for a in packager.artifacts}
    assert by_band["quiet"].shields == []
    assert {s.route for s in by_band["city"].shields} == {"r301"}
    assert {s.route for s in by_band["urban"].shields} == {"r301", "r7"}

    geo = json.loads(geojson_path.read_text(encoding="utf-8"))
    shield_feats = [f for f in geo["features"] if f["properties"].get("kind") == "shield"]
    assert len(shield_feats) >= 1
    assert {f["properties"]["route"] for f in shield_feats} == {"r301"}
    assert shield_feats[0]["geometry"]["type"] == "LineString"
    props = shield_feats[0]["properties"]
    assert props["band"] == "city"
    assert props["label"]
    assert props["color"].startswith("#")
    assert props["text_color"] in ("#000000", "#ffffff")
    assert isinstance(props["stroke-width"], float)
    assert isinstance(props["sort_key"], float)


def test_main_band_export_cascades_to_match_full_pmtiles_build_and_cascade_direction(tmp_path, monkeypatch):
    import json

    from .. import jarrett as cli_mod
    from ..jarrett import main
    from ..packager import FakePackager
    from ..transitmap import SimpleMap as RealSimpleMap

    _stub_pipeline_io(monkeypatch, tmp_path)
    cfg_path = tmp_path / "cascade.toml"
    pmtiles_path = tmp_path / "out" / "full.pmtiles"
    single_geojson = tmp_path / "out" / "city.geojson"
    cache_dir = tmp_path / "cache"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["all"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    seen_calls: list[tuple[str | None, bool]] = []

    class SpySimpleMap(RealSimpleMap):
        def __init__(self, *args, **kwargs):
            priors = kwargs.get("order_priors")
            has_prior_orders = bool(priors is not None and priors.fine_orders)
            seen_calls.append((kwargs.get("band_name"), has_prior_orders))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "SimpleMap", SpySimpleMap)

    # 1. Default fine_to_coarse cascade: urban solves first (no priors), then city receives priors.
    packager = FakePackager()
    main(["--config", str(cfg_path)], packager=packager)
    assert seen_calls == [("urban", False), ("city", True)]
    assert [a.band.name for a in packager.artifacts] == ["city", "urban"]
    full_city_geo = packager.artifacts[0].scene.to_geojson()

    # 2. --band city GeoJSON export cascades urban -> city so output matches PMTiles city band identically.
    seen_calls.clear()
    main(["--config", str(cfg_path), "--band", "city", "--output", str(single_geojson)])
    assert seen_calls == [("urban", False), ("city", True)]
    single_geo = json.loads(single_geojson.read_text(encoding="utf-8"))
    assert single_geo["features"] == full_city_geo["features"]

    # 3. Internal coarse_to_fine flag reverses cascade order (city first, then urban with priors).
    seen_calls.clear()
    packager_rev = FakePackager()
    main(["--config", str(cfg_path)], packager=packager_rev, cascade_direction="coarse_to_fine")
    assert seen_calls == [("city", False), ("urban", True)]

    # 4. Invalid cascade_direction raises ValueError.
    with pytest.raises(ValueError, match="cascade_direction"):
        main(["--config", str(cfg_path)], packager=FakePackager(), cascade_direction="sideways")


def test_merge_colinear_passthroughs_merges_gentle_stub_and_keeps_corners():
    g = nx.MultiDiGraph()
    pts = {
        1: (0.0, 0.0),
        2: (20.0, 2.0),     # gentle <15 deg pass-through with unused terminal spur
        3: (100.0, 10.0),   # 90 deg street corner -> must remain a node
        4: (100.0, 110.0),
        -1: (20.0, 5.0),    # terminal node
    }
    for nid, (x, y) in pts.items():
        g.add_node(nid, x=x, y=y, terminal=(nid < 0))
    for u, v, term in [(1, 2, False), (2, 3, False), (3, 4, False), (2, -1, True)]:
        ls = LineString([pts[u], pts[v]])
        rev = LineString([pts[v], pts[u]])
        g.add_edge(u, v, geom=ls, length=ls.length, terminal=term)
        g.add_edge(v, u, geom=rev, length=rev.length, terminal=term)

    paths = {"s1": [(1, 2, 0), (2, 3, 0), (3, 4, 0)]}
    merged_g, merged_paths = mergeColinearPassthroughs(g, paths)

    assert -1 not in merged_g
    assert 2 not in merged_g
    assert 3 in merged_g
    assert merged_paths["s1"] == [(1, 3, 0), (3, 4, 0)]


def test_merge_colinear_passthroughs_merges_voronoi_stairstep_jog():
    """Short Voronoi stair-step degree-2 chains with small chord deviation collapse into one edge."""
    g = nx.MultiDiGraph()
    # Mirror Exhibition GO 4-edge Voronoi stair-step (total ~280.5m, chord ~259.1m, max_perp ~34.7m)
    # where intermediate turn angles (46 deg, 70 deg, 34 deg) exceed maxTurnDeg=30 deg.
    pts = {
        10: (200.0, 50.0),      # east stem
        1: (0.0, 0.0),          # branch start (63392)
        2: (-14.3, -35.7),      # 38.5m
        3: (-120.3, -77.9),     # 114.1m
        4: (-119.5, -97.7),     # 19.8m
        5: (-176.9, -189.2),    # branch end (62820), 108.1m
        20: (-350.0, -240.0),   # west stem
        11: (-150.0, 50.0),     # parallel corridor from 1
        21: (-50.0, -220.0),    # side branch from 5
    }
    for nid, (x, y) in pts.items():
        g.add_node(nid, x=x, y=y, terminal=False)
    for u, v in [(10, 1), (1, 11), (1, 2), (2, 3), (3, 4), (4, 5), (5, 20), (5, 21)]:
        ls = LineString([pts[u], pts[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([pts[v], pts[u]]), length=ls.length, terminal=False)

    paths = {
        "lw_wb": [(10, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 20, 0)],
        "lw_eb": [(20, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0), (1, 10, 0)],
        "other": [(10, 1, 0), (1, 11, 0)],
        "bus": [(21, 5, 0), (5, 20, 0)],
    }
    merged_g, merged_paths = mergeColinearPassthroughs(g, paths)

    for mid in (2, 3, 4):
        assert mid not in merged_g
    assert merged_g.has_edge(1, 5)
    assert merged_g.has_edge(5, 1)
    assert merged_paths["lw_wb"] == [(10, 1, 0), (1, 5, 0), (5, 20, 0)]
    assert merged_paths["lw_eb"] == [(20, 5, 0), (5, 1, 0), (1, 10, 0)]


def test_merge_colinear_passthroughs_preserves_long_curve_and_real_bend():
    """Long curves and high-deviation street bends stay intact while adjacent short stair-steps collapse."""
    import math

    # 1. Long curve of 8 x 100m segments (800m > max_total_len) with 35 deg alternating/curved turns (> maxTurnDeg):
    # must NOT be flattened into a single chord.
    g_curve = nx.MultiDiGraph()
    curve_pts = {0: (0.0, 0.0)}
    x, y = 0.0, 0.0
    for i in range(1, 9):
        ang = math.radians(35.0 if i % 2 == 1 else 0.0)
        x += 100.0 * math.cos(ang)
        y += 100.0 * math.sin(ang)
        curve_pts[i] = (x, y)
    for nid, (px, py) in curve_pts.items():
        g_curve.add_node(nid, x=px, y=py, terminal=False)
    for u in range(8):
        v = u + 1
        ls = LineString([curve_pts[u], curve_pts[v]])
        g_curve.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g_curve.add_edge(v, u, key=0, geom=LineString([curve_pts[v], curve_pts[u]]), length=ls.length, terminal=False)
    curve_paths = {"s": [(u, u + 1, 0) for u in range(8)]}
    mg_curve, mp_curve = mergeColinearPassthroughs(g_curve, curve_paths)
    assert len(mp_curve["s"]) == 8
    for nid in range(1, 8):
        assert nid in mg_curve

    # 2. Short high-deviation street jog (0,0)->(0,80)->(80,80)->(80,160): real offset > 0.18 * chord -> kept.
    g_jog = nx.MultiDiGraph()
    jog_pts = {1: (0.0, 0.0), 2: (0.0, 80.0), 3: (80.0, 80.0), 4: (80.0, 160.0)}
    for nid, (px, py) in jog_pts.items():
        g_jog.add_node(nid, x=px, y=py, terminal=False)
    for u, v in ((1, 2), (2, 3), (3, 4)):
        ls = LineString([jog_pts[u], jog_pts[v]])
        g_jog.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g_jog.add_edge(v, u, key=0, geom=LineString([jog_pts[v], jog_pts[u]]), length=ls.length, terminal=False)
    jog_paths = {"s": [(1, 2, 0), (2, 3, 0), (3, 4, 0)]}
    mg_jog, mp_jog = mergeColinearPassthroughs(g_jog, jog_paths)
    assert 2 in mg_jog and 3 in mg_jog
    assert mp_jog["s"] == jog_paths["s"]

    # 3. Long 500m segment followed by a 3-edge Voronoi stair-step subchain -> collapses only the stair-step.
    g_sub = nx.MultiDiGraph()
    sub_pts = {
        1: (0.0, 0.0),
        2: (500.0, 0.0),
        3: (525.0, 15.0),   # >30 deg kink
        4: (555.0, -5.0),   # >30 deg kink
        5: (590.0, 0.0),
    }
    for nid, (px, py) in sub_pts.items():
        g_sub.add_node(nid, x=px, y=py, terminal=False)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 5)):
        ls = LineString([sub_pts[u], sub_pts[v]])
        g_sub.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g_sub.add_edge(v, u, key=0, geom=LineString([sub_pts[v], sub_pts[u]]), length=ls.length, terminal=False)
    sub_paths = {"s": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0)]}
    mg_sub, mp_sub = mergeColinearPassthroughs(g_sub, sub_paths)
    assert 3 not in mg_sub and 4 not in mg_sub
    assert mp_sub["s"] == [(1, 2, 0), (2, 5, 0)]
    assert 1 in mg_sub and 2 in mg_sub and 5 in mg_sub


def test_merge_colinear_passthroughs_preserves_short_two_edge_and_monotonic_bends():
    """Short 2-edge corners and same-sign monotonic curves stay unmerged."""
    # 1. Short 2-segment corner with a ~38.7 deg turn (> maxTurnDeg=30 deg)
    g_two = nx.MultiDiGraph()
    pts_two = {1: (0.0, 0.0), 2: (20.0, 0.0), 3: (35.0, 12.0)}
    for nid, (px, py) in pts_two.items():
        g_two.add_node(nid, x=px, y=py, terminal=False)
    for u, v in ((1, 2), (2, 3)):
        ls = LineString([pts_two[u], pts_two[v]])
        g_two.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g_two.add_edge(v, u, key=0, geom=LineString([pts_two[v], pts_two[u]]), length=ls.length, terminal=False)
    paths_two = {"s": [(1, 2, 0), (2, 3, 0)]}
    mg_two, mp_two = mergeColinearPassthroughs(g_two, paths_two)
    assert 2 in mg_two
    assert mp_two["s"] == paths_two["s"]

    # 2. Short 3-segment same-sign curve (+22 deg then +21 deg left, total span 43 deg <= 45 deg):
    # both turns exceed maxTurnDeg=20 deg and turn in the same direction, so it is not a stair-step.
    g_mono = nx.MultiDiGraph()
    pts_mono = {1: (0.0, 0.0), 2: (40.0, 0.0), 3: (77.1, 15.0), 4: (106.3, 42.3)}
    for nid, (px, py) in pts_mono.items():
        g_mono.add_node(nid, x=px, y=py, terminal=False)
    for u, v in ((1, 2), (2, 3), (3, 4)):
        ls = LineString([pts_mono[u], pts_mono[v]])
        g_mono.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g_mono.add_edge(v, u, key=0, geom=LineString([pts_mono[v], pts_mono[u]]), length=ls.length, terminal=False)
    paths_mono = {"s": [(1, 2, 0), (2, 3, 0), (3, 4, 0)]}
    mg_mono, mp_mono = mergeColinearPassthroughs(
        g_mono, paths_mono, maxTurnDeg=20.0, maxSpanDeg=45.0
    )
    assert 2 in mg_mono and 3 in mg_mono
    assert mp_mono["s"] == paths_mono["s"]


def test_merge_colinear_passthroughs_merges_tiny_micro_stub_on_long_approach():
    """A tiny (<15m) Voronoi micro-stub with a ~34 deg bend into a long edge merges cleanly."""
    g = nx.MultiDiGraph()
    pts = {1: (0.0, 0.0), 2: (8.0, 0.0), 3: (174.0, 112.0)}  # ~34 deg turn, lat_jog ~ 4.5m
    for nid, (px, py) in pts.items():
        g.add_node(nid, x=px, y=py, terminal=False)
    for u, v in ((1, 2), (2, 3)):
        ls = LineString([pts[u], pts[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([pts[v], pts[u]]), length=ls.length, terminal=False)
    paths = {"s": [(1, 2, 0), (2, 3, 0)]}
    mg, mp = mergeColinearPassthroughs(g, paths)
    assert 2 not in mg
    assert mp["s"] == [(1, 3, 0)]


def test_unpinch_parallel_corridor_bridges_smooths_divided_highway_pinch():
    """A short bridge pinching two parallel one-way highway carriageways is removed cleanly."""
    g = nx.MultiDiGraph()
    coords = {
        1: (-200.0, 15.0),  # north carriageway west
        2: (-15.0, 15.0),   # north pre-pinch
        3: (-4.0, 0.0),     # pinch node u
        4: (4.0, 0.0),      # pinch node v (8m bridge)
        5: (15.0, 15.0),    # north post-pinch
        6: (200.0, 15.0),   # north carriageway east
        7: (-200.0, -15.0), # south carriageway west
        8: (-15.0, -15.0),  # south pre-pinch
        9: (15.0, -15.0),   # south post-pinch
        10: (200.0, -15.0), # south carriageway east
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (8, 3), (4, 9), (9, 10)]:
        ls = LineString([coords[u], coords[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "wb": [(6, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0)],
        "eb": [(7, 8, 0), (8, 3, 0), (3, 4, 0), (4, 9, 0), (9, 10, 0)],
    }

    unpinched_g, unpinched_paths = unpinchParallelCorridorBridges(g, paths)
    assert 3 not in unpinched_g and 4 not in unpinched_g
    assert unpinched_paths["wb"] == [(6, 5, 0), (5, 2, 0), (2, 1, 0)]
    assert unpinched_paths["eb"] == [(7, 8, 0), (8, 9, 0), (9, 10, 0)]

    # Followed by mergeColinearPassthroughs, both carriageways collapse to straight edges.
    merged_g, merged_paths = mergeColinearPassthroughs(unpinched_g, unpinched_paths)
    assert merged_paths["wb"] == [(6, 1, 0)]
    assert merged_paths["eb"] == [(7, 10, 0)]


def _build_two_sided_terminal():
    """Build a synthetic two-sided terminal loop between portals 1 and 2."""
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 150.0),   # north approach
        1: (0.0, 50.0),     # north portal
        3: (15.0, 20.0),    # east bay 1
        4: (15.0, -20.0),   # east bay 2
        2: (0.0, -50.0),    # south portal
        5: (-15.0, -20.0),  # west bay 1
        6: (-15.0, 20.0),   # west bay 2
        20: (0.0, -150.0),  # south approach
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    edges = [
        (10, 1),
        (1, 3),
        (3, 4),
        (4, 2),
        (2, 5),
        (5, 6),
        (6, 1),
        (2, 20),
    ]
    for u, v in edges:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)
    return g


def test_collapse_terminal_stations_collapses_two_sided_loop():
    g = _build_two_sided_terminal()
    paths = {
        # Route A enters from north, loops around east->south->west to end at bay 5
        "rA_in": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 5, 0)],
        "rA_out": [(5, 6, 0), (6, 1, 0), (1, 10, 0)],
        # Route B enters from south, loops around west->north->east to end at bay 3
        "rB_in": [(20, 2, 0), (2, 5, 0), (5, 6, 0), (6, 1, 0), (1, 3, 0)],
        "rB_out": [(3, 4, 0), (4, 2, 0), (2, 20, 0)],
        # Route C arrives from south, ends at bay 4, departs north
        "rC_in": [(20, 2, 0), (2, 4, 0)],
        "rC_out": [(4, 3, 0), (3, 1, 0), (1, 10, 0)],
        # Route D passes straight through
        "rD_thru": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 20, 0)],
    }

    cg, cpaths = collapseTerminalStations(g, paths, minRoutes=3)

    for interior in (3, 4, 5, 6):
        assert interior not in cg
    hubs = [n for n in cg.nodes if n not in {10, 1, 2, 20}]
    assert len(hubs) == 1
    h = hubs[0]
    assert cg.nodes[h]["x"] == 0.0
    assert cg.nodes[h]["y"] == 0.0

    assert cpaths["rA_in"] == [(10, 1, 0), (1, h, 0)]
    assert cpaths["rA_out"] == [(h, 1, 0), (1, 10, 0)]
    assert cpaths["rB_in"] == [(20, 2, 0), (2, h, 0)]
    assert cpaths["rB_out"] == [(h, 2, 0), (2, 20, 0)]
    assert cpaths["rC_in"] == [(20, 2, 0), (2, h, 0)]
    assert cpaths["rC_out"] == [(h, 1, 0), (1, 10, 0)]
    assert cpaths["rD_thru"] == [(10, 1, 0), (1, h, 0), (h, 2, 0), (2, 20, 0)]

    # Merging collinear pass-throughs should also simplify the now-straight portals.
    mg, mpaths = mergeColinearPassthroughs(cg, cpaths)
    assert 1 not in mg and 2 not in mg
    assert h in mg
    assert mpaths["rA_in"] == [(10, h, 0)]
    assert mpaths["rC_in"] == [(20, h, 0)]
    assert mpaths["rD_thru"] == [(10, h, 0), (h, 20, 0)]


def test_collapse_terminal_stations_skips_few_routes_and_multi_portal():
    g = _build_two_sided_terminal()
    few_paths = {
        "r1_in": [(10, 1, 0), (1, 3, 0)],
        "r2_in": [(20, 2, 0), (2, 5, 0)],
    }
    cg, cpaths = collapseTerminalStations(g, few_paths, minRoutes=3)
    assert set(cg.nodes) == set(g.nodes)
    assert cpaths == few_paths

    # Add a third portal at node 3 -> 3 portals total, should not be collapsed.
    g3 = _build_two_sided_terminal()
    g3.add_node(30, x=115.0, y=20.0)
    ls = LineString([(15.0, 20.0), (115.0, 20.0)])
    rev = LineString([(115.0, 20.0), (15.0, 20.0)])
    g3.add_edge(3, 30, key=0, geom=ls, length=ls.length, terminal=False)
    g3.add_edge(30, 3, key=0, geom=rev, length=rev.length, terminal=False)
    many_paths = {
        "r1": [(10, 1, 0), (1, 3, 0)],
        "r2": [(20, 2, 0), (2, 5, 0)],
        "r3": [(10, 1, 0), (1, 6, 0)],
        "r4": [(30, 3, 0), (3, 4, 0)],
    }
    cg3, cpaths3 = collapseTerminalStations(g3, many_paths, minRoutes=3)
    assert set(cg3.nodes) == set(g3.nodes)
    assert cpaths3 == many_paths


def test_collapse_terminal_stations_creates_t_stub_for_off_street_loop():
    """Off-street terminal loop (bays offset east of p0--p1) collapses to a T-stub."""
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 150.0),   # north approach
        1: (0.0, 50.0),     # north portal on main street
        3: (45.0, 20.0),    # east bay 1 (45m off main street)
        4: (45.0, -20.0),   # east bay 2 (45m off main street)
        2: (0.0, -50.0),    # south portal on main street
        20: (0.0, -150.0),  # south approach
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 3), (3, 4), (4, 2), (1, 2), (2, 20)]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "rA_in": [(10, 1, 0), (1, 3, 0)],
        "rA_out": [(3, 4, 0), (4, 2, 0), (2, 1, 0), (1, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 4, 0)],
        "rB_out": [(4, 2, 0), (2, 20, 0)],
        "rC_thru": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 20, 0)],
    }

    cg, cpaths = collapseTerminalStations(
        g, paths, minRoutes=3, minOffsetForT=25.0, minStemLength=100.0
    )

    assert 3 not in cg and 4 not in cg
    added = sorted(n for n in cg.nodes if n not in {10, 1, 2, 20})
    assert len(added) == 2
    junc, hub = added
    # Junction J sits on the main street spine (x=0), hub H sits 100m east
    assert abs(cg.nodes[junc]["x"] - 0.0) < 1e-6
    assert abs(cg.nodes[junc]["y"] - 0.0) < 1e-6
    assert abs(cg.nodes[hub]["x"] - 100.0) < 1e-6
    assert abs(cg.nodes[hub]["y"] - 0.0) < 1e-6

    assert cpaths["rA_in"] == [(10, 1, 0), (1, junc, 0), (junc, hub, 0)]
    assert cpaths["rA_out"] == [(hub, junc, 0), (junc, 1, 0), (1, 10, 0)]
    assert cpaths["rB_in"] == [(20, 2, 0), (2, junc, 0), (junc, hub, 0)]
    assert cpaths["rB_out"] == [(hub, junc, 0), (junc, 2, 0), (2, 20, 0)]
    assert cpaths["rC_thru"] == [
        (10, 1, 0),
        (1, junc, 0),
        (junc, hub, 0),
        (hub, junc, 0),
        (junc, 2, 0),
        (2, 20, 0),
    ]


def test_collapse_terminal_stations_collapses_single_portal_balloon_loop():
    """Single-portal balloon terminal loops collapse directly onto the anchor node."""
    # Subcase A: short driveway neck (23m <= spurRadius) into a street T-junction.
    g = nx.MultiDiGraph()
    coords = {
        10: (150.0, -50.0),   # east approach
        20: (-120.0, -140.0), # southwest approach
        2: (0.0, 0.0),        # street junction J
        1: (10.0, 20.6),      # loop portal (~23m NNE of J, <= spurRadius=60m)
        3: (60.0, 45.0),      # bay 1
        4: (40.0, 95.0),      # bay 2
        5: (-10.0, 75.0),     # bay 3
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 2), (20, 2), (2, 1), (1, 3), (3, 4), (4, 5), (5, 1)]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "rA_in": [(10, 2, 0), (2, 1, 0), (1, 3, 0)],
        "rA_out": [(3, 4, 0), (4, 5, 0), (5, 1, 0), (1, 2, 0), (2, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 1, 0), (1, 3, 0), (3, 4, 0)],
        "rB_out": [(4, 5, 0), (5, 1, 0), (1, 2, 0), (2, 20, 0)],
        "rC_in": [(10, 2, 0), (2, 1, 0), (1, 5, 0)],
        "rC_out": [(5, 1, 0), (1, 2, 0), (2, 10, 0)],
        "rD_thru": [
            (10, 2, 0),
            (2, 1, 0),
            (1, 3, 0),
            (3, 4, 0),
            (4, 5, 0),
            (5, 1, 0),
            (1, 2, 0),
            (2, 10, 0),
        ],
        "rF_through_loop": [
            (10, 2, 0),
            (2, 1, 0),
            (1, 3, 0),
            (3, 4, 0),
            (4, 5, 0),
            (5, 1, 0),
            (1, 2, 0),
            (2, 20, 0),
        ],
        "rE_bypass": [(10, 2, 0), (2, 20, 0)],
    }

    cg, cpaths = collapseTerminalStations(g, paths, minRoutes=3, spurRadius=60.0)

    for removed in (1, 3, 4, 5):
        assert removed not in cg
    assert set(cg.nodes) == {10, 20, 2}

    assert cpaths["rA_in"] == [(10, 2, 0)]
    assert cpaths["rA_out"] == [(2, 10, 0)]
    assert cpaths["rB_in"] == [(20, 2, 0)]
    assert cpaths["rB_out"] == [(2, 20, 0)]
    assert cpaths["rC_in"] == [(10, 2, 0)]
    assert cpaths["rC_out"] == [(2, 10, 0)]
    assert cpaths["rD_thru"] == [(10, 2, 0), (2, 10, 0)]
    assert cpaths["rF_through_loop"] == [(10, 2, 0), (2, 20, 0)]
    assert cpaths["rE_bypass"] == [(10, 2, 0), (2, 20, 0)]

    # Subcase B: single long approach (200m > spurRadius), portal 1 stays anchored.
    gb = nx.MultiDiGraph()
    coords_b = {
        10: (-200.0, 0.0),
        1: (0.0, 0.0),
        3: (40.0, 40.0),
        4: (80.0, 0.0),
        5: (40.0, -40.0),
    }
    for nid, (x, y) in coords_b.items():
        gb.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 3), (3, 4), (4, 5), (5, 1)]:
        ls = LineString([coords_b[u], coords_b[v]])
        rev = LineString([coords_b[v], coords_b[u]])
        gb.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        gb.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths_b = {
        "r1_in": [(10, 1, 0), (1, 3, 0)],
        "r1_out": [(3, 4, 0), (4, 5, 0), (5, 1, 0), (1, 10, 0)],
        "r2_in": [(10, 1, 0), (1, 3, 0), (3, 4, 0)],
        "r2_out": [(4, 5, 0), (5, 1, 0), (1, 10, 0)],
        "r3_in": [(10, 1, 0), (1, 5, 0)],
        "r3_out": [(5, 1, 0), (1, 10, 0)],
    }
    cgb, cpaths_b = collapseTerminalStations(gb, paths_b, minRoutes=3, spurRadius=60.0)
    assert set(cgb.nodes) == {10, 1}
    assert cpaths_b["r1_in"] == [(10, 1, 0)]
    assert cpaths_b["r1_out"] == [(1, 10, 0)]


def test_collapse_multi_portal_terminals_builds_mated_platform():
    """All-terminating 4-portal hub collapses into a W--M--E parallel platform."""
    g = nx.MultiDiGraph()
    coords = {
        # External approaches
        100: (-300.0, 0.0),    # west
        101: (0.0, 300.0),     # north
        102: (-100.0, -300.0), # south
        103: (300.0, 0.0),     # east
        # 4 boundary portals on a perimeter loop
        1: (-90.0, 0.0),
        2: (-10.0, 80.0),
        3: (-60.0, -80.0),
        4: (100.0, -15.0),
        # Interior terminal bays (north and south loops)
        10: (-25.0, 10.0),
        11: (25.0, 10.0),
        12: (0.0, -30.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    edges = [
        (100, 1), (101, 2), (102, 3), (103, 4),
        (1, 2), (2, 4), (4, 12), (12, 3), (3, 1),
        (1, 10), (10, 11), (11, 4), (10, 12),
    ]
    for u, v in edges:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "w1": [(100, 1, 0), (1, 10, 0)],
        "n1": [(101, 2, 0), (2, 1, 0), (1, 10, 0)],
        "s1": [(102, 3, 0), (3, 12, 0)],
        "e1": [(103, 4, 0), (4, 11, 0)],
        "e2": [(103, 4, 0), (4, 11, 0)],
    }

    cg, cpaths = collapseMultiPortalTerminals(
        g, paths, minRoutes=4, minPortals=4, localRadius=250.0, maxCyclePerimeter=900.0
    )

    assert 10 not in cg and 11 not in cg and 12 not in cg
    added = sorted(n for n in cg.nodes if n not in coords)
    assert len(added) == 3
    w_node, m_node, e_node = added
    assert cg.has_edge(w_node, m_node) and cg.has_edge(m_node, e_node)
    # All routes terminate at midpoint M from opposite ends W and E.
    assert cpaths["w1"][-1] == (w_node, m_node, 0)
    assert cpaths["e1"][-1] == (e_node, m_node, 0)


def test_collapse_multi_portal_terminals_clusters_nearby_rail_spur_and_adj_cycle():
    """A rail spur terminal within Euclidean range merges into the bus hub,
    an adjacent small driveway triangle is absorbed, and a side portal balances ends.
    """
    g = nx.MultiDiGraph()
    coords = {
        # External approaches
        100: (0.0, -300.0),    # south
        101: (-250.0, 250.0),  # nw rail
        102: (0.0, 300.0),     # north
        103: (300.0, 120.0),   # east (beyond driveway triangle)
        # Boundary portals
        1: (0.0, -100.0),      # south portal
        2: (-90.0, 90.0),      # nw rail portal
        3: (0.0, 110.0),       # north portal
        4: (130.0, 110.0),     # east portal (apex of adjacent driveway triangle)
        # Bus bay cycle interior
        10: (10.0, 0.0),       # bus bay 1
        11: (20.0, 60.0),      # bus bay 2 (shared with driveway triangle)
        12: (60.0, 110.0),     # north-east corner (shared with driveway triangle)
        # Rail spur interior (35m Euclidean from bus bay 10, >180m along graph)
        20: (-25.0, 0.0),      # rail terminal platform
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    edges = [
        (100, 1), (101, 2), (102, 3), (103, 4),
        # Bus loop
        (1, 2), (2, 3), (3, 12), (12, 11), (11, 10), (10, 1),
        # Adjacent small driveway triangle (11 -- 12 -- 4 -- 11, perim ~240m)
        (12, 4), (4, 11),
        # Rail spur connecting back at portal 2 (length ~111m from 2, graph dist to 10 > 200m)
        (2, 20),
    ]
    for u, v in edges:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "s1": [(100, 1, 0), (1, 10, 0)],
        "n1": [(102, 3, 0), (3, 12, 0), (12, 11, 0)],
        "n2": [(102, 3, 0), (3, 12, 0), (12, 11, 0)],
        "e1": [(103, 4, 0), (4, 11, 0)],
        "rail": [(101, 2, 0), (2, 20, 0)],
    }

    # GTFS route_type 2 marks "rail" as the corridor the platform aligns with.
    schedule = SimpleNamespace(
        trips=pd.DataFrame({"shape_id": list(paths), "route_id": list(paths)}),
        routes=pd.DataFrame(
            {"route_id": list(paths), "route_type": [2 if r == "rail" else 3 for r in paths]}
        ),
    )

    cg, cpaths = collapseMultiPortalTerminals(
        g,
        paths,
        schedule,
        minRoutes=5,
        minPortals=4,
        clusterDist=150.0,
        euclidClusterDist=80.0,
    )

    # Rail spur (20) and driveway triangle corners (11, 12) are absorbed; portal 4 remains.
    assert 20 not in cg and 10 not in cg and 11 not in cg and 12 not in cg
    assert 4 in cg
    added = sorted(n for n in cg.nodes if n not in coords)
    assert len(added) == 3
    w_node, m_node, e_node = added
    assert cpaths["rail"][-1][1] == m_node
    assert cpaths["s1"][-1][1] == m_node
    assert cpaths["e1"][-1][1] == m_node
    # East side-cone portal (4) balances onto the same end as south (1) against north/nw (2, 3).
    assert cpaths["e1"][-1][0] == cpaths["s1"][-1][0]
    assert cpaths["n1"][-1][0] != cpaths["s1"][-1][0]


def test_collapse_multi_portal_terminals_three_portal_with_opposite_side_through():
    """3-portal terminal with an opposite-side through-running route collapses cleanly."""
    g = nx.MultiDiGraph()
    coords = {
        # External approaches
        100: (-100.0, -300.0),  # south-west (Ainslie S)
        101: (-100.0, 300.0),   # north-west (Ainslie N)
        102: (300.0, 0.0),      # east (Wellington)
        # 3 portals
        1: (-80.0, -50.0),      # south-west portal
        2: (-80.0, 50.0),       # north-west portal
        3: (80.0, 0.0),         # east portal
        # Interior bus bay loop
        10: (-60.0, 0.0),
        11: (0.0, 40.0),
        12: (0.0, -40.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    edges = [
        (100, 1), (101, 2), (102, 3),
        (1, 2), (2, 11), (11, 3), (3, 12), (12, 1),
        (1, 10), (10, 2),
    ]
    for u, v in edges:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "nw1": [(101, 2, 0), (2, 10, 0)],
        "sw1": [(100, 1, 0), (1, 12, 0)],
        "sw2": [(100, 1, 0), (1, 12, 0)],
        "e1": [(102, 3, 0), (3, 11, 0)],
        "e2": [(102, 3, 0), (3, 11, 0)],
        "thru": [(100, 1, 0), (1, 12, 0), (12, 3, 0), (3, 102, 0)],
    }

    cg, cpaths = collapseMultiPortalTerminals(
        g, paths, minRoutes=5, minPortals=3, platformHalfLength=100.0
    )

    assert 10 not in cg and 11 not in cg and 12 not in cg
    added = sorted(n for n in cg.nodes if n not in coords)
    assert len(added) == 3
    w_node, m_node, e_node = added
    # Through-running route passes straight across W -- M -- E without U-turning.
    assert cpaths["thru"] == [
        (100, 1, 0),
        (1, w_node, 0),
        (w_node, m_node, 0),
        (m_node, e_node, 0),
        (e_node, 3, 0),
        (3, 102, 0),
    ]
    assert cpaths["nw1"][-1] == (w_node, m_node, 0)
    assert cpaths["e1"][-1] == (e_node, m_node, 0)


def test_collapse_multi_portal_terminals_does_not_fold_side_approach():
    """Equally busy portals must not leave a side approach doubling back to its end.

    Coordinates follow Ainslie Terminal: the south-west and east portals carry the same
    number of routes, and the south-west one is farther from the bays, so aiming the
    platform at the busiest, farthest portal sends the north-west routes past the
    midpoint and back.
    """
    g = nx.MultiDiGraph()
    coords = {
        # External approaches
        100: (-65.0, -242.0),  # south-west
        101: (-27.0, 300.0),   # north-west
        102: (250.0, -31.0),   # east
        # Portals
        1: (-55.0, -48.0),
        2: (-43.0, 57.0),
        3: (54.0, 31.0),
        # Interior bus bay loop
        10: (-34.0, -3.0),
        11: (15.0, 42.0),
        12: (17.0, -24.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [
        (100, 1), (101, 2), (102, 3),
        (1, 10), (10, 2), (2, 11), (11, 3), (3, 12), (12, 1),
    ]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "sw1": [(100, 1, 0), (1, 12, 0)],
        "sw2": [(100, 1, 0), (1, 10, 0)],
        "nw1": [(101, 2, 0), (2, 10, 0)],
        "e1": [(102, 3, 0), (3, 11, 0)],
        "e2": [(102, 3, 0), (3, 12, 0)],
    }

    cg, cpaths = collapseMultiPortalTerminals(g, paths, minRoutes=5, minPortals=3)

    end_by_route = {r: p[-1][0] for r, p in cpaths.items()}
    assert len({p[-1][1] for p in cpaths.values()}) == 1
    assert end_by_route["nw1"] == end_by_route["sw1"] == end_by_route["sw2"]
    assert end_by_route["e1"] == end_by_route["e2"] != end_by_route["nw1"]

    # The old axis turned the north-west routes by about 130 degrees at the platform end.
    max_turn_deg = 120.0
    for path in cpaths.values():
        (a, b, _), (_, c, _) = path[-2:]
        xy = [(cg.nodes[n]["x"], cg.nodes[n]["y"]) for n in (a, b, c)]
        h_in = math.atan2(xy[1][1] - xy[0][1], xy[1][0] - xy[0][0])
        h_out = math.atan2(xy[2][1] - xy[1][1], xy[2][0] - xy[1][0])
        turn = abs(math.degrees(math.remainder(h_out - h_in, math.tau)))
        assert turn < max_turn_deg


def _roundabout_ring(cx: float, cy: float, r: float = 20.0) -> list[LineString]:
    import math

    pts = [
        (cx + r * math.cos(2 * math.pi * i / 16), cy + r * math.sin(2 * math.pi * i / 16))
        for i in range(17)
    ]
    return [LineString(pts)]


def test_collapse_roundabouts_three_way_and_through():
    """Three-way roundabout collapses interior zigzags and spurs to one hub;
    two-way through-roundabout subsequently merges into a single straight edge.
    """
    g = nx.MultiDiGraph()
    coords = {
        # External nodes
        100: (-200.0, 0.0),   # west approach
        101: (200.0, 0.0),    # east approach
        102: (0.0, -200.0),   # south approach
        # Interior roundabout skeleton nodes (inside r=20 + buffer=15 -> 35m)
        1: (-25.0, 5.0),      # west perimeter kink
        2: (-5.0, 12.0),      # zigzag interior
        3: (5.0, -8.0),       # zigzag interior
        4: (25.0, -4.0),      # east perimeter kink
        5: (3.0, -24.0),      # south perimeter kink
        6: (0.0, 26.0),       # unused north spur
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)

    # Give west approach an intermediate outside vertex that should be preserved
    west_ls = LineString([(-200.0, 0.0), (-80.0, 5.0), (-25.0, 5.0)])
    g.add_edge(100, 1, key=0, geom=west_ls, length=west_ls.length, terminal=False)
    g.add_edge(1, 100, key=0, geom=LineString(list(reversed(west_ls.coords))), length=west_ls.length, terminal=False)

    for u, v in [(1, 2), (2, 3), (3, 4), (4, 101), (3, 5), (5, 102), (2, 6)]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "thru": [(100, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 101, 0)],
        "turn": [(100, 1, 0), (1, 2, 0), (2, 3, 0), (3, 5, 0), (5, 102, 0)],
    }
    rbs = _roundabout_ring(0.0, 0.0, r=20.0)

    cg, cpaths = collapseRoundabouts(g, paths, rbs, bufferRadius=15.0)
    for interior in (1, 2, 3, 4, 5, 6):
        assert interior not in cg
    hubs = [n for n in cg.nodes if n not in {100, 101, 102}]
    assert len(hubs) == 1
    h = hubs[0]
    assert abs(cg.nodes[h]["x"]) < 1e-3
    assert abs(cg.nodes[h]["y"]) < 1e-3
    # Outside vertex (-80, 5) preserved on west approach; interior kink (-25, 5) dropped
    west_coords = list(cg[100][h][0]["geom"].coords)
    assert (-80.0, 5.0) in west_coords
    assert (-25.0, 5.0) not in west_coords
    assert cpaths["thru"] == [(100, h, 0), (h, 101, 0)]
    assert cpaths["turn"] == [(100, h, 0), (h, 102, 0)]

    # If only the through route exists, mergeColinearPassthroughs straightens it into 1 edge
    cg2, cpaths2 = collapseRoundabouts(g, {"thru": paths["thru"]}, rbs, bufferRadius=15.0)
    mg2, mpaths2 = mergeColinearPassthroughs(cg2, cpaths2)
    assert mpaths2["thru"] == [(100, 101, 0)]


def test_collapse_roundabouts_consecutive_and_skips_uturn():
    """Consecutive roundabouts share an edge that re-attaches hub-to-hub,
    while a roundabout with a U-turn is left untouched.
    """
    g = nx.MultiDiGraph()
    coords = {
        100: (-200.0, 0.0),
        1: (-20.0, 5.0),    # RB1 west
        2: (20.0, -5.0),    # RB1 east
        3: (180.0, 5.0),    # RB2 west (center at x=200)
        4: (220.0, -5.0),   # RB2 east
        101: (400.0, 0.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(100, 1), (1, 2), (2, 3), (3, 4), (4, 101)]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    rbs = _roundabout_ring(0.0, 0.0, r=20.0) + _roundabout_ring(200.0, 0.0, r=20.0)
    paths = {"s1": [(100, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 101, 0)]}

    cg, cpaths = collapseRoundabouts(g, paths, rbs, bufferRadius=15.0)
    assert len(cpaths["s1"]) == 3
    h1 = cpaths["s1"][0][1]
    h2 = cpaths["s1"][1][1]
    assert cpaths["s1"] == [(100, h1, 0), (h1, h2, 0), (h2, 101, 0)]
    assert cg.has_edge(h1, h2, 0)

    # U-turn at RB1: should skip RB1
    uturn_paths = {"u": [(100, 1, 0), (1, 2, 0), (2, 1, 0), (1, 100, 0)]}
    cg_u, cpaths_u = collapseRoundabouts(g, uturn_paths, _roundabout_ring(0.0, 0.0, r=20.0))
    assert 1 in cg_u and 2 in cg_u
    assert cpaths_u == uturn_paths

    # Roundabout exceeding maxApproaches is skipped
    cg_cap, cpaths_cap = collapseRoundabouts(
        g, paths, _roundabout_ring(0.0, 0.0, r=20.0), maxApproaches=1
    )
    assert 1 in cg_cap and 2 in cg_cap
    assert cpaths_cap == paths


def test_collapse_roundabouts_absorbs_approach_flares():
    """Approach-flare Y-junctions sitting just outside the buffered roundabout
    polygon (e.g. 5m past bufferRadius) are absorbed when they connect to >=2
    interior nodes, collapsing a 4-way roundabout cleanly to one hub.
    """
    g = nx.MultiDiGraph()
    coords = {
        # External approaches
        100: (-200.0, 0.0),   # west
        101: (200.0, 0.0),    # east
        102: (0.0, 200.0),    # north
        103: (0.0, -200.0),   # south
        # Interior ring nodes (inside r=20 + buffer=15 -> 35m)
        1: (-25.0, 0.0),
        2: (0.0, -25.0),
        3: (22.0, 15.0),
        # Approach-flare Y-junctions just outside r=35m (at 40m -> 5m outside filled)
        4: (40.0, 0.0),       # east flare connecting to 2 and 3
        5: (0.0, 40.0),       # north flare connecting to 1 and 3
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [
        (100, 1), (1, 2), (2, 103),
        (2, 4), (4, 101), (4, 3),
        (3, 5), (5, 102), (5, 1),
    ]:
        ls = LineString([coords[u], coords[v]])
        rev = LineString([coords[v], coords[u]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)

    paths = {
        "ew": [(100, 1, 0), (1, 2, 0), (2, 4, 0), (4, 101, 0)],
        "ns": [(102, 5, 0), (5, 1, 0), (1, 2, 0), (2, 103, 0)],
        "ne": [(101, 4, 0), (4, 3, 0), (3, 5, 0), (5, 102, 0)],
        "turn": [(100, 1, 0), (1, 2, 0), (2, 103, 0)],
    }
    rbs = _roundabout_ring(0.0, 0.0, r=20.0)

    cg, cpaths = collapseRoundabouts(g, paths, rbs, bufferRadius=15.0, flareMargin=15.0)
    for interior in (1, 2, 3, 4, 5):
        assert interior not in cg
    hubs = [n for n in cg.nodes if n not in {100, 101, 102, 103}]
    assert len(hubs) == 1
    h = hubs[0]
    assert cpaths["ew"] == [(100, h, 0), (h, 101, 0)]
    assert cpaths["ns"] == [(102, h, 0), (h, 103, 0)]
    assert cpaths["ne"] == [(101, h, 0), (h, 102, 0)]
    assert cpaths["turn"] == [(100, h, 0), (h, 103, 0)]

    # With flareMargin=0, the conflict on flare nodes 4 & 5 skips the roundabout
    cg0, cpaths0 = collapseRoundabouts(g, paths, rbs, bufferRadius=15.0, flareMargin=0.0)
    assert 4 in cg0 and 5 in cg0
    assert cpaths0 == paths


def test_prune_shape_end_defects_trims_suffix_and_prefix_shortcuts():
    """Straight-line chords near shape ends that cut across empty space are trimmed."""
    # Legitimate street corridor going east then north to a terminal at (600, 400).
    good_corridor = LineString(
        [(0.0, 0.0), (200.0, 0.0), (400.0, 0.0), (600.0, 0.0), (600.0, 200.0), (600.0, 400.0)]
    )
    # Defective suffix: follows street to (200, 0), then jumps straight across
    # diagonal (~566m) to (600, 400) and continues 40m into the terminal bay.
    bad_suffix = LineString(
        [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (600.0, 400.0), (640.0, 400.0)]
    )
    # Defective prefix on a separate corridor: starts with a 40m stub at (600, 400)
    # and jumps straight (~600m) to (0, 0) instead of following the street.
    bad_prefix = LineString(
        [(640.0, 400.0), (600.0, 400.0), (0.0, 0.0), (0.0, 100.0), (0.0, 200.0)]
    )
    # Legitimate isolated one-way suburban terminal loop far from other shapes.
    suburban_loop = LineString(
        [(0.0, 0.0), (0.0, -300.0), (-300.0, -300.0), (-300.0, -600.0), (-200.0, -600.0)]
    )

    cleaned = pruneShapeEndDefects(
        {
            "good": good_corridor,
            "bad_suffix": bad_suffix,
            "bad_prefix": bad_prefix,
            "loop": suburban_loop,
        }
    )

    assert list(cleaned["good"].coords) == list(good_corridor.coords)
    assert list(cleaned["bad_suffix"].coords) == [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0)]
    assert list(cleaned["bad_prefix"].coords) == [(0.0, 0.0), (0.0, 100.0), (0.0, 200.0)]
    assert list(cleaned["loop"].coords) == list(suburban_loop.coords)


def test_prune_path_end_defects_trims_cached_path_and_removes_orphan_edges():
    """Cached matched paths are trimmed at the cut point and unused shortcut edges removed."""
    good_ls = LineString([(0.0, 0.0), (200.0, 0.0), (600.0, 0.0), (600.0, 400.0), (640.0, 400.0)])
    bad_ls = LineString([(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (600.0, 400.0), (640.0, 400.0)])
    raw_lines = {"good": good_ls, "bad": bad_ls}
    clean_lines = pruneShapeEndDefects(raw_lines)

    g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 0.0),
        2: (200.0, 0.0),
        3: (600.0, 0.0),
        4: (600.0, 400.0),
        5: (640.0, 400.0),
        6: (400.0, 200.0),  # intermediate node on the bogus diagonal chord
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (6, 4)]:
        ls = LineString([coords[u], coords[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "good": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0)],
        "bad": [(1, 2, 0), (2, 6, 0), (6, 4, 0), (4, 5, 0)],
    }

    pruned_g, pruned_paths = prunePathEndDefects(g, paths, raw_lines, clean_lines)
    assert pruned_paths["good"] == paths["good"]
    assert pruned_paths["bad"] == [(1, 2, 0)]
    # Bogus diagonal edges and isolated node 6 are removed; shared edge (4, 5) stays.
    assert 6 not in pruned_g
    assert not pruned_g.has_edge(2, 6)
    assert not pruned_g.has_edge(6, 4)
    assert pruned_g.has_edge(4, 5)

    # Running again on the already-trimmed path is a no-op.
    pruned_g2, pruned_paths2 = prunePathEndDefects(pruned_g, pruned_paths, raw_lines, clean_lines)
    assert pruned_paths2 == pruned_paths


def test_collapse_parallel_transit_bypasses_merges_adjacent_rail_row():
    # Street corridor 1 -- 2 -- 3 -- 4 carries bus routes r6 and r22.
    # Single-route rail bypass 2 -- 5 -- 6 -- 3 runs 25m parallel to 2 -- 3 (len 160m).
    g = nx.MultiDiGraph()
    coords = {
        1: (-100.0, 0.0),
        2: (0.0, 0.0),
        3: (160.0, 0.0),
        4: (260.0, 0.0),
        5: (0.0, -25.0),
        6: (160.0, -25.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (2, 5), (5, 6), (6, 3)]:
        ls = LineString([coords[u], coords[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "r6": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r22": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r301": [(1, 2, 0), (2, 5, 0), (5, 6, 0), (6, 3, 0), (3, 4, 0)],
    }

    cg, cpaths = collapseParallelTransitBypasses(g, paths)
    assert not cg.has_edge(5, 6)
    assert cpaths["r301"] == [(1, 2, 0), (2, 3, 0), (3, 4, 0)]
    assert cpaths["r6"] == paths["r6"]
    assert cpaths["r22"] == paths["r22"]


def test_normalize_topology_runs_full_pipeline_in_order():
    """normalize_topology chains reversal pruning, bypass collapse, and colinear merging through one seam."""
    # Corridor 1 -- 2 -- 3 -- 4 carries r6 and r22; single-route bypass 2 -- 5 -- 6 -- 3 runs 25m south;
    # node 7 is a short spurious side bounce off node 2 (40m).
    g = nx.MultiDiGraph()
    coords = {
        1: (-100.0, 0.0),
        2: (0.0, 0.0),
        3: (160.0, 0.0),
        4: (260.0, 0.0),
        5: (0.0, -25.0),
        6: (160.0, -25.0),
        7: (0.0, 40.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (2, 5), (5, 6), (6, 3), (2, 7)]:
        ls = LineString([coords[u], coords[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    straight = LineString([coords[1], coords[4]])
    clean_lines = {"r6": straight, "r22": straight, "r301": straight}
    paths = {
        "r6": [(1, 2, 0), (2, 7, 0), (7, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r22": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r301": [(1, 2, 0), (2, 5, 0), (5, 6, 0), (6, 3, 0), (3, 4, 0)],
    }

    ng, npaths = normalize_topology(
        g, paths, raw_linestrings=clean_lines, clean_linestrings=clean_lines
    )

    # Spurious bounce (2->7->2) is pruned, parallel bypass (5-6) is collapsed, and the remaining
    # straight corridor 1--2--3--4 collapses cleanly so all 3 shapes share the same normalized path.
    assert not ng.has_edge(5, 6)
    assert all((2, 7, 0) not in p and (7, 2, 0) not in p for p in npaths.values())
    assert npaths["r6"] == npaths["r22"] == npaths["r301"]
    assert npaths["r6"][0][0] == 1 and npaths["r6"][-1][1] == 4


def test_main_attaches_service_level_and_agency_and_respects_disabled(tmp_path, monkeypatch, capsys):
    import json

    from ..jarrett import main
    from ..packager import FakePackager, serialize_scene_layers

    _stub_pipeline_io(monkeypatch, tmp_path)
    cache_dir = tmp_path / "cache"
    pmtiles_on = tmp_path / "on" / "map.pmtiles"
    geojson_on = tmp_path / "on" / "map.geojson"
    cfg_on = tmp_path / "on.toml"
    cfg_on.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_on.as_posix()}"
geojson = "{geojson_on.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["all"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    pk_on = FakePackager()
    main(["--config", str(cfg_on)], packager=pk_on)
    stdout_on = capsys.readouterr().out
    assert "Service Levels:" in stdout_on
    assert "peak-only" in stdout_on

    geo_on = json.loads(geojson_on.read_text(encoding="utf-8"))
    line_feats_on = [
        f for f in geo_on["features"] if f["properties"].get("kind") in ("stroke", "junction")
    ]
    assert line_feats_on
    for feat in line_feats_on:
        props = feat["properties"]
        assert props["service_level"] == "peak-only"
        assert props["route_service_level"] == "peak-only"
        assert props["agency"] == "a1"

    urban_artifact = pk_on.artifacts[1]
    assert urban_artifact.band.name == "urban"
    urban_routes = serialize_scene_layers(urban_artifact.scene, "urban")["routes"]
    assert urban_routes
    for feat in urban_routes:
        assert feat["properties"]["service_level"] == "peak-only"
        assert feat["properties"]["route_service_level"] == "peak-only"
        assert feat["properties"]["agency"] == "a1"

    # Coarser band also receives carried-over service_level, identical route_service_level, and agency.
    city_artifact = pk_on.artifacts[0]
    city_routes = serialize_scene_layers(city_artifact.scene, "city")["routes"]
    assert city_routes
    for feat in city_routes:
        assert feat["properties"]["service_level"] == "peak-only"
        assert feat["properties"]["route_service_level"] == "peak-only"
        assert feat["properties"]["agency"] == "a1"

    # Now disable classification: report skipped, service_level/route_service_level omitted,
    # agency preserved, and drawing properties unchanged.
    pmtiles_off = tmp_path / "off" / "map.pmtiles"
    geojson_off = tmp_path / "off" / "map.geojson"
    cfg_off = tmp_path / "off.toml"
    cfg_off.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[classification]
enabled = false

[output]
pmtiles = "{pmtiles_off.as_posix()}"
geojson = "{geojson_off.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["all"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    pk_off = FakePackager()
    main(["--config", str(cfg_off)], packager=pk_off)
    stdout_off = capsys.readouterr().out
    assert "Service Levels:" not in stdout_off

    geo_off = json.loads(geojson_off.read_text(encoding="utf-8"))
    line_feats_off = [
        f for f in geo_off["features"] if f["properties"].get("kind") in ("stroke", "junction")
    ]
    assert len(line_feats_off) == len(line_feats_on)
    for feat_on, feat_off in zip(line_feats_on, line_feats_off):
        p_on, p_off = feat_on["properties"], feat_off["properties"]
        assert "service_level" not in p_off
        assert "route_service_level" not in p_off
        assert p_off["agency"] == "a1"
        assert p_off["stroke"] == p_on["stroke"]
        # Classification on draws peak-only one-way synthetic trips at max(1.0, 2.5 * 0.5) = 1.25 px;
        # off uses style.thickness (3.0 px).
        assert p_on["stroke-width"] == pytest.approx(1.25)
        assert p_off["stroke-width"] == 3.0
        assert p_off["stroke-opacity"] == p_on["stroke-opacity"]


def test_build_scene_corridor_service_level_falls_back_to_route_level():
    from ..config import StyleConfig
    from ..corridors import LayoutConfig
    from ..scene import build_scene
    from ..topology import canonical_edge
    from ..util import utm_projector_for_lon

    ek = (0, 1, 0)
    a = (0, ek)
    b = (1, ek)
    g = nx.Graph()
    g.add_edge(
        a,
        b,
        junction=False,
        geom=LineString([(0.0, 0.0), (100.0, 0.0)]),
        sequence=["r9"],
        offsets={"r9": 0.0},
    )
    cfg = LayoutConfig.from_style(StyleConfig(), {"r9": {}}, latitude=43.45, reference_zoom=14.0)
    utm = utm_projector_for_lon(-80.5, 43.45)

    # Stub edge missing from corridor_service_levels falls back to route_service_levels[route]
    # when corridor_service_levels is provided (finest band).
    scene_stub = build_scene(
        g,
        cfg,
        utm,
        corridor_service_levels={},
        route_service_levels={"r9": "frequent"},
        service_level_rank={"frequent": 0, "all-day": 1},
    )
    assert len(scene_stub.strokes) == 1
    assert scene_stub.strokes[0].service_level == "frequent"
    assert scene_stub.strokes[0].route_service_level == "frequent"

    # Explicit corridor entry still takes precedence over route-level fallback.
    scene_explicit = build_scene(
        g,
        cfg,
        utm,
        corridor_service_levels={(canonical_edge(0, 1, 0), "r9"): "all-day"},
        route_service_levels={"r9": "frequent"},
        service_level_rank={"frequent": 0, "all-day": 1},
    )
    assert scene_explicit.strokes[0].service_level == "all-day"
    assert scene_explicit.strokes[0].route_service_level == "frequent"

    # Coarser band (corridor_service_levels=None) still omits service_level.
    scene_coarse = build_scene(
        g,
        cfg,
        utm,
        corridor_service_levels=None,
        route_service_levels={"r9": "frequent"},
        service_level_rank={"frequent": 0, "all-day": 1},
    )
    assert scene_coarse.strokes[0].service_level is None
    assert scene_coarse.strokes[0].route_service_level == "frequent"


def test_main_service_level_groups_and_overrides_end_to_end(tmp_path, monkeypatch, capsys):
    from .. import jarrett as cli_mod
    from ..classify import classify_service_levels as real_classify
    from ..jarrett import main
    from ..multiscale import build_coarse_band_topologies as real_build_coarse
    from ..multiscale import build_fine_topology as real_build_fine
    from ..packager import FakePackager, serialize_scene_layers
    from ..util import utm_projector_for_schedule

    stops = pd.DataFrame(
        [
            {"stop_id": "s1", "stop_name": "Alpha", "stop_lat": 43.45, "stop_lon": -80.50},
            {"stop_id": "s2", "stop_name": "Beta", "stop_lat": 43.46, "stop_lon": -80.49},
            {"stop_id": "s3", "stop_name": "Gamma", "stop_lat": 43.47, "stop_lon": -80.48},
        ]
    )
    routes = pd.DataFrame(
        [
            {"route_id": "r7", "route_short_name": "7", "route_type": 3, "route_color": "0000FF", "agency_id": "grt"},
            {"route_id": "r301", "route_short_name": "301", "route_type": 0, "route_color": "00AA00", "agency_id": "grt"},
            {"route_id": "r3011", "route_short_name": "3011", "route_type": 3, "route_color": "999999", "agency_id": "grt"},
        ]
    )
    agencies = pd.DataFrame([{"agency_id": "grt", "agency_name": "GRT"}])
    # r7 runs every 15 min from 07:00 to 18:30 (classified 'frequent').
    # r301 runs only peak-only (will be forced to 'frequent' via [[classification_overrides]]).
    # r3011 runs every 15 min too, but is excluded by 'regular' so must NOT enter G_fine.
    trip_rows = []
    st_rows = []
    for idx, hour in enumerate(range(7, 19)):
        for quarter in (0, 15, 30, 45):
            if hour == 18 and quarter > 30:
                continue
            t0 = f"{hour:02d}:{quarter:02d}:00"
            t1 = f"{hour:02d}:{quarter + 5:02d}:00"
            for rid, sid in (("r7", "sh7"), ("r3011", "sh3011")):
                tid = f"{rid}_{idx}_{quarter}"
                trip_rows.append({"trip_id": tid, "route_id": rid, "shape_id": sid, "direction_id": 0})
                st_rows.append({"trip_id": tid, "stop_id": "s1", "stop_sequence": 1, "arrival_time": t0, "departure_time": t0})
                st_rows.append({"trip_id": tid, "stop_id": "s2", "stop_sequence": 2, "arrival_time": t1, "departure_time": t1})
    trip_rows.append({"trip_id": "r301_am", "route_id": "r301", "shape_id": "sh301", "direction_id": 0})
    st_rows.append({"trip_id": "r301_am", "stop_id": "s1", "stop_sequence": 1, "arrival_time": "08:00:00", "departure_time": "08:00:00"})
    st_rows.append({"trip_id": "r301_am", "stop_id": "s2", "stop_sequence": 2, "arrival_time": "08:05:00", "departure_time": "08:05:00"})

    feed = SimpleNamespace(
        agency=agencies,
        routes=routes,
        stops=stops,
        trips=pd.DataFrame(trip_rows),
        stop_times=pd.DataFrame(st_rows),
        shapes=pd.DataFrame(
            [
                {"shape_id": "sh7", "shape_pt_lat": 43.45, "shape_pt_lon": -80.50, "shape_pt_sequence": 1},
                {"shape_id": "sh7", "shape_pt_lat": 43.46, "shape_pt_lon": -80.49, "shape_pt_sequence": 2},
                {"shape_id": "sh301", "shape_pt_lat": 43.45, "shape_pt_lon": -80.50, "shape_pt_sequence": 1},
                {"shape_id": "sh301", "shape_pt_lat": 43.46, "shape_pt_lon": -80.49, "shape_pt_sequence": 2},
                {"shape_id": "sh3011", "shape_pt_lat": 43.46, "shape_pt_lon": -80.49, "shape_pt_sequence": 1},
                {"shape_id": "sh3011", "shape_pt_lat": 43.47, "shape_pt_lon": -80.48, "shape_pt_sequence": 2},
            ]
        ),
    )
    utm = utm_projector_for_schedule(feed)
    ls_main = LineString([utm(-80.50, 43.45), utm(-80.49, 43.46)])
    ls_shuttle = LineString([utm(-80.49, 43.46), utm(-80.48, 43.47)])
    raw_lines = {"sh7": ls_main, "sh301": ls_main, "sh3011": ls_shuttle}

    events: list[str] = []
    seen_union_routes: list[frozenset[str]] = []

    def fake_get_schedule(**_kwargs):
        return feed, dict(raw_lines), [], []

    def spy_build_fine(*args, **kwargs):
        events.append("build_fine_topology")
        seen_union_routes.append(frozenset(kwargs["union_routes"]))
        return real_build_fine(*args, **kwargs)

    def spy_classify(*args, **kwargs):
        events.append("classify_service_levels")
        return real_classify(*args, **kwargs)

    def spy_build_coarse(*args, **kwargs):
        events.append("build_coarse_band_topologies")
        return real_build_coarse(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", fake_get_schedule)
    monkeypatch.setattr(cli_mod, "build_fine_topology", spy_build_fine)
    monkeypatch.setattr(cli_mod, "classify_service_levels", spy_classify)
    monkeypatch.setattr(cli_mod, "build_coarse_band_topologies", spy_build_coarse)

    cache_dir = tmp_path / "cache"
    pmtiles_path = tmp_path / "out" / "map.pmtiles"
    cfg_path = tmp_path / "jarrett.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
pmtiles = "{pmtiles_path.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.shuttle]
routes = ["3011"]

[route_groups.regular]
none_of = ["shuttle"]

[route_groups.ion]
routes = ["301"]

[route_groups.frequent]
service_levels = ["frequent"]

[route_groups.regular_frequent]
all_of = ["regular", "frequent"]

[[service_levels]]
name = "frequent"
max_headway = 15
width = 6.0

[[classification_overrides]]
groups = ["ion"]
service_level = "frequent"

[stations]
routes = ["frequent"]

[[style.route_rules]]
groups = ["frequent"]
color = "c8102e"
width = 8.0

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["regular_frequent"]
shields = ["frequent"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["regular_frequent"]
shields = ["frequent"]
""",
        encoding="utf-8",
    )

    pk = FakePackager()
    main(["--config", str(cfg_path)], packager=pk)
    stdout = capsys.readouterr().out

    # Exact two-phase order: G_fine -> classify -> G_b.
    assert events == [
        "build_fine_topology",
        "classify_service_levels",
        "build_coarse_band_topologies",
    ]
    # Shuttle route 3011 is excluded from G_fine before classification even runs!
    assert seen_union_routes == [frozenset({"r7", "r301"})]
    assert "301 (manual)" in stdout

    urban_layers = serialize_scene_layers(pk.artifacts[1].scene, "urban")
    drawn_routes = {f["properties"]["route"] for f in urban_layers["routes"]}
    assert drawn_routes == {"r7", "r301"}
    assert "r3011" not in drawn_routes
    # Route Style Rule targeting the service_levels group applied color & width
    # (scaled to 4.0 px because the synthetic fixture trips are one-way).
    for feat in urban_layers["routes"]:
        assert feat["properties"]["stroke"] == "#c8102e"
        assert feat["properties"]["stroke-width"] == pytest.approx(4.0)
    # Stations and shields targeting the service_levels group were populated.
    assert len(urban_layers["stations"]) >= 1
    assert len(urban_layers["shields"]) >= 1
    assert {f["properties"]["route"] for f in urban_layers["shields"]} <= {"r7", "r301"}


def test_main_stopping_patterns_with_classification_disabled_and_detect_false(
    tmp_path, monkeypatch, capsys
):
    import json

    from .. import jarrett as cli_mod
    from ..jarrett import main
    from ..multiscale import build_fine_topology as real_build_fine
    from ..packager import FakePackager, serialize_scene_layers
    from ..util import utm_projector_for_schedule

    # 13 stops spaced ~300 m apart horizontally along 43.45 N (~3.6 km corridor).
    n_stops = 13
    d_lon = 0.0037  # ~300 m at 43.45 N
    lon0, lat0 = -80.52, 43.45
    stops = pd.DataFrame(
        [
            {
                "stop_id": f"s{i}",
                "stop_name": f"Stop {i}",
                "stop_lat": lat0,
                "stop_lon": lon0 + i * d_lon,
            }
            for i in range(n_stops)
        ]
    )
    routes = pd.DataFrame(
        [
            {"route_id": "r_local", "route_short_name": "1", "route_type": 3, "route_color": "0000FF", "agency_id": "grt"},
            {"route_id": "r_expr", "route_short_name": "201", "route_type": 3, "route_color": "00AA00", "agency_id": "grt"},
            {"route_id": "r_shuttle", "route_short_name": "3011", "route_type": 3, "route_color": "999999", "agency_id": "grt"},
        ]
    )
    agencies = pd.DataFrame([{"agency_id": "grt", "agency_name": "GRT"}])
    trip_rows = []
    st_rows = []
    for rid, sid, idxs in (
        ("r_local", "sh_local", list(range(n_stops))),
        ("r_expr", "sh_expr", [0, 3, 6, 9, 12]),
        ("r_shuttle", "sh_shuttle", [0, 3, 6, 9, 12]),
    ):
        tid = f"t_{rid}"
        trip_rows.append({"trip_id": tid, "route_id": rid, "shape_id": sid, "direction_id": 0})
        for seq, stop_i in enumerate(idxs):
            t = f"08:{seq * 2:02d}:00"
            st_rows.append({"trip_id": tid, "stop_id": f"s{stop_i}", "stop_sequence": seq + 1, "arrival_time": t, "departure_time": t})

    shape_rows = []
    for sid in ("sh_local", "sh_expr", "sh_shuttle"):
        shape_rows.append({"shape_id": sid, "shape_pt_lat": lat0, "shape_pt_lon": lon0, "shape_pt_sequence": 1})
        shape_rows.append({"shape_id": sid, "shape_pt_lat": lat0, "shape_pt_lon": lon0 + (n_stops - 1) * d_lon, "shape_pt_sequence": 2})

    feed = SimpleNamespace(
        agency=agencies,
        routes=routes,
        stops=stops,
        trips=pd.DataFrame(trip_rows),
        stop_times=pd.DataFrame(st_rows),
        shapes=pd.DataFrame(shape_rows),
    )
    utm = utm_projector_for_schedule(feed)
    ls = LineString([utm(lon0, lat0), utm(lon0 + (n_stops - 1) * d_lon, lat0)])
    raw_lines = {"sh_local": ls, "sh_expr": ls, "sh_shuttle": ls}

    seen_union_routes: list[frozenset[str]] = []

    def fake_get_schedule(**_kwargs):
        return feed, dict(raw_lines), [], []

    def spy_build_fine(*args, **kwargs):
        seen_union_routes.append(frozenset(kwargs["union_routes"]))
        return real_build_fine(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "getScheduleAndShapes", fake_get_schedule)
    monkeypatch.setattr(cli_mod, "build_fine_topology", spy_build_fine)

    cache_dir = tmp_path / "cache"
    pmtiles_on = tmp_path / "on" / "map.pmtiles"
    geojson_on = tmp_path / "on" / "map.geojson"
    cfg_on = tmp_path / "on.toml"
    cfg_on.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[classification]
enabled = false

[output]
pmtiles = "{pmtiles_on.as_posix()}"
geojson = "{geojson_on.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.shuttle]
routes = ["3011"]

[route_groups.regular]
none_of = ["shuttle"]

[route_groups.express]
stopping_patterns = ["limited-stop-express"]

[route_groups.regular_express]
all_of = ["regular", "express"]

[[bands]]
name = "city"
min_zoom = 11
max_zoom = 13
reference_zoom = 12
routes = ["regular_express"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["regular"]
""",
        encoding="utf-8",
    )

    pk_on = FakePackager()
    main(["--config", str(cfg_on)], packager=pk_on)
    stdout_on = capsys.readouterr().out
    assert "Service Levels:" not in stdout_on
    assert "Stopping Patterns:" in stdout_on
    assert "limited-stop-express (1): 201" in stdout_on
    assert "conventional (1): 1" in stdout_on

    # Shuttle 3011 excluded from G_fine before detection runs!
    assert seen_union_routes == [frozenset({"r_local", "r_expr"})]

    city_routes = serialize_scene_layers(pk_on.artifacts[0].scene, "city")["routes"]
    assert {f["properties"]["route"] for f in city_routes} == {"r_expr"}
    assert all(f["properties"]["stopping_pattern"] == "limited-stop-express" for f in city_routes)

    geo_on = json.loads(geojson_on.read_text(encoding="utf-8"))
    by_route = {}
    for feat in geo_on["features"]:
        props = feat["properties"]
        if props.get("kind") in ("stroke", "junction"):
            by_route.setdefault(props["route"], set()).add(props.get("stopping_pattern"))
    assert by_route == {
        "r_local": {"conventional"},
        "r_expr": {"limited-stop-express"},
    }

    # Now set detect = false with one manual override: only the overridden route carries
    # stopping_pattern; other routes omit the property completely.
    pmtiles_off = tmp_path / "off" / "map.pmtiles"
    geojson_off = tmp_path / "off" / "map.geojson"
    cfg_off = tmp_path / "off.toml"
    cfg_off.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[classification]
enabled = false

[stopping_patterns]
detect = false

[output]
pmtiles = "{pmtiles_off.as_posix()}"
geojson = "{geojson_off.as_posix()}"
max_tile_zoom = 14

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.shuttle]
routes = ["3011"]

[route_groups.regular]
none_of = ["shuttle"]

[route_groups.expr_static]
routes = ["201"]

[[classification_overrides]]
groups = ["expr_static"]
stopping_pattern = "inter-city"

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["regular"]
""",
        encoding="utf-8",
    )

    pk_off = FakePackager()
    main(["--config", str(cfg_off)], packager=pk_off)
    stdout_off = capsys.readouterr().out
    assert "Stopping Patterns:" in stdout_off
    assert "inter-city (1): 201 (manual)" in stdout_off

    geo_off = json.loads(geojson_off.read_text(encoding="utf-8"))
    for feat in geo_off["features"]:
        props = feat["properties"]
        if props.get("kind") not in ("stroke", "junction"):
            continue
        if props["route"] == "r_expr":
            assert props["stopping_pattern"] == "inter-city"
        else:
            assert "stopping_pattern" not in props

    # When detect = false AND no manual overrides exist, report is omitted and no line
    # carries stopping_pattern.
    geojson_none = tmp_path / "none" / "map.geojson"
    cfg_none = tmp_path / "none.toml"
    cfg_none.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[classification]
enabled = false

[stopping_patterns]
detect = false

[output]
geojson = "{geojson_none.as_posix()}"

[cache]
topology_dir = "{cache_dir.as_posix()}"

[route_groups.shuttle]
routes = ["3011"]

[route_groups.regular]
none_of = ["shuttle"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["regular"]
""",
        encoding="utf-8",
    )
    main(["--config", str(cfg_none)], packager=FakePackager())
    stdout_none = capsys.readouterr().out
    assert "Stopping Patterns:" not in stdout_none
    geo_none = json.loads(geojson_none.read_text(encoding="utf-8"))
    for feat in geo_none["features"]:
        if feat["properties"].get("kind") in ("stroke", "junction"):
            assert "stopping_pattern" not in feat["properties"]


def test_build_scene_carries_stopping_pattern_on_strokes_and_junctions():
    from ..config import StyleConfig
    from ..corridors import LayoutConfig
    from ..scene import build_scene
    from ..util import utm_projector_for_lon

    ek1 = (0, 1, 0)
    ek2 = (1, 2, 0)
    a1, b1 = (0, ek1), (1, ek1)
    a2, b2 = (1, ek2), (2, ek2)
    g = nx.Graph()
    g.add_edge(
        a1,
        b1,
        junction=False,
        geom=LineString([(0.0, 0.0), (100.0, 0.0)]),
        sequence=["r1", "r2"],
        offsets={"r1": 0.0, "r2": 10.0},
    )
    g.add_edge(
        a2,
        b2,
        junction=False,
        geom=LineString([(120.0, 0.0), (220.0, 100.0)]),
        sequence=["r1", "r3"],
        offsets={"r1": 0.0, "r3": 10.0},
    )
    g.add_edge(
        b1,
        a2,
        junction=True,
        routes={"r1": [("t1", 1)]},
        interlines={((b1, "r2"), (a2, "r3")): 1},
    )
    g.nodes[b1]["order"] = [a2]
    g.nodes[a2]["order"] = [b1]

    cfg = LayoutConfig.from_style(
        StyleConfig(), {"r1": {}, "r2": {}, "r3": {}}, latitude=43.45, reference_zoom=14.0
    )
    utm = utm_projector_for_lon(-80.5, 43.45)
    scene = build_scene(
        g,
        cfg,
        utm,
        route_stopping_patterns={
            "r1": "limited-stop-express",
            "r2": "conventional",
            "r3": "inter-city",
        },
    )
    expected = {
        "r1": "limited-stop-express",
        "r2": "conventional",
        "r3": "inter-city",
    }
    assert len(scene.strokes) == 4
    assert all(s.stopping_pattern == expected[s.route] for s in scene.strokes)
    # 1 same-route junction (r1) + 2 interline halves (r2, r3)
    assert len(scene.junctions) == 3
    assert {j.route for j in scene.junctions} == {"r1", "r2", "r3"}
    assert all(j.stopping_pattern == expected[j.route] for j in scene.junctions)

    geojson = scene.to_geojson()
    for feat in geojson["features"]:
        props = feat["properties"]
        if props.get("kind") in ("stroke", "junction"):
            assert props["stopping_pattern"] == expected[props["route"]]


def test_fade_hex_color_blends_in_srgb():
    from ..scene import DARK_THEME_BG_COLOR, LIGHT_THEME_BG_COLOR, fade_hex_color

    assert LIGHT_THEME_BG_COLOR == "#f4f4f1"
    assert DARK_THEME_BG_COLOR == "#0f172a"
    # fade == 0 leaves colour unchanged (lowercased with leading #).
    assert fade_hex_color("#00857C", LIGHT_THEME_BG_COLOR, 0.0) == "#00857c"
    # fade == 1 reaches exact background colour.
    assert fade_hex_color("#6b7280", LIGHT_THEME_BG_COLOR, 1.0) == "#f4f4f1"
    assert fade_hex_color("#6b7280", DARK_THEME_BG_COLOR, 1.0) == "#0f172a"
    # 0.4 fade of #6b7280 (107, 114, 128) toward #f4f4f1 (244, 244, 241)
    # -> round(0.6*107 + 0.4*244)=162 (a2), round(0.6*114 + 0.4*244)=166 (a6), round(0.6*128 + 0.4*241)=173 (ad)
    assert fade_hex_color("#6b7280", LIGHT_THEME_BG_COLOR, 0.4) == "#a2a6ad"
    # 0.4 fade of #00857c (0, 133, 124) toward #f4f4f1 (244, 244, 241) -> #62b1ab (GRT route 62).
    assert fade_hex_color("#00857c", LIGHT_THEME_BG_COLOR, 0.4) == "#62b1ab"
    # 0.4 fade of #6b7280 (107, 114, 128) toward #0f172a (15, 23, 42)
    # -> round(0.6*107 + 0.4*15)=70 (46), round(0.6*114 + 0.4*23)=78 (4e), round(0.6*128 + 0.4*42)=94 (5e)
    assert fade_hex_color("#6b7280", DARK_THEME_BG_COLOR, 0.4) == "#464e5e"
    # Custom fade value works identically.
    assert fade_hex_color("#ff0000", "#000000", 0.5) == "#800000"
    with pytest.raises(ValueError, match="fade must be in"):
        fade_hex_color("#ffffff", "#000000", 1.2)
    with pytest.raises(ValueError, match="6-digit hex"):
        fade_hex_color("#fff", "#000000", 0.4)


def test_build_scene_fades_per_stretch_and_keeps_shields_unfaded_and_continuous():
    from ..config import RouteShieldStyle, ServiceLevelConfig, StyleConfig
    from ..corridors import LayoutConfig
    from ..scene import (
        DARK_THEME_BG_COLOR,
        LIGHT_THEME_BG_COLOR,
        build_scene,
        fade_hex_color,
    )
    from ..topology import canonical_edge
    from ..util import utm_projector_for_lon

    ek1 = (0, 1, 0)
    ek2 = (1, 2, 0)
    n0, n1_a = (0, ek1), (1, ek1)
    n1_b, n2 = (1, ek2), (2, ek2)

    g = nx.Graph()
    g.add_node(n0, order=[])
    g.add_node(n1_a, order=[n1_b], level_split=True)
    g.add_node(n1_b, order=[n1_a], level_split=True)
    g.add_node(n2, order=[])
    g.add_edge(
        n0,
        n1_a,
        junction=False,
        geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
        sequence=["r1"],
        offsets={"r1": 0.0},
    )
    g.add_edge(
        n1_b,
        n2,
        junction=False,
        geom=LineString([(210.0, 10.0), (410.0, 10.0)]),
        sequence=["r1"],
        offsets={"r1": 0.0},
    )
    g.add_edge(
        n1_a,
        n1_b,
        junction=True,
        routes={"r1": [("t1", 1)]},
    )

    levels = (
        ServiceLevelConfig(name="all-day", kind="all-day", max_gap=180.0, width=3.5, color="00857c"),
        ServiceLevelConfig(name="custom-fade", kind="infrequent", width=1.5, color="6b7280", fade=0.5),
    )
    route_meta = {"r1": {"route_short_name": "7", "route_color": "0055aa"}}
    cfg = LayoutConfig.from_style(
        StyleConfig(),
        route_meta,
        latitude=43.45,
        reference_zoom=14.0,
        service_levels=levels,
        route_service_levels={"r1": "all-day"},
        corridor_service_levels={
            (canonical_edge(0, 1, 0), "r1"): "all-day",
            (canonical_edge(1, 2, 0), "r1"): "custom-fade",
        },
    )
    utm = utm_projector_for_lon(-80.5, 43.45)
    scene = build_scene(
        g,
        cfg,
        utm,
        route_metadata=route_meta,
        shield_routes={"r1"},
        shield_style=RouteShieldStyle(),
        band_name="urban",
        corridor_service_levels={
            (canonical_edge(0, 1, 0), "r1"): "all-day",
            (canonical_edge(1, 2, 0), "r1"): "custom-fade",
        },
        route_service_levels={"r1": "all-day"},
        service_level_rank={"all-day": 0, "custom-fade": 1},
        service_levels=levels,
    )

    # Taper spans the shorter junction curve and continues onto the custom-fade stroke;
    # all taper pieces stay solid and unfaded until fade begins after the taper ends.
    assert scene.junctions
    assert all(j.service_level == "custom-fade" for j in scene.junctions)
    assert all(j.taper for j in scene.junctions)
    assert all(j.stroke_color == "#0055aa" and j.stroke_color_dark is None for j in scene.junctions)
    faded_strokes = [s for s in scene.strokes if s.service_level == "custom-fade" and not s.taper]
    assert len(faded_strokes) == 1
    assert faded_strokes[0].stroke_color == fade_hex_color(
        "#0055aa", LIGHT_THEME_BG_COLOR, 0.5
    )
    assert faded_strokes[0].stroke_color_dark == fade_hex_color(
        "#0055aa", DARK_THEME_BG_COLOR, 0.5
    )
    all_day_strokes = [s for s in scene.strokes if s.service_level == "all-day"]
    assert len(all_day_strokes) == 1
    assert all_day_strokes[0].stroke_color == "#0055aa"
    assert all_day_strokes[0].stroke_color_dark is None

    # GeoJSON keeps separate strokes & junctions and omits stroke_dark on unfaded/taper features.
    gj = scene.to_geojson()
    stroke_feats = [f for f in gj["features"] if f["properties"].get("kind") == "stroke"]
    junc_feats = [f for f in gj["features"] if f["properties"].get("kind") == "junction"]
    assert len(junc_feats) == len(scene.junctions)
    unfaded = next(f for f in stroke_feats if f["properties"]["service_level"] == "all-day")
    faded = next(
        f
        for f in stroke_feats
        if f["properties"]["service_level"] == "custom-fade" and not f["properties"].get("taper")
    )
    assert "stroke_dark" not in unfaded["properties"]
    assert faded["properties"]["stroke_dark"] == faded_strokes[0].stroke_color_dark
    assert all("stroke_dark" not in f["properties"] for f in junc_feats)
    assert all(f["properties"].get("taper") is True for f in junc_feats)

    # Route Shield keeps full unfaded colour and chains continuously across the level split.
    assert len(scene.shields) == 1
    assert scene.shields[0].color == "#0055aa"
    assert scene.shields[0].geometry.length > 400.0


def test_assign_route_sort_keys_modes_and_geojson_order():
    from shapely.geometry import LineString

    from ..scene import JunctionCurve, MapScene, RouteStroke, assign_route_sort_keys
    from ..util import utm_projector_for_lon

    def _make_items():
        line = LineString([(540000.0, 4810000.0), (540100.0, 4810000.0)])
        return [
            RouteStroke(route="r22", geometry=line, stroke_color="#00857c", stroke_width=3.5, service_level="all-day"),
            JunctionCurve(route="r7", geometry=line, stroke_color="#c8102e", stroke_width=6.0, service_level="frequent"),
            RouteStroke(route="r7", geometry=line, stroke_color="#c8102e", stroke_width=6.0, service_level="frequent"),
            JunctionCurve(route="r22", geometry=line, stroke_color="#00857c", stroke_width=3.5, service_level="frequent"),
            RouteStroke(route="r301", geometry=line, stroke_color="#0055aa", stroke_width=9.0, service_level="frequent"),
        ]

    meta = {
        "r301": {"route_short_name": "301"},
        "r7": {"route_short_name": "7"},
        "r22": {"route_short_name": "22"},
    }
    levels = {"r301": "frequent", "r7": "frequent", "r22": "all-day"}
    ranks = {"frequent": 0, "all-day": 1}

    # Default: frequent_first -> r301 (thicker frequent) > r7 (frequent) > r22 (all-day).
    items = _make_items()
    keys = assign_route_sort_keys(
        items,
        "frequent_first",
        route_metadata=meta,
        route_service_levels=levels,
        service_level_rank=ranks,
    )
    assert keys == {"r301": 2.0, "r7": 1.0, "r22": 0.0}
    # Every stroke and junction of a route shares that route's unique sort_key
    # (even when one segment has a different corridor service_level).
    assert len({item.sort_key for item in items if item.route == "r22"}) == 1
    assert len({item.sort_key for item in items if item.route == "r7"}) == 1

    # GeoJSON emits line features sorted bottom-to-top (ascending sort_key).
    utm = utm_projector_for_lon(-80.5, 43.45)
    scene = MapScene(
        strokes=[i for i in items if isinstance(i, RouteStroke)],
        junctions=[i for i in items if isinstance(i, JunctionCurve)],
        stations=[],
        utm=utm,
    )
    gj = scene.to_geojson()
    line_routes = [f["properties"]["route"] for f in gj["features"]]
    line_keys = [f["properties"]["sort_key"] for f in gj["features"]]
    assert line_routes == ["r22", "r22", "r7", "r7", "r301"]
    assert line_keys == [0.0, 0.0, 1.0, 1.0, 2.0]

    # least_frequent_first reverses the order.
    items_rev = _make_items()
    keys_rev = assign_route_sort_keys(
        items_rev,
        "least_frequent_first",
        route_metadata=meta,
        route_service_levels=levels,
        service_level_rank=ranks,
    )
    assert keys_rev == {"r22": 2.0, "r7": 1.0, "r301": 0.0}

    # Custom order puts listed routes on top in listed order, matching short name or id.
    items_custom = _make_items()
    keys_custom = assign_route_sort_keys(
        items_custom,
        ["22", "r301"],
        route_metadata=meta,
        route_service_levels=levels,
        service_level_rank=ranks,
    )
    assert keys_custom == {"r22": 2.0, "r301": 1.0, "r7": 0.0}


def test_assign_route_sort_keys_custom_order_accepts_numeric_ranges():
    from ..scene import RouteStroke, assign_route_sort_keys

    line = LineString([(0.0, 0.0), (100.0, 0.0)])
    items = [
        RouteStroke(route=rid, geometry=line, stroke_color="#000000", stroke_width=3.0)
        for rid in ("r7", "r201", "r205")
    ]
    meta = {rid: {"route_short_name": rid[1:]} for rid in ("r7", "r201", "r205")}

    keys = assign_route_sort_keys(items, ["200-299", "7"], route_metadata=meta)

    assert keys == {"r201": 2.0, "r205": 1.0, "r7": 0.0}


def test_main_warns_about_route_order_entries_matching_no_route(tmp_path, monkeypatch):
    from ..jarrett import main

    _stub_pipeline_io(monkeypatch, tmp_path)
    cfg_path = tmp_path / "jarrett.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[output]
geojson = "{(tmp_path / 'out.geojson').as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache').as_posix()}"

[style]
route_order = ["999", "r7", "300-399", "500-599"]
""",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match="route_order") as caught:
        main(["--config", str(cfg_path)])

    message = next(str(w.message) for w in caught if "route_order" in str(w.message))
    assert message.endswith("loaded feeds: '999', '500-599'")
