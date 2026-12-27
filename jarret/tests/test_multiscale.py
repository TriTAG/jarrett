"""Unit tests for multi-scale Road Topology, provenance, and keyed cache in jarret.multiscale."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import network_topology as nt
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString

from ..config import (
    BandConfig,
    Dimension,
    JarrettConfig,
    ResolvedTopologyConfig,
    StyleConfig,
    TopologyConfig,
)
from ..multiscale import (
    BandTopology,
    ProvenanceMap,
    ProvenanceTarget,
    TopologyCache,
    build_coarse_band_topologies,
    build_fine_topology,
    build_multiscale_topologies,
    compute_band_hash,
    compute_fine_hash,
)
from ..route_groups import ResolvedRouteGroups, RouteGroupConfig
from ..topology import EdgeLineage, canonical_edge, directed_orientation


def test_provenance_map_bidirectional_and_compose():
    f1 = (1, 2, 0)
    f2 = (3, 4, 0)
    f3 = (5, 6, 0)
    pmap = ProvenanceMap(
        {
            f1: (ProvenanceTarget((10, 20, 0), 1, 100.0),),
            f2: (ProvenanceTarget((20, 30, 0), -1, 80.0),),
            f3: (ProvenanceTarget((40, 50, 0), 1, 60.0),),
        }
    )

    assert pmap.coarse_targets(f1) == (ProvenanceTarget((10, 20, 0), 1, 100.0),)
    assert pmap.fine_sources((20, 30, 0)) == ((f2, -1, 80.0),)
    assert pmap.coarse_targets((99, 100, 0)) == ()
    assert pmap.fine_sources((99, 100, 0)) == ()

    # Compose: (10,20,0) and (20,30,0) merge into (10,30,0) with (20,30,0) flipped; (40,50,0) splits into two.
    lineage = EdgeLineage(
        {
            (10, 20, 0): (((10, 30, 0), 1),),
            (20, 30, 0): (((10, 30, 0), -1),),
            (40, 50, 0): (((40, 45, 0), 1), ((45, 50, 0), -1)),
        }
    )
    composed = pmap.compose(lineage)
    assert composed.coarse_targets(f1) == (ProvenanceTarget((10, 30, 0), 1, 100.0),)
    assert composed.coarse_targets(f2) == (ProvenanceTarget((10, 30, 0), 1, 80.0),)
    assert set(composed.fine_sources((10, 30, 0))) == {(f1, 1, 100.0), (f2, 1, 80.0)}
    assert composed.coarse_targets(f3) == (
        ProvenanceTarget((40, 45, 0), 1, 30.0),
        ProvenanceTarget((45, 50, 0), -1, 30.0),
    )

    # Deleted coarse edge drops from composed provenance.
    deleted = composed.compose(EdgeLineage({(40, 45, 0): ()}))
    assert deleted.coarse_targets(f3) == (ProvenanceTarget((45, 50, 0), -1, 30.0),)


def test_cache_hashes_and_topology_cache_roundtrip_and_clean(tmp_path):
    clean = {"s1": LineString([(0.0, 0.0), (100.0, 0.0)]), "s2": LineString([(0.0, 10.0), (100.0, 10.0)])}
    clean_reordered = {"s2": clean["s2"], "s1": clean["s1"]}
    raw = dict(clean)
    rb1 = LineString([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)])
    rb2 = LineString([(200.0, 0.0), (210.0, 0.0), (210.0, 10.0), (200.0, 0.0)])
    topo_m = ResolvedTopologyConfig(
        thickness=8.0,
        min_inner_perimeter=150.0,
        turn_threshold=10.0,
        scope=35.0,
        merge_gap=20.0,
        increment=50.0,
    )

    h1 = compute_fine_hash(clean, raw, [rb1, rb2], topo_m, frozenset({"r1", "r2"}))
    h2 = compute_fine_hash(clean_reordered, raw, [rb2, rb1], topo_m, frozenset({"r2", "r1"}))
    assert h1 == h2

    # Mutating any input key changes the fine hash.
    assert h1 != compute_fine_hash(clean, raw, [rb1], topo_m, frozenset({"r1", "r2"}))
    assert h1 != compute_fine_hash(clean, raw, [rb1, rb2], topo_m, frozenset({"r1"}))
    assert h1 != compute_fine_hash(
        clean,
        raw,
        [rb1, rb2],
        ResolvedTopologyConfig(12.0, 150.0, 10.0, 35.0, 20.0, 50.0),
        frozenset({"r1", "r2"}),
    )
    assert h1 != compute_fine_hash(
        clean, raw, [rb1, rb2], topo_m, frozenset({"r1", "r2"}), cache_version=999
    )
    assert h1 != compute_fine_hash(
        clean, raw, [rb1, rb2], topo_m, frozenset({"r1", "r2"}), nt_version="9.9.9"
    )

    bh1 = compute_band_hash(h1, topo_m, frozenset({"r1"}))
    assert bh1 != compute_band_hash("otherfine", topo_m, frozenset({"r1"}))
    assert bh1 != compute_band_hash(h1, topo_m, frozenset({"r1", "r2"}))
    assert bh1 != compute_band_hash(h1, topo_m, frozenset({"r1"}), nt_version="9.9.9")

    cache = TopologyCache(tmp_path)
    g = nx.MultiDiGraph()
    g.add_node(1, x=0.0, y=0.0)
    fine_bt = BandTopology("urban", g, {"s1": []}, None)
    cache.save_fine(h1, fine_bt.graph, fine_bt.paths)
    assert (tmp_path / f"fine_{h1}.pickle").exists()
    loaded_g, loaded_p = cache.load_fine(h1)
    assert set(loaded_g.nodes) == {1} and loaded_p == {"s1": []}

    pmap = ProvenanceMap({(1, 2, 0): (ProvenanceTarget((10, 20, 0), 1, 50.0),)})
    cache.save_band("region", bh1, g, {"s1": []}, pmap)
    assert (tmp_path / f"band_region_{bh1}.pickle").exists()
    bg, bp, bprov = cache.load_band("region", bh1)
    assert set(bg.nodes) == {1} and bp == {"s1": []}
    assert bprov.coarse_targets((1, 2, 0)) == (ProvenanceTarget((10, 20, 0), 1, 50.0),)

    # Non-cache file is preserved by clean().
    sentinel = tmp_path / "notes.txt"
    sentinel.write_text("keep", encoding="utf-8")
    removed = cache.clean()
    assert removed == 2
    assert not (tmp_path / f"fine_{h1}.pickle").exists()
    assert not (tmp_path / f"band_region_{bh1}.pickle").exists()
    assert sentinel.exists()


def _make_schedule(shape_routes: list[tuple[str, str]]) -> SimpleNamespace:
    trips = pd.DataFrame(
        [{"shape_id": sid, "route_id": rid} for sid, rid in shape_routes]
    )
    route_ids = sorted({rid for _, rid in shape_routes})
    routes = pd.DataFrame(
        [{"route_id": rid, "route_short_name": rid, "route_type": 3} for rid in route_ids]
    )
    return SimpleNamespace(trips=trips, routes=routes)


def test_build_multiscale_topologies_non_nested_union_and_cache_sharing(tmp_path, monkeypatch):
    # Non-nested route sets: region carries express (omitted at urban); urban carries local.
    route_groups_cfg = {
        "local_grp": RouteGroupConfig(routes=("local",)),
        "express_grp": RouteGroupConfig(routes=("express",)),
    }
    route_meta = {
        "local": {"route_id": "local", "route_short_name": "L", "route_type": 3},
        "express": {"route_id": "express", "route_short_name": "E", "route_type": 2},
    }
    route_groups = ResolvedRouteGroups.from_metadata(route_groups_cfg, route_meta)
    bands = (
        BandConfig(name="region", min_zoom=9, max_zoom=11, reference_zoom=10.0, routes=("express_grp",)),
        BandConfig(name="urban", min_zoom=11, max_zoom=17, reference_zoom=14.0, routes=("local_grp",)),
    )
    cfg = JarrettConfig(
        route_groups=route_groups_cfg,
        bands=bands,
        style=StyleConfig(thickness=3.0),
    )
    schedule = _make_schedule([("s_local", "local"), ("s_express", "express")])
    clean = {
        "s_local": LineString([(0.0, 0.0), (2000.0, 0.0)]),
        "s_express": LineString([(0.0, 500.0), (2000.0, 500.0)]),
    }
    cache_dir = tmp_path / "topo_cache"

    calls = []
    real_get_topo = nt.getNetworkTopology

    def spy_get_topo(*args, **kwargs):
        calls.append(kwargs.get("thickness"))
        return real_get_topo(*args, **kwargs)

    monkeypatch.setattr(nt, "getNetworkTopology", spy_get_topo)

    # 1. Single-band build for "region" builds fine_<hash>.pickle over union + band_region_<hash>.pickle.
    fine_bt, band_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
        target_bands=("region",),
    )
    assert len(calls) == 2  # G_fine + region
    assert set(fine_bt.paths.keys()) == {"s_local", "s_express"}
    assert set(band_bts.keys()) == {"region"}
    assert set(band_bts["region"].paths.keys()) == {"s_express"}
    assert band_bts["region"].provenance is not None
    fine_files = list(cache_dir.glob("fine_*.pickle"))
    assert len(fine_files) == 1
    assert len(list(cache_dir.glob("band_region_*.pickle"))) == 1

    # 2. Full build reuses BOTH fine_<hash>.pickle and band_region_<hash>.pickle with zero new nt calls.
    calls.clear()
    fine_bt2, all_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
    )
    assert calls == []
    assert list(cache_dir.glob("fine_*.pickle")) == fine_files
    assert set(all_bts.keys()) == {"region", "urban"}
    assert set(all_bts["urban"].paths.keys()) == {"s_local"}
    assert all_bts["urban"].provenance is None
    assert set(fine_bt2.paths.keys()) == {"s_local", "s_express"}

    # 3. Changing style does not invalidate fine or region cache.
    cfg_style = replace(cfg, style=StyleConfig(thickness=5.0))
    build_multiscale_topologies(
        cfg_style,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
    )
    assert calls == []

    # 4. recompute_bands=True reuses fine_<hash>.pickle and rebuilds only coarse band "region".
    build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
        recompute_bands=True,
    )
    assert len(calls) == 1

    # 5. recompute_all=True rebuilds both G_fine and coarse band "region".
    calls.clear()
    build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
        recompute_all=True,
    )
    assert len(calls) == 2


def test_build_multiscale_topologies_folds_couplet_with_signed_provenance(tmp_path):
    # Parallel one-way Couplet 60m apart carrying opposite directions of route "301".
    bands = (
        BandConfig(name="region", min_zoom=9, max_zoom=11, reference_zoom=10.0),
        BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
    )
    cfg = JarrettConfig(bands=bands)
    route_meta = {"301": {"route_id": "301", "route_short_name": "301", "route_type": 0}}
    route_groups = ResolvedRouteGroups.from_metadata({}, route_meta)
    schedule = _make_schedule([("eb", "301"), ("wb", "301")])
    clean = {
        "eb": LineString([(0.0, 0.0), (2000.0, 0.0)]),
        "wb": LineString([(2000.0, 60.0), (0.0, 60.0)]),
    }

    fine_bt, band_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=tmp_path / "cache",
    )

    eb_fine_edges = {canonical_edge(u, v, k) for u, v, k in fine_bt.paths["eb"]}
    wb_fine_edges = {canonical_edge(u, v, k) for u, v, k in fine_bt.paths["wb"]}
    assert eb_fine_edges and wb_fine_edges
    # At street zoom (z_ML=14), the 60m Couplet stays split into two separate Corridors.
    assert eb_fine_edges.isdisjoint(wb_fine_edges)

    region_bt = band_bts["region"]
    assert region_bt.provenance is not None
    eb_coarse_edges = {canonical_edge(u, v, k) for u, v, k in region_bt.paths["eb"]}
    wb_coarse_edges = {canonical_edge(u, v, k) for u, v, k in region_bt.paths["wb"]}
    # At regional zoom (z_ML=10), the 60m Couplet folds automatically onto one Corridor.
    assert eb_coarse_edges == wb_coarse_edges
    assert len(eb_coarse_edges) == 1
    folded = next(iter(eb_coarse_edges))

    # Provenance traces both fine streets onto the single folded coarse edge with opposite signs.
    eb_u, eb_v, eb_k = fine_bt.paths["eb"][0]
    wb_u, wb_v, wb_k = fine_bt.paths["wb"][0]
    eb_targets = region_bt.provenance.coarse_targets(canonical_edge(eb_u, eb_v, eb_k))
    wb_targets = region_bt.provenance.coarse_targets(canonical_edge(wb_u, wb_v, wb_k))
    assert eb_targets and wb_targets
    assert eb_targets[0].coarse_edge == folded
    assert wb_targets[0].coarse_edge == folded
    assert eb_targets[0].overlap_m > 1500.0
    assert wb_targets[0].overlap_m > 1500.0
    eb_walk_sign = eb_targets[0].orientation * directed_orientation(eb_u, eb_v)
    wb_walk_sign = wb_targets[0].orientation * directed_orientation(wb_u, wb_v)
    assert eb_walk_sign == -wb_walk_sign

    sources = {s.fine_edge for s in region_bt.provenance.fine_sources(folded)}
    assert {canonical_edge(eb_u, eb_v, eb_k), canonical_edge(wb_u, wb_v, wb_k)} <= sources


def test_build_multiscale_topologies_handles_empty_band_routes(tmp_path):
    route_groups_cfg = {
        "local_grp": RouteGroupConfig(routes=("local",)),
        "ghost_grp": RouteGroupConfig(routes=("ghost",)),
    }
    route_meta = {"local": {"route_id": "local", "route_short_name": "L", "route_type": 3}}
    route_groups = ResolvedRouteGroups.from_metadata(route_groups_cfg, route_meta)
    bands = (
        BandConfig(name="region", min_zoom=9, max_zoom=11, reference_zoom=10.0, routes=("ghost_grp",)),
        BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0, routes=("local_grp",)),
    )
    cfg = JarrettConfig(route_groups=route_groups_cfg, bands=bands)
    schedule = _make_schedule([("s_local", "local")])
    clean = {"s_local": LineString([(0.0, 0.0), (1000.0, 0.0)])}

    _, band_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=tmp_path / "cache",
    )
    assert len(band_bts["region"].graph.edges) == 0
    assert band_bts["region"].paths == {}
    assert band_bts["region"].provenance == ProvenanceMap({})


def test_cli_flags_clean_cache_recompute_bands_and_full_run(tmp_path, monkeypatch):
    from .. import jarrett as jarrett_mod

    cache_dir = tmp_path / "topo_cache"
    cache_dir.mkdir()
    stale_fine = cache_dir / "fine_deadbeef.pickle"
    stale_band = cache_dir / "band_region_cafebabe.pickle"
    keep_file = cache_dir / "keep.txt"
    stale_fine.write_bytes(b"old")
    stale_band.write_bytes(b"old")
    keep_file.write_text("keep", encoding="utf-8")

    # --clean-cache without --output or --feeds wipes cache artifacts and exits cleanly.
    jarrett_mod.main(["--clean-cache", "--cache-dir", str(cache_dir)])
    assert not stale_fine.exists()
    assert not stale_band.exists()
    assert keep_file.exists()

    # --recompute-bands and --full-run are forwarded into build_fine_topology / build_coarse_band_topologies.
    fine_recorded: list[dict[str, object]] = []
    coarse_recorded: list[dict[str, object]] = []

    def fake_build_fine(cfg, **kwargs):
        fine_recorded.append(kwargs)
        finest = max(cfg.bands, key=lambda b: (b.reference_zoom, b.min_zoom, b.max_zoom))
        return BandTopology(finest.name, nx.MultiDiGraph(), {}, None), "fakehash", finest

    def fake_build_coarse(cfg, **kwargs):
        coarse_recorded.append(kwargs)
        return {
            name: BandTopology(name, nx.MultiDiGraph(), {}, ProvenanceMap({}))
            for name in kwargs["target_bands"]
        }

    class FakeScene:
        labels = ()

        def to_geojson(self):
            return {"type": "FeatureCollection", "features": []}

    class FakeMap:
        surviving_station_names = None

        def __init__(self, *args, **kwargs):
            pass

        def record_fine_orders(self, *args, **kwargs):
            pass

        def build_scene(self, preferred_label_sides=None):
            return FakeScene()

    monkeypatch.setattr(
        jarrett_mod,
        "getScheduleAndShapes",
        lambda **kwargs: (
            _make_schedule([("s1", "r1")]),
            {"s1": LineString([(0.0, 0.0), (500.0, 0.0)])},
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        jarrett_mod,
        "get_route_metadata",
        lambda schedule: {"r1": {"route_id": "r1", "route_short_name": "1", "route_type": 3}},
    )
    monkeypatch.setattr(jarrett_mod, "get_stop_bounding_box", lambda schedule: (43.4, -80.6, 43.6, -80.4))
    monkeypatch.setattr(jarrett_mod, "build_fine_topology", fake_build_fine)
    monkeypatch.setattr(jarrett_mod, "build_coarse_band_topologies", fake_build_coarse)
    monkeypatch.setattr(jarrett_mod, "TransitGraph", lambda *args, **kwargs: object())
    monkeypatch.setattr(jarrett_mod, "SimpleMap", FakeMap)

    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["local.zip"]

[cache]
topology_dir = "{cache_dir}"

[[bands]]
name = "region"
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

    out_geojson = tmp_path / "out.geojson"
    jarrett_mod.main(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(out_geojson),
            "--band",
            "region",
            "--recompute-bands",
        ]
    )
    assert len(fine_recorded) == 1
    assert fine_recorded[0]["recompute_all"] is False
    assert len(coarse_recorded) == 1
    assert coarse_recorded[0]["target_bands"] == ("urban", "region")
    assert coarse_recorded[0]["recompute_bands"] is True
    assert coarse_recorded[0]["recompute_all"] is False

    jarrett_mod.main(
        [
            "--config",
            str(cfg_path),
            "--output",
            str(out_geojson),
            "--band",
            "region",
            "--full-run",
        ]
    )
    assert len(fine_recorded) == 2
    assert fine_recorded[1]["recompute_all"] is True
    assert len(coarse_recorded) == 2
    assert coarse_recorded[1]["recompute_all"] is True
    assert coarse_recorded[1]["recompute_bands"] is False

    # --clean-cache with [output] in TOML (and no --output/--full-run/--recompute-bands)
    # still wipes the cache and exits cleanly without kicking off a full build.
    out_cfg_path = tmp_path / "cfg_with_out.toml"
    out_cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8") + f'\n[output]\ngeojson = "{out_geojson}"\n',
        encoding="utf-8",
    )
    (cache_dir / "fine_stale.pickle").write_bytes(b"stale")
    jarrett_mod.main(["--config", str(out_cfg_path), "--clean-cache"])
    assert not (cache_dir / "fine_stale.pickle").exists()
    assert len(fine_recorded) == 2
    assert len(coarse_recorded) == 2

    # --clean-cache --full-run with no output fails before wiping cached files.
    sentinel = cache_dir / "fine_keep.pickle"
    sentinel.write_bytes(b"keep")
    with pytest.raises(SystemExit) as exc_info:
        jarrett_mod.main(["--config", str(cfg_path), "--clean-cache", "--full-run"])
    assert exc_info.value.code == 2
    assert sentinel.exists()


def test_topology_cache_treats_corrupt_pickles_as_miss_and_band_hash_tracks_pixel_size(tmp_path):
    cache = TopologyCache(tmp_path)
    cache.fine_path("bad").write_bytes(b"not a valid pickle")
    cache.band_path("urban", "bad").write_bytes(b"truncated")
    assert cache.load_fine("bad") is None
    assert cache.load_band("urban", "bad") is None

    topo = ResolvedTopologyConfig(
        thickness=10.0,
        min_inner_perimeter=100.0,
        turn_threshold=10.0,
        scope=30.0,
        merge_gap=20.0,
        increment=50.0,
    )
    h1 = compute_band_hash("fine1", topo, ["7"], band_pixel_size=3.47)
    h2 = compute_band_hash("fine1", topo, ["7"], band_pixel_size=13.87)
    assert h1 != h2



@pytest.mark.parametrize(("carriageway_gap_m", "collapsed"), [(50.0, True), (0.0, False)])
def test_divided_highway_collapses_into_one_corridor(tmp_path, carriageway_gap_m, collapsed):
    route_meta = {"40": {"route_id": "40", "route_short_name": "40", "route_type": 3}}
    cfg = JarrettConfig(
        bands=(BandConfig(name="urban", min_zoom=11, max_zoom=17, reference_zoom=14.0),),
        topology=TopologyConfig(carriageway_gap=Dimension(carriageway_gap_m, "m")),
    )
    clean = {
        "eastbound": LineString([(0.0, 0.0), (5000.0, 0.0)]),
        "westbound": LineString([(5000.0, 40.0), (0.0, 40.0)]),
    }
    fine_bt, _ = build_multiscale_topologies(
        cfg,
        route_groups=ResolvedRouteGroups.from_metadata({}, route_meta),
        schedule=_make_schedule([("eastbound", "40"), ("westbound", "40")]),
        clean_linestrings=clean,
        latitude=43.5,
        cache_dir=tmp_path,
    )
    east, west = (
        {canonical_edge(*edge) for edge in fine_bt.paths[sid]} for sid in ("eastbound", "westbound")
    )
    # Each end of the joined stretch tapers back into two carriageways.
    shared_length = sum(fine_bt.graph.edges[edge]["length"] for edge in east & west)
    assert shared_length == pytest.approx(5000.0 if collapsed else 0.0, abs=250.0)


def test_shared_topology_street_band_keeps_urban_fine_reference_zoom(tmp_path, monkeypatch):
    from ..corridors import pixel_size_for_zoom

    route_meta = {
        "r1": {"route_id": "r1", "route_short_name": "1", "route_type": 3},
        "r2": {"route_id": "r2", "route_short_name": "2", "route_type": 3},
    }
    route_groups_cfg = {
        "urban_grp": RouteGroupConfig(routes=("r1",)),
        "street_grp": RouteGroupConfig(routes=("r1", "r2")),
    }
    route_groups = ResolvedRouteGroups.from_metadata(route_groups_cfg, route_meta)
    bands = (
        BandConfig(
            name="urban",
            min_zoom=13,
            max_zoom=15,
            reference_zoom=14.0,
            routes=("urban_grp",),
        ),
        BandConfig(
            name="street",
            min_zoom=15,
            max_zoom=17,
            reference_zoom=16.0,
            routes=("street_grp",),
            topology_from="urban",
        ),
    )
    cfg = JarrettConfig(route_groups=route_groups_cfg, bands=bands)
    schedule = _make_schedule([("s1", "r1"), ("s2", "r2")])
    clean = {
        "s1": LineString([(0.0, 0.0), (1500.0, 0.0)]),
        "s2": LineString([(0.0, 400.0), (1500.0, 400.0)]),
    }
    cache_dir = tmp_path / "topo_cache"

    calls = []
    real_get_topo = nt.getNetworkTopology

    def spy_get_topo(*args, **kwargs):
        calls.append(kwargs.get("thickness"))
        return real_get_topo(*args, **kwargs)

    monkeypatch.setattr(nt, "getNetworkTopology", spy_get_topo)

    expected_urban_thickness = cfg.topology.thickness.to_metres(
        pixel_size_for_zoom(43.5, 14.0)
    )
    fine_bt, all_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
    )

    # G_fine is built once at urban's reference_zoom=14 (not street's 16).
    assert len(calls) == 1
    assert calls[0] == pytest.approx(expected_urban_thickness)
    assert fine_bt.band_name == "urban"
    assert set(fine_bt.paths.keys()) == {"s1", "s2"}
    assert all_bts["urban"].graph is fine_bt.graph
    assert all_bts["street"].graph is fine_bt.graph
    assert all_bts["urban"].provenance is None
    assert all_bts["street"].provenance is None
    assert set(all_bts["urban"].paths.keys()) == {"s1"}
    assert set(all_bts["street"].paths.keys()) == {"s1", "s2"}
    assert len(list(cache_dir.glob("fine_*.pickle"))) == 1
    assert list(cache_dir.glob("band_*.pickle")) == []

    # Requesting only the child band reuses cached G_fine without building a coarse topology.
    calls.clear()
    fine_bt2, street_only = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=cache_dir,
        target_bands=("street",),
    )
    assert calls == []
    assert set(street_only.keys()) == {"street"}
    assert street_only["street"].graph is fine_bt2.graph
    assert street_only["street"].provenance is None
    assert set(street_only["street"].paths.keys()) == {"s1", "s2"}


def test_shared_topology_reuses_coarse_owner_and_filters_paths(tmp_path, monkeypatch):
    from .. import multiscale as multiscale_mod

    route_meta = {
        "r1": {"route_id": "r1", "route_short_name": "1", "route_type": 3},
        "r2": {"route_id": "r2", "route_short_name": "2", "route_type": 3},
        "r3": {"route_id": "r3", "route_short_name": "3", "route_type": 3},
    }
    route_groups_cfg = {
        "city_grp": RouteGroupConfig(routes=("r1",)),
        "city_detail_grp": RouteGroupConfig(routes=("r2",)),
        "urban_grp": RouteGroupConfig(routes=("r1", "r2", "r3")),
    }
    route_groups = ResolvedRouteGroups.from_metadata(route_groups_cfg, route_meta)
    bands = (
        BandConfig(
            name="city",
            min_zoom=9,
            max_zoom=11,
            reference_zoom=10.0,
            routes=("city_grp",),
        ),
        BandConfig(
            name="city_detail",
            min_zoom=11,
            max_zoom=13,
            reference_zoom=12.0,
            routes=("city_detail_grp",),
            topology_from="city",
        ),
        BandConfig(
            name="urban",
            min_zoom=13,
            max_zoom=17,
            reference_zoom=14.0,
            routes=("urban_grp",),
        ),
    )
    cfg = JarrettConfig(route_groups=route_groups_cfg, bands=bands)
    schedule = _make_schedule([("s1", "r1"), ("s2", "r2"), ("s3", "r3")])
    clean = {
        "s1": LineString([(0.0, 0.0), (2000.0, 0.0)]),
        "s2": LineString([(0.0, 600.0), (2000.0, 600.0)]),
        "s3": LineString([(0.0, 1200.0), (2000.0, 1200.0)]),
    }

    derive_calls: list[tuple[str, list[str]]] = []
    real_derive = multiscale_mod._derive_coarse_band

    def spy_derive(band_name, G_fine, paths_fine, band_shape_ids, *args, **kwargs):
        derive_calls.append((band_name, list(band_shape_ids)))
        return real_derive(band_name, G_fine, paths_fine, band_shape_ids, *args, **kwargs)

    monkeypatch.setattr(multiscale_mod, "_derive_coarse_band", spy_derive)

    _, band_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=tmp_path / "topo_cache",
    )

    assert derive_calls == [("city", ["s1", "s2"])]
    assert band_bts["city_detail"].graph is band_bts["city"].graph
    assert band_bts["city_detail"].provenance is band_bts["city"].provenance
    assert band_bts["city_detail"].provenance is not None
    assert set(band_bts["city"].paths.keys()) == {"s1"}
    assert set(band_bts["city_detail"].paths.keys()) == {"s2"}


@pytest.mark.parametrize("pinned_order", [0, 1])
def test_ordering_cascade_preserves_order_across_street_and_urban(tmp_path, pinned_order):
    from ..corridors import OrderingPriors, build_fine_edge_routes
    from ..graph import TransitGraph
    from ..transitmap import SimpleMap

    route_meta = {
        "A": {"route_id": "A", "route_short_name": "A", "route_type": 3},
        "B": {"route_id": "B", "route_short_name": "B", "route_type": 3},
    }
    route_groups = ResolvedRouteGroups.from_metadata({}, route_meta)
    bands = (
        BandConfig(name="urban", min_zoom=13, max_zoom=15, reference_zoom=14.0),
        BandConfig(
            name="street",
            min_zoom=15,
            max_zoom=17,
            reference_zoom=16.0,
            topology_from="urban",
        ),
    )
    cfg = JarrettConfig(bands=bands, style=StyleConfig(thickness=3.0))
    schedule = SimpleNamespace(
        routes=pd.DataFrame(
            [{"route_id": r, "route_short_name": r, "route_type": 3, "route_color": "336699"} for r in ("A", "B")]
        ),
        trips=pd.DataFrame(
            [
                {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
                {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
            ]
        ),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    clean = {
        "sA": LineString([(0.0, 0.0), (1500.0, 0.0)]),
        "sB": LineString([(0.0, 0.0), (1500.0, 0.0)]),
    }

    fine_bt, band_bts = build_multiscale_topologies(
        cfg,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=clean,
        raw_linestrings=clean,
        roundabouts=[],
        latitude=43.5,
        cache_dir=tmp_path / "topo_cache",
    )
    assert band_bts["street"].graph is fine_bt.graph
    assert band_bts["urban"].graph is fine_bt.graph
    assert band_bts["street"].provenance is None
    assert band_bts["urban"].provenance is None

    fine_edge_routes = build_fine_edge_routes(fine_bt.paths, schedule)
    prior_fine_orders: dict = {}

    street_tg = TransitGraph(band_bts["street"].graph, band_bts["street"].paths, schedule)
    street_map = SimpleMap(
        street_tg,
        style=cfg.style,
        reference_zoom=16.0,
        route_groups=route_groups,
        band_name="street",
        order_priors=OrderingPriors(
            fine_orders=prior_fine_orders,
            fine_graph=fine_bt.graph,
            provenance=band_bts["street"].provenance,
            fine_edge_routes=fine_edge_routes,
            chain_priors={0: {("A", "B"): (pinned_order, 1.25)}},
        ),
        provenance=band_bts["street"].provenance,
        fine_graph=fine_bt.graph,
        coarse_graph=band_bts["street"].graph,
        fine_paths=fine_bt.paths,
    )
    street_map.record_fine_orders(prior_fine_orders)
    assert prior_fine_orders

    urban_tg = TransitGraph(band_bts["urban"].graph, band_bts["urban"].paths, schedule)
    urban_map = SimpleMap(
        urban_tg,
        style=cfg.style,
        reference_zoom=14.0,
        route_groups=route_groups,
        band_name="urban",
        order_priors=OrderingPriors(
            fine_orders=prior_fine_orders,
            fine_graph=fine_bt.graph,
            provenance=band_bts["urban"].provenance,
            fine_edge_routes=fine_edge_routes,
        ),
        provenance=band_bts["urban"].provenance,
        fine_graph=fine_bt.graph,
        coarse_graph=band_bts["urban"].graph,
        fine_paths=fine_bt.paths,
    )
    assert urban_map.corridor_orders == street_map.corridor_orders


def test_split_fine_and_coarse_topology_excludes_non_possible_routes(tmp_path):
    route_meta = {
        "7": {"route_id": "7", "route_short_name": "7", "route_type": 3},
        "6": {"route_id": "6", "route_short_name": "6", "route_type": 3},
        "3011": {"route_id": "3011", "route_short_name": "3011", "route_type": 3},
    }
    groups = {
        "shuttle": RouteGroupConfig(routes=("3011",)),
        "regular": RouteGroupConfig(none_of=("shuttle",)),
        "frequent": RouteGroupConfig(service_levels=("frequent",)),
        "regular_frequent": RouteGroupConfig(all_of=("regular", "frequent")),
    }
    cfg = JarrettConfig(
        route_groups=groups,
        bands=(
            BandConfig(
                name="city",
                min_zoom=11,
                max_zoom=13,
                reference_zoom=12.0,
                routes=("regular_frequent",),
            ),
            BandConfig(
                name="urban",
                min_zoom=13,
                max_zoom=17,
                reference_zoom=14.0,
                routes=("regular",),
            ),
        ),
    )
    partial = ResolvedRouteGroups.partial_from_metadata(groups, route_meta)
    possible_union = frozenset().union(*(partial.possible(b.routes) for b in cfg.bands))
    assert possible_union == frozenset({"7", "6"})

    clean = {
        "s7": LineString([(0.0, 0.0), (1500.0, 0.0)]),
        "s6": LineString([(0.0, 300.0), (1500.0, 300.0)]),
        "s3011": LineString([(0.0, 600.0), (1500.0, 600.0)]),
    }
    schedule = _make_schedule([("s7", "7"), ("s6", "6"), ("s3011", "3011")])

    fine_bt, fine_hash, finest_band = build_fine_topology(
        cfg,
        union_routes=possible_union,
        schedule=schedule,
        clean_linestrings=clean,
        latitude=43.5,
        cache_dir=tmp_path,
    )
    assert set(fine_bt.paths) == {"s7", "s6"}
    assert "s3011" not in fine_bt.paths
    assert finest_band.name == "urban"

    resolved = ResolvedRouteGroups.from_metadata(
        groups,
        route_meta,
        route_service_levels={"7": "frequent", "6": "all-day", "3011": "frequent"},
    )
    band_bts = build_coarse_band_topologies(
        cfg,
        fine_topology=fine_bt,
        fine_hash=fine_hash,
        finest_band=finest_band,
        route_groups=resolved,
        schedule=schedule,
        clean_linestrings=clean,
        latitude=43.5,
        cache_dir=tmp_path,
    )
    assert set(band_bts["city"].paths) == {"s7"}
    assert set(band_bts["urban"].paths) == {"s7", "s6"}
    assert band_bts["city"].provenance is not None
    assert band_bts["urban"].provenance is None
