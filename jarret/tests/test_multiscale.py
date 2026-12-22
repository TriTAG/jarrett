"""Unit tests for multi-scale Road Topology, provenance, and keyed cache in jarret.multiscale."""

from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from ..config import ResolvedTopologyConfig
from ..multiscale import (
    BandTopology,
    ProvenanceMap,
    ProvenanceTarget,
    TopologyCache,
    compute_band_hash,
    compute_fine_hash,
)
from ..topology import EdgeLineage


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
