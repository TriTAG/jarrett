"""Unit tests for EdgeLineage tracking and scale-aware normalization in jarret.topology."""

from __future__ import annotations

import math
from types import SimpleNamespace

import networkx as nx
import pandas as pd
from shapely.geometry import LineString

from ..topology import (
    EdgeLineage,
    canonical_edge,
    collapseClutterTerminalLoops,
    collapseMultiPortalTerminals,
    collapseParallelTransitBypasses,
    collapseRoundabouts,
    collapseSingleEntranceTerminals,
    collapseTerminalStations,
    directed_orientation,
    mergeColinearPassthroughs,
    normalize_topology,
    removeReplayedSections,
    trimThroughRouteSpurs,
    unpinchParallelCorridorBridges,
)


def test_edge_lineage_tracks_colinear_and_stairstep_merges():
    # Colinear chain 1 -> 5 -> 3 (note non-monotonic node IDs to verify orientation sign).
    g = nx.MultiDiGraph()
    pts = {
        1: (0.0, 0.0),
        5: (50.0, 1.0),
        3: (100.0, 0.0),
    }
    for nid, (x, y) in pts.items():
        g.add_node(nid, x=x, y=y, terminal=False)
    for u, v in ((1, 5), (5, 3)):
        ls = LineString([pts[u], pts[v]])
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(
            v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length, terminal=False
        )
    # Add an unused terminal stub attached to node 5 so terminal removal is also recorded.
    g.add_node(-1, x=50.0, y=5.0, terminal=True)
    term_ls = LineString([(50.0, 1.0), (50.0, 5.0)])
    g.add_edge(5, -1, key=0, geom=term_ls, length=term_ls.length, terminal=True)
    g.add_edge(
        -1, 5, key=0, geom=LineString(list(reversed(term_ls.coords))), length=term_ls.length, terminal=True
    )

    paths = {"s1": [(1, 5, 0), (5, 3, 0)]}
    lineage = EdgeLineage()
    mg, mpaths = mergeColinearPassthroughs(g, paths, lineage=lineage)

    assert mpaths["s1"] == [(1, 3, 0)]
    assert lineage.resolve(canonical_edge(1, 5, 0)) == ((canonical_edge(1, 3, 0), 1),)
    # Canonical (3, 5, 0) points opposite to the walk 5 -> 3, while (1, 3, 0) aligns with 1 -> 3.
    assert directed_orientation(5, 3) == -1
    assert lineage.resolve(canonical_edge(3, 5, 0)) == ((canonical_edge(1, 3, 0), -1),)
    # Unused terminal edge was removed cleanly.
    assert lineage.resolve(canonical_edge(-1, 5, 0)) == ()
    assert mg.has_edge(1, 3, 0)

    # Stair-step chain (Exhibition GO style) merges 1--2--3--4--5 into (1, 5, 0) with exact signs.
    gs = nx.MultiDiGraph()
    spts = {
        10: (200.0, 50.0),
        1: (0.0, 0.0),
        2: (-14.3, -35.7),
        3: (-120.3, -77.9),
        4: (-119.5, -97.7),
        5: (-176.9, -189.2),
        20: (-350.0, -240.0),
        11: (-150.0, 50.0),
        21: (-50.0, -220.0),
    }
    for nid, (x, y) in spts.items():
        gs.add_node(nid, x=x, y=y, terminal=False)
    for u, v in [(10, 1), (1, 11), (1, 2), (2, 3), (3, 4), (4, 5), (5, 20), (5, 21)]:
        ls = LineString([spts[u], spts[v]])
        gs.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        gs.add_edge(
            v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length, terminal=False
        )
    spaths = {
        "wb": [(10, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 20, 0)],
        "eb": [(20, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0), (1, 10, 0)],
        "other": [(10, 1, 0), (1, 11, 0)],
        "bus": [(21, 5, 0), (5, 20, 0)],
    }
    s_lineage = EdgeLineage()
    mergeColinearPassthroughs(gs, spaths, lineage=s_lineage)
    for a, b in ((1, 2), (2, 3), (3, 4), (4, 5)):
        assert s_lineage.resolve(canonical_edge(a, b, 0)) == ((canonical_edge(1, 5, 0), 1),)


def _add_bi_edge(g: nx.MultiDiGraph, coords: dict[int, tuple[float, float]], u: int, v: int) -> None:
    ls = LineString([coords[u], coords[v]])
    rev = LineString([coords[v], coords[u]])
    g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
    g.add_edge(v, u, key=0, geom=rev, length=rev.length, terminal=False)


def _roundabout_ring(cx: float, cy: float, r: float = 20.0) -> list[LineString]:
    pts = [
        (cx + r * math.cos(2 * math.pi * i / 16), cy + r * math.sin(2 * math.pi * i / 16))
        for i in range(17)
    ]
    return [LineString(pts)]


def test_edge_lineage_tracks_terminal_station_collapse():
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 150.0),
        1: (0.0, 50.0),
        3: (15.0, 20.0),
        4: (15.0, -20.0),
        2: (0.0, -50.0),
        5: (-15.0, -20.0),
        6: (-15.0, 20.0),
        20: (0.0, -150.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 3), (3, 4), (4, 2), (2, 5), (5, 6), (6, 1), (2, 20)]:
        _add_bi_edge(g, coords, u, v)

    paths = {
        "rA_in": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 5, 0)],
        "rA_out": [(5, 6, 0), (6, 1, 0), (1, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 5, 0), (5, 6, 0), (6, 1, 0), (1, 3, 0)],
        "rB_out": [(3, 4, 0), (4, 2, 0), (2, 20, 0)],
        "rC_in": [(20, 2, 0), (2, 4, 0)],
        "rC_out": [(4, 3, 0), (3, 1, 0), (1, 10, 0)],
    }
    lineage = EdgeLineage()
    cg, cpaths = collapseTerminalStations(g, paths, minRoutes=3, lineage=lineage)
    hub = next(n for n in cg.nodes if n not in {10, 1, 2, 20})

    # External approaches untouched.
    assert lineage.resolve(canonical_edge(10, 1, 0)) is None
    # Internal edge (1, 3, 0) maps to live portal-hub edges.
    targets_13 = lineage.resolve(canonical_edge(1, 3, 0))
    assert targets_13
    assert any(edge == canonical_edge(1, hub, 0) for edge, _ in targets_13)
    for edge, ori in targets_13:
        assert cg.has_edge(edge[0], edge[1], key=edge[2])
        assert ori in (-1, 1)
    assert cpaths["rA_in"][-1] == (1, hub, 0)


def test_edge_lineage_tracks_single_portal_terminal_collapse():
    g = nx.MultiDiGraph()
    coords = {
        10: (150.0, -50.0),
        20: (-120.0, -140.0),
        2: (0.0, 0.0),
        1: (10.0, 20.6),
        3: (60.0, 45.0),
        4: (40.0, 95.0),
        5: (-10.0, 75.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 2), (20, 2), (2, 1), (1, 3), (3, 4), (4, 5), (5, 1)]:
        _add_bi_edge(g, coords, u, v)

    paths = {
        "rA_in": [(10, 2, 0), (2, 1, 0), (1, 3, 0)],
        "rA_out": [(3, 4, 0), (4, 5, 0), (5, 1, 0), (1, 2, 0), (2, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 1, 0), (1, 3, 0)],
        "rC_in": [(10, 2, 0), (2, 1, 0), (1, 5, 0)],
    }
    lineage = EdgeLineage()
    cg, cpaths = collapseTerminalStations(g, paths, minRoutes=3, spurRadius=60.0, lineage=lineage)
    assert set(cg.nodes) == {10, 20, 2}

    # External approaches untouched.
    assert lineage.resolve(canonical_edge(10, 2, 0)) is None
    assert lineage.resolve(canonical_edge(20, 2, 0)) is None
    # Absorbed driveway neck and all internal loop edges resolve to deleted ().
    for old_edge in (
        canonical_edge(2, 1, 0),
        canonical_edge(1, 3, 0),
        canonical_edge(3, 4, 0),
        canonical_edge(4, 5, 0),
        canonical_edge(5, 1, 0),
    ):
        assert lineage.resolve(old_edge) == ()
    assert cpaths["rA_in"] == [(10, 2, 0)]


def test_edge_lineage_tracks_multi_portal_terminal_collapse():
    g = nx.MultiDiGraph()
    coords = {
        100: (-300.0, 0.0),
        101: (0.0, 300.0),
        102: (-100.0, -300.0),
        103: (300.0, 0.0),
        1: (-90.0, 0.0),
        2: (-10.0, 80.0),
        3: (-60.0, -80.0),
        4: (100.0, -15.0),
        10: (-25.0, 10.0),
        11: (25.0, 10.0),
        12: (0.0, -30.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [
        (100, 1), (101, 2), (102, 3), (103, 4),
        (1, 2), (2, 4), (4, 12), (12, 3), (3, 1),
        (1, 10), (10, 11), (11, 4), (10, 12),
    ]:
        _add_bi_edge(g, coords, u, v)

    paths = {
        "w1": [(100, 1, 0), (1, 10, 0)],
        "n1": [(101, 2, 0), (2, 1, 0), (1, 10, 0)],
        "s1": [(102, 3, 0), (3, 12, 0)],
        "e1": [(103, 4, 0), (4, 11, 0)],
        "e2": [(103, 4, 0), (4, 11, 0)],
    }
    lineage = EdgeLineage()
    cg, cpaths = collapseMultiPortalTerminals(
        g, paths, minRoutes=4, minPortals=4, localRadius=250.0, maxCyclePerimeter=900.0, lineage=lineage
    )
    w_node, m_node, e_node = sorted(n for n in cg.nodes if n not in coords)
    # w1 maps (1, 10, 0) -> (1, w_node, 0), (w_node, m_node, 0); n1 also routes through (2, w_node, 0).
    targets_1_10 = lineage.resolve(canonical_edge(1, 10, 0))
    assert targets_1_10 == (
        (canonical_edge(1, w_node, 0), directed_orientation(1, 10) * directed_orientation(1, w_node)),
        (canonical_edge(w_node, m_node, 0), directed_orientation(1, 10) * directed_orientation(w_node, m_node)),
        (canonical_edge(2, w_node, 0), directed_orientation(1, 10) * directed_orientation(2, w_node)),
    )
    # Unused internal edge (10, 11, 0) is recorded as deleted.
    assert lineage.resolve(canonical_edge(10, 11, 0)) == ()
    assert cpaths["e1"][-1] == (e_node, m_node, 0)


def test_multi_portal_terminal_absorbs_link_between_its_driveways():
    """A bus that leaves by one driveway and re-enters by another stays in the terminal."""
    g = nx.MultiDiGraph()
    link = 20
    coords = {
        100: (-300.0, 0.0),
        101: (0.0, 300.0),
        102: (-100.0, -300.0),
        103: (300.0, 130.0),
        1: (-90.0, 0.0),
        2: (-10.0, 80.0),
        3: (-60.0, -80.0),
        4: (100.0, -15.0),
        10: (-25.0, 10.0),
        11: (25.0, 10.0),
        12: (0.0, -30.0),
        link: (60.0, 130.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [
        (100, 1), (101, 2), (102, 3), (103, link),
        (1, 2), (2, 4), (4, 12), (12, 3), (3, 1),
        (1, 10), (10, 11), (11, 4), (10, 12),
        (4, link), (link, 2),
    ]:
        _add_bi_edge(g, coords, u, v)

    paths = {
        "w1": [(100, 1, 0), (1, 10, 0)],
        "s1": [(102, 3, 0), (3, 12, 0)],
        "e1": [(103, link, 0), (link, 4, 0), (4, 11, 0)],
        "e2": [(103, link, 0), (link, 2, 0), (2, 1, 0), (1, 10, 0)],
        "n1": [(11, 4, 0), (4, link, 0), (link, 2, 0), (2, 101, 0)],
    }
    # The link node is just out of reach of the bays, so only the paths tie it to the hub.
    cg, cpaths = collapseMultiPortalTerminals(
        g, paths, minRoutes=4, localRadius=200.0, maxExcursionLength=240.0
    )

    assert 4 not in cg  # an inner driveway, not a separate way in
    assert set(cg.nodes) - set(coords), "the terminal was not collapsed"
    for path in cpaths.values():
        nodes = [path[0][0], *(v for _, v, _ in path)]
        assert len(nodes) == len(set(nodes)), f"path doubles back: {nodes}"
    # Both ways in from the east share one street into the platform.
    assert cpaths["e1"] == cpaths["e2"]


def test_edge_lineage_tracks_consecutive_roundabout_collapses():
    g = nx.MultiDiGraph()
    coords = {
        100: (-200.0, 0.0),
        1: (-20.0, 5.0),
        2: (20.0, -5.0),
        3: (180.0, 5.0),
        4: (220.0, -5.0),
        101: (400.0, 0.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(100, 1), (1, 2), (2, 3), (3, 4), (4, 101)]:
        _add_bi_edge(g, coords, u, v)
    rbs = _roundabout_ring(0.0, 0.0, r=20.0) + _roundabout_ring(200.0, 0.0, r=20.0)
    paths = {"s1": [(100, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 101, 0)]}

    lineage = EdgeLineage()
    cg, cpaths = collapseRoundabouts(g, paths, rbs, bufferRadius=15.0, lineage=lineage)
    h1 = cpaths["s1"][0][1]
    h2 = cpaths["s1"][1][1]
    # Connecting edge (2, 3, 0) composed through both RB1 and RB2 collapses to (h1, h2, 0).
    assert lineage.resolve(canonical_edge(2, 3, 0)) == (
        (canonical_edge(h1, h2, 0), directed_orientation(2, 3) * directed_orientation(h1, h2)),
    )
    assert lineage.resolve(canonical_edge(100, 1, 0)) == (
        (canonical_edge(100, h1, 0), directed_orientation(100, 1) * directed_orientation(100, h1)),
    )
    assert lineage.resolve(canonical_edge(4, 101, 0)) == (
        (canonical_edge(h2, 101, 0), directed_orientation(4, 101) * directed_orientation(h2, 101)),
    )
    assert cg.has_edge(h1, h2, 0)


def test_edge_lineage_tracks_unpinch_parallel_corridor_bridges():
    g = nx.MultiDiGraph()
    coords = {
        1: (-200.0, 15.0),
        2: (-15.0, 15.0),
        3: (-4.0, 0.0),
        4: (4.0, 0.0),
        5: (15.0, 15.0),
        6: (200.0, 15.0),
        7: (-200.0, -15.0),
        8: (-15.0, -15.0),
        9: (15.0, -15.0),
        10: (200.0, -15.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (8, 3), (4, 9), (9, 10)]:
        _add_bi_edge(g, coords, u, v)
    paths = {
        "wb": [(6, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0)],
        "eb": [(7, 8, 0), (8, 3, 0), (3, 4, 0), (4, 9, 0), (9, 10, 0)],
    }
    lineage = EdgeLineage()
    unpinchParallelCorridorBridges(g, paths, lineage=lineage)

    assert lineage.resolve(canonical_edge(2, 3, 0)) == ((canonical_edge(2, 5, 0), 1),)
    assert lineage.resolve(canonical_edge(4, 5, 0)) == ((canonical_edge(2, 5, 0), 1),)
    assert lineage.resolve(canonical_edge(8, 3, 0)) == ((canonical_edge(8, 9, 0), -1),)
    assert lineage.resolve(canonical_edge(4, 9, 0)) == ((canonical_edge(8, 9, 0), 1),)
    bridge_targets = dict(lineage.resolve(canonical_edge(3, 4, 0)))
    assert set(bridge_targets.keys()) == {canonical_edge(2, 5, 0), canonical_edge(8, 9, 0)}


def test_edge_lineage_tracks_parallel_transit_bypass_collapse():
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
        _add_bi_edge(g, coords, u, v)
    paths = {
        "r6": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r22": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "r301": [(1, 2, 0), (2, 5, 0), (5, 6, 0), (6, 3, 0), (3, 4, 0)],
    }
    lineage = EdgeLineage()
    collapseParallelTransitBypasses(g, paths, lineage=lineage)

    # Bypass edge (5, 6, 0) reroutes onto (2, 3, 0) with parallel orientation.
    assert lineage.resolve(canonical_edge(5, 6, 0)) == ((canonical_edge(2, 3, 0), 1),)


def test_normalize_topology_tracks_composed_lineage_and_backwards_compat():
    # Bypass 2--5--6--3 sits parallel to 2--9--3 (degree-2 node 9 is later merged after bypass collapse
    # only when node 9 is pinned? No — node 9 merges on pass 1 into 2--3; use a tiny micro-stub or
    # a 3-edge chain so bypass collapse feeds straight into a subsequent colinear merge).
    g = nx.MultiDiGraph()
    coords = {
        1: (-100.0, 0.0),
        2: (0.0, 0.0),
        3: (160.0, 0.0),
        4: (260.0, 0.0),
        5: (0.0, -25.0),
        6: (160.0, -25.0),
        7: (0.0, 40.0),
        8: (360.0, 0.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 8), (2, 5), (5, 6), (6, 3), (2, 7)]:
        _add_bi_edge(g, coords, u, v)

    straight = LineString([coords[1], coords[8]])
    clean_lines = {"r6": straight, "r22": straight, "r301": straight}
    paths = {
        "r6": [(1, 2, 0), (2, 7, 0), (7, 2, 0), (2, 3, 0), (3, 4, 0), (4, 8, 0)],
        "r22": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 8, 0)],
        "r301": [(1, 2, 0), (2, 5, 0), (5, 6, 0), (6, 3, 0), (3, 4, 0), (4, 8, 0)],
    }

    # Backwards-compatible default returns 2-tuple.
    ng2, np2 = normalize_topology(
        g, paths, raw_linestrings=clean_lines, clean_linestrings=clean_lines
    )
    assert np2["r301"] == [(1, 2, 0), (2, 3, 0), (3, 8, 0)]
    assert ng2.has_edge(2, 3, 0) and ng2.has_edge(3, 8, 0)

    # With track_lineage=True, returns 3-tuple and composes bypass collapse + colinear merge.
    ng, npaths, lineage = normalize_topology(
        g, paths, raw_linestrings=clean_lines, clean_linestrings=clean_lines, track_lineage=True
    )
    assert npaths["r6"] == npaths["r22"] == npaths["r301"] == [(1, 2, 0), (2, 3, 0), (3, 8, 0)]
    assert lineage.resolve(canonical_edge(5, 6, 0)) == ((canonical_edge(2, 3, 0), 1),)
    assert lineage.resolve(canonical_edge(3, 4, 0)) == ((canonical_edge(3, 8, 0), 1),)
    assert lineage.resolve(canonical_edge(4, 8, 0)) == ((canonical_edge(3, 8, 0), 1),)
    assert ng.has_edge(2, 3, 0) and ng.has_edge(3, 8, 0)

    # Unpinch followed by colinear merge composes lineage across distinct passes.
    gu = nx.MultiDiGraph()
    ucoords = {
        1: (-200.0, 15.0),
        2: (-15.0, 15.0),
        3: (-4.0, 0.0),
        4: (4.0, 0.0),
        5: (15.0, 15.0),
        6: (200.0, 15.0),
        7: (-200.0, -15.0),
        8: (-15.0, -15.0),
        9: (15.0, -15.0),
        10: (200.0, -15.0),
    }
    for nid, (x, y) in ucoords.items():
        gu.add_node(nid, x=x, y=y)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (8, 3), (4, 9), (9, 10)]:
        _add_bi_edge(gu, ucoords, u, v)
    upaths = {
        "wb": [(6, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0)],
        "eb": [(7, 8, 0), (8, 3, 0), (3, 4, 0), (4, 9, 0), (9, 10, 0)],
    }
    ngu, nupaths, ulineage = normalize_topology(gu, upaths, track_lineage=True)
    assert nupaths["wb"] == [(6, 1, 0)]
    assert nupaths["eb"] == [(7, 10, 0)]
    assert ulineage.resolve(canonical_edge(2, 3, 0)) == ((canonical_edge(1, 6, 0), 1),)
    assert ulineage.resolve(canonical_edge(8, 3, 0)) == ((canonical_edge(7, 10, 0), -1),)
    assert ngu.has_edge(1, 6, 0) and ngu.has_edge(7, 10, 0)


def test_normalize_topology_scales_visual_clutter_with_caps_at_z8():
    # Coarse regional band pixel_size ≈ 222 m (z_ML = 8 at 43.5 deg lat).
    px_z8 = 222.0
    px_z14 = 3.47

    def _pinch_graph(bridge_len: float):
        half = bridge_len / 2.0
        g = nx.MultiDiGraph()
        coords = {
            1: (-500.0, 100.0),
            2: (-100.0, 100.0),
            3: (-half, 0.0),
            4: (half, 0.0),
            5: (100.0, 100.0),
            6: (500.0, 100.0),
            7: (-500.0, -100.0),
            8: (-100.0, -100.0),
            9: (100.0, -100.0),
            10: (500.0, -100.0),
        }
        for nid, (x, y) in coords.items():
            g.add_node(nid, x=x, y=y)
        for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (8, 3), (4, 9), (9, 10)]:
            _add_bi_edge(g, coords, u, v)
        paths = {
            "wb": [(6, 5, 0), (5, 4, 0), (4, 3, 0), (3, 2, 0), (2, 1, 0)],
            "eb": [(7, 8, 0), (8, 3, 0), (3, 4, 0), (4, 9, 0), (9, 10, 0)],
        }
        return g, paths

    # 180m bridge: kept at z_ML=14 (30m cap), unpinched at z_ML=8 (200m cap).
    g180, p180 = _pinch_graph(180.0)
    ng14, _ = normalize_topology(g180, p180, pixel_size=px_z14)
    assert 3 in ng14 and 4 in ng14
    ng8, _ = normalize_topology(g180, p180, pixel_size=px_z8)
    assert 3 not in ng8 and 4 not in ng8

    # 240m bridge: exceeds 200m upper cap even at z_ML=8, so stays intact.
    g240, p240 = _pinch_graph(240.0)
    ng240, _ = normalize_topology(g240, p240, pixel_size=px_z8)
    assert 3 in ng240 and 4 in ng240


def test_normalize_topology_keeps_physical_thresholds_fixed_at_z8():
    px_z8 = 222.0

    # Two-sided terminal loop with perimeter ~1030m (> the 900m ground cap that
    # collapseClutterTerminalLoops applies in coarse bands) and >30 deg corners so
    # mergeColinearPassthroughs does not simplify its bays. If thresholds scaled by
    # px_z8/3.47 (~64x) without a ground cap, it would falsely collapse.
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 600.0),
        1: (0.0, 180.0),
        3: (150.0, 75.0),
        4: (150.0, -75.0),
        2: (0.0, -180.0),
        5: (-150.0, -75.0),
        6: (-150.0, 75.0),
        20: (0.0, -600.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 3), (3, 4), (4, 2), (2, 5), (5, 6), (6, 1), (2, 20)]:
        _add_bi_edge(g, coords, u, v)
    paths = {
        "rA_in": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 5, 0)],
        "rA_out": [(5, 6, 0), (6, 1, 0), (1, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 5, 0), (5, 6, 0), (6, 1, 0), (1, 3, 0)],
        "rB_out": [(3, 4, 0), (4, 2, 0), (2, 20, 0)],
        "rC_in": [(20, 2, 0), (2, 4, 0)],
        "rC_out": [(4, 3, 0), (3, 1, 0), (1, 10, 0)],
    }
    ng, _ = normalize_topology(g, paths, pixel_size=px_z8)
    for interior in (3, 4, 5, 6):
        assert interior in ng
    assert set(ng.nodes) == set(g.nodes)

    # Roundabout of radius 20m: node at (70, 0) is 50m outside ring (> fixed 15m buffer + 15m flare).
    gr = nx.MultiDiGraph()
    rcoords = {
        100: (-300.0, 0.0),
        1: (-70.0, 0.0),
        2: (70.0, 0.0),
        3: (0.0, -70.0),
        101: (300.0, 0.0),
        102: (0.0, -300.0),
    }
    for nid, (x, y) in rcoords.items():
        gr.add_node(nid, x=x, y=y)
    for u, v in [(100, 1), (1, 2), (2, 101), (1, 3), (3, 2), (3, 102)]:
        _add_bi_edge(gr, rcoords, u, v)
    rpaths = {
        "ew": [(100, 1, 0), (1, 2, 0), (2, 101, 0)],
        "s": [(100, 1, 0), (1, 3, 0), (3, 102, 0)],
        "es": [(101, 2, 0), (2, 3, 0), (3, 102, 0)],
    }
    ngr, _ = normalize_topology(
        gr, rpaths, roundabouts=_roundabout_ring(0.0, 0.0, r=20.0), pixel_size=px_z8
    )
    assert 1 in ngr and 2 in ngr and 3 in ngr


def test_coarse_pixel_size_still_collapses_parallel_transit_bypass():
    """At coarse z8 pixel_size=222, bypass_min must remain <= bypass_max so collapses still run."""
    g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 0.0),
        2: (0.0, 120.0),
        3: (600.0, 120.0),
        4: (600.0, 0.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 4), (1, 2), (2, 3), (3, 4)]:
        _add_bi_edge(g, coords, u, v)
    paths = {
        "solo": [(1, 4, 0)],
        "bus_a": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "bus_b": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
    }
    ng, npaths, lineage = normalize_topology(
        g, paths, pixel_size=222.0, track_lineage=True
    )
    assert not ng.has_edge(1, 4), "600m bypass should collapse even at coarse pixel_size=222"
    assert lineage.resolve((1, 4, 0))
    assert npaths["solo"]


def test_edge_lineage_reverse_index_matches_chained_rewrites_and_deletions():
    lineage = EdgeLineage()
    lineage.compose_step({(1, 2, 0): [((2, 3, 0), 1), ((3, 4, 0), -1)]})
    lineage.compose_step({(2, 3, 0): [((5, 6, 0), -1)]})
    lineage.compose_step({(3, 4, 0): []})
    assert lineage.resolve((1, 2, 0)) == (((5, 6, 0), -1),)
    assert lineage.resolve((2, 3, 0)) == (((5, 6, 0), -1),)
    assert lineage.resolve((3, 4, 0)) == ()
    # Re-referencing a deleted key must not resurrect it.
    lineage.compose_step({(3, 4, 0): [((9, 9, 0), 1)]})
    assert lineage.resolve((3, 4, 0)) == ()
    # Independent edge untouched.
    assert lineage.resolve((10, 11, 0)) is None


def test_bypass_collapse_maps_to_empty_when_all_replacements_backtrack_cancel():
    g = nx.MultiDiGraph()
    coords = {
        1: (0.0, 0.0),
        2: (0.0, 20.0),
        3: (100.0, 20.0),
        4: (100.0, 0.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(1, 4), (1, 2), (2, 3), (3, 4)]:
        _add_bi_edge(g, coords, u, v)
    # solo runs 4->3->2->1 then immediately traverses bypass 1->4, so replacing 1->4
    # with 1->2->3->4 cancels every replacement edge via backtracking.
    paths = {
        "solo": [(4, 3, 0), (3, 2, 0), (2, 1, 0), (1, 4, 0)],
        "bus_a": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "bus_b": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
    }
    lineage = EdgeLineage()
    ng, npaths = collapseParallelTransitBypasses(g, paths, lineage=lineage)
    assert not ng.has_edge(1, 4)
    assert npaths["solo"] == []
    assert lineage.resolve((1, 4, 0)) == ()


def test_collapse_clutter_terminal_loops_joins_routes_only_in_coarse_bands():
    """Two routes sharing a large one-way terminal loop meet inline once it is tiny on screen."""
    # Modelled on GRT 202/204 at The Boardwalk: ~730 m loop, bays 150 m off the street.
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 1000.0),
        1: (0.0, 115.0),
        2: (0.0, -115.0),
        20: (0.0, -1000.0),
        3: (-135.0, 115.0),
        4: (-135.0, 0.0),
        5: (-135.0, -115.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 2), (2, 20), (1, 3), (3, 4), (4, 5), (5, 2)]:
        _add_bi_edge(g, coords, u, v)
    paths = {
        "rA_in": [(10, 1, 0), (1, 2, 0), (2, 5, 0), (5, 4, 0)],
        "rA_out": [(4, 3, 0), (3, 1, 0), (1, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 5, 0), (5, 4, 0)],
        "rB_out": [(4, 3, 0), (3, 1, 0), (1, 2, 0), (2, 20, 0)],
    }
    px_z14, px_z12 = 3.5, 13.9

    fine_g, fine_paths = collapseClutterTerminalLoops(g, paths, pixel_size=px_z14)
    assert set(fine_g.nodes) == set(coords)
    assert fine_paths == paths

    lineage = EdgeLineage()
    cg, cpaths = collapseClutterTerminalLoops(g, paths, pixel_size=px_z12, lineage=lineage)
    (hub,) = set(cg.nodes) - set(coords)
    assert set(cg.nodes) == {10, 1, hub, 2, 20}
    assert (cg.nodes[hub]["x"], cg.nodes[hub]["y"]) == (0.0, 0.0)
    assert cpaths["rA_in"] == [(10, 1, 0), (1, hub, 0)]
    assert cpaths["rA_out"] == [(hub, 1, 0), (1, 10, 0)]
    assert cpaths["rB_in"] == [(20, 2, 0), (2, hub, 0)]
    assert cpaths["rB_out"] == [(hub, 2, 0), (2, 20, 0)]
    assert lineage.resolve(canonical_edge(10, 1, 0)) is None
    for edge, _ in lineage.resolve(canonical_edge(5, 4, 0)):
        assert cg.has_edge(edge[0], edge[1], key=edge[2])

    # A loop used by a single terminating route keeps its shape.
    lone = {sid: p for sid, p in paths.items() if sid == "rA_in"}
    lone_g, lone_paths = collapseClutterTerminalLoops(g, lone, pixel_size=px_z12)
    assert set(lone_g.nodes) == set(coords)
    assert lone_paths == lone


def _large_terminal_loop(n_terminating: int, second_exit: bool = False):
    """Build a 150 m square terminal loop entered at node 1, plus one route passing through."""
    coords = {
        0: (-400.0, 0.0),
        9: (-50.0, 400.0),
        1: (-50.0, 0.0),
        2: (0.0, 0.0),
        3: (150.0, 0.0),
        4: (150.0, 150.0),
        5: (0.0, 150.0),
        6: (150.0, 400.0),
    }
    edges = [(0, 1), (9, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 2)]
    if second_exit:
        edges.append((4, 6))
    g = nx.MultiDiGraph()
    for nid in {n for edge in edges for n in edge}:
        g.add_node(nid, x=coords[nid][0], y=coords[nid][1])
    for u, v in edges:
        _add_bi_edge(g, coords, u, v)
    paths = {}
    for i in range(n_terminating):
        paths[f"r{i}"] = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0)]
    paths["through"] = [
        (0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 2, 0), (2, 1, 0), (1, 9, 0),
    ]
    return g, paths


def test_large_single_entrance_terminal_collapses_onto_its_entrance():
    # Five routes end here and a sixth passes through; all six share the loop.
    g, paths = _large_terminal_loop(n_terminating=5)
    # The 600 m loop is beyond the limit for ordinary terminals.
    untouched, _ = collapseTerminalStations(g, paths)
    assert set(untouched.nodes) == set(g.nodes)

    lineage = EdgeLineage()
    collapsed, cpaths = collapseSingleEntranceTerminals(g, paths, lineage=lineage)
    # The 50 m neck is absorbed too, so routes end or pass through at the junction.
    assert set(collapsed.nodes) == {0, 9, 1}
    assert cpaths["r0"] == [(0, 1, 0)]
    assert cpaths["through"] == [(0, 1, 0), (1, 9, 0)]
    assert lineage.resolve(canonical_edge(3, 4, 0)) == ()


def test_large_terminal_loop_is_kept_with_few_routes_or_two_entrances():
    for g, paths in (
        _large_terminal_loop(n_terminating=4),
        _large_terminal_loop(n_terminating=5, second_exit=True),
    ):
        collapsed, cpaths = collapseSingleEntranceTerminals(g, paths)
        assert set(collapsed.nodes) == set(g.nodes)
        assert cpaths == paths


def _terminal_driveway_graph():
    """A street 10-1-20 with a 150 m driveway from 1 to a terminal at 2 (GRT Cambridge Centre)."""
    g = nx.MultiDiGraph()
    coords = {10: (0.0, 1000.0), 1: (0.0, 0.0), 20: (0.0, -1000.0), 2: (150.0, 0.0)}
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 20), (1, 2)]:
        _add_bi_edge(g, coords, u, v)
    return g


def test_trim_through_route_spurs_runs_loop_route_straight_past_terminal():
    """A route that ends in a terminal but carries on along the street skips the driveway."""
    g = _terminal_driveway_graph()
    paths = {
        "203_in": [(20, 1, 0), (1, 2, 0)],
        "203_out": [(2, 1, 0), (1, 10, 0)],
        "302": [(20, 1, 0), (1, 10, 0)],
    }
    schedule = SimpleNamespace(
        trips=pd.DataFrame(
            {"route_id": ["203", "203", "302"], "shape_id": ["203_in", "203_out", "302"]}
        )
    )
    lineage = EdgeLineage()
    ng, npaths = trimThroughRouteSpurs(g, paths, schedule, maxLength=320.0, lineage=lineage)
    assert 2 not in ng
    assert npaths["203_in"] == [(20, 1, 0)]
    assert npaths["203_out"] == [(1, 10, 0)]
    assert npaths["302"] == paths["302"]
    assert lineage.resolve(canonical_edge(1, 2, 0)) == ()
    assert 2 in g

    # Zoomed in, the driveway is long enough to read.
    ng, npaths = trimThroughRouteSpurs(g, paths, schedule, maxLength=80.0)
    assert 2 in ng and npaths == paths


def test_trim_through_route_spurs_keeps_real_route_ends():
    """A driveway stays when its routes turn back there, or when a trip uses nothing else."""
    g = _terminal_driveway_graph()
    turning_back = {"a": [(20, 1, 0), (1, 2, 0)], "b": [(10, 1, 0), (1, 2, 0)]}
    ng, npaths = trimThroughRouteSpurs(g, turning_back, maxLength=320.0)
    assert 2 in ng and npaths == turning_back

    schedule = SimpleNamespace(
        trips=pd.DataFrame({"route_id": ["r", "r", "s"], "shape_id": ["in", "out", "shuttle"]})
    )
    paths = {
        "in": [(20, 1, 0), (1, 2, 0)],
        "out": [(2, 1, 0), (1, 10, 0)],
        "shuttle": [(1, 2, 0)],
    }
    ng, npaths = trimThroughRouteSpurs(g, paths, schedule, maxLength=320.0)
    assert 2 in ng and npaths == paths


def test_remove_replayed_section_drops_the_jump_back():
    # GRT route 19: the shape follows Albert from Weber to Longwood, jumps back to Weber,
    # and follows the same block again (the first trace has an extra vertex at the stop).
    before = [(-268.0, 141.0), (24.0, 90.0)]
    after = [(-217.0, -165.0), (-251.0, -211.0)]
    weber, longwood = (72.0, 76.0), (-108.0, -84.0)
    bend = [(53.0, 38.0), (21.0, 1.0), (-4.0, -18.0)]
    stop = (62.5, 57.0)
    first_trace = [weber, stop, stop, *bend, longwood]
    shape = LineString([*before, *first_trace, weber, *bend, longwood, *after])

    cleaned = removeReplayedSections({"190041": shape})["190041"]

    assert list(cleaned.coords) == [*before, weber, stop, *bend, longwood, *after]


def test_remove_replayed_section_keeps_real_repeats():
    loop = [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)]
    shapes = {
        "loop_driven_twice": LineString([(-300.0, 0.0), *loop, *loop, (-300.0, 200.0)]),
        "out_and_back": LineString([(0.0, 0.0), (100.0, 5.0), (200.0, 0.0), (100.0, 5.0), (0.0, 0.0)]),
        "loop_then_same_street": LineString([*loop, (0.0, 0.0), (200.0, 0.0), (400.0, 0.0)]),
    }

    cleaned = removeReplayedSections(shapes)

    assert {sid: list(ls.coords) for sid, ls in cleaned.items()} == {
        sid: list(ls.coords) for sid, ls in shapes.items()
    }


def test_normalize_topology_collapses_off_street_terminal_inline():
    """normalize_topology places a 2-portal off-street terminal inline on the street spine."""
    g = nx.MultiDiGraph()
    coords = {
        10: (0.0, 200.0),
        1: (0.0, 50.0),
        3: (45.0, 20.0),
        4: (45.0, -20.0),
        2: (0.0, -50.0),
        20: (0.0, -200.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x=x, y=y)
    for u, v in [(10, 1), (1, 3), (3, 4), (4, 2), (1, 2), (2, 20)]:
        _add_bi_edge(g, coords, u, v)

    paths = {
        "rA_in": [(10, 1, 0), (1, 3, 0)],
        "rA_out": [(3, 4, 0), (4, 2, 0), (2, 1, 0), (1, 10, 0)],
        "rB_in": [(20, 2, 0), (2, 4, 0)],
        "rB_out": [(4, 2, 0), (2, 20, 0)],
        "rC_thru": [(10, 1, 0), (1, 3, 0), (3, 4, 0), (4, 2, 0), (2, 20, 0)],
    }

    ng, npaths = normalize_topology(g, paths)

    assert 3 not in ng and 4 not in ng
    # Every node remains on the street spine (x == 0); no perpendicular T-stub is created.
    for nid, data in ng.nodes(data=True):
        assert abs(data["x"]) < 1e-6, f"node {nid} sits off-street at x={data['x']}"
    # rC passes straight through from 10 to 20 without turning off the street.
    assert npaths["rC_thru"][0][0] == 10
    assert npaths["rC_thru"][-1][1] == 20
