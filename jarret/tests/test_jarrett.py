"""Unit tests for reversal pruning and CLI utilities in jarret.jarrett."""

from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from ..jarrett import (
    collapseMultiPortalTerminals,
    collapseTerminalStations,
    mergeColinearPassthroughs,
    parse_args,
    pruneSpuriousReversals,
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


def test_parse_args_exclude_shapes():
    args = parse_args(["--exclude-shapes", "260006", "123"])
    assert args.exclude_shapes == ["260006", "123"]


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
