"""Unit tests for reversal pruning and CLI utilities in jarret.jarrett."""

from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from ..jarrett import parse_args, pruneSpuriousReversals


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
