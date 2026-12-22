"""Unit tests for EdgeLineage tracking and scale-aware normalization in jarret.topology."""

from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from ..topology import (
    EdgeLineage,
    canonical_edge,
    directed_orientation,
    mergeColinearPassthroughs,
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
