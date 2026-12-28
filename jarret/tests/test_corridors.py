"""Unit tests for corridor route sorting (chain contraction, LOP ordering, junction deduplication)."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from ..config import (
    DEFAULT_SERVICE_LEVELS,
    RouteStyleRule,
    ServiceLevelConfig,
    StyleConfig,
)
from ..corridors import (
    LayoutConfig,
    OrderingPriors,
    _contract_degree2_chains,
    compute_ordering_priors,
    corridor_edge_key,
    extract_corridor_orders,
    find_offsets,
    record_fine_orders,
    resolve_route_styles,
    separate_linked_parallel_blocks,
    separate_parallel_corridors,
    sort_routes,
)
from ..graph import TransitGraph, junction_route_pairs
from ..multiscale import ProvenanceMap, ProvenanceTarget
from ..scene import (
    RouteStroke,
    _shared_split_points,
    _shift_interline_handoff_to_station,
    build_scene,
)
from ..util import edgeKey, firstNode, fullEdge


def _make_config(routes: list[str]) -> LayoutConfig:
    return LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=1.0,
        min_radius=10.0,
        max_angle=math.radians(20.0),
        route_colors={r: "336699" for r in routes},
    )


def _junction_crossing_count(graph, end1, end2) -> int:
    """Count pairwise inversions across junction *(end1, end2)*."""
    e1, e2 = fullEdge(end1), fullEdge(end2)
    s1 = list(graph.edges[e1]["sequence"])
    s2 = list(graph.edges[e2]["sequence"])
    in1 = s1 if not firstNode(end1) else list(reversed(s1))
    out2 = s2 if firstNode(end2) else list(reversed(s2))
    idx1 = {r: i for i, r in enumerate(in1)}
    idx2 = {r: i for i, r in enumerate(out2)}
    pairs = [
        (rA, rB)
        for rA, rB, _ in junction_route_pairs(graph.edges[end1, end2], end1, end2)
        if rA in idx1 and rB in idx2
    ]
    crosses = 0
    for i, (r1a, r1b) in enumerate(pairs):
        for r2a, r2b in pairs[i + 1 :]:
            if r1a == r2a or r1b == r2b:
                continue
            if (idx1[r1a] < idx1[r2a]) != (idx2[r1b] < idx2[r2b]):
                crosses += 1
    return crosses


def test_contract_degree2_chains_orientation_reversal_and_projection():
    """Degree-2 chains with alternating node-ID orientations contract to 1 chain and project back crossing-free."""
    coords = {
        10: (0.0, 0.0),
        2: (100.0, 0.0),
        5: (200.0, 0.0),
        1: (300.0, 0.0),
        8: (400.0, 0.0),
        20: (400.0, 100.0),
        30: (400.0, -100.0),
        21: (0.0, 100.0),
        31: (0.0, -100.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((10, 2), (2, 5), (5, 1), (1, 8), (8, 20), (8, 30), (10, 21), (10, 31)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    chain_edges = [(10, 2, 0), (2, 5, 0), (5, 1, 0), (1, 8, 0)]
    paths = {
        "sA": [(21, 10, 0), *chain_edges, (8, 20, 0)],
        "sB": [*chain_edges],
        "sC": [(31, 10, 0), *chain_edges, (8, 30, 0)],
    }
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B", "C")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
            {"route_id": "C", "trip_id": "tC", "shape_id": "sC"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(["A", "B", "C"])

    edge_routes = {
        fullEdge((u, edgeKey(u, v, 0))): ["A", "B", "C"]
        for u, v, _ in chain_edges
    }
    chains, _, _ = _contract_degree2_chains(tg.graph, edge_routes)
    assert len(chains) == 1
    assert len(chains[0].edges) == 4
    flips = [flip for _, flip in chains[0].edges]
    assert len(set(flips)) == 2

    obj = sort_routes(tg.graph, cfg)
    assert obj == pytest.approx(0.0)

    for bend_node, ek1, ek2 in (
        (2, edgeKey(10, 2, 0), edgeKey(2, 5, 0)),
        (5, edgeKey(2, 5, 0), edgeKey(5, 1, 0)),
        (1, edgeKey(5, 1, 0), edgeKey(1, 8, 0)),
    ):
        assert _junction_crossing_count(tg.graph, (bend_node, ek1), (bend_node, ek2)) == 0
    # B terminates at both chain ends, so its slot is an arbitrary tie between solver versions;
    # only C-before-A and the reversal across the orientation flip are determined.
    seq = tg.graph.edges[fullEdge((2, edgeKey(2, 5, 0)))]["sequence"]
    assert sorted(seq) == ["A", "B", "C"]
    assert seq.index("C") < seq.index("A")
    assert tg.graph.edges[fullEdge((2, edgeKey(10, 2, 0)))]["sequence"] == seq[::-1]


def test_contract_degree2_chains_skips_interline_swap_and_terminating_route():
    """Degree-2 nodes with interline swaps or non-continuing routes must not be contracted."""
    # Closed 3-edge cycle 1--2--3--1 where node 2 has only A continuing (B terminates),
    # node 3 has an interline swap A<->B, and node 1 has normal parallel A, B.
    coords = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (50.0, 80.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 1)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {"cyc": [(1, 2, 0), (2, 3, 0), (3, 1, 0)]}
    routes = ["A", "B"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([
            {"route_id": r, "trip_id": f"t{r}", "shape_id": "cyc"} for r in routes
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    e12 = fullEdge((1, (1, 2, 0)))
    e23 = fullEdge((2, (2, 3, 0)))
    e13 = fullEdge((3, (1, 3, 0)))

    # Node 2: B terminates (dropped from junction); Node 3: interline swap A<->B.
    tg.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]["routes"].pop("B", None)
    tg.graph.edges[(3, (2, 3, 0)), (3, (1, 3, 0))]["routes"].clear()
    tg._add_interline((3, (2, 3, 0)), "A", (3, (1, 3, 0)), "B")
    tg._add_interline((3, (2, 3, 0)), "B", (3, (1, 3, 0)), "A")

    edge_routes = {e12: ["A", "B"], e23: ["A", "B"], e13: ["A", "B"]}
    chains, _, _ = _contract_degree2_chains(tg.graph, edge_routes)
    # Only node 1 is contractible (merges e12 and e13), leaving 2 chains instead of 1 cycle.
    assert len(chains) == 2

    cfg = _make_config(routes)
    obj = sort_routes(tg.graph, cfg)
    # Interline swap at deg-2 node 3 is resolved for free because node 2 only carries 1 pair (A->A) across the junction!
    assert obj == pytest.approx(0.0)

    # Restore B at node 2 so all 3 junctions couple A and B: now interline swap at node 3 forces 1 deg-2 crossing (4.25).
    tg2 = TransitGraph(G, paths, schedule)
    tg2.graph.edges[(3, (2, 3, 0)), (3, (1, 3, 0))]["routes"].clear()
    tg2._add_interline((3, (2, 3, 0)), "A", (3, (1, 3, 0)), "B")
    tg2._add_interline((3, (2, 3, 0)), "B", (3, (1, 3, 0)), "A")
    chains2, _, _ = _contract_degree2_chains(tg2.graph, edge_routes)
    assert len(chains2) == 1
    assert not chains2[0].is_cycle
    obj2 = sort_routes(tg2.graph, cfg)
    assert obj2 == pytest.approx(4.25)


def test_contract_degree2_chains_pure_cycle():
    """A pure degree-2 closed cycle contracts into a single cycle chain with zero crossings."""
    coords = {1: (0.0, 0.0), 4: (100.0, 0.0), 2: (100.0, 100.0), 3: (0.0, 100.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    cycle_edges = [(1, 4), (4, 2), (2, 3), (3, 1)]
    for u, v in cycle_edges:
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {"loop": [(1, 4, 0), (4, 2, 0), (2, 3, 0), (3, 1, 0)]}
    routes = ["R1", "R2", "R3"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([{"route_id": r, "trip_id": f"t_{r}", "shape_id": "loop"} for r in routes]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(routes)
    edge_routes = {fullEdge((u, edgeKey(u, v, 0))): list(routes) for u, v in cycle_edges}

    chains, _, _ = _contract_degree2_chains(tg.graph, edge_routes)
    assert len(chains) == 1
    assert chains[0].is_cycle
    assert len(chains[0].edges) == 4

    obj = sort_routes(tg.graph, cfg)
    assert obj == pytest.approx(0.0)
    for u, v in cycle_edges:
        ek1 = edgeKey(u, v, 0)
        v_node = (v, ek1)
        other = tg.graph.nodes[v_node]["order"][0]
        assert _junction_crossing_count(tg.graph, v_node, other) == 0


def test_sort_routes_lop_transitivity_enforces_acyclic_order_for_condorcet_cycle():
    """LOP 3-cycle transitivity forbids cyclic pairwise preferences across 3 routes."""
    coords = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        3: (200.0, 0.0),
        4: (300.0, 0.0),
        10: (-50.0, 80.0),
        11: (-50.0, -80.0),
        20: (100.0, 80.0),
        21: (100.0, -80.0),
        30: (200.0, 80.0),
        31: (200.0, -80.0),
        40: (400.0, 0.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 40), (1, 10), (1, 11), (2, 20), (2, 21), (3, 30), (3, 31)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "pA": [(10, 1, 0), (1, 2, 0), (2, 3, 0), (3, 31, 0)],
        "pB": [(11, 1, 0), (1, 2, 0), (2, 20, 0)],
        "pC": [(21, 2, 0), (2, 3, 0), (3, 30, 0)],
        "pA2": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 40, 0)],
        "pB2": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 40, 0)],
        "pC2": [(1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 40, 0)],
    }
    routes = ["A", "B", "C"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA1", "shape_id": "pA"},
            {"route_id": "B", "trip_id": "tB1", "shape_id": "pB"},
            {"route_id": "C", "trip_id": "tC1", "shape_id": "pC"},
            {"route_id": "A", "trip_id": "tA2", "shape_id": "pA2"},
            {"route_id": "B", "trip_id": "tB2", "shape_id": "pB2"},
            {"route_id": "C", "trip_id": "tC2", "shape_id": "pC2"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(routes)
    obj = sort_routes(tg.graph, cfg)

    e12 = fullEdge((1, (1, 2, 0)))
    seq12 = tg.graph.edges[e12]["sequence"]
    assert set(seq12) == {"A", "B", "C"}
    assert len(seq12) == 3
    # Conflicting branch preferences force 3 branch crossings across 3 nodes (3 * (0.5 + 0.25) = 2.25);
    # LOP keeps total order acyclic.
    assert obj == pytest.approx(2.25)


def test_sort_routes_junction_deduplication_and_calibrated_weights():
    """Junction penalties use calibrated 2x deduplicated weights (angled=2.25 vs straight=3.25)."""
    # Lollipop loop 1--2, 2--3--4--2: stem (1,2) meets straight arm (2,3) at 180 deg and angled arm (2,4) at 90 deg.
    coords = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (200.0, 0.0), 4: (100.0, 100.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (4, 2)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "in_s": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "out_s": [(4, 2, 0), (2, 1, 0)],
    }
    routes = ["A", "B"]
    trips_rows, st_rows = [], []
    for r in routes:
        trips_rows.append({"route_id": r, "trip_id": f"{r}_in", "shape_id": "in_s", "block_id": f"b_{r}"})
        trips_rows.append({"route_id": r, "trip_id": f"{r}_out", "shape_id": "out_s", "block_id": f"b_{r}"})
        st_rows.append({"trip_id": f"{r}_in", "arrival_time": "08:00:00", "departure_time": "08:00:00"})
        st_rows.append({"trip_id": f"{r}_out", "arrival_time": "08:15:00", "departure_time": "08:15:00"})
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame(trips_rows),
        stop_times=pd.DataFrame(st_rows),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    n12 = (2, (1, 2, 0))
    n23 = (2, (2, 3, 0))
    n24 = (2, (2, 4, 0))

    cfg = _make_config(routes)
    obj = sort_routes(tg.graph, cfg)

    # Crossing must land on the 90-deg co-splitting junction n12<->n24 (cost 1.5 + 0.25 = 1.75) plus 0.5 branch term.
    assert _junction_crossing_count(tg.graph, n12, n23) == 0
    assert _junction_crossing_count(tg.graph, n12, n24) == 1
    assert obj == pytest.approx(2.25)


def test_sort_routes_runs_routes_concentrically_around_shared_loop():
    """Two routes using both sides of a loop keep one inside the other instead of weaving."""
    coords = {
        1: (0.0, 0.0),
        2: (200.0, 0.0),
        3: (300.0, 100.0),
        4: (300.0, -100.0),
        5: (400.0, 0.0),
        6: (600.0, 0.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 5), (2, 4), (4, 5), (5, 6)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "out": [(1, 2, 0), (2, 3, 0), (3, 5, 0), (5, 6, 0)],
        "back": [(6, 5, 0), (5, 4, 0), (4, 2, 0), (2, 1, 0)],
    }
    routes = ["A", "B"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame(
            [{"route_id": r, "trip_id": f"{r}_{s}", "shape_id": s} for r in routes for s in paths]
        ),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    sort_routes(tg.graph, _make_config(routes))

    # Going around from node 2 through 3 to 5 and back through 4, the same route stays inside.
    def _order_walking(u, v):
        seq = tg.graph.edges[fullEdge((u, edgeKey(u, v, 0)))]["sequence"]
        return list(seq) if firstNode((u, edgeKey(u, v, 0))) else list(reversed(seq))

    ring = [_order_walking(u, v) for u, v in ((2, 3), (3, 5), (5, 4), (4, 2))]
    assert all(order == ring[0] for order in ring)
    # Each end of the loop has exactly the one unavoidable crossing.
    for trunk, node, arms in ((1, 2, (3, 4)), (6, 5, (3, 4))):
        end = (node, edgeKey(node, trunk, 0))
        flips = [
            _junction_crossing_count(tg.graph, end, (node, edgeKey(node, arm, 0))) for arm in arms
        ]
        assert sum(flips) == 1


def test_sort_routes_preserves_order_across_dead_end_stub():
    """Routes entering and leaving a side dead-end U-turn stub keep their main-corridor order."""
    # North-south main road (1 - 2 - 3) with a dead-end stub (2 - 4) on the east side.
    # Route A splits west at node 1 and route B splits east at node 1.
    coords = {
        1: (0.0, 200.0),
        2: (0.0, 0.0),
        3: (0.0, -200.0),
        4: (100.0, 0.0),
        5: (-100.0, 300.0),
        6: (100.0, 300.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((5, 1), (6, 1), (1, 2), (2, 4), (2, 3)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(
            v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False
        )

    paths = {
        "a": [(5, 1, 0), (1, 2, 0), (2, 4, 0), (4, 2, 0), (2, 3, 0)],
        "b": [(6, 1, 0), (1, 2, 0), (2, 4, 0), (4, 2, 0), (2, 3, 0)],
    }
    routes = ["A", "B"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame(
            [{"route_id": r, "trip_id": f"{r}_{s}", "shape_id": s} for r in routes for s in paths]
        ),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    sort_routes(tg.graph, _make_config(routes))

    def _order_southbound(u, v):
        end = (u, edgeKey(u, v, 0))
        seq = tg.graph.edges[fullEdge(end)]["sequence"]
        return list(seq) if firstNode(end) else list(reversed(seq))

    # A stays west (index 0 southbound) and B stays east (index 1 southbound) on both legs.
    assert _order_southbound(1, 2) == ["A", "B"]
    assert _order_southbound(2, 3) == ["A", "B"]


def test_sort_routes_single_route_edges_bypass_milp():
    """Single-route edges get populated directly without creating MILP chain variables."""
    coords = {1: (0.0, 0.0), 2: (100.0, 0.0), 3: (200.0, 0.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {"sA": [(1, 2, 0), (2, 3, 0)]}
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": "A", "route_color": "336699"}]),
        trips=pd.DataFrame([{"route_id": "A", "trip_id": "tA", "shape_id": "sA"}]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(["A"])
    obj = sort_routes(tg.graph, cfg)
    assert obj == 0.0
    assert tg.graph.edges[fullEdge((1, (1, 2, 0)))]["sequence"] == ["A"]
    assert tg.graph.edges[fullEdge((2, (2, 3, 0)))]["sequence"] == ["A"]


def test_sort_routes_concentrates_crossings_and_avoids_shallow_merge():
    """A route crossing a 2-route bundle must stay outside it and cross both at the wider split."""
    # Trunk 1--2 runs east; at node 1 a shallow merge joins from SW (10) and WSW (11);
    # at node 2 a wide split exits NW (20) and SW (21) so X must cross {A, B} once.
    coords = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        10: (-100.0, -35.0),  # shallow SW arm for X (south/inside)
        11: (-100.0, 5.0),    # nearly parallel arm for A, B (north/outside)
        20: (140.0, 90.0),    # wide NE arm for X (north/outside)
        21: (140.0, -90.0),   # wide SE arm for A, B (south/inside)
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((10, 1), (11, 1), (1, 2), (2, 20), (2, 21)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "pX": [(10, 1, 0), (1, 2, 0), (2, 20, 0)],
        "pA": [(11, 1, 0), (1, 2, 0), (2, 21, 0)],
        "pB": [(11, 1, 0), (1, 2, 0), (2, 21, 0)],
    }
    routes = ["A", "B", "X"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([{"route_id": r, "trip_id": f"t{r}", "shape_id": f"p{r}"} for r in routes]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(routes)
    sort_routes(tg.graph, cfg)

    seq12 = tg.graph.edges[fullEdge((1, (1, 2, 0)))]["sequence"]
    # For eastbound (1, 2), index 0 is the south (negative-offset) side: X must NOT split A and B
    # apart, and must stay on the south side (matching node 1's shallow merge) until crossing both at node 2.
    assert seq12[0] == "X"
    assert set(seq12[1:]) == {"A", "B"}


def test_sort_routes_aligns_terminating_route_slots_across_deg2_junction():
    """Terminating routes on opposite sides of a degree-2 junction align in the same slot so through routes stay parallel."""
    # West corridor 1--2 carries [A, T_west, B, C]; T_west is locked between A and B by branches at node 1.
    # East corridor 2--3 carries [A, B, T_east, C]; T_east terminates at node 2 and is unconstrained at node 3.
    # Without slot alignment, T_east can land between B and C (forcing B to jog sideways across node 2).
    coords = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        3: (200.0, 0.0),
        10: (-80.0, 60.0),   # A and T_west from NW
        11: (-80.0, -60.0),  # B and C from SW
        30: (280.0, 60.0),   # A from NE
        31: (280.0, 0.0),    # B and T_east from E
        32: (280.0, -60.0),  # C from SE
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((10, 1), (11, 1), (1, 2), (2, 3), (3, 30), (3, 31), (3, 32)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)

    paths = {
        "pA": [(10, 1, 0), (1, 2, 0), (2, 3, 0), (3, 30, 0)],
        "pTw": [(10, 1, 0), (1, 2, 0)],
        "pB": [(11, 1, 0), (1, 2, 0), (2, 3, 0), (3, 31, 0)],
        "pTe": [(31, 3, 0), (3, 2, 0)],
        "pC": [(11, 1, 0), (1, 2, 0), (2, 3, 0), (3, 32, 0)],
    }
    routes = ["A", "B", "C", "Te", "Tw"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "pA"},
            {"route_id": "Tw", "trip_id": "tTw", "shape_id": "pTw"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "pB"},
            {"route_id": "Te", "trip_id": "tTe", "shape_id": "pTe"},
            {"route_id": "C", "trip_id": "tC", "shape_id": "pC"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(routes)
    sort_routes(tg.graph, cfg)

    seq12 = tg.graph.edges[fullEdge((1, (1, 2, 0)))]["sequence"]
    seq23 = tg.graph.edges[fullEdge((2, (2, 3, 0)))]["sequence"]
    # Both sides should place their terminating route strictly between A and B so A, B, C stay 1-to-1 aligned.
    assert abs(seq12.index("A") - seq12.index("B")) == abs(seq23.index("A") - seq23.index("B"))
    assert abs(seq12.index("B") - seq12.index("C")) == abs(seq23.index("B") - seq23.index("C"))


def test_separate_parallel_corridors_scales_proportionally_with_pixel_size():
    """Doubling pixel_size and synthetic Corridor coordinates doubles separated geometry exactly."""
    def _run_scaled(scale: float) -> list[tuple[float, float]]:
        px = 3.47 * scale
        cfg = LayoutConfig(
            thickness=3.0,
            spacing=1.0,
            pixel_size=px,
            min_radius=2.9 * px,
            route_colors={r: "336699" for r in ("A", "B", "C")},
        )
        s_width = cfg.total_thickness
        g = nx.Graph()
        e_wide = ((1, (1, 2, 0)), (2, (1, 2, 0)))
        e_small = ((3, (3, 4, 0)), (4, (3, 4, 0)))
        wide_geom = LineString([(0.0, 0.0), (120.0 * scale, 0.0)])
        small_geom = LineString([(0.0, 14.0 * scale), (120.0 * scale, 14.0 * scale)])
        g.add_edge(
            *e_wide,
            junction=False,
            geom=wide_geom,
            sequence=["A", "B"],
            width=2.0 * s_width,
        )
        g.add_edge(
            *e_small,
            junction=False,
            geom=small_geom,
            sequence=["C"],
            width=s_width,
        )
        separate_parallel_corridors(g, cfg)
        return list(g.edges[e_small]["geom"].coords)

    coords_1x = _run_scaled(1.0)
    coords_2x = _run_scaled(2.0)

    assert len(coords_1x) > 2
    assert len(coords_2x) == len(coords_1x)
    # Verify e_small actually got pushed upward near its midpoint.
    assert max(y for _, y in coords_1x) > 14.0
    for (x1, y1), (x2, y2) in zip(coords_1x, coords_2x):
        assert x2 == pytest.approx(2.0 * x1, abs=1e-6)
        assert y2 == pytest.approx(2.0 * y1, abs=1e-6)


def _linked_blocks_graph(street_gap: float) -> nx.Graph:
    """Two one-block parallel streets joined by a cross street, each continuing at both ends."""
    xy = {
        1: (-2000.0, 0.0), 2: (0.0, 0.0), 3: (150.0, 0.0), 4: (150.0, -2000.0),
        5: (-2000.0, street_gap), 6: (0.0, street_gap), 7: (150.0, street_gap),
        8: (2000.0, street_gap),
    }
    slot = 50.0
    g = nx.Graph()
    for u, v, seq in (
        (1, 2, ["301"]), (2, 3, ["301", "205"]), (3, 4, ["301", "205"]),
        (5, 6, ["7"]), (6, 7, ["7", "205"]), (7, 8, ["7"]), (2, 6, ["205"]),
    ):
        e = (u, v, 0)
        g.add_edge(
            (u, e), (v, e), junction=False, geom=LineString([xy[u], xy[v]]),
            sequence=seq, width=slot * len(seq),
        )
    return g


def _node_points(g: nx.Graph) -> dict[int, set[tuple[float, float]]]:
    points: dict[int, set[tuple[float, float]]] = {}
    for a, b in g.edges:
        a, b = (a, b) if a[0] == a[1][0] else (b, a)
        coords = g.edges[a, b]["geom"].coords
        for node, pt in ((a[0], coords[0]), (b[0], coords[-1])):
            points.setdefault(node, set()).add((round(pt[0], 6), round(pt[1], 6)))
    return points


def test_separate_linked_parallel_blocks_makes_room_for_both_bundles():
    """Blocks 60 m apart whose bundles need 100 m spread evenly and keep every node joined."""
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=12.5)
    g = _linked_blocks_graph(60.0)
    separate_linked_parallel_blocks(g, cfg)

    points = _node_points(g)
    assert all(len(pts) == 1 for pts in points.values()), points
    assert points[2] == {(0.0, -20.0)}
    assert points[3] == {(150.0, -20.0)}
    assert points[6] == {(0.0, 80.0)}
    assert points[7] == {(150.0, 80.0)}
    # The far ends of the longer streets stay where they were.
    assert points[1] == {(-2000.0, 0.0)}
    assert points[8] == {(2000.0, 60.0)}


def test_separate_linked_parallel_blocks_leaves_roomy_streets_alone():
    cfg = LayoutConfig(thickness=3.0, spacing=1.0, pixel_size=12.5)
    g = _linked_blocks_graph(120.0)
    before = {e: g.edges[e]["geom"].wkt for e in g.edges}
    separate_linked_parallel_blocks(g, cfg)
    assert {e: g.edges[e]["geom"].wkt for e in g.edges} == before


def test_sort_routes_soft_priors_preserve_order_on_symmetrical_corridor():
    """Soft priors pin a symmetrical corridor to either orientation with zero extra penalty."""
    coords = {1: (0.0, 0.0), 2: (200.0, 0.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    ls = LineString([coords[1], coords[2]])
    G.add_edge(1, 2, key=0, geom=ls, length=ls.length, terminal=False)
    G.add_edge(2, 1, key=0, geom=LineString([coords[2], coords[1]]), length=ls.length, terminal=False)

    paths = {"sA": [(1, 2, 0)], "sB": [(1, 2, 0)]}
    routes = ["A", "B"]
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    cfg = _make_config(routes)
    e12 = fullEdge((1, (1, 2, 0)))

    for p_ref, expected_seq in ((0, ["B", "A"]), (1, ["A", "B"])):
        tg = TransitGraph(G, paths, schedule)
        priors = OrderingPriors(chain_priors={0: {("A", "B"): (p_ref, 1.25)}})
        obj = sort_routes(tg.graph, cfg, order_priors=priors)
        assert obj == pytest.approx(0.0)
        assert tg.graph.edges[e12]["sequence"] == expected_seq
        orders = extract_corridor_orders(tg.graph)
        assert orders[(1, 2, 0)] == {("A", "B"): p_ref}


def test_sort_routes_soft_priors_feasible_under_transitivity_conflict_and_yields_to_crossing():
    """Cyclic priors stay feasible (1 violated pair) and real junction crossings outweigh w_consistency=1.25."""
    coords = {1: (0.0, 0.0), 2: (200.0, 0.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    ls = LineString([coords[1], coords[2]])
    G.add_edge(1, 2, key=0, geom=ls, length=ls.length, terminal=False)
    G.add_edge(2, 1, key=0, geom=LineString([coords[2], coords[1]]), length=ls.length, terminal=False)

    routes = ["A", "B", "C"]
    paths = {f"s{r}": [(1, 2, 0)] for r in routes}
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in routes]),
        trips=pd.DataFrame([{"route_id": r, "trip_id": f"t{r}", "shape_id": f"s{r}"} for r in routes]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cyclic_priors = OrderingPriors(
        chain_priors={
            0: {
                ("A", "B"): (1, 1.25),
                ("B", "C"): (1, 1.25),
                ("A", "C"): (0, 1.25),  # conflicts with A < B < C
            }
        }
    )
    obj = sort_routes(tg.graph, _make_config(routes), order_priors=cyclic_priors)
    seq = tg.graph.edges[fullEdge((1, (1, 2, 0)))]["sequence"]
    assert set(seq) == {"A", "B", "C"}
    assert obj == pytest.approx(1.25)

    # Real junction crossing beats w_consistency=1.25: B is forced south of A at node 2's wide split.
    coords_j = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        10: (-80.0, 80.0),
        11: (-80.0, -80.0),
        20: (180.0, 80.0),
        21: (180.0, -80.0),
    }
    Gj = nx.MultiDiGraph()
    for nid, (x, y) in coords_j.items():
        Gj.add_node(nid, x=x, y=y)
    for u, v in ((10, 1), (11, 1), (1, 2), (2, 20), (2, 21)):
        seg = LineString([coords_j[u], coords_j[v]])
        Gj.add_edge(u, v, key=0, geom=seg, length=seg.length, terminal=False)
        Gj.add_edge(v, u, key=0, geom=LineString([coords_j[v], coords_j[u]]), length=seg.length, terminal=False)

    paths_j = {
        "pA": [(10, 1, 0), (1, 2, 0), (2, 20, 0)],
        "pB": [(11, 1, 0), (1, 2, 0), (2, 21, 0)],
    }
    sched_j = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "pA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "pB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg_j = TransitGraph(Gj, paths_j, sched_j)
    # Without prior, B sits south (index 0) and A sits north (index 1) -> sequence ["B", "A"].
    # Wait: branch penalties at both ends total 2 * 0.5 + 0.5 = 1.5 (with node indicators y_1, y_2),
    # which is > 1.25! So opposing prior p_ref=1 (["A", "B"]) must yield to ["B", "A"].
    opposing = OrderingPriors(chain_priors={0: {("A", "B"): (1, 1.25)}})
    obj_j = sort_routes(tg_j.graph, _make_config(["A", "B"]), order_priors=opposing)
    assert tg_j.graph.edges[fullEdge((1, (1, 2, 0)))]["sequence"] == ["B", "A"]
    assert obj_j == pytest.approx(1.25)


def test_compute_ordering_priors_orientation_flip_and_orthogonal_loop_immunity():
    """Orientation-flipped fine edges agree and long orthogonal loops contribute zero vote weight."""
    coarse_g = nx.MultiDiGraph()
    coarse_ls = LineString([(0.0, 0.0), (300.0, 0.0)])
    coarse_g.add_edge(10, 20, key=0, geom=coarse_ls, length=coarse_ls.length, terminal=False)
    coarse_g.add_edge(20, 10, key=0, geom=LineString(list(reversed(coarse_ls.coords))), length=coarse_ls.length, terminal=False)
    paths = {"sA": [(10, 20, 0)], "sB": [(10, 20, 0)]}
    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(coarse_g, paths, sched)
    e_canon = fullEdge((10, (10, 20, 0)))
    chains, _, _ = _contract_degree2_chains(tg.graph, {e_canon: ["A", "B"]})

    fine_g = nx.MultiDiGraph()
    fe1, fe2, fe_ortho = (1, 2, 0), (3, 4, 0), (5, 6, 0)
    fine_g.add_edge(1, 2, key=0, geom=LineString([(0.0, 0.0), (100.0, 0.0)]), terminal=False)
    fine_g.add_edge(3, 4, key=0, geom=LineString([(200.0, 0.0), (100.0, 0.0)]), terminal=False)
    fine_g.add_edge(5, 6, key=0, geom=LineString([(150.0, 0.0), (150.0, 500.0)]), terminal=False)
    fine_routes = {fe1: frozenset({"A", "B"}), fe2: frozenset({"A", "B"}), fe_ortho: frozenset({"A", "B"})}
    prov = ProvenanceMap(
        {
            fe1: (ProvenanceTarget((10, 20, 0), 1, 100.0),),
            fe2: (ProvenanceTarget((10, 20, 0), -1, 100.0),),
            fe_ortho: (ProvenanceTarget((10, 20, 0), 1, 500.0),),
        }
    )
    prior_orders = {
        fe1: {("A", "B"): 1},
        fe2: {("A", "B"): 0},       # flipped orientation (-1) -> agrees with p=1
        fe_ortho: {("A", "B"): 0},  # 500 m orthogonal loop -> 0 projected weight
    }

    priors = compute_ordering_priors(
        tg.graph, chains, fine_g, prov, prior_orders, w_consistency=1.25, fine_edge_routes=fine_routes
    )
    assert priors.for_chain(0)[("A", "B")][0] == 1
    assert priors.for_chain(0)[("A", "B")][1] == pytest.approx(1.25)

    # Reversing chain walk direction (flip=True) flips p_ref to 0 with full net agreement.
    from ..corridors import _CorridorChain

    rev_chain = [_CorridorChain(edges=((e_canon, True),), routes=("A", "B"), start_end=e_canon[1], end_end=e_canon[0])]
    rev_priors = compute_ordering_priors(
        tg.graph, rev_chain, fine_g, prov, prior_orders, w_consistency=1.25, fine_edge_routes=fine_routes
    )
    assert rev_priors.for_chain(0)[("A", "B")][0] == 0
    assert rev_priors.for_chain(0)[("A", "B")][1] == pytest.approx(1.25)


def test_compute_ordering_priors_scales_down_near_station():
    """Consistency priors on chains ending near a station are scaled by ILP_STATION_PRIOR_SCALE."""
    from ..corridors import ILP_STATION_PRIOR_SCALE

    coarse_g = nx.MultiDiGraph()
    coarse_ls = LineString([(0.0, 0.0), (300.0, 0.0)])
    coarse_g.add_edge(10, 20, key=0, geom=coarse_ls, length=coarse_ls.length, terminal=False)
    coarse_g.add_edge(
        20, 10, key=0,
        geom=LineString(list(reversed(coarse_ls.coords))),
        length=coarse_ls.length,
        terminal=False,
    )
    paths = {"sA": [(10, 20, 0)], "sB": [(10, 20, 0)]}
    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(coarse_g, paths, sched)
    e_canon = fullEdge((10, (10, 20, 0)))
    chains, _, _ = _contract_degree2_chains(tg.graph, {e_canon: ["A", "B"]})

    fine_g = nx.MultiDiGraph()
    fe = (1, 2, 0)
    fine_g.add_edge(1, 2, key=0, geom=LineString([(0.0, 0.0), (300.0, 0.0)]), terminal=False)
    fine_routes = {fe: frozenset({"A", "B"})}
    prov = ProvenanceMap({fe: (ProvenanceTarget((10, 20, 0), 1, 300.0),)})
    prior_orders = {fe: {("A", "B"): 1}}

    near_cat = SimpleNamespace(stations=(SimpleNamespace(x=10.0, y=0.0),))
    far_cat = SimpleNamespace(stations=(SimpleNamespace(x=-500.0, y=0.0),))

    near_priors = compute_ordering_priors(
        tg.graph,
        chains,
        fine_g,
        prov,
        prior_orders,
        w_consistency=1.25,
        fine_edge_routes=fine_routes,
        station_catalog=near_cat,
        station_prior_radius=100.0,
    )
    assert near_priors.for_chain(0)[("A", "B")] == (
        1,
        pytest.approx(1.25 * ILP_STATION_PRIOR_SCALE),
    )

    far_priors = compute_ordering_priors(
        tg.graph,
        chains,
        fine_g,
        prov,
        prior_orders,
        w_consistency=1.25,
        fine_edge_routes=fine_routes,
        station_catalog=far_cat,
        station_prior_radius=100.0,
    )
    assert far_priors.for_chain(0)[("A", "B")] == (1, pytest.approx(1.25))


def test_compute_ordering_priors_concentric_loop_collapse_lets_stem_win():
    """Collapsed concentric loop yields near-zero net agreement so the stem junction picks the winner."""
    coords = {10: (-80.0, 80.0), 11: (-80.0, -80.0), 1: (0.0, 0.0), 2: (200.0, 0.0)}
    coarse_g = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        coarse_g.add_node(nid, x=x, y=y)
    for u, v in ((10, 1), (11, 1), (1, 2)):
        ls = LineString([coords[u], coords[v]])
        coarse_g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        coarse_g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length, terminal=False)
    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "pA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "pB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(
        coarse_g,
        {"pA": [(10, 1, 0), (1, 2, 0)], "pB": [(11, 1, 0), (1, 2, 0)]},
        sched,
    )
    e12 = fullEdge((1, (1, 2, 0)))
    chains, _, _ = _contract_degree2_chains(tg.graph, {e12: ["A", "B"]})

    fine_g = nx.MultiDiGraph()
    fe_out, fe_turn, fe_back = (100, 101, 0), (101, 102, 0), (102, 103, 0)
    fine_g.add_edge(100, 101, key=0, geom=LineString([(0.0, -10.0), (205.0, -10.0)]), terminal=False)
    fine_g.add_edge(101, 102, key=0, geom=LineString([(205.0, -10.0), (205.0, 10.0)]), terminal=False)
    fine_g.add_edge(102, 103, key=0, geom=LineString([(205.0, 10.0), (10.0, 10.0)]), terminal=False)
    fine_routes = {fe_out: frozenset({"A", "B"}), fe_turn: frozenset({"A", "B"}), fe_back: frozenset({"A", "B"})}
    prov = ProvenanceMap(
        {
            fe_out: (ProvenanceTarget((1, 2, 0), 1, 200.0),),
            fe_turn: (ProvenanceTarget((1, 2, 0), 1, 20.0),),
            fe_back: (ProvenanceTarget((1, 2, 0), -1, 195.0),),
        }
    )
    # Concentric loop: outer route A stays on the right (p=1) on both outbound and return legs.
    prior_orders = {
        fe_out: {("A", "B"): 1},
        fe_turn: {("A", "B"): 1},
        fe_back: {("A", "B"): 1},
    }
    priors = compute_ordering_priors(
        tg.graph, chains, fine_g, prov, prior_orders, w_consistency=1.25, fine_edge_routes=fine_routes
    )
    p_ref, w_eff = priors.for_chain(0)[("A", "B")]
    assert p_ref == 1
    assert w_eff == pytest.approx(1.25 * 10.0 / 400.0)
    assert w_eff < 0.1

    # Stem branches at node 1 favor ["B", "A"] (p=0); near-zero loop penalty lets it win cleanly.
    sort_routes(
        tg.graph,
        _make_config(["A", "B"]),
        order_priors=OrderingPriors(
            fine_orders=prior_orders,
            fine_graph=fine_g,
            provenance=prov,
            fine_edge_routes=fine_routes,
            w_consistency=1.25,
        ),
    )
    assert tg.graph.edges[e12]["sequence"] == ["B", "A"]


def test_compute_ordering_priors_geo_side_tie_breaker_for_folded_couplet():
    """Folded parallel streets sharing no fine edge get a w_geo=0.5 tie-breaker aligned with offsets[0] < 0."""
    # Coarse edge (10, 20, 0) runs eastbound along y=0; south (right) has negative offset and cross2d < 0.
    coarse_g = nx.MultiDiGraph()
    cls = LineString([(0.0, 0.0), (200.0, 0.0)])
    coarse_g.add_edge(10, 20, key=0, geom=cls, length=cls.length, terminal=False)
    coarse_g.add_edge(20, 10, key=0, geom=LineString(list(reversed(cls.coords))), length=cls.length, terminal=False)
    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(coarse_g, {"sA": [(10, 20, 0)], "sB": [(10, 20, 0)]}, sched)
    e12 = fullEdge((10, (10, 20, 0)))
    chains, _, _ = _contract_degree2_chains(tg.graph, {e12: ["A", "B"]})

    # Route A runs on north parallel street (y=+20, left), route B runs on south parallel street (y=-20, right).
    fine_g = nx.MultiDiGraph()
    fe_a, fe_b, fe_stub = (1, 2, 0), (3, 4, 0), (5, 6, 0)
    fine_g.add_edge(1, 2, key=0, geom=LineString([(0.0, 20.0), (200.0, 20.0)]), terminal=False)
    fine_g.add_edge(3, 4, key=0, geom=LineString([(0.0, -20.0), (200.0, -20.0)]), terminal=False)
    # Orthogonal stub carrying A far south must not skew A's lateral average (dot=0).
    fine_g.add_edge(5, 6, key=0, geom=LineString([(100.0, 20.0), (100.0, -300.0)]), terminal=False)
    fine_routes = {fe_a: frozenset({"A"}), fe_b: frozenset({"B"}), fe_stub: frozenset({"A"})}
    prov = ProvenanceMap(
        {
            fe_a: (ProvenanceTarget((10, 20, 0), 1, 200.0),),
            fe_b: (ProvenanceTarget((10, 20, 0), -1, 200.0),),
            fe_stub: (ProvenanceTarget((10, 20, 0), 1, 50.0),),
        }
    )

    priors = compute_ordering_priors(
        tg.graph, chains, fine_g, prov, {}, w_consistency=1.25, w_geo=0.5, fine_edge_routes=fine_routes
    )
    assert priors.chain_priors == {}
    # B sits farther right (y=-20 < y=+20) so p_ref["A", "B"] == 0 (B before A).
    assert priors.geo_priors[0][("A", "B")] == (0, pytest.approx(0.5))

    cfg = _make_config(["A", "B"])
    sort_routes(tg.graph, cfg, order_priors=priors)
    find_offsets(tg.graph, cfg)
    assert tg.graph.edges[e12]["sequence"] == ["B", "A"]
    assert tg.graph.edges[e12]["offsets"]["B"] < tg.graph.edges[e12]["offsets"]["A"]

    # Reversed coarse chain walk (flip=True, westbound) flips p_ref to 1 while keeping B south in canonical seq.
    from ..corridors import _CorridorChain

    rev_chain = [_CorridorChain(edges=((e12, True),), routes=("A", "B"), start_end=e12[1], end_end=e12[0])]
    rev_priors = compute_ordering_priors(
        tg.graph, rev_chain, fine_g, prov, {}, w_consistency=1.25, w_geo=0.5, fine_edge_routes=fine_routes
    )
    assert rev_priors.geo_priors[0][("A", "B")] == (1, pytest.approx(0.5))


def test_record_fine_orders_preserves_prior_and_records_non_nested_route():
    """Earlier bands' orders stay intact while non-nested route pairs are recorded onto shared fine edges."""
    coarse_g = nx.MultiDiGraph()
    cls = LineString([(0.0, 0.0), (200.0, 0.0)])
    coarse_g.add_edge(10, 20, key=0, geom=cls, length=cls.length, terminal=False)
    coarse_g.add_edge(20, 10, key=0, geom=LineString(list(reversed(cls.coords))), length=cls.length, terminal=False)
    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B", "C")]),
        trips=pd.DataFrame([
            {"route_id": r, "trip_id": f"t{r}", "shape_id": f"s{r}"} for r in ("A", "B", "C")
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(coarse_g, {f"s{r}": [(10, 20, 0)] for r in ("A", "B", "C")}, sched)
    e12 = fullEdge((10, (10, 20, 0)))
    chains, _, _ = _contract_degree2_chains(tg.graph, {e12: ["A", "B", "C"]})

    fine_g = nx.MultiDiGraph()
    fe_shared = (1, 2, 0)
    fe_only_ac = (3, 4, 0)
    fine_g.add_edge(1, 2, key=0, geom=LineString([(0.0, 0.0), (100.0, 0.0)]), terminal=False)
    fine_g.add_edge(3, 4, key=0, geom=LineString([(200.0, 0.0), (100.0, 0.0)]), terminal=False)
    fine_routes = {fe_shared: frozenset({"A", "B", "C"}), fe_only_ac: frozenset({"A", "C"})}
    prov = ProvenanceMap(
        {
            fe_shared: (ProvenanceTarget((10, 20, 0), 1, 100.0),),
            fe_only_ac: (ProvenanceTarget((10, 20, 0), -1, 100.0),),
        }
    )

    # Prior band solved (A, B) = 1 only; C is a non-nested route first appearing in this coarse band.
    prior_orders = {fe_shared: {("A", "B"): 1}}
    priors = compute_ordering_priors(
        tg.graph, chains, fine_g, prov, prior_orders, fine_edge_routes=fine_routes
    )
    # C shared fe_shared with A and B, so NO geo tie-breaker fires for (A, C) or (B, C).
    assert priors.geo_priors == {}
    assert set(priors.chain_priors[0].keys()) == {("A", "B")}

    # Record coarse order ["C", "B", "A"] onto G_fine: (A, B)=1 must NOT be overwritten,
    # while new pairs (A, C)=0 and (B, C)=0 are recorded (and flipped to (A, C)=1 on fe_only_ac!).
    record_fine_orders(
        prior_orders,
        {(10, 20, 0): {("A", "B"): 0, ("A", "C"): 0, ("B", "C"): 0}},
        prov,
        fine_edge_routes=fine_routes,
    )
    assert prior_orders[fe_shared] == {("A", "B"): 1, ("A", "C"): 0, ("B", "C"): 0}
    assert prior_orders[fe_only_ac] == {("A", "C"): 1}


def test_simple_map_coarse_to_fine_flag_propagates_order_via_provenance():
    """coarse_to_fine cascade reverses band iteration and propagates coarse orders down to G_fine."""
    from ..transitmap import SimpleMap

    coarse_g = nx.MultiDiGraph()
    fine_g = nx.MultiDiGraph()
    ls = LineString([(0.0, 0.0), (200.0, 0.0)])
    for g, (u, v) in ((coarse_g, (10, 20)), (fine_g, (1, 2))):
        g.add_node(u, x=0.0, y=0.0)
        g.add_node(v, x=200.0, y=0.0)
        g.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        g.add_edge(v, u, key=0, geom=LineString(list(reversed(ls.coords))), length=ls.length, terminal=False)

    sched = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg_coarse = TransitGraph(coarse_g, {"sA": [(10, 20, 0)], "sB": [(10, 20, 0)]}, sched)
    tg_fine = TransitGraph(fine_g, {"sA": [(1, 2, 0)], "sB": [(1, 2, 0)]}, sched)
    prov = ProvenanceMap({(1, 2, 0): (ProvenanceTarget((10, 20, 0), -1, 200.0),)})
    fine_routes = {(1, 2, 0): frozenset({"A", "B"})}

    prior_orders: dict = {}
    # Coarse band solves first with a prior pinning ["B", "A"] (p=0); orientation -1 flips to p=1 on G_fine.
    m_coarse = SimpleMap(
        tg_coarse,
        order_priors=OrderingPriors(
            fine_orders=prior_orders,
            fine_graph=fine_g,
            provenance=prov,
            fine_edge_routes=fine_routes,
            chain_priors={0: {("A", "B"): (0, 1.25)}},
        ),
    )
    assert m_coarse.corridor_orders[(10, 20, 0)] == {("A", "B"): 0}
    m_coarse.record_fine_orders(prior_orders)
    assert prior_orders[(1, 2, 0)] == {("A", "B"): 1}

    # Fine band runs second with identity provenance (provenance=None) and inherits ["A", "B"] (p=1).
    m_fine = SimpleMap(
        tg_fine,
        order_priors=OrderingPriors(
            fine_orders=prior_orders,
            fine_graph=fine_g,
            provenance=None,
            fine_edge_routes=fine_routes,
        ),
    )
    assert m_fine.corridor_orders[(1, 2, 0)] == {("A", "B"): 1}


def test_corridor_edge_key_normalization():
    ek = (1, 2, 0)
    node_a = (1, ek)
    node_b = (2, ek)
    fe = (node_a, node_b)

    assert corridor_edge_key(fe) == ek
    assert corridor_edge_key(node_a) == ek
    assert corridor_edge_key(node_b) == ek
    assert corridor_edge_key(ek) == ek
    assert corridor_edge_key("custom-key") == "custom-key"
    # Coordinate-tuple node ID inside a half-edge node still extracts the 3-tuple edge key.
    coord_node = ((0.0, 1.0), ek)
    assert corridor_edge_key(coord_node) == ek


def test_layout_config_standard_slot_independent_of_thickness():
    default_cfg = LayoutConfig(thickness=5.0, spacing=1.0, pixel_size=2.0)
    assert default_cfg.standard_line_thickness == 5.0
    assert default_cfg.standard_slot == (5.0 + 1.0) * 2.0
    assert default_cfg.total_thickness == default_cfg.standard_slot

    custom_cfg = LayoutConfig(
        thickness=5.0,
        standard_thickness=3.0,
        spacing=1.5,
        pixel_size=2.0,
    )
    assert custom_cfg.standard_line_thickness == 3.0
    assert custom_cfg.standard_slot == (3.0 + 1.5) * 2.0
    assert custom_cfg.total_thickness == custom_cfg.standard_slot
    assert custom_cfg.whole_route_line_thickness("unknown") == 5.0


def test_per_corridor_route_widths_layout_and_scene():
    """One route with different widths on two Corridors flows through sort, offsets, separation, and scene."""
    e_wide = (1, 2, 0)
    e_narrow = (3, 4, 0)
    e_nbr = (5, 6, 0)
    fe_wide = ((1, e_wide), (2, e_wide))
    fe_narrow = ((3, e_narrow), (4, e_narrow))
    fe_nbr = ((5, e_nbr), (6, e_nbr))

    g = nx.Graph()
    g.add_edge(
        *fe_wide,
        junction=False,
        geom=LineString([(0.0, 0.0), (200.0, 0.0)]),
        routes=["A", "B"],
    )
    g.add_edge(
        *fe_narrow,
        junction=False,
        geom=LineString([(300.0, 0.0), (500.0, 0.0)]),
        routes=["A", "B"],
    )
    # Parallel single-route neighbour positioned 8 m north of the wide corridor:
    # For wide corridor: A=10 px, B=2 px, spacing=1 px, pixel_size=1.0 -> width = (11 + 3) = 14 m.
    # For narrow corridor: A=2 px, B=2 px, spacing=1 px, pixel_size=1.0 -> width = (3 + 3) = 6 m.
    # Neighbour corridor: C=2 px -> width = 3 m.
    # Required clearance with wide corridor: 0.5*(14 + 3) + 0.75*3 = 8.5 + 2.25 = 10.75 m (push = 2.75 m).
    # Required clearance with narrow corridor: 0.5*(6 + 3) + 0.75*3 = 4.5 + 2.25 = 6.75 m (no push at y=8 m).
    g.add_edge(
        *fe_nbr,
        junction=False,
        geom=LineString([(0.0, 8.0), (200.0, 8.0)]),
        routes=["C"],
    )
    for node in list(g.nodes):
        g.nodes[node]["trim"] = 0.0
        g.nodes[node]["order"] = []

    # Mix full-edge tuple and half-edge node keys to exercise normalization.
    cfg = LayoutConfig(
        thickness=2.0,
        spacing=1.0,
        pixel_size=1.0,
        route_colors={"A": "aa0000", "B": "00aa00", "C": "0000aa"},
        corridor_route_widths={
            (fe_wide, "A"): 10.0,
            (fe_narrow[0], "A"): 2.0,
        },
    )

    assert cfg.corridor_route_line_thickness(e_wide, "A") == 10.0
    assert cfg.corridor_route_line_thickness(fe_narrow, "A") == 2.0
    assert cfg.corridor_route_line_thickness(e_wide, "B") == 2.0
    assert cfg.corridor_route_total_thickness(fe_wide, "A") == 11.0
    assert cfg.corridor_route_total_thickness(fe_narrow, "A") == 3.0

    sort_routes(g, cfg)
    assert math.isclose(g.edges[fe_wide]["width"], 14.0)
    assert math.isclose(g.edges[fe_narrow]["width"], 6.0)
    assert math.isclose(g.edges[fe_nbr]["width"], 3.0)

    find_offsets(g, cfg)
    # On fe_wide, slots are 11.0 ("A") and 3.0 ("B") summing to 14.0; centres are +/-1.5 vs +/-5.5.
    wide_offs = g.edges[fe_wide]["offsets"]
    narrow_offs = g.edges[fe_narrow]["offsets"]
    assert math.isclose(abs(wide_offs["A"] - wide_offs["B"]), 7.0)
    assert math.isclose(abs(narrow_offs["A"] - narrow_offs["B"]), 3.0)
    # Co-located neighbour "B" shifts outward by a different distance on each corridor.
    assert math.isclose(abs(wide_offs["B"]), 5.5)
    assert math.isclose(abs(narrow_offs["B"]), 1.5)
    assert math.isclose(abs(wide_offs["A"]), 1.5)
    assert math.isclose(abs(narrow_offs["A"]), 1.5)

    # Confirm separate_parallel_corridors uses real per-corridor widths.
    g_sep = copy.deepcopy(g)
    e_nbr_narrow = (7, 8, 0)
    fe_nbr_narrow = ((7, e_nbr_narrow), (8, e_nbr_narrow))
    g_sep.add_edge(
        *fe_nbr_narrow,
        junction=False,
        geom=LineString([(300.0, 8.0), (500.0, 8.0)]),
        routes=["C"],
        sequence=["C"],
        width=3.0,
        offsets={"C": 0.0},
    )
    separate_parallel_corridors(g_sep, cfg)
    nbr_wide_y = g_sep.edges[fe_nbr]["geom"].interpolate(0.5, normalized=True).y
    nbr_narrow_y = g_sep.edges[fe_nbr_narrow]["geom"].interpolate(0.5, normalized=True).y
    # Neighbour beside wide corridor is pushed out past 10.5 m; beside narrow corridor stays at 8.0 m.
    assert nbr_wide_y > 10.5
    assert math.isclose(nbr_narrow_y, 8.0)

    scene = build_scene(g, cfg, utm=None)
    a_widths_by_x = {
        round(item.geometry.interpolate(0.5, normalized=True).x): item.stroke_width
        for item in scene.strokes
        if isinstance(item, RouteStroke) and item.route == "A"
    }
    assert a_widths_by_x == {100: 10.0, 400: 2.0}


def test_shift_interline_handoff_uses_r_far_touching_stroke_width():
    """Shifted and split r_far pieces take r_far's touching per-Corridor stroke width, not r_near's."""
    cfg = LayoutConfig(
        thickness=4.0,
        spacing=1.0,
        pixel_size=1.0,
        route_colors={"near": "111111", "far": "999999"},
        route_widths={"near": 3.0, "far": 5.0},
    )
    poly = box(90.0, -10.0, 110.0, 10.0)
    r_line = LineString([(100.0, -20.0), (100.0, 20.0)])
    handoff_pt = np.array([0.0, 0.0])

    # r_near starts at 3 px; r_far's touching segment carries a per-Corridor width of 9 px
    # (distinct from its whole-route width of 5 px).
    near_chain = RouteStroke("near", LineString([(0.0, 0.0), (50.0, 0.0)]), "#111111", 3.0)
    near_split = RouteStroke("near", LineString([(50.0, 0.0), (150.0, 0.0)]), "#111111", 3.0)
    far_touch = RouteStroke("far", LineString([(-50.0, 0.0), (0.0, 0.0)]), "#999999", 9.0)
    far_distant = RouteStroke("far", LineString([(200.0, 0.0), (250.0, 0.0)]), "#999999", 5.0)
    items = [near_chain, near_split, far_touch, far_distant]

    assert _shift_interline_handoff_to_station(
        items, "near", "far", handoff_pt, poly, r_line, cfg
    )
    moved_or_split_far = [it for it in items if it.route == "far" and it is not far_distant]
    assert len(moved_or_split_far) == 3
    assert all(it.stroke_width == 9.0 for it in moved_or_split_far)
    remaining_near = [it for it in items if it.route == "near"]
    assert len(remaining_near) == 1
    assert remaining_near[0].stroke_width == 3.0

    # Without a touching r_far segment within match_tol, fall back to whole-route width (5 px).
    fallback_chain = RouteStroke("near", LineString([(0.0, 0.0), (50.0, 0.0)]), "#111111", 3.0)
    fallback_split = RouteStroke("near", LineString([(50.0, 0.0), (150.0, 0.0)]), "#111111", 3.0)
    fallback_items = [fallback_chain, fallback_split]

    assert _shift_interline_handoff_to_station(
        fallback_items, "near", "far", handoff_pt, poly, r_line, cfg
    )
    fallback_far = [it for it in fallback_items if it.route == "far"]
    assert len(fallback_far) == 2
    assert all(it.stroke_width == 5.0 for it in fallback_far)


def test_shared_split_points_returns_per_route_corridor_fe():
    """Each route returned by _shared_split_points carries its own Corridor edge fe."""
    e_anchor = (1, 2, 0)
    e_own_a = (1, 3, 0)
    e_own_b = (1, 4, 0)
    e_conn = (1, 5, 0)
    e_conn_a = (1, 6, 0)
    e_conn_b = (1, 7, 0)

    n_anchor = (1, e_anchor)
    n_own_a = (1, e_own_a)
    n_own_b = (1, e_own_b)
    n_conn = (1, e_conn)
    n_conn_a = (1, e_conn_a)
    n_conn_b = (1, e_conn_b)

    fe_anchor = fullEdge(n_anchor)
    fe_own_a = fullEdge(n_own_a)
    fe_own_b = fullEdge(n_own_b)
    fe_conn = fullEdge(n_conn)
    fe_conn_a = fullEdge(n_conn_a)
    fe_conn_b = fullEdge(n_conn_b)

    g = nx.Graph()
    g.add_edge(*fe_anchor, sequence=["own"], routes={"own": {("t1", 1), ("t2", -1)}})
    g.add_edge(*fe_own_a, sequence=["own"], routes={"own": {("t1", 1)}})
    g.add_edge(*fe_own_b, sequence=["own"], routes={"own": {("t2", -1)}})
    g.add_edge(*fe_conn, sequence=["conn"], routes={"conn": {("c1", 1), ("c2", -1)}})
    g.add_edge(*fe_conn_a, sequence=["conn"], routes={"conn": {("c1", 1)}})
    g.add_edge(*fe_conn_b, sequence=["conn"], routes={"conn": {("c2", -1)}})

    g.nodes[n_anchor]["order"] = [n_own_a, n_own_b, n_conn]
    g.nodes[n_conn]["order"] = [n_conn_a, n_conn_b]

    curves = {
        (n_anchor, n_own_a, "own"): LineString([(0.0, 0.0), (10.0, 0.0), (20.0, 5.0)]),
        (n_anchor, n_own_b, "own"): LineString([(0.0, 0.0), (10.0, 0.0), (20.0, -5.0)]),
        (n_conn, n_conn_a, "conn"): LineString([(0.0, 10.0), (10.0, 10.0), (20.0, 15.0)]),
        (n_conn, n_conn_b, "conn"): LineString([(0.0, 10.0), (10.0, 10.0), (20.0, 5.0)]),
    }

    split_points = _shared_split_points(
        g, fe_anchor, ["own"], ["conn"], curves, Point(0.0, 0.0), overlap_tol=0.5
    )
    assert set(split_points.keys()) == {"own", "conn"}
    own_pt, own_fe = split_points["own"]
    conn_pt, conn_fe = split_points["conn"]
    assert own_fe == fe_anchor
    assert conn_fe == fe_conn
    assert conn_fe != fe_anchor
    assert own_pt[0] > 0.0
    assert conn_pt[0] > 0.0

    # Lookup with conn_fe hits conn's per-Corridor width instead of falling back to whole-route width.
    cfg = LayoutConfig(
        thickness=3.0,
        spacing=1.0,
        pixel_size=1.0,
        route_widths={"conn": 3.0},
        corridor_route_widths={(fe_conn, "conn"): 9.0},
    )
    assert cfg.corridor_route_line_thickness(conn_fe, "conn") == 9.0
    assert cfg.corridor_route_line_thickness(fe_anchor, "conn") == 3.0


def test_service_level_widths_rules_and_standard_slot():
    """Default widths, custom widths, band level_widths overrides, rules, and standard_slot."""
    from ..config import RouteGroupConfig
    from ..route_groups import ResolvedRouteGroups

    meta = {
        "r_freq": {"route_color": None},
        "r_all": {"route_color": None},
        "r_peak": {"route_color": None},
        "r_infreq": {"route_color": None},
        "r_scaled": {"route_color": None},
        "r_fixed": {"route_color": None},
        "r_unlevel": {"route_color": None},
    }
    route_levels = {
        "r_freq": "frequent",
        "r_all": "all-day",
        "r_peak": "peak-only",
        "r_infreq": "infrequent",
        "r_scaled": "frequent",
        "r_fixed": "frequent",
    }
    e_hi = (1, 2, 0)
    e_lo = (2, 3, 0)
    corridor_levels = {
        (e_hi, "r_freq"): "frequent",
        (e_lo, "r_freq"): "all-day",
        (e_hi, "r_scaled"): "frequent",
        (e_lo, "r_scaled"): "all-day",
        (e_hi, "r_fixed"): "frequent",
        (e_lo, "r_fixed"): "all-day",
    }
    groups = ResolvedRouteGroups.from_metadata(
        {
            "scaled": RouteGroupConfig(routes=("r_scaled",)),
            "fixed": RouteGroupConfig(routes=("r_fixed",)),
        },
        meta,
    )
    style = StyleConfig(
        thickness=99.0,  # Must NOT apply when classification is active.
        spacing=1.0,
        route_rules=(
            RouteStyleRule(groups=("scaled",), width_multiplier=1.5),
            RouteStyleRule(groups=("fixed",), width=4.0),
        ),
    )

    cfg = LayoutConfig.from_style(
        style,
        meta,
        latitude=43.45,
        reference_zoom=14.0,
        route_groups=groups,
        service_levels=DEFAULT_SERVICE_LEVELS,
        route_service_levels=route_levels,
        corridor_service_levels=corridor_levels,
    )

    # Default widths: 6.0, 3.5, 2.5, 1.5; style.thickness=99.0 is ignored.
    assert cfg.whole_route_line_thickness("r_freq") == 6.0
    assert cfg.whole_route_line_thickness("r_all") == 3.5
    assert cfg.whole_route_line_thickness("r_peak") == 2.5
    assert cfg.whole_route_line_thickness("r_infreq") == 1.5
    assert cfg.whole_route_line_thickness("r_unlevel") == 3.5

    # Per-Corridor stretch widths & rule modes (scale vs replace).
    assert cfg.corridor_route_line_thickness(e_hi, "r_freq") == 6.0
    assert cfg.corridor_route_line_thickness(e_lo, "r_freq") == 3.5
    assert cfg.corridor_route_line_thickness(e_hi, "r_scaled") == 9.0
    assert cfg.corridor_route_line_thickness(e_lo, "r_scaled") == 5.25
    assert cfg.corridor_route_line_thickness(e_hi, "r_fixed") == 4.0
    assert cfg.corridor_route_line_thickness(e_lo, "r_fixed") == 4.0

    # Standard slot comes from resolved All-day width (3.5 + 1.0) * pixel_size.
    assert cfg.standard_thickness == 3.5
    assert cfg.standard_slot == pytest.approx((3.5 + 1.0) * cfg.pixel_size)

    # Band level_widths override updates both route widths and standard_slot.
    band_style = StyleConfig(
        thickness=99.0,
        spacing=1.5,
        level_widths={"frequent": 7.5, "all-day": 4.25},
        route_rules=(RouteStyleRule(groups=("scaled",), width_multiplier=2.0),),
    )
    band_cfg = LayoutConfig.from_style(
        band_style,
        meta,
        latitude=43.45,
        reference_zoom=14.0,
        route_groups=groups,
        service_levels=DEFAULT_SERVICE_LEVELS,
        route_service_levels=route_levels,
        corridor_service_levels=corridor_levels,
    )
    assert band_cfg.corridor_route_line_thickness(e_hi, "r_freq") == 7.5
    assert band_cfg.corridor_route_line_thickness(e_lo, "r_freq") == 4.25
    assert band_cfg.corridor_route_line_thickness(e_hi, "r_scaled") == 15.0
    assert band_cfg.corridor_route_line_thickness(e_lo, "r_scaled") == 8.5
    assert band_cfg.standard_thickness == 4.25
    assert band_cfg.standard_slot == pytest.approx((4.25 + 1.5) * band_cfg.pixel_size)

    # Custom [[service_levels]] width is honoured directly.
    custom_levels = (
        ServiceLevelConfig(name="express-tier", kind="headway", max_headway=10.0, width=8.0, color="112233"),
        ServiceLevelConfig(name="all-day", kind="all-day", max_gap=180.0, width=4.0, color="445566"),
    )
    custom_cfg = LayoutConfig.from_style(
        StyleConfig(thickness=99.0, spacing=1.0),
        {"r1": {}},
        latitude=43.45,
        service_levels=custom_levels,
        route_service_levels={"r1": "express-tier"},
    )
    assert custom_cfg.whole_route_line_thickness("r1") == 8.0
    assert custom_cfg.route_color("r1") == "112233"
    assert custom_cfg.standard_thickness == 4.0

    # When classification is off, style.thickness applies and standard_thickness stays unset.
    off_cfg = LayoutConfig.from_style(style, meta, latitude=43.45, route_groups=groups)
    assert off_cfg.whole_route_line_thickness("r_freq") == 99.0
    assert off_cfg.standard_thickness is None
    assert off_cfg.standard_slot == pytest.approx((99.0 + 1.0) * off_cfg.pixel_size)


def test_route_color_precedence_and_single_color_per_route():
    """Rule color > non-blank GTFS color > overall Service Level color > fallback (off/no level)."""
    from ..config import RouteGroupConfig
    from ..route_groups import ResolvedRouteGroups

    meta = {
        "rule_wins": {"route_color": "00ff00"},
        "gtfs_wins": {"route_color": "0000ff"},
        "blank_gtfs": {"route_color": "   "},
        "none_gtfs": {"route_color": None},
        "no_level": {"route_color": ""},
    }
    groups = ResolvedRouteGroups.from_metadata(
        {"ruled": RouteGroupConfig(routes=("rule_wins",))}, meta
    )
    style = StyleConfig(
        fallback_color="abcdef",
        route_rules=(
            RouteStyleRule(groups=("ruled",), color="111111"),
            RouteStyleRule(groups=("ruled",), color="ff0000"),  # Last match wins.
        ),
    )
    levels = {"rule_wins": "frequent", "gtfs_wins": "frequent", "blank_gtfs": "frequent", "none_gtfs": "all-day"}

    _, colors_on = resolve_route_styles(
        meta, style, route_groups=groups, service_levels=DEFAULT_SERVICE_LEVELS, route_service_levels=levels
    )
    assert colors_on == {
        "rule_wins": "ff0000",
        "gtfs_wins": "0000ff",
        "blank_gtfs": "c8102e",  # Overall Frequent colour (even on thinner All-day branches).
        "none_gtfs": "00857c",   # Overall All-day colour.
        "no_level": "abcdef",    # No level -> fallback_color.
    }

    _, colors_off = resolve_route_styles(
        meta, style, route_groups=groups
    )
    assert colors_off == {
        "rule_wins": "ff0000",
        "gtfs_wins": "0000ff",
        "blank_gtfs": "abcdef",
        "none_gtfs": "abcdef",
        "no_level": "abcdef",
    }


def _make_straight_trunk_with_side_route(
    west_len: float = 100.0, mid_len: float = 100.0, east_len: float = 100.0
):
    """Build a 3-segment straight east-west trunk where C joins from south on the middle block."""
    coords = {
        1: (0.0, 0.0),
        2: (west_len, 0.0),
        3: (west_len + mid_len, 0.0),
        4: (west_len + mid_len + east_len, 0.0),
        5: (west_len, -100.0),
        6: (west_len + mid_len, -100.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (5, 2), (3, 6)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)
    paths = {
        "sA": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "sB": [(1, 2, 0), (2, 3, 0), (3, 4, 0)],
        "sC": [(5, 2, 0), (2, 3, 0), (3, 6, 0)],
    }
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B", "C")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
            {"route_id": "C", "trip_id": "tC", "shape_id": "sC"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    return TransitGraph(G, paths, schedule), _make_config(["A", "B", "C"])


def test_centreline_offset_straightens_through_routes():
    """Per-Corridor centreline offset eliminates straight-through jogs when a side route joins/leaves."""
    tg, cfg = _make_straight_trunk_with_side_route(west_len=300.0, mid_len=100.0, east_len=300.0)
    sort_routes(tg.graph, cfg)

    g_no_opt = copy.deepcopy(tg.graph)
    find_offsets(g_no_opt, cfg, optimize_centreline=False)
    e_west = ((1, edgeKey(1, 2, 0)), (2, edgeKey(1, 2, 0)))
    e_mid = ((2, edgeKey(2, 3, 0)), (3, edgeKey(2, 3, 0)))
    e_east = ((3, edgeKey(3, 4, 0)), (4, edgeKey(3, 4, 0)))
    assert abs(g_no_opt.edges[e_mid]["offsets"]["A"] - g_no_opt.edges[e_west]["offsets"]["A"]) == pytest.approx(
        0.5 * cfg.standard_slot
    )

    find_offsets(tg.graph, cfg, optimize_centreline=True)
    for r in ("A", "B"):
        assert tg.graph.edges[e_mid]["offsets"][r] == pytest.approx(tg.graph.edges[e_west]["offsets"][r], abs=1e-6)
        assert tg.graph.edges[e_east]["offsets"][r] == pytest.approx(tg.graph.edges[e_west]["offsets"][r], abs=1e-6)
    assert abs(tg.graph.edges[e_mid]["centreline_offset"]) == pytest.approx(0.5 * cfg.standard_slot, abs=1e-6)
    assert tg.graph.edges[e_west]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)
    assert tg.graph.edges[e_east]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)


def test_centreline_offset_keeps_long_corridor_centered():
    """A very long Corridor stays centered rather than drifting off its road to eliminate one end jog."""
    from ..corridors import CENTRELINE_OFFSET_REF_LENGTH_SLOTS

    coords = {1: (0.0, 0.0), 2: (10000.0, 0.0), 3: (20000.0, 0.0), 4: (10000.0, -100.0)}
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (2, 4)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)
    paths = {"sA": [(1, 2, 0), (2, 3, 0)], "sB": [(1, 2, 0), (2, 4, 0)]}
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(["A", "B"])
    assert 10000.0 > CENTRELINE_OFFSET_REF_LENGTH_SLOTS * cfg.standard_slot
    sort_routes(tg.graph, cfg)
    find_offsets(tg.graph, cfg, optimize_centreline=True)
    assert tg.graph.edges[((1, edgeKey(1, 2, 0)), (2, edgeKey(1, 2, 0)))]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)
    assert tg.graph.edges[((2, edgeKey(2, 3, 0)), (3, edgeKey(2, 3, 0)))]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)


def test_corridor_side_reach_accounts_for_centreline_offset():
    """Asymmetric centreline offsets expand reach on the shifted side and shrink it on the other."""
    from ..corridors import _corridor_side_reach

    ed = {"width": 10.0, "centreline_offset": 3.0}
    tangent = np.array([1.0, 0.0])  # Eastbound -> left normal is North (0, +1).
    assert _corridor_side_reach(ed, tangent, np.array([0.0, 1.0])) == pytest.approx(8.0)
    assert _corridor_side_reach(ed, tangent, np.array([0.0, -1.0])) == pytest.approx(2.0)


def test_centreline_offset_pins_interchange_station_corridors_but_not_through_stops():
    """Corridors ending at a hub/terminus/interchange stay centered; simple through-stops align."""
    tg, cfg = _make_straight_trunk_with_side_route(west_len=300.0, mid_len=300.0, east_len=300.0)
    sort_routes(tg.graph, cfg)

    # Simple through-stop where every incident corridor carries a station route -> stays free to align.
    through_station = SimpleNamespace(
        stations=(SimpleNamespace(x=300.0, y=0.0, is_hub=False, is_terminus=False, station_routes=["A", "C"]),)
    )
    g_mid = copy.deepcopy(tg.graph)
    find_offsets(g_mid, cfg, optimize_centreline=True, station_catalog=through_station)
    e_mid = ((2, edgeKey(2, 3, 0)), (3, edgeKey(2, 3, 0)))
    assert abs(g_mid.edges[e_mid]["centreline_offset"]) == pytest.approx(0.5 * cfg.standard_slot, abs=1e-6)

    # Terminus station at corridor endpoint (x=300, y=0) -> incident corridors pinned to 0.
    end_station = SimpleNamespace(
        stations=(SimpleNamespace(x=300.0, y=0.0, is_hub=False, is_terminus=True, station_routes=["A"]),)
    )
    g_end = copy.deepcopy(tg.graph)
    find_offsets(g_end, cfg, optimize_centreline=True, station_catalog=end_station)
    e_west = ((1, edgeKey(1, 2, 0)), (2, edgeKey(1, 2, 0)))
    assert g_end.edges[e_west]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)
    assert g_end.edges[e_mid]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)


def test_centreline_offset_does_not_dump_jog_into_moderate_bend():
    """A 1-route corridor meeting a 45-degree bend does not shift to move its jog onto the bend."""
    # Route A+B run east on (1->2); B turns south on (2->5); A continues straight on (2->3) then
    # bends 45 deg northeast on (3->4). With bend continuity weight == 1.0, shifting (2->3) would
    # move A's jog from node 2 onto node 3 for zero net gain, so (2->3) stays centered.
    coords = {
        1: (0.0, 0.0),
        2: (1000.0, 0.0),
        3: (1200.0, 0.0),
        4: (1900.0, 700.0),
        5: (1000.0, -200.0),
    }
    G = nx.MultiDiGraph()
    for nid, (x, y) in coords.items():
        G.add_node(nid, x=x, y=y)
    for u, v in ((1, 2), (2, 3), (3, 4), (2, 5)):
        ls = LineString([coords[u], coords[v]])
        G.add_edge(u, v, key=0, geom=ls, length=ls.length, terminal=False)
        G.add_edge(v, u, key=0, geom=LineString([coords[v], coords[u]]), length=ls.length, terminal=False)
    paths = {"sA": [(1, 2, 0), (2, 3, 0), (3, 4, 0)], "sB": [(1, 2, 0), (2, 5, 0)]}
    schedule = SimpleNamespace(
        routes=pd.DataFrame([{"route_id": r, "route_color": "336699"} for r in ("A", "B")]),
        trips=pd.DataFrame([
            {"route_id": "A", "trip_id": "tA", "shape_id": "sA"},
            {"route_id": "B", "trip_id": "tB", "shape_id": "sB"},
        ]),
        stop_times=pd.DataFrame(),
        stops=pd.DataFrame([{"stop_id": "s1", "stop_lat": 43.5, "stop_lon": -80.5}]),
    )
    tg = TransitGraph(G, paths, schedule)
    cfg = _make_config(["A", "B"])
    sort_routes(tg.graph, cfg)
    find_offsets(tg.graph, cfg, optimize_centreline=True)
    e_mid = ((2, edgeKey(2, 3, 0)), (3, edgeKey(2, 3, 0)))
    assert tg.graph.edges[e_mid]["centreline_offset"] == pytest.approx(0.0, abs=1e-6)


def test_layout_config_scales_one_way_corridor_widths_with_floor():
    from jarret.config import ServiceLevelConfig, StyleConfig

    levels = (
        ServiceLevelConfig(name="frequent", kind="headway", max_headway=15.0, width=6.0, color="c8102e"),
        ServiceLevelConfig(name="all-day", kind="all-day", max_gap=180.0, width=3.5, color="00857c"),
        ServiceLevelConfig(name="peak-only", kind="peak-only", width=2.5, color="7a5195"),
        ServiceLevelConfig(name="infrequent", kind="infrequent", width=1.5, color="6b7280"),
    )
    style = StyleConfig(one_way_width_scale=0.5, one_way_min_width=1.0)
    e_two = (0, 1, 0)
    e_one = (1, 2, 0)
    corridor_levels = {
        (e_two, "r_freq"): "frequent",
        (e_one, "r_freq"): "frequent",
        (e_one, "r_all"): "all-day",
        (e_one, "r_peak"): "peak-only",
        (e_one, "r_inf"): "infrequent",
    }
    corridor_one_way = {
        (e_one, "r_freq"),
        (e_one, "r_all"),
        (e_one, "r_peak"),
        (e_one, "r_inf"),
    }
    cfg = LayoutConfig.from_style(
        style,
        {},
        latitude=43.5,
        reference_zoom=14.0,
        service_levels=levels,
        route_service_levels={
            "r_freq": "frequent",
            "r_all": "all-day",
            "r_peak": "peak-only",
            "r_inf": "infrequent",
        },
        corridor_service_levels=corridor_levels,
        corridor_one_way=corridor_one_way,
    )
    assert cfg.corridor_route_line_thickness(e_two, "r_freq") == pytest.approx(6.0)
    assert cfg.corridor_route_line_thickness(e_one, "r_freq") == pytest.approx(3.0)
    assert cfg.corridor_route_line_thickness(e_one, "r_all") == pytest.approx(1.75)
    assert cfg.corridor_route_line_thickness(e_one, "r_peak") == pytest.approx(1.25)
    # Clamped at the 1.0 px floor instead of 0.75 px.
    assert cfg.corridor_route_line_thickness(e_one, "r_inf") == pytest.approx(1.0)

    # Disabling via one_way_width_scale=1.0 leaves one-way corridors at full width.
    cfg_off = LayoutConfig.from_style(
        StyleConfig(one_way_width_scale=1.0, one_way_min_width=1.0),
        {},
        latitude=43.5,
        reference_zoom=14.0,
        service_levels=levels,
        route_service_levels={"r_freq": "frequent"},
        corridor_service_levels={(e_one, "r_freq"): "frequent"},
        corridor_one_way={(e_one, "r_freq")},
    )
    assert cfg_off.corridor_route_line_thickness(e_one, "r_freq") == pytest.approx(6.0)

    # Floor never widens a line whose two-way width is already below the floor.
    cfg_thin = LayoutConfig.from_style(
        StyleConfig(thickness=0.8, one_way_width_scale=0.5, one_way_min_width=1.0),
        {},
        latitude=43.5,
        reference_zoom=14.0,
        corridor_one_way={(e_one, "r_thin")},
    )
    assert cfg_thin.corridor_route_line_thickness(e_one, "r_thin") == pytest.approx(0.8)


