"""Unit tests for junction geometry generation in jarret.transitmap."""

from __future__ import annotations

import networkx as nx
import numpy as np
from shapely.geometry import LineString

from ..transitmap import SimpleMap, _build_junction_points


def test_zero_gap_junction_returns_none():
    pt = np.array([100.0, 200.0])
    dA = np.array([1.0, 0.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = _build_junction_points(pt, dA, pt, dB, 10.0, True, np.pi / 2, np.deg2rad(20.0))
    assert pts is None
    assert not fallback


def test_clean_right_angle_uses_circular_arc():
    ptA = np.array([-20.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([0.0, 20.0])
    dB = np.array([0.0, 1.0])
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 10.0, False, np.pi / 2, np.deg2rad(20.0))
    assert not fallback
    ls = LineString(pts)
    assert ls.is_simple
    assert np.allclose(pts[0], ptA)
    assert np.allclose(pts[-1], ptB)


def test_overshooting_corner_falls_back_without_folding():
    # ptA is already past the corner, so a circular fillet would fold backwards.
    ptA = np.array([5.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([25.0, 5.0])
    dB = np.array([1.0, 0.2])
    dB = dB / np.linalg.norm(dB)
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 15.0, False, np.deg2rad(165.0), np.deg2rad(20.0))
    assert fallback
    ls = LineString(pts)
    assert ls.is_simple
    assert ls.length < 30.0
    assert np.allclose(pts[0], ptA)
    assert np.allclose(pts[-1], ptB)


def test_shallow_s_bend_bezier_is_simple_and_monotonic():
    ptA = np.array([0.0, 0.0])
    dA = np.array([-1.0, 0.0])
    ptB = np.array([40.0, 12.0])
    dB = np.array([1.0, 0.0])
    pts, fallback = _build_junction_points(ptA, dA, ptB, dB, 25.0, False, np.pi, np.deg2rad(20.0))
    assert fallback
    ls = LineString(pts)
    assert ls.is_simple
    xs = [p[0] for p in pts]
    assert xs == sorted(xs)


def test_resolve_reversal_trims_synchronizes_parallel_unequal_trims():
    # Two edges leaving node 1 at ~11 deg where edge 2 was trimmed deeper than edge 1.
    e1 = (1, 2, 0)
    e2 = (1, 3, 0)
    a1, a2 = (1, e1), (2, e1)
    b1, b2 = (1, e2), (3, e2)

    g = nx.Graph()
    g.add_node(a1, trim=20.0, order=[b1])
    g.add_node(a2, trim=10.0, order=[])
    g.add_node(b1, trim=65.0, order=[a1])
    g.add_node(b2, trim=10.0, order=[])
    g.add_edge(a1, a2, junction=False, geom=LineString([(0.0, 0.0), (150.0, 0.0)]))
    g.add_edge(b1, b2, junction=False, geom=LineString([(0.0, 0.0), (150.0, 30.0)]))
    g.add_edge(a1, b1, junction=True, routes={"6": [0]})

    dummy = SimpleMap.__new__(SimpleMap)
    dummy.graph = g
    dummy._resolve_reversal_trims()

    assert g.nodes[a1]["trim"] >= 60.0
    assert abs(g.nodes[a1]["trim"] - g.nodes[b1]["trim"]) < 5.0
