"""Unit tests for junction geometry generation in jarret.transitmap."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString

from ..transitmap import _build_junction_points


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
