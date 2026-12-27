import math

import numpy as np
import pyproj
import shapely

from .gtfs import get_stop_bounding_box

# Half-length (m) of the chord probed either side of a point to estimate a tangent.
TANGENT_PROBE_M = 2.0
# Cap on that half-length as a share of the line, so short lines are still probed locally.
TANGENT_PROBE_MAX_SHARE = 0.1
# Probe spans and chords (m) at or below these are degenerate and fall back to the x-axis.
TANGENT_MIN_SPAN_M = 1e-6
TANGENT_MIN_CHORD_M = 1e-9


def utm_projector_for_lon(lon: float, lat: float = 0.0) -> pyproj.Proj:
    """Return a WGS84 UTM projector for the zone and hemisphere containing *(lon, lat)*."""
    zone = (int((lon + 180.0) / 6.0) % 60) + 1
    return pyproj.Proj(proj="utm", zone=zone, ellps="WGS84", south=(lat < 0))


def utm_projector_for_schedule(schedule) -> pyproj.Proj:
    """Build a WGS84 UTM projector centered on *schedule*'s stop bounding box."""
    bb = get_stop_bounding_box(schedule)
    latitude = (bb[0] + bb[2]) / 2.0
    longitude = (bb[1] + bb[3]) / 2.0
    return utm_projector_for_lon(longitude, latitude)


def edgeKey(u, v, i):
    """Return source, target pair in sorted order."""
    if u > v:
        return v, u, i
    else:
        return u, v, i


def firstNode(A):
    u, (a, b, i) = A
    return u == a


def otherNode(A):
    u, (a, b, i) = A
    if firstNode(A):
        return b, (a, b, i)
    else:
        return a, (a, b, i)


def fullEdge(A):
    if firstNode(A):
        return A, otherNode(A)
    else:
        return otherNode(A), A


def getDirection(line, fromStart=True):
    """Unit vector in direction of line at start or end."""
    coords = line.coords
    n = len(coords)
    if fromStart:
        c0 = coords[0]
        x0, y0 = float(c0[0]), float(c0[1])
        for i in range(1, n):
            ci = coords[i]
            dx = float(ci[0]) - x0
            dy = float(ci[1]) - y0
            norm = math.hypot(dx, dy)
            if norm > 1e-12:
                return np.array([x0, y0], dtype=float), np.array([dx / norm, dy / norm], dtype=float)
    else:
        c0 = coords[n - 1]
        x0, y0 = float(c0[0]), float(c0[1])
        for i in range(n - 2, -1, -1):
            ci = coords[i]
            dx = float(ci[0]) - x0
            dy = float(ci[1]) - y0
            norm = math.hypot(dx, dy)
            if norm > 1e-12:
                return np.array([x0, y0], dtype=float), np.array([dx / norm, dy / norm], dtype=float)
    return np.array([x0, y0], dtype=float), np.array([1.0, 0.0], dtype=float)

    # if distance == line.length:
    #     n1 = 1. - 1e-6
    #     n2 = 1.
    # else:
    #     n1 = distance / line.length
    #     n2 = n1 + 1e-6
    # p1 = line.interpolate(n1, normalized=True)
    # p2 = line.interpolate(n2, normalized=True)
    # v = np.array([p2.x - p1.x, p2.y - p1.y])
    # return v / np.linalg.norm(v)


def intersection(pA, dA, pB, dB):
    t = (dB[1]*(pB[0]-pA[0])-dB[0]*(pB[1]-pA[1]))/(dA[0]*dB[1]-dB[0]*dA[1])
    return np.array([pA[0]+dA[0]*t, pA[1]+dA[1]*t])


def cubic_bezier_points(p0, p1, p2, p3, steps=10):
    """Sample a cubic Bézier curve from *p0* to *p3* with control points *p1*, *p2*."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p3 = np.asarray(p3, dtype=float)
    ts = np.linspace(0.0, 1.0, steps + 1)[:, None]
    omt = 1.0 - ts
    pts = (
        (omt ** 3) * p0
        + 3.0 * (omt ** 2) * ts * p1
        + 3.0 * omt * (ts ** 2) * p2
        + (ts ** 3) * p3
    )
    return list(pts)


def tangent_at_dist(geom, dist):
    """Return unit tangent vector of *geom* at arc-length *dist*."""
    geom_len = geom.length
    eps = min(TANGENT_PROBE_M, geom_len * TANGENT_PROBE_MAX_SHARE)
    d0 = max(0.0, dist - eps)
    d1 = min(geom_len, dist + eps)
    if d1 - d0 < TANGENT_MIN_SPAN_M:
        return np.array([1.0, 0.0])
    p0 = geom.interpolate(d0)
    p1 = geom.interpolate(d1)
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    n = math.hypot(dx, dy)
    return np.array([dx / n, dy / n], dtype=float) if n > TANGENT_MIN_CHORD_M else np.array([1.0, 0.0])


def tangents_at_dists(geom, dists):
    """Return an ``(n, 2)`` array of :func:`tangent_at_dist` results for *geom* at each of *dists*."""
    dists = np.asarray(dists, dtype=float)
    geom_len = geom.length
    eps = min(TANGENT_PROBE_M, geom_len * TANGENT_PROBE_MAX_SHARE)
    d0 = np.maximum(0.0, dists - eps)
    d1 = np.minimum(geom_len, dists + eps)
    p0 = shapely.get_coordinates(shapely.line_interpolate_point(geom, d0))
    p1 = shapely.get_coordinates(shapely.line_interpolate_point(geom, d1))
    chords = p1 - p0
    norms = np.hypot(chords[:, 0], chords[:, 1])
    valid = (d1 - d0 >= TANGENT_MIN_SPAN_M) & (norms > TANGENT_MIN_CHORD_M)
    tangents = np.tile((1.0, 0.0), (len(dists), 1))
    tangents[valid] = chords[valid] / norms[valid, None]
    return tangents
