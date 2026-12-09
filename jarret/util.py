import numpy as np
import pyproj
from shapely.geometry import LineString

from .gtfs import get_stop_bounding_box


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
    coords = list(line.coords)
    if not fromStart:
        coords = list(reversed(coords))
    p0 = np.array(coords[0], dtype=float)
    for pt in coords[1:]:
        diff = np.array(pt, dtype=float) - p0
        norm = np.linalg.norm(diff)
        if norm > 1e-12:
            return p0, np.squeeze(diff / norm)
    return p0, np.array([1.0, 0.0])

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
