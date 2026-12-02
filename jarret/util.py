import numpy as np
from shapely.geometry import LineString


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
