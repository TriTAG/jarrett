"""PROTOTYPE: test drawn station markers against the six rules, from the drawing alone."""
import itertools, math
from collections import defaultdict
import numpy as np, shapely
from shapely.geometry import LineString, Point

D = math.degrees


def _turns(g, slot, upto):
    """Net left and right turning over the first *upto* metres of a line."""
    pts = [np.array(g.interpolate(x).coords[0]) for x in np.arange(0, min(upto, g.length) + 1e-9, 0.25 * slot)]
    a = [math.atan2(*(q - p)[::-1]) for p, q in zip(pts, pts[1:])]
    d = [D((y - x + math.pi) % (2 * math.pi) - math.pi) for x, y in zip(a, a[1:])]
    return sum(x for x in d if x > 0), -sum(x for x in d if x < 0)


def entries(items, poly, slot):
    """[(route, width, point, outward direction, outward line)] where lines meet the marker."""
    by = defaultdict(list)
    zone = poly.buffer(7 * slot)
    for r, w, g in items:
        if g.intersects(zone):
            by[r].append((w, g))
    out = []
    for r, L in by.items():
        u = shapely.line_merge(shapely.union_all([shapely.set_precision(g, 0.01) for _, g in L]))
        w = max(w for w, _ in L)
        v = u.difference(poly).intersection(zone)
        for g in getattr(v, "geoms", [v]):
            if g.geom_type != "LineString" or g.length < 0.8 * slot:
                continue
            for e in (0, -1):
                p = np.array(g.coords[e])
                if poly.exterior.distance(Point(p)) < 0.03 * slot:
                    h = g if e == 0 else g.reverse(); q = np.array(h.interpolate(0.6 * slot).coords[0]) - p
                    if not any(o[0] == r and math.dist(o[2], p) < 0.3 * slot for o in out):
                        w = max([w_ for w_, z in L if z.distance(Point(h.interpolate(0.5 * slot))) < 0.02 * slot] or [w])
                        out.append((r, w, p, q / max(np.hypot(*q), 1e-9), h))
    return out


def check(items, poly, kind, slot, px, spacing):
    """{rule: [faults]}"""
    E = entries(items, poly, slot); F = defaultdict(list)
    need = lambda a, b: ((a[1] + b[1]) / 2 + spacing) * px
    mr = np.array(poly.minimum_rotated_rectangle.exterior.coords); s1, s2 = mr[1] - mr[0], mr[2] - mr[1]
    long_, short = (s1, s2) if np.hypot(*s1) >= np.hypot(*s2) else (s2, s1)
    pill = np.hypot(*long_) > 1.1 * np.hypot(*short); c = np.array(poly.centroid.coords[0])
    if pill:
        p = long_ / np.hypot(*long_); a = np.array([-p[1], p[0]]); half = (np.hypot(*long_) - np.hypot(*short)) / 2; hw = np.hypot(*short) / 2
        side = {1: [], -1: []}
        tips = defaultdict(set)  # a route through both rounded ends: the pill follows it, and the others keep their course
        for e in E:
            x = (e[2] - c) @ p
            if abs(x) > half + 0.3 * hw and abs(e[3] @ p) > 0.7:
                tips[e[0]].add(x > 0)
        along = any(len(v) == 2 for v in tips.values()); lim = 45 if along else 12
        for e in E:
            x = (e[2] - c) @ p; off = D(math.acos(min(1, abs(e[3] @ a))))
            if abs(x) > half + 0.6 * hw and off > 45:  # meets the rounded end, along the pill
                if off < 75:
                    F["square"].append(f"{e[0]} meets the end {90-off:.0f}° off")
                continue
            if off > lim:
                F["square"].append(f"{e[0]} {off:.0f}° off")
            side[1 if (e[2] - c) @ a > 0 else -1].append((x, e))
        for L in side.values():
            L.sort(key=lambda z: z[0])
            for (x, e), (y, f) in zip(L, L[1:]):
                q = (y - x) * (abs(e[3] @ a) if along else 1) / need(e, f)
                if q < 0.85 or (q > 1.25 and q < 1.95):
                    F["spacing"].append(f"{e[0]}/{f[0]} {q:.2f}")
    else:
        H = [e[3] for e in E]
        if len(E) >= 3 and any(all(min(D(math.acos(min(1, abs(h @ k)))), 90) <= 25 for k in H) for h in H):
            F["shape"].append("a pill would do")
        ways = []
        for h in H:
            if all(D(math.acos(max(-1, min(1, h @ k)))) >= 30 for k in ways):
                ways.append(h)
        if len(E) >= 4 and len(ways) <= 2 and not F["shape"]:
            F["shape"].append("a pill would do")
        if not F["shape"]:
            del F["shape"]
    for e in E:  # an S just outside the marker
        l, r = _turns(e[4], slot, 4 * slot)
        if min(l, r) > 14:
            F["s-curve"].append(f"{e[0]} {l:.0f}/{r:.0f}")
    for e, f in itertools.combinations(E, 2):
        if e[0] == f[0]:
            continue
        g, h = (shapely.ops.substring(z[4], 0, 5 * slot) for z in (e, f)); d = g.distance(h) / need(e, f)
        if g.crosses(h):
            F["crossing"].append(f"{e[0]}/{f[0]}")
        elif d < 0.8 and math.dist(e[2], f[2]) < 2.2 * need(e, f) and e[3] @ f[3] > math.cos(math.radians(25)):
            F["nesting"].append(f"{e[0]}/{f[0]} {d:.2f}")
    return F, E
