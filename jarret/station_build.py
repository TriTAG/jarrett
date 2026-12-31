"""PROTOTYPE: build each station from six hard rules instead of pricing compromises.

1 parallel routes: a pill square across them            2 many-by-many crossings or several oblique approaches: a circle
3 lines meet a pill's side squarely, at map spacing     4 parallel lines curve as one nested bundle
5 the two sides line up, any S-curve is under the marker 6 one route crossing the rest: the pill runs along it

Everything a station's routes do inside a ring around it is discarded and drawn again: the lines cross the ring in
bundles, and each bundle is one centreline with its lanes offset from it, so lanes cannot pinch or lose their nesting.
"""
from __future__ import annotations

import itertools
import math
import os
from collections import defaultdict
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import LineString, Point

D = math.degrees
GRID = (-3, -1.5, -0.5, 0, 0.5, 1.5, 3)
unit = lambda v: np.asarray(v, float) / max(float(np.hypot(*v)), 1e-12)
rot = lambda v: np.array([-v[1], v[0]])


def ang(u, v):
    return abs(D(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])))


class Arm:
    __slots__ = ("r", "e", "v", "w", "tpl", "b", "off", "side", "t")

    def __init__(s, r, e, v, w, tpl):
        s.r, s.e, s.v, s.w, s.tpl = r, np.array(e), v, w, tpl
        s.b = s.off = s.side = s.t = None


def cut(items, c, R, marker, routes, slot, pairs):
    """Arms of the routes at the ring, and the pieces to keep."""
    disc = Point(c).buffer(R, quad_segs=64); ring = disc.exterior
    arms, keep = [], []
    groups = []
    for r in sorted(routes):  # routes that share a vehicle are one line that changes its number
        g = {r} | set(pairs.get(r, ()))
        for h in [h for h in groups if h & g]:
            groups.remove(h); g |= h
        groups.append(g)
    for grp in groups:
        pcs = []
        for i in items:
            if i.route not in grp or not i.geometry.intersects(disc):
                continue
            g = i.geometry.intersection(disc)
            pcs += [(i, x) for x in getattr(g, "geoms", [g]) if x.geom_type == "LineString" and x.length > 1e-6]
        n = len(pcs); root = list(range(n))

        def find(x):
            while root[x] != x:
                x = root[x]
            return x

        for a in range(n):
            for b in range(a):
                if pcs[a][0].route != pcs[b][0].route:
                    if min(math.dist(x, y) for x in (pcs[a][1].coords[0], pcs[a][1].coords[-1]) for y in (pcs[b][1].coords[0], pcs[b][1].coords[-1])) <= 0.3 * slot:
                        root[find(a)] = find(b)
                elif pcs[a][1].distance(pcs[b][1]) <= 0.5 * slot and any(
                    pcs[p][1].distance(Point(pcs[q][1].coords[e])) <= 0.5 * slot for p, q in ((a, b), (b, a)) for e in (0, -1)):
                    root[find(a)] = find(b)
        dist = defaultdict(lambda: 1e9)
        for k in range(n):
            dist[find(k)] = min(dist[find(k)], pcs[k][1].distance(marker))
        if not dist:
            continue
        near = {}
        for k, d in dist.items():
            for r in {pcs[q][0].route for q in range(n) if find(q) == k}:
                near[r] = min(near.get(r, 1e9), d)
        hit = {k for k, d in dist.items() if d <= 0.3 * slot or any(d <= near[pcs[q][0].route] + 0.3 * slot and pcs[q][0].route in routes for q in range(n) if find(q) == k)}
        for k, (i, g) in enumerate(pcs):
            r = i.route
            if find(k) not in hit:
                keep.append((i, g)); continue
            for e in (0, -1):
                p = Point(g.coords[e])
                if ring.distance(p) < 0.02 * slot:
                    q = g.interpolate(min(0.4 * slot, g.length) if e == 0 else max(0, g.length - 0.4 * slot))
                    if math.dist(q.coords[0], p.coords[0]) < 1e-6:
                        continue
                    if any(a.r == r and math.dist(a.e, p.coords[0]) < 0.4 * slot for a in arms):
                        continue
                    arms.append(Arm(r, p.coords[0], unit((p.x - q.x, p.y - q.y)), i.stroke_width, i))
    return disc, arms, keep


def bundle(arms, c, need):
    arms.sort(key=lambda a: math.atan2(*(a.e - c)[::-1]))
    n = len(arms); link = []
    for k in range(n):
        a, b = arms[k], arms[(k + 1) % n]
        d = abs(float((b.e - a.e) @ rot(unit(a.v + b.v)))) if ang(a.v, b.v) < 25 else 1e9
        link.append(n > 1 and d <= 1.35 * need(a, b) and math.dist(a.e, b.e) < 4 * need(a, b))
    if n > 1 and all(link):
        link[-1] = False
    start = next((k for k in range(n) if not link[k - 1]), 0)
    out = []
    for q in range(n):
        k = (start + q) % n
        if q and link[k - 1]:
            out[-1].append(arms[k])
        else:
            out.append([arms[k]])
    for b in out:
        for a in b:
            a.b = b
    return out


def head(b):
    return unit(sum(a.v for a in b))


def mid(b):
    return (b[0].e + b[-1].e) / 2


def crossings(arms):
    """Pairs of through routes whose ends alternate around the ring."""
    pos = defaultdict(list)
    for k, a in enumerate(arms):
        pos[a.r].append(k)
    thr = {r: p for r, p in pos.items() if len(p) == 2}
    X = set()
    for r, s in itertools.combinations(sorted(thr), 2):
        (a, b), (x, y) = thr[r], thr[s]
        if (a < x < b) != (a < y < b):
            X.add((r, s))
    return thr, X


SQUARE_OFF = 40.0  # a line may turn this far to meet a pill squarely
STRAYS = 0.26  # share of the lines that may need more than that


def classify(bs, arms):
    """[(kind, axis, crossing route)] allowed by the rules. Axis is the way lines run through a pill."""
    seen = set(); full = arms
    for b in bs:  # a route drawn twice in one bundle counts once
        rs = set()
        for q in b:
            if q.r in rs:
                seen.add(id(q))
            rs.add(q.r)
    arms = [q for q in arms if id(q) not in seen]
    thr, X = crossings(arms); H = [(head(b), len(b)) for b in bs]; n_ = len(arms)
    bend = lambda a, h: min(ang(a, h), 180 - ang(a, h))
    lost = lambda a, x: sum(bend(a, q.v) > SQUARE_OFF for q in arms if q.r != x)
    vote = lambda a, x: sum(min(bend(a, q.v), 45) for q in arms if q.r != x)
    cand = [h for h, _ in H] + [unit(h - k) for h, _ in H for k, _ in H if ang(h, k) > 120]

    def axes(x):
        n = max(1, sum(q.r != x for q in arms))
        ok = [a for a in cand if lost(a, x) <= max(STRAYS * n, 1 if n > 2 else 0)]
        if not ok:
            return []
        m = min(vote(a, x) for a in ok)
        ok = sorted((a for a in ok if vote(a, x) <= m + 6 * n), key=lambda a: vote(a, x)); out = []
        for a in ok:
            if all(bend(a, b) > 4 for b in out):
                out.append(a)
        return out[:3]
    # rule 6: one route on its own runs across the others, which cross it on both sides
    count = defaultdict(set)
    for r, s in X:
        if bend(unit(thr_axis(arms, r)), unit(thr_axis(arms, s))) > 30:
            count[r].add(s); count[s].add(r)
    if os.environ.get('DBG'):
        print('   count', {k: sorted(v) for k, v in count.items()}, [(q.r, round(D(math.atan2(*q.v[::-1])))) for q in arms])
    for r in sorted(count, key=lambda r: (-len(count[r]), r)):
        a, b = [q for q in arms if q.r == r]
        if len(count[r]) < 2 or any(count[o] - {r} for o in count if o != r) or min(len(a.b), len(b.b)) > 1:
            continue
        ax = [z for z in (unit(a.e - b.e), unit(a.v - b.v), a.v, unit(-b.v)) if bend(z, a.v) <= 35 and bend(z, b.v) <= 35]
        if ax:
            return [("pill6", rot(z), r) for z in ax]
    # rule 2: several routes across several others
    if sum(len(v) >= 2 for v in count.values()) >= 2 and len(count) >= 4:
        return [("circle", None, None)]
    if _ways([h for h, _ in H]) >= 5:
        return [("circle", None, None)]
    ax = axes(None)
    if not ax and not count and _ways([h for h, _ in H]) == 2:  # parallel routes that turn a corner here
        far = max(((h, k) for h, _ in H for k, _ in H), key=lambda z: ang(*z))
        ax = [unit(far[0] - far[1])]
    return [("pill", a, None) for a in ax] or [("circle", None, None)]


def thr_axis(arms, r):
    a, b = [q for q in arms if q.r == r]
    return a.e - b.e


def fillet(pts, r):
    """Polyline with every corner rounded to radius r, or None when it does not fit."""
    pts = [np.asarray(p, float) for p in pts]; out = [pts[0]]; used = 0.0
    for k in range(1, len(pts) - 1):
        u, v = pts[k] - pts[k - 1], pts[k + 1] - pts[k]; lu, lv = np.hypot(*u), np.hypot(*v)
        if lu < 1e-9 or lv < 1e-9:
            return None
        u, v = u / lu, v / lv; th = math.radians(ang(u, v))
        if th < 0.01:
            continue
        if th > 2.8:
            return None
        t = r * math.tan(th / 2)
        if t > lu - used + 1e-6 or t > lv + 1e-6:
            return None
        s = 1 if u[0] * v[1] - u[1] * v[0] > 0 else -1; o = pts[k] - u * t + rot(u) * s * r; a0 = pts[k] - u * t - o
        for q in np.linspace(0, th * s, max(3, int(th / 0.06))):
            out.append(o + np.array([a0[0] * math.cos(q) - a0[1] * math.sin(q), a0[0] * math.sin(q) + a0[1] * math.cos(q)]))
        used = t
    out.append(pts[-1])
    if len(pts) > 2 and used > np.hypot(*(pts[-1] - pts[-2])) + 1e-6:
        return None
    return out


def join(P, n, E, v, r, slot, stub):
    for k in (1.0, 0.6, 0.35):
        z = _join(P, n, E, v, r * k, slot, stub * k)
        if z[1]:
            return z[0] + 40 * (1 - k), z[1]
    return z


def _join(P, n, E, v, r, slot, stub):
    """Centreline from port P (leaving along n) to ring point E (leaving along v): one bend if possible, else two."""
    det = -n[0] * v[1] + n[1] * v[0]; w = E - P
    if ang(n, v) < 3 and abs(w @ rot(n)) < 0.06 * slot:
        return 0.0, [P, E]
    if abs(det) > 0.05:
        s = (-w[0] * v[1] + w[1] * v[0]) / det; q = P + s * n; back = (E - q) @ v; t = r * math.tan(math.radians(ang(n, v)) / 2)
        if s >= t + stub and back >= t:
            f = fillet([P, q, E], r)
            if f:
                return ang(n, v), f
    best = (1e9, None); L = np.hypot(*w)
    for s in np.linspace(stub, max(stub, 0.7 * L), 6):
        for b in np.linspace(0, 0.7 * L, 6):
            A, B = P + s * n, E - b * v; m = B - A
            if np.hypot(*m) < 1e-6 or (b < 1e-6 and ang(m, v) > 4):
                continue
            c = ang(n, m) + ang(m, v)
            if c >= best[0] - 20:
                continue
            f = fillet([P, A, B, E], r)
            if f and s - r * math.tan(math.radians(ang(n, m)) / 2) >= stub - 1e-6:
                best = (c + 20, f)
    return best


class Plan:
    pass


def pill_plan(bs, arms, c, axis, x, need, slot, pad, pairs, caps=()):
    a = unit(axis); p = rot(a); Pn = Plan(); Pn.kind = "pill"; Pn.a, Pn.p = a, p
    out_ = {id(q) for q in arms if q.r == x} | {id(q) for q in caps}; use = [q for q in arms if id(q) not in out_]
    if not use:
        return None
    opp = defaultdict(list)
    for q in use:
        opp[q.r].append(q)
        for r in pairs.get(q.r, ()):
            opp[q.r] += [o for o in use if o.r == r]
    for q in use:
        z = (q.e - c) @ a / max(np.hypot(*(q.e - c)), 1e-9) * 0.5 + (q.v @ a) * 0.5
        q.side = (1 if z > 0 else -1); q.t = abs(z)
    # an arm that comes in along the pill goes to the side its other half does not use
    for b in bs:
        ks = [q for q in b if id(q) not in out_]
        if ks and np.mean([q.t for q in ks]) < 0.35:
            vote = sum(-o.side for q in ks for o in opp[q.r] if o.b is not b and o.t > 0.35)
            if vote:
                for q in ks:
                    q.side = 1 if vote > 0 else -1
            else:
                s = 1 if sum(q.side * q.t for q in ks) > 0 else -1
                for q in ks:
                    q.side = s
    sides = {}
    for s in (1, -1):
        L = [q for q in use if q.side == s]
        L.sort(key=lambda q: math.atan2((q.e - c) @ p, ((q.e - c) @ a) * s))
        t = 0.0
        for k, q in enumerate(L):
            t = 0.0 if k == 0 else t + need(L[k - 1], q); q.t = t
        sides[s] = L
    pos = {(q.r, s): q.t for s in sides for q in sides[s]}
    nat = {s: np.median([(q.e - c) @ p - q.t for q in L if ang(q.v, s * a) < 20] or [np.mean([(q.e - c) @ p - q.t for q in L])]) if L else None for s, L in sides.items()}
    d = [pos[r, 1] - pos[r, -1] for r in {q.r for q in use} if (r, 1) in pos and (r, -1) in pos]
    d += [pos[r, 1] - pos[o, -1] for r in pairs for o in pairs[r] if (r, 1) in pos and (o, -1) in pos]
    big = max(sides, key=lambda s: len([q for q in sides[s] if ang(q.v, s * a) < 20]) + 0.01 * len(sides[s]))
    if sides[1] and sides[-1]:
        shift = float(np.median(d)) if d else (sides[1][-1].t - sides[-1][-1].t) / 2
        for q in sides[-1]:
            q.t += shift
        if big == -1:
            nat[1] = nat[-1] - shift
        for q in use:
            q.t += nat[1]
    else:
        for q in use:
            q.t += nat[big]
    Pn.sides = sides; Pn.lo, Pn.hi = min(q.t for q in use), max(q.t for q in use)
    Pn.x = x; Pn.caps = [q for q in arms if id(q) in out_]
    return Pn


def port_groups(P, s):
    """Runs of neighbouring lanes that also travel together at the ring."""
    out = []
    for q in P.sides[s]:
        if out and out[-1][-1].b is q.b:
            out[-1].append(q)
        else:
            out.append([q])
    return out


def draw_pill(P, c, hw, slot, need):
    """Lines for a pill centred at c. Returns (bend, {arm: line}, marker, notes) or None."""
    a, p = P.a, P.p; res = {}; tot = 0.0; stub = 0.5 * slot
    lo, hi = P.lo, P.hi
    if P.x is not None:
        lo, hi = min(lo, 0), max(hi, 0)
    spine = LineString([c + p * lo, c + p * hi]) if hi - lo > 1e-6 else Point(c + p * lo)
    mk = spine.buffer(hw, quad_segs=32)
    todo = [(g, s * a) for s in (1, -1) for g in port_groups(P, s)]
    for g, n in todo:
        s = 1 if n @ a > 0 else -1; m = (g[0].t + g[-1].t) / 2; half = (g[-1].t - g[0].t) / 2
        E = (g[0].e + g[-1].e) / 2; v = unit(sum(q.v for q in g)); port = c + p * m + n * hw * 0.98
        cost, line = join(port, n, E, v, half + 1.0 * slot, slot, stub)
        if line is None:
            return None
        tot += cost * len(g) ** 0.5
        cl = LineString([c + p * m] + list(line))
        for q in g:
            o = (q.t - m) * (1 if (rot(n) @ p) > 0 else -1)
            l = cl.offset_curve(o, quad_segs=16) if abs(o) > 1e-6 else cl
            if l.geom_type != "LineString" or l.is_empty:
                return None
            if math.dist(l.coords[0], c + p * q.t) > math.dist(l.coords[-1], c + p * q.t):
                l = l.reverse()
            gap = math.dist(l.coords[-1], q.e); tot += 25 * max(0, gap / slot - 0.05)
            res[q] = LineString(list(l.coords)[:-1] + [tuple(q.e)]) if gap < 0.6 * slot else LineString(list(l.coords) + [tuple(q.e)])
    return tot, res, mk, spine


def finish_x(P, c, hw, slot, xarms, res, spine):
    a, p = P.a, P.p; tot = 0.0
    lo, hi = (min(P.lo, 0), max(P.hi, 0)) if P.x is not None else (P.lo, P.hi)
    for q in xarms:
        s = 1 if (q.e - c) @ p > 0 else -1; end = c + p * (hi if s > 0 else lo)
        cost, line = join(end + s * p * hw * 0.98, s * p, q.e, q.v, 1.0 * slot, slot, 0.0)
        if line is None:
            return None
        tot += cost; res[q] = LineString([tuple(c if P.x is not None else end)] + [tuple(z) for z in line])
    return tot


def draw_circle(bs, c, R, slot, need):
    """Every bundle runs straight on into the circle; bends only when it would miss."""
    res = {}; tot = 0.0; mk = Point(c).buffer(R, quad_segs=48)
    for b in bs:
        v = head(b); half = float(abs((b[-1].e - b[0].e) @ rot(v))) / 2 + max(q.w for q in b) * 0.5 * slot / need.unit; E = mid(b)
        lat = float((E - c) @ rot(v)); room = max(0.0, R * 0.95 - half)
        if abs(lat) <= room:
            along = (E - c) @ v
            for q in b:
                o = float((q.e - c) @ rot(v))
                res[q] = LineString([c + rot(v) * o * 0.999, q.e])
            if along < 0:
                return None
        else:
            tgt = c + rot(v) * math.copysign(room, lat)
            cost, line = join(tgt + v * math.sqrt(max(R * R - room * room, 0)) * 0.9, v, E, v, half + 1.0 * slot, slot, 0.2 * slot)
            if line is None:
                return None
            tot += cost; cl = LineString([tgt] + list(line))
            for q in b:
                o = float((q.e - E) @ rot(v)); l = cl.offset_curve(o, quad_segs=16) if abs(o) > 1e-6 else cl
                if l.geom_type != "LineString" or l.is_empty:
                    return None
                res[q] = LineString(list(l.coords)[:-1] + [tuple(q.e)]) if math.dist(l.coords[-1], q.e) < math.dist(l.coords[0], q.e) else LineString([tuple(q.e)] + list(l.coords)[1:]).reverse()
    return tot, res, mk, Point(c)


def clashes(res, mk, need):
    """Lane pairs that cross or crowd each other where they can be seen."""
    L = [(q, l.difference(mk)) for q, l in res.items()]; n = 0.0
    for (q, g), (o, h) in itertools.combinations(L, 2):
        if g.is_empty or h.is_empty or q.r == o.r:
            continue
        d = g.distance(h) / need(q, o)
        if d < 0.02:
            n += 3
        elif d < 0.85:
            n += 1 + (0.85 - d)
    return n


def _ways(vs):
    out = []
    for v in vs:
        if all(ang(v, k) >= 30 for k in out):
            out.append(v)
    return len(out)


REF = 9.0  # the shape is read from the lines this many slots out, so that it does not depend on the drawing


def build(st, seed, routes, items, slot, spacing, px, hw, gap_cap, cmax, pairs, limit):
    c0 = np.array(seed.centroid.coords[0]); stop = np.array([st.x, st.y])

    class N:
        unit = slot / px

        def __call__(s, a, b):
            return ((a.w + b.w) / 2 + spacing) * px
    need = N(); best = None; plans = []; ref = min(REF * slot, max(gap_cap, 5 * slot))
    for R in sorted({5.0, 6.5, 8.0, 10.0, 12.5, 15.0} | {ref / slot}):
        R *= slot
        if R > gap_cap and R > 5 * slot:
            break
        disc, arms, keep = cut(items, c0, R, seed, routes, slot, pairs)
        if not arms:
            continue
        bs = bundle(arms, c0, need)
        rough = sum(ang(q.v, head(b)) for b in bs for q in b) / 10 + 3 * sum(len(b) - len({q.r for q in b}) for b in bs)
        extra = sum(max(0, sum(q.r == r for q in arms) - 2) for r in {q.r for q in arms}); rough += 4 * extra
        plans.append((R, disc, arms, keep, bs, rough, classify(bs, arms), extra))
    if not plans:
        return None
    at = min(plans, key=lambda q: abs(q[0] - ref) / slot + 3 * q[7])[6]
    want = (at[0][0], at[0][2])
    first = None
    for strict in (True, False):
        for R, disc, arms, keep, bs, rough, kinds, _ in plans:
            for kind, axis, x in kinds if strict and want[0] != "circle" else [("circle", None, None)]:
                if strict and (kind, x) != want:
                    continue
                opts = []
                G = [c0 + np.array([i, j]) * slot for i in GRID for j in GRID]
                G = [g for g in G if math.dist(g, stop) <= limit] or [c0]
                if kind == "circle":
                    span = lambda b: abs((b[-1].e - b[0].e) @ rot(head(b))) / 2 + max(q.w for q in b) * px / 2
                    reach = lambda g: max(abs((mid(b) - g) @ rot(head(b))) + span(b) for b in bs) / 0.95
                    fits = sorted((1.6 * reach(g) / slot + 0.35 * math.dist(g, c0) / slot, k) for k, g in enumerate(G))[:14]
                    top = min(cmax * slot, R - 1.0 * slot)
                    for g, full in ((G[k], reach(G[k])) for _, k in fits):
                        for rad in sorted({min(top, max(1.6 * slot, full * f)) for f in (0.75, 1.0, 1.12, 1.25, 1.4, 1.5)}):
                            z = draw_circle(bs, g, rad, slot, need)
                            if z:
                                opts.append((z[0] / 12 + 1.6 * rad / slot + 0.35 * math.dist(g, c0) / slot, g, z, rad, None))
                else:
                    p = rot(unit(axis)); caps = [()]
                    if x is None:  # a lone line that runs along the pill may meet its end
                        lone = [b[0] for b in bs if len(b) == 1 and sum(q.r == b[0].r or q.r in pairs.get(b[0].r, ()) for q in arms) == 1 and min(ang(b[0].v, axis), 180 - ang(b[0].v, axis)) >= 55 and abs((b[0].e - c0) @ p) > 0.6 * R]
                        up = [q for q in lone if (q.e - c0) @ p > 0]; dn = [q for q in lone if (q.e - c0) @ p < 0]
                        caps = [tuple(q for q in z if q) for z in itertools.product([None] + up, [None] + dn)]
                    for cp in caps:
                        P = pill_plan(bs, arms, c0, axis, x, need, slot, hw, pairs, cp)
                        if P is None:
                            continue
                        for g in G:
                            dt = (g - c0) @ P.p
                            if x is None and abs(dt) > 1.6 * slot:
                                continue
                            z = draw_pill(P, g, hw, slot, need)
                            if not z:
                                continue
                            t = finish_x(P, g, hw, slot, P.caps, z[1], z[3]) if P.caps else 0.0
                            if t is None:
                                continue
                            opts.append(((z[0] + 2 * t) / 12 + 0.35 * math.dist(g, c0) / slot, g, z, hw, P))
                opts.sort(key=lambda o: o[0])
                for o in opts[:40]:
                    cost = o[0] + 6 * clashes(o[2][1], o[2][2], need) + rough + 0.45 * R / slot
                    if best is None or cost < best[0]:
                        best = (cost, kind, o[1], o[2], arms, keep, disc, R, x, o[3], o[4])
        if best and strict and best[1] == "pill" and len({q.r for q in best[4]}) > 2 and _ways([q.v for q in best[4]]) > 2 and best[3][0] > 33.5 * len({(q.r, id(q.b)) for q in best[4]}):
            print('   turns', st.name[:20], round(best[3][0]), round(best[3][0] / len({(q.r, id(q.b)) for q in best[4]}), 1)); first, best = best, None  # square approaches would need too many turns: see if a circle does without
            continue
        if best:
            break
    if first and (best is None or best[3][0] > 0.4 * first[3][0]):
        best = first
    return best


def rebuild(catalog, seeds, items, slot, spacing, px, partner):
    """seeds: list of (station, polygon, routes, half width). Returns {station name: (polygon, kind, routes, a, b, rad)}."""
    out = {}; log = []
    if os.environ.get('DBG'):
        for st, poly, routes, hw, more in seeds:
            if os.environ['DBGS'] in st.name: print('   start', sorted(routes), [(i.route, getattr(i, 'interline', None), round(i.geometry.length / slot, 1), round(i.geometry.distance(poly) / slot, 2)) for i in items if i.route in os.environ['DBG'].split(',') and i.geometry.distance(poly) < 9 * slot])
    cen = {s[0].name: np.array(s[1].centroid.coords[0]) for s in seeds}
    import time
    for st, poly, routes, hw, more in seeds:
        t0 = time.time()
        others = [math.dist(cen[st.name], c) for n, c in cen.items() if n != st.name]
        cap = 0.5 * min(others, default=1e9)
        near = min((i.geometry.distance(Point(st.x, st.y)) for i in items if i.route in set(st.station_routes)), default=0)
        limit = max(150.0, near + 2.5 * slot, math.dist(cen[st.name], (st.x, st.y)) + 0.5 * slot)
        def make(rs):
            pr = {r: set(partner[r]) for r in rs if partner.get(r)}
            return build(st, poly, rs, items, slot, spacing, px, hw, cap, float(os.environ.get("CIRCMAX", "5.6")), pr, limit)
        b = make(routes)
        if more - routes:  # a line just out of reach joins only where it can do so cleanly
            z = make(more)
            if z and (b is None or z[0] <= b[0] + 8 * len(more - routes)):
                b, routes = z, more
        pr = {r: set(partner[r]) for r in routes if partner.get(r)}
        if b is None:
            log.append((st.name[:20], "kept")); continue
        cost, kind, c, (bend, res, mk, spine), arms, keep, disc, R, x, rad, P = b
        rts = {q.r for q in res} | {o for q in res for o in pr.get(q.r, ())}
        if os.environ.get('DBG'): print('   dbg', st.name[:20], R / slot, [(q.r, round(q.side or 0), round(math.dist(q.e, c) / slot, 1)) for q in res if q.r in os.environ['DBG'].split(',')], [(i.route, round(g.length / slot, 1)) for i, g in keep if i.route in os.environ['DBG'].split(',')], [round(i.geometry.length/slot,1) for i in items if i.route in os.environ['DBG'].split(',') and i.geometry.distance(Point(c)) < 15 * slot])
        if kind != "circle" and spine.length < 0.3 * slot:
            c = np.array(spine.centroid.coords[0]); mk = Point(c).buffer(hw * 1.15, quad_segs=48); spine = Point(c); kind = "dot"
        # clear the ring of these routes, put back what belongs elsewhere, then draw the new lines
        for k in range(len(items) - 1, -1, -1):
            i = items[k]
            if i.route in rts and i.geometry.intersects(disc):
                g = i.geometry.difference(disc)
                items[k:k + 1] = [replace(i, geometry=z) for z in getattr(g, "geoms", [g]) if z.geom_type == "LineString" and z.length > 1e-3]
        for i, g in keep:
            if i.route in rts:
                items.append(replace(i, geometry=g))
        by = defaultdict(list)
        for q, l in res.items():
            items.append(replace(q.tpl, geometry=l, **({"interline": None} if hasattr(q.tpl, "interline") else {}))); by[q.r].append((q, l))
        for r, L in by.items():  # joins between the two sides, all under the marker
            for (q, l), (o, m) in zip(L, L[1:]):
                a, b_ = l.coords[0], m.coords[0]
                if math.dist(a, b_) > 1e-6:
                    items.append(replace(q.tpl, geometry=LineString([a, b_]), **({"interline": None} if hasattr(q.tpl, "interline") else {})))
        out[st.name] = (mk, "circle" if kind in ("circle", "dot") else "pill", sorted(rts), spine, rad)
        print('  built', st.name[:20], kind, flush=True); log.append((st.name[:20], kind, str(x) if x else "", "ring %.0f" % (R / slot), "bend %.0f" % bend, "cost %.1f" % cost, "t %.1f" % (time.time() - t0)))
    return out, log
