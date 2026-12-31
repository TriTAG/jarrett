"""PROTOTYPE: the station rules as one measure, used both to choose a drawing and to judge the finished map.

Everything is measured from the lines as drawn, in line spacings, for every pair of lines around the marker.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point

D = math.degrees
NEAR = 6.0  # how far out from the marker the rules hold, in spacings
WEIGHT = dict(square=8, spacing=10, crowd=10, crossing=20, double=14, covers=16, missed=24, gap=18, stub=10, loop=10, squiggle=8, hook=8, shape=5, kind=45, size=4, overlap=20)


def unit(v):
    return np.asarray(v, float) / max(float(np.hypot(*v)), 1e-12)


def ang(u, v):
    return abs(D(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])))


def merged(gs):
    if not gs:
        return LineString()
    u = shapely.union_all([shapely.set_precision(g, 0.01) for g in gs])
    return shapely.line_merge(u) if u.geom_type != "LineString" else u


def parts(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "LineString" and p.length > 1e-6]


def sample(g, slot, upto, step=0.5):
    s = np.arange(0, min(upto * slot, g.length) + 1e-9, step * slot)
    return shapely.get_coordinates(shapely.line_interpolate_point(g, s))


class Entry:
    __slots__ = ("r", "w", "p", "v", "g", "x", "side", "pts")


def entries(L, W, M, slot):
    """Where each line meets the marker, and the line from there outward. Also loose ends beside it."""
    out, loose = [], []; ring = M.exterior; near = M.buffer(3 * slot)
    for r, g in L.items():
        if not g.intersects(near):
            continue
        ps = parts(g.difference(M)); mine = []
        ends = defaultdict(int)
        for p in ps:
            for e in (0, -1):
                ends[tuple(np.round(p.coords[e], 1))] += 1
        for p in ps:
            on = [ring.distance(Point(p.coords[e])) < 0.03 * slot for e in (0, -1)]
            if all(on) and p.length < 0.6 * slot:
                continue
            for k, e in enumerate((0, -1)):
                if on[k]:
                    h = p if e == 0 else p.reverse(); a = np.array(h.coords[0]); q = np.array(h.interpolate(min(0.6 * slot, h.length)).coords[0]) - a
                    z = Entry(); z.r, z.w, z.p, z.v, z.g = r, W(r, h.interpolate(min(0.8 * slot, h.length / 2)), slot), a, unit(q), h
                    if any(math.dist(z.p, o.p) < 0.3 * slot and ang(z.v, o.v) < 60 for o in mine):
                        continue
                    if h.length < 6 * slot and not on[1 - k] and ends[tuple(np.round(h.coords[-1], 1))] == 1 and Point(h.coords[-1]).distance(M) < 5 * slot:
                        loose.append((r, "stub", h.length / slot)); continue
                    mine.append(z)
        tip = min((M.distance(Point(p.coords[e])) for p in ps for e in (0, -1) if ends[tuple(np.round(p.coords[e], 1))] == 1 and M.exterior.distance(Point(p.coords[e])) > 0.03 * slot and not any(ring.distance(Point(p.coords[o])) < 0.03 * slot for o in (0, -1))), default=1e9) / slot
        if tip < 3:
            loose.append((r, "gap", tip))
        if any(all(ring.distance(Point(p.coords[e])) < 0.03 * slot for e in (0, -1)) and 0.6 * slot <= p.length < 45 * slot for p in ps):
            loose.append((r, "loop", 1))
        out += mine
    for z in out:
        z.pts = sample(z.g, slot, NEAR)
    return out, loose


def turning(g, slot, upto):
    p = sample(g, slot, upto, 0.35)
    if len(p) < 3:
        return 0.0, 0.0
    v = np.diff(p, axis=0); a = np.arctan2(v[:, 1], v[:, 0]); d = np.degrees((np.diff(a) + math.pi) % (2 * math.pi) - math.pi)
    return float(d[d > 0].sum()), float(-d[d < 0].sum())


LASTX = {}


def wants_pill(E, M, slot):
    """Circles are for several routes crossing several others, or lines from many directions."""
    c = np.array(M.centroid.coords[0]); S = sorted(E, key=lambda e: math.atan2(*(e.p - c)[::-1])); pos = defaultdict(list)
    for k, e in enumerate(S):
        pos[e.r].append(k)
    thr = {r: p for r, p in pos.items() if len(p) == 2}; X = defaultdict(set); global LASTX
    for r, q in itertools.combinations(sorted(thr), 2):
        (a, b), (x, y) = thr[r], thr[q]
        if (a < x < b) != (a < y < b) and min(ang(S[a].p - S[b].p, S[x].p - S[y].p), 180 - ang(S[a].p - S[b].p, S[x].p - S[y].p)) > 30:
            X[r].add(q); X[q].add(r)
    LASTX = X; ways = []
    for e in S:
        if all(ang(e.v, w) >= 35 for w in ways):
            ways.append(e.v)
    if not X:
        return "parallel" if len(ways) <= 3 or len(ways) == 4 and len(pos) < 4 else ""
    top = max(sorted(X), key=lambda r: len(X[r]))
    ends = [e for e in E if e.r == top]
    beside = [{f.r for f in E if f.r != top and ang(e.v, f.v) <= 20 and math.dist(e.p, f.p) <= 1.8 * slot} for e in ends]
    alone = not (beside[0] & beside[1]) and ang(ends[0].v, ends[1].v) >= 135
    if alone and len(X[top]) >= 2 and all(X[r] <= {top} for r in X if r != top):
        return "along " + top
    if any(len(X[r]) >= 2 and ang(*(S[k].v for k in thr[r])) < 135 for r in X):
        return ""  # a route that turns across several others would meet a pill twice on one side
    if len(ways) <= 3 and sum(len(v) >= 2 for v in X.values()) < 4:
        return "few crossings"
    return ""


def judge(L, W, M, kind, spine, slot, need, want, dist, base=None, others=(), at=None, stop=None, spare=(), kin={}):
    """(cost, [(rule, routes, how bad)]).

    L route -> line, W(route, line, slot) -> width, need(w, w) -> distance between two neighbours, want the routes that
    stop here, dist route -> how far its line runs from the station (spacings), base route -> line before any redrawing.
    """
    F = []; add = lambda k, who, much=1.0: F.append((k, who, round(float(much), 2)))
    E, loose = entries(L, W, M, slot); mine = {e.r for e in E}
    E0 = E
    for r in sorted(mine):  # a line whose corner just touches the marker is one line at the station
        two = [e for e in E if e.r == r]
        if len(two) == 2 and math.dist(two[0].p, two[1].p) < 1.8 * slot and 40 < ang(two[0].v, two[1].v) < 140 and L[r].intersection(M).length < 3 * slot:
            E = [e for e in E if e.r != r]
    for r, k, much in loose:
        if r in want and not (k == "gap" and any(L[q].distance(L[r]) < 0.2 * slot for q in set(kin.get(r, ())) & mine)):
            add(k, r, 1)
    # rule: only the station's own routes, all of them
    skin = M.buffer(0.35 * slot)
    for r, g in L.items():
        if r not in want and g.intersects(skin):
            add("covers", r)
    for r in want:
        if r not in mine and not set(kin.get(r, ())) & mine and dist.get(r, 99) < 90 and not (r in L and L[r].intersects(M)):
            add("missed", r, (1.0 if dist[r] <= 4 else 0.35) if r not in spare else 0.0)
    pill = kind == "pill" and spine is not None and spine.length > 0.3 * slot
    along = False
    if pill:
        cs = np.array(spine.coords); p = unit(cs[-1] - cs[0]); a = np.array([-p[1], p[0]]); c = cs.mean(axis=0) if len(cs) == 2 else np.array(spine.centroid.coords[0])
        half = spine.length / 2; hw = math.sqrt(max(M.area - 0, 1e-9)) if half == 0 else (-2 * half + math.sqrt(4 * half * half + math.pi * M.area)) / math.pi
        caps = defaultdict(set)
        for e in E:
            e.x = float((e.p - c) @ p); e.side = 1 if (e.p - c) @ a > 0 else -1
            if abs(e.x) > half + 0.25 * hw and abs(e.v @ p) > 0.7 or abs(e.x) > half - 1.0 * slot and abs(e.v @ p) > 0.93 and e.x * (e.v @ p) > 0:
                caps[e.r].add(e.x > 0); e.side = 2 if e.x > 0 else -2
        along = any(len(v) == 2 for v in caps.values())
        for e in E:
            if abs(e.side) == 2:
                off = min(ang(e.v, p), 180 - ang(e.v, p)); lim = 24
            else:
                off = min(ang(e.v, a), 180 - ang(e.v, a)); lim = 50 if along else 12
            if off > lim:
                add("square", e.r, 1 + (off - lim) / 30)
        wants_pill(E, M, slot)
        if sum(len(v) >= 2 for v in LASTX.values()) >= 4:  # several across several others
            add("kind", "circle", 1)
        for s in (1, -1, 2, -2):
            S = sorted((e for e in E if e.side == s), key=lambda e: e.x if abs(s) == 1 else float((e.p - c) @ a))
            for e, f in zip(S, S[1:]):
                n = need(e.w, f.w); g = (abs(e.x - f.x) * (abs(e.v @ a) if along else 1) if abs(s) == 1 else abs(float((e.p - f.p) @ a))) / n
                if e.r == f.r:
                    continue
                if g < 0.88:
                    add("spacing", f"{e.r}/{f.r}", 1 + 1 - g)
                elif 1.3 < g < 1.9:
                    add("spacing", f"{e.r}/{f.r}", 0.5)
            for r in {e.r for e in S}:
                two = [e for e in S if e.r == r]
                if len(two) > 1 and not any(e.r == r and e.side == -s for e in E):  # a line may split into its two one-way halves here
                    far = [e.pts[min(5, len(e.pts) - 1)] - e.p for e in two]
                    add("double", r, 1.0 if ang(far[0], far[1]) < 75 else 0.5)
    else:
        for e, f in itertools.combinations(E, 2):
            if e.r != f.r and math.dist(e.p, f.p) < 0.88 * need(e.w, f.w):
                add("spacing", f"{e.r}/{f.r}", 2 - math.dist(e.p, f.p) / need(e.w, f.w))
            elif e.r == f.r and ang(e.v, f.v) < 40:
                add("double", e.r, 1.0)
        if kind == "circle" and len(E) >= 3:
            why = wants_pill(E, M, slot)
            if why:
                add("kind", why)
    # rule: lines keep their distance, and never cross where it can be seen beside the marker
    far = {}
    done = set()
    for e in E:
        for r, g in L.items():
            if r == e.r:
                continue
            key = (e.r, r)
            if e.g.distance(g) > 3 * slot:
                continue
            n = need(e.w, W(r, g, slot))
            if g.distance(e.g) > n:
                continue
            o = far.setdefault(r, g.difference(M))
            if o.is_empty:
                continue
            d = shapely.distance(shapely.points(e.pts), o); k = Point(e.pts[int(d.argmin())])
            n = need(W(e.r, k, slot), W(r, shapely.shortest_line(k, o).interpolate(1, normalized=True), slot)); d = d / n
            if not (d < 0.85).any():
                continue
            short = shapely.ops.substring(e.g, 0, 7.5 * slot)
            x = short.intersection(o); hit = [z for z in getattr(x, "geoms", [x]) if not z.is_empty]
            if hit:
                where = min(z.distance(M) for z in hit) / slot
                if tuple(sorted(key)) in done:
                    continue
                if where >= 3:  # two streets crossing square in the next block is geography; a slanting swap of lanes is not
                    q = min(hit, key=lambda z: z.distance(M)).representative_point(); dv = []
                    for h in (e.g, min(parts(o), key=lambda z: z.distance(q))):
                        t_ = h.project(q); dv.append(np.array(h.interpolate(min(t_ + slot, h.length)).coords[0]) - np.array(h.interpolate(max(t_ - slot, 0)).coords[0]))
                    if 40 < ang(*dv) < 140:
                        if r in mine and r in want and e.r in want and where < 7.5:  # better hidden under the marker, if the drawing allows
                            done.add(tuple(sorted(key))); add("crossing", f"{e.r}/{r}", 0.35)
                        continue
                if where < 5.8 and (r in mine and r not in spare and e.r not in spare or where < 1.5):
                    done.add(tuple(sorted(key))); add("crossing", f"{e.r}/{r}", 1.0 if where < 3 else 0.6)
                    continue
                run = sum(z.length for z in hit)
                if run > 0.8 * slot:
                    done.add(tuple(sorted(key))); add("crowd", f"{e.r}/{r}", 1.5)
                continue
            m = float(d.min())
            if int(d.argmin()) > 7 and shapely.ops.substring(e.g, 0, (NEAR + 5) * slot).crosses(o):
                continue  # about to cross further out
            if r in mine and min(ang(e.v, f.v) for f in E0 if f.r == r) > 40 and int(d.argmin()) < 3:
                continue  # they meet the marker from different directions: the spacing at its edge covers that
            if tuple(sorted(key)) not in done:
                done.add(tuple(sorted(key))); add("crowd", f"{e.r}/{r}", 0.5 + (0.85 - m) * 2)
    # rule: lines run straight in, not round a sharp corner right beside the marker
    for e in E:
        if e.g.length > 3 * slot and e.r in want:
            u_ = np.array(e.g.interpolate(2.8 * slot).coords[0]) - np.array(e.g.interpolate(1.8 * slot).coords[0])
            if ang(u_, e.v) > 75:
                add("square", e.r, 1.0)
    # rule: no squiggles, hooks or lost shape
    for e in E:
        l, r_ = turning(e.g, slot, 5)
        if min(l, r_) > 14:
            add("squiggle", e.r, 0.6 + min(l, r_) / 40)
        elif max(l, r_) > 105 and (not base or e.r not in base or float(shapely.distance(shapely.points(e.pts), base[e.r]).max()) > 0.5 * slot):
            add("hook", e.r, 0.6 + (max(l, r_) - 105) / 40)
    mid_ = np.array(M.centroid.coords[0]); ring_ = M.buffer(9 * slot)
    for r in sorted(mine & set(want)):
        if any(k == "double" and w == r for k, w, _ in F):
            continue
        ps = [p for p in parts(L[r].intersection(ring_).difference(M)) if p.length > 3 * slot]; hit = False
        for u, v in itertools.combinations(ps if sum(e.r == r for e in E0) > 1 else [], 2):  # the same route drawn twice side by side, unless each half has its own station
            if any(min(u.distance(o), v.distance(o)) < 0.5 * slot for o in others):
                continue
            pu = sample(u, slot, 12); q = shapely.distance(shapely.points(pu), v); step = np.hypot(*np.diff(np.array(pu), axis=0).T) if len(pu) > 1 else np.zeros(1)
            par = np.append(np.abs(np.diff(q)) < 0.6 * np.maximum(step, 1e-9), True)  # side by side, not a fork whose halves lead apart
            if ((q < 4 * slot) & (q > 0.3 * slot) & par[:len(q)]).sum() >= 9:
                hit = True
        two = [e for e in E0 if e.r == r]
        if len(two) == 2 and max(e.g.length for e in two) < 24 * slot and math.dist(two[0].g.coords[-1], two[1].g.coords[-1]) < 0.4 * slot:
            hit = True  # round a block and back to where it came from
        if len(two) == 2 and all(len(e.pts) > 10 for e in two):  # or out and back the same way
            a_, b_ = (unit(np.array(e.g.interpolate(min(e.g.length, 11 * slot)).coords[0]) - mid_) for e in two)
            hit = hit or ang(a_, b_) < 35
        if hit:
            add("double", r, 1.0)
    for e in E:  # a line that runs a lap around the terminal before it heads off
        l, r_ = turning(e.g, slot, 20)
        if abs(l - r_) > 200 and e.r in want:
            add("loop", e.r, 1.0)
    # a route that joins the others beside the station crosses them under the marker, not on the way there
    for e, f in itertools.combinations(E, 2):
        if e.r == f.r or not {e.r, f.r} <= set(want) or tuple(sorted((e.r, f.r))) in done or ang(e.v, f.v) > 25 or f.r in kin.get(e.r, ()):
            continue
        a_, b_ = (shapely.ops.substring(z.g, 0, min(z.g.length, 11 * slot)) for z in (e, f)); x = a_.intersection(b_); hit = [z for z in getattr(x, "geoms", [x]) if not z.is_empty]
        if hit and min(z.distance(M) for z in hit) > 1.5 * slot:
            s_ = min(a_.project(z.representative_point()) for z in hit); d = shapely.distance(shapely.points(sample(shapely.ops.substring(a_, 0, s_), slot, 12)), b_)
            if d.max() < 5 * slot:
                done.add(tuple(sorted((e.r, f.r)))); add("crossing", f"{e.r}/{f.r}", 0.9)
    # two of the station's routes crossing in plain sight a little further out
    seen = sorted(r for r in want if r in L and r not in spare); zone = M.buffer(6 * slot); free = {r: L[r].intersection(zone).difference(M) for r in seen}
    for r, q in itertools.combinations(seen, 2):
        if tuple(sorted((r, q))) not in done and (r not in mine or q not in mine) and free[r].crosses(free[q]):
            add("crossing", f"{r}/{q}", 0.7)
    band = M.exterior.buffer(0.4 * slot)  # a crossing on the marker's very edge still shows
    for r, q in itertools.combinations(sorted(mine & set(want)), 2):
        if tuple(sorted((r, q))) not in done and q not in kin.get(r, ()):
            x = L[r].intersection(L[q]).intersection(band)
            if any(z.geom_type == "Point" and not z.is_empty for z in getattr(x, "geoms", [x])):
                add("crossing", f"{r}/{q}", 0.5)
    if base:
        zone = M.buffer(9 * slot)
        for r in mine:
            if r not in base:
                continue
            fam = [r, *kin.get(r, ())]; b0 = shapely.union_all([base[q] for q in fam if q in base]); l0 = shapely.union_all([L[q] for q in fam if q in L])
            a_, b_ = base[r].intersection(zone).difference(M.buffer(0.3 * slot)), L[r].intersection(zone).difference(M.buffer(0.3 * slot))
            m = 0.0; street = None
            for u, v in ((a_, l0), (b_, b0))[1 if sum(e.r == r for e in E0) == 1 else 0:]:  # a route that ends here may end sooner
                for g in parts(u):
                    pt = shapely.points(sample(g, slot, 40)); d = shapely.distance(pt, v) / slot
                    if u is b_ and d.max() > 2.0 and street is None:
                        street = shapely.union_all([base[q] for q in mine if q in base and q != r])
                    if u is b_ and d.max() > 2.0:  # another lane of the same street is still the same street
                        d = np.where((d < 4.5) & (shapely.distance(pt, street) < 1.5 * slot), 0.0, d)
                    m = max(m, float(d.max()))
            if m > 2.0:
                add("shape", r, min(4, m - 1.0))
    # as small as its lines allow, and clear of the next station
    if not pill and kind == "circle":
        rad = math.sqrt(M.area / math.pi); mid = np.array(M.centroid.coords[0]); fair = 1.6 * slot
        while fair < rad:  # the smallest circle at whose edge all its lines stand apart
            at_ = []
            for e in E:
                q = e.p - mid; b_ = float(q @ e.v); z = b_ * b_ - float(q @ q) + fair * fair
                at_.append(q + (-b_ + math.sqrt(z)) * e.v if z > (0.3 * fair) ** 2 else None)
            if all(u is not None for u in at_) and all(e.r == f.r or math.dist(u, v) >= 0.9 * need(e.w, f.w) for (e, u), (f, v) in itertools.combinations(list(zip(E, at_)), 2)):
                break
            fair += 0.1 * slot
        if rad > 1.2 * fair:
            add("size", "circle", (rad / fair - 1.2) * 6)
    for o in others:
        if M.distance(o) < 0.6 * slot:
            add("overlap", "marker")
    # a line runs under the marker, it doesn't just brush its edge
    core = spine if pill else M.centroid; reach = (hw if pill else math.sqrt(M.area / math.pi))
    for r in sorted(mine):
        if r in want and core.distance(L[r]) > 0.8 * reach and not any(e.r == r and core.distance(Point(e.p)) < 1.05 * reach and abs(float(e.v @ unit(e.p - np.array(shapely.shortest_line(core, Point(e.p)).coords[0])))) > 0.9 for e in E):
            add("gap", r, 0.7)
    F = [f for f in F if f[2] > 0]
    return sum(WEIGHT[k] * m for k, _, m in F), F


def spine_of(poly):
    """The middle line of a pill, or None for a circle."""
    mr = np.array(poly.minimum_rotated_rectangle.exterior.coords); a, b = mr[1] - mr[0], mr[2] - mr[1]; l, s = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    n, m = float(np.hypot(*l)), float(np.hypot(*s)); c = np.array(poly.centroid.coords[0])
    return None if n < 1.08 * m else LineString([c - l / n * (n - m) / 2, c + l / n * (n - m) / 2])


def check_marker(items, poly, stops, names, slot, px, spacing, conn, others, also=()):
    """Judge one marker on a finished map. items [(route, width, line)], conn what each station reaches at street zoom."""
    from .station_solve import width_of
    zone = poly.buffer(12 * slot); by = defaultdict(list)
    for r, w, g in items:
        if g.intersects(zone):
            by[r].append((w, g))
    L = {r: shapely.line_merge(merged([g for _, g in v]).intersection(zone)) for r, v in by.items()}; L = {r: g for r, g in L.items() if not g.is_empty}
    kin = {r: set(v) for r, v in conn.get("_kin", {}).items()}; sure = {r for n in names for r in conn.get(n, ())} & set(L)
    dist = {r: min(L[r].distance(Point(p)) for p in stops) / slot for r in L}; cap = max(min(20 * slot, 125.0), 7 * slot) / slot
    want = {r for r in sure if dist[r] <= cap or L[r].intersects(poly)} | {r for r in also if r in L and L[r].intersects(poly)}; sp = spine_of(poly); need = lambda a, b: ((a + b) / 2 + spacing) * px
    return judge(L, width_of(by), poly, "pill" if sp is not None else "circle", sp, slot, need, want, {r: 4.0 for r in want}, None, others, kin=kin)[1]
