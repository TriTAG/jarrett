"""PROTOTYPE: draw each station several ways and keep the drawing that breaks the fewest rules (station_strict).

Ways: today's lines untouched under a pill or circle placed anywhere sensible, and lines redrawn as nested bundles
inside rings of several sizes around several centres. One measure decides for every station and zoom.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from collections import defaultdict
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import station_build as B
from .station_strict import ang, judge, merged, parts, sample, unit

WIN = 13.0


class Local:
    """The lines around one station."""

    def __init__(s, items, c, slot):
        s.box = Point(c).buffer(max(WIN * slot, 200.0)); s.by = defaultdict(list)
        for i in items:
            if i.geometry.intersects(s.box):
                s.by[i.route].append(i)
        s.L = {r: merged([i.geometry for i in v]).intersection(s.box) for r, v in s.by.items()}
        s.L = {r: g if g.geom_type == "LineString" else shapely.line_merge(shapely.MultiLineString(parts(g))) for r, g in s.L.items() if parts(g)}


def width_of(by):
    memo = {}; geo = {r: np.array([g for _, g in v], dtype=object) for r, v in by.items()}; wd = {r: np.array([w for w, _ in v]) for r, v in by.items()}

    def W(r, pt, slot):
        if pt.geom_type != "Point":
            return float(wd[r].max())
        k = (r, round(pt.x, 1), round(pt.y, 1))
        if k not in memo:
            d = shapely.distance(geo[r], pt); memo[k] = float(wd[r][d < max(0.04 * slot, d.min() + 1e-6)].max())
        return memo[k]
    return W


def fan(f, ks):
    """Run independent looks at one station side by side. Same answers as a plain loop."""
    import multiprocessing as mp
    import pickle
    ks = list(ks); ctx = mp.get_context("fork")
    if len(ks) < 2 or os.environ.get("SOLO"):
        return [f(k) for k in ks]

    def go(k, w):
        w.send_bytes(pickle.dumps(f(k))); w.close()
    ps = []
    for k in ks:
        a, b = ctx.Pipe(False); p = ctx.Process(target=go, args=(k, b)); p.start(); b.close(); ps.append((p, a))
    out = []
    for p, a in ps:
        out.append(pickle.loads(a.recv_bytes())); p.join()
    return out


def soft(M, kind, spine, slot, at, limit, stop):
    c = M.centroid; off = math.dist((c.x, c.y), stop) / slot; ln = spine.length / slot if spine is not None else 0
    z = 0.12 * off + 0.35 * ln + max(0, math.dist((c.x, c.y), stop) - limit) / slot * 3
    if kind == "circle":
        z += 2.0 + 1.6 * math.sqrt(M.area / math.pi) / slot
    return z


def markers(loc, want, c0, stop, slot, hw, limit, need, cmax):
    """Pills across, and circles over, the lines as they are."""
    L = {r: loc.L[r] for r in want if r in loc.L}; out = []
    if not L:
        return out
    U = shapely.union_all(list(L.values()))
    pts = [np.array(c0), np.array(stop)]
    for g in L.values():
        for p in parts(g):
            for s in np.arange(0, p.length, 0.7 * slot):
                q = np.array(p.interpolate(s).coords[0])
                if math.dist(q, stop) <= limit + 1.5 * slot or math.dist(q, c0) <= 2.5 * slot:
                    pts.append(q)
    keep = []
    for p in pts:
        if all(math.dist(p, q) > 0.6 * slot for q in keep):
            keep.append(p)
    gl = list(L.items()); xy = []
    for (_, g), (_, h) in itertools.combinations(gl, 2):  # the middle of the crossings
        x = g.intersection(h)
        xy += [np.array(q.coords[0]) for q in getattr(x, "geoms", [x]) if q.geom_type == "Point" and not q.is_empty and math.dist(q.coords[0], stop) <= limit + 1.5 * slot]
    for z in list(xy):
        m = np.mean([q for q in xy if math.dist(q, z) < 3.5 * slot], axis=0)
        if all(math.dist(m, q) > 0.15 * slot for q in keep):
            keep.append(m)
    for p in keep:
        near = [(r, g) for r, g in gl if g.distance(Point(p)) < 8 * slot]
        dirs = []
        for r, g in near:
            for q in parts(g):
                s = q.project(Point(p))
                if q.interpolate(s).distance(Point(p)) > 3.5 * slot:
                    continue
                u, v = (np.array(q.interpolate(min(max(s + k * slot, 0), q.length)).coords[0]) for k in (-0.8, 0.8))
                if math.dist(u, v) > 0.5 * slot:
                    d = unit(v - u)
                    if all(min(ang(d, z), 180 - ang(d, z)) > 7 for z in dirs):
                        dirs.append(d)
        for d, ax in [(d, np.array([-d[1], d[0]])) for d in dirs[:7]] + [(d, d) for d in dirs[:4]]:
            far = 9 * slot
            line = LineString([p - ax * far, p + ax * far]); xs = []
            for r, g in near:
                x = g.intersection(line)
                if x.length > 0.5 * slot:
                    continue
                for q in getattr(x, "geoms", [x]):
                    if not q.is_empty:
                        t = (np.array(q.coords[0]) - p) @ ax; xs.append((float(t), r))
            xs.sort()
            if not xs:
                continue
            k0 = min(range(len(xs)), key=lambda k: abs(xs[k][0])); seen = set()
            for a in range(max(0, k0 - 7), k0 + 1):  # every run of neighbours that includes this point
                for b in range(k0, min(len(xs), k0 + 8)):
                    if any(xs[k + 1][0] - xs[k][0] > 8.5 * slot for k in range(a, b)):
                        continue
                    lo, hi = xs[a][0], xs[b][0]
                    if hi - lo > 11 * slot or (round(lo), round(hi)) in seen:
                        continue
                    seen.add((round(lo), round(hi))); got = len({r for _, r in xs[a:b + 1]})
                    sp = LineString([p + ax * lo, p + ax * hi]) if hi - lo > 0.3 * slot else None
                    out.append((got, "pill" if sp is not None else "circle", sp, (sp if sp is not None else Point(p + ax * (lo + hi) / 2)).buffer(hw if sp is not None else hw * 1.15, quad_segs=16)))
        for rad in (1.6, 2.0, 2.25, 2.5, 2.75, 3.0, 3.3, 3.6, 3.9, 4.2):
            if rad > cmax:
                break
            M = Point(p).buffer(rad * slot, quad_segs=24)
            out.append((sum(g.intersects(M) for _, g in gl), "circle", None, M))
    return out


def solve(catalog, seeds, items, slot, spacing, px, partner):
    out = {}; log = []
    if slot > 500:
        return B.rebuild(catalog, seeds, items, slot, spacing, px, partner)
    print("  strands joined", one_strand(items, slot)); B.pull_handoffs(seeds, items, slot, partner); B.trim_overshoots(seeds, items, slot)
    need = lambda a, b: ((a + b) / 2 + spacing) * px
    cen = {s[0].name: np.array(s[1].centroid.coords[0]) for s in seeds}; mk = {s[0].name: s[1] for s in seeds}
    order = sorted(seeds, key=lambda s: (-len(s[4] | s[2]), s[0].name)); only = os.environ.get("ONLY")
    first = list(items); path = os.environ.get("CONN", "/tmp/w/conn.json"); top = os.environ.get("ST") == "1"
    street = json.load(open(path)) if not top and os.path.exists(path) else {}
    kin = {r: set(v) for r, v in partner.items()}
    for r, v in street.pop("_kin", {}).items():  # routes that share vehicles at any zoom are one line at every zoom
        kin.setdefault(r, set()).update(v)
    street = {s[0].name: sorted({r for n in s[0].name.split(" / ") for r in street.get(n, [])}) for s in seeds} if street else {}
    def search(st, poly, routes, hw, more, dist, items, first, asked=()):
        stop = (st.x, st.y); loc = Local(items, cen[st.name], slot); orig = Local(first, cen[st.name], slot)
        at = Point(stop); dd = {r: loc.L[r].distance(at) / slot for r in set(dist) | set(st.station_routes) if r in loc.L}
        dd = {r: min(d, dist.get(r, 99)) for r, d in dd.items()}
        cap = max(min(20 * slot, 125.0), 4 * slot)

        def ours(r):
            g = loc.L[r]; p = shapely.shortest_line(g, poly).coords[0]
            return not any(n != st.name and m.distance(Point(p)) < poly.distance(Point(p)) for n, m in mk.items())
        want = {r for r, d in dd.items() if d * slot <= cap and ours(r)} | (routes & set(loc.L))
        base = street.get(st.name)
        spare = set()
        if base:  # what connects here at the most detailed zoom connects here at every zoom
            sure = {r for n in [st.name] for r in base if r in loc.L and min(loc.L[r].distance(at), loc.L[r].distance(Point(cen[st.name]))) <= max(cap, 7 * slot)}
            spare = want - sure; want = want | sure
            for r in sure:
                dd[r] = min(dd.get(r, 99), 4.0)
        want |= {r for r in asked if r in loc.L}
        for r in asked:
            dd[r] = min(dd.get(r, 4.0), 4.0)
        near = min((loc.L[r].distance(at) for r in want), default=0.0)
        limit = max(150.0, near + 2.5 * slot, math.dist(cen[st.name], stop) + 0.5 * slot)
        others = [m for n, m in mk.items() if n != st.name and m.distance(poly) < 30 * slot + 300]
        cmax = 5.0

        def rate(L, W, M, kind, spine, extra=0.0):
            for r in want & set(L):
                bad = without_loops(L[r], M, slot, loc.box)
                if bad:
                    L = dict(L); g = L[r].difference(shapely.union_all(bad).buffer(0.05 * slot, cap_style="flat")); L[r] = shapely.line_merge(shapely.MultiLineString(parts(g)))
            c, F = judge(L, W, M, kind, spine, slot, need, want, dd, orig.L, others, spare=spare, kin=kin)
            c += 5 * sum(r in L and not L[r].intersects(M) for r in spare)  # not connected at street zoom, but close enough to reach
            return c + soft(M, kind, spine, slot, at, limit, stop) + extra, F
        W0 = width_of({r: [(i.stroke_width, i.geometry) for i in v] for r, v in loc.by.items()})
        best = []
        cands = markers(loc, want, cen[st.name], stop, slot, hw, limit, need, cmax)
        # cheap look first: how many of its routes a marker touches, how many strangers it covers
        rs = list(loc.L); G = np.array([loc.L[r] for r in rs], dtype=object); isw = np.array([r in want for r in rs]); rough = []; close = np.array(others, dtype=object)
        for got, kind, sp, M in cands:
            shapely.prepare(M); hit = shapely.intersects(G, M)
            z = 12 * (isw & ~hit).sum() + 16 * (~isw & hit).sum() + soft(M, kind, sp, slot, at, limit, stop) + 20 * int((shapely.distance(close, M) < 0.6 * slot).sum())
            rough.append((float(z), len(rough)))
        rough.sort()
        kinds = defaultdict(int); pick = []
        for z, k in rough:  # look at both shapes, pills more closely
            kd = cands[k][1] if cands[k][1] == "pill" else round(cands[k][3].area / slot ** 2, 1); kinds[kd] += 1
            if kinds[kd] <= (80 if kd == "pill" else 6):
                pick.append((z, k))
        for z, k in pick:
            _, kind, sp, M = cands[k]; c, F = rate(loc.L, W0, M, kind, sp); best.append((c, F, "as is", kind, sp, M, None))
        best.sort(key=lambda b: b[0])
        for _ in range(3):  # nudge the best few: a little longer, turned or moved
            if not best or not best[0][1]:
                break
            old = best[0][0]
            for b in best[:3] + [b for b in best[3:] if b[4] is None][:2]:
                if b[4] is None:
                    q0 = np.array(b[5].centroid.coords[0]); r0 = math.sqrt(b[5].area / math.pi)
                    tries = [("circle", None, Point(q0 + np.array(m) * slot).buffer(max(1.2 * hw, r0 + e * slot), quad_segs=16)) for m in ((0, 0), (0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4)) for e in (-0.3, 0, 0.3)]
                else:
                    u, v = (np.array(z) for z in b[4].coords); d = unit(v - u); n = np.array([-d[1], d[0]]); m = (u + v) / 2; h = math.dist(u, v) / 2; tries = []
                    for lo, hi, t, k in [(0.5, 0, 0, 0), (1, 0, 0, 0), (0, 0.5, 0, 0), (0, 1, 0, 0), (-0.5, 0, 0, 0), (0, -0.5, 0, 0), (0, 0, 4, 0), (0, 0, -4, 0), (0, 0, 10, 0), (0, 0, -10, 0), (0, 0, 0, 0.5), (0, 0, 0, -0.5), (0, 0, 0, 1.2), (0, 0, 0, -1.2)]:
                        co, si = math.cos(math.radians(t)), math.sin(math.radians(t)); e = np.array([d[0] * co - d[1] * si, d[0] * si + d[1] * co]); w = m + n * k * slot
                        if h * 2 + (lo + hi) * slot > 0.4 * slot:
                            sp = LineString([w - e * (h + lo * slot), w + e * (h + hi * slot)]); tries.append(("pill", sp, sp.buffer(hw, quad_segs=16)))
                for kind, sp, M in tries:
                    c, F = rate(loc.L, W0, M, kind, sp); best.append((c, F, "as is", kind, sp, M, None))
            best.sort(key=lambda b: b[0])
            if best[0][0] > old - 0.5:
                break
        for z in filter(None, os.environ.get("TRY", "").split(";")):
            q = [float(v) for v in z.split(",")]; sp = LineString([(stop[0] + q[0], stop[1] + q[1]), (stop[0] + q[2], stop[1] + q[3])]); M = sp.buffer(hw); print("   try", z, rate(loc.L, W0, M, "pill", sp), sorted(want), {r: round(g.distance(M) / slot, 2) for r, g in loc.L.items() if r in want})
        if os.environ.get("SEE"):
            for b in [b for b in best if os.environ["SEE"] in {r for r in want if loc.L[r].intersects(b[5])}][:4]:
                print("   see", round(b[0], 1), b[3], b[1], [round(float(x)) for x in (np.array(b[5].centroid.coords[0]) - np.array(stop))])
        # redraw the lines near the marker
        if not best or any(k != "missed" or m > 0.5 for k, _, m in best[0][1]):
            seedsc = [cen[st.name]]
            for b in best[:12]:
                q = np.array(b[5].centroid.coords[0])
                if all(math.dist(q, o) > 1.5 * slot for o in seedsc):
                    seedsc.append(q)
            others_c = [c for n, c in cen.items() if n != st.name]
            def ring(k_):
                k_, fine = k_; c0 = seedsc[k_]; got = []
                dn = min((math.dist(c0, o) for o in others_c), default=1e9); gap = max(0.5 * dn, dn - 2.2 * slot)
                for n_, d in enumerate(redraws(st, poly, {r for r in want if r not in spare or loc.L[r].distance(Point(c0)) < 2.5 * slot}, items, c0, slot, spacing, px, hw, gap, cmax, partner, limit, stop, fine)):
                    kind, sp, M, res, keep, disc, arms = d
                    rts = {q.r for q in res} | {o for q in res for o in partner.get(q.r, ())}
                    by = {r: [(i.stroke_width, i.geometry) for i in v] for r, v in loc.by.items()}
                    for r in rts & set(by):
                        by[r] = [(w, z) for w, g in by[r] for z in parts(g.difference(disc))]
                    for i, g in keep:
                        by.setdefault(i.route, []).append((i.stroke_width, g))
                    lead = defaultdict(list)
                    for q, l in res.items():
                        by.setdefault(q.r, []).append((q.w, l)); lead[q.r].append(l.coords[0])
                    for r, z in lead.items():
                        for a, b in zip(z, z[1:]):
                            if math.dist(a, b) > 1e-6:
                                by[r].append((1.0, LineString([a, b])))
                    L = dict(loc.L)
                    for r in rts:
                        if by.get(r):
                            g = merged([g for _, g in by[r]]); L[r] = shapely.line_merge(shapely.MultiLineString(parts(g.intersection(loc.box)))) if parts(g.intersection(loc.box)) else g
                        else:
                            L.pop(r, None)
                    by = {r: v for r, v in by.items() if v}
                    c, F = rate(L, width_of(by), M, kind, sp, 1.5)
                    got.append((c, F, "drawn", kind, sp, M, (k_, n_, fine)))
                return got

            def redo(k_, n, fine):
                c0 = seedsc[k_]; dn = min((math.dist(c0, o) for o in others_c), default=1e9); gap = max(0.5 * dn, dn - 2.2 * slot)
                d = next(itertools.islice(redraws(st, poly, {r for r in want if r not in spare or loc.L[r].distance(Point(c0)) < 2.5 * slot}, items, c0, slot, spacing, px, hw, gap, cmax, partner, limit, stop, fine), n, None))
                return d[3], d[4], d[5], {q.r for q in d[3]} | {o for q in d[3] for o in partner.get(q.r, ())}
            for fine in (False, True):  # a closer look only where the first one leaves a fault
                if fine and min((b[0] for b in best), default=99) < 7:
                    break
                for z in fan(ring, [(k, fine) for k in range(len(seedsc[:4]))]):
                    best += z
            best.sort(key=lambda b: b[0])
        if not best:
            return None
        if os.environ.get("TOP"):
            print("   top want", sorted(want), "spare", sorted(spare), "base", base)
            last = None
            for b in best[:200] + [b for b in best if b[3] == "pill"][:3]:
                k = [(f[0], f[1]) for f in b[1]]
                if k != last:
                    print("   top", round(b[0], 1), b[2], b[3], "%.1f" % (math.sqrt(b[5].area / math.pi) / slot), b[1]); last = k
        if os.environ.get("FORCE"):
            best = [b for b in best if b[3] == os.environ["FORCE"]] or best
        b = best[0]
        if b[6] and len(b[6]) == 3 and isinstance(b[6][2], bool):
            best[0] = (*b[:6], redo(*b[6]))
        return best, want

    for st, poly, routes, hw, more, dist in order:
        if only and only not in st.name:
            continue
        got = search(st, poly, routes, hw, more, dist, items, first)
        if got is None:
            log.append((st.name[:20], "kept")); continue
        best, want = got
        turned = False
        for _ in range(3):
            plain_ = next((b for b in best if b[2] == "as is"), best[0]); seen_ = best[0][1] + (plain_[1] if best[0][0] > 12 else [f for f in plain_[1] if f[0] in ("double", "loop")] if best[0][6] and not turned else [])
            bad = {r for k, w, _ in seen_ if k in ("double", "loop", "crowd", "crossing", "square", "stub", "hook", "squiggle", "gap") for r in w.split("/")} & want
            if bad:  # is a turnaround in the way? Try again with those routes reduced to their direct lines
                base_, tried = best[0][0], []
                some = {r for k, w, _ in seen_ if k in ("double", "loop") for r in w.split("/")} & want
                for rs_, stem in ((some, True), (some, False), (bad, False)):
                    alt = list(items); cut = [r for r in sorted(rs_) if direct(alt, r, st, poly, slot, stem)]
                    if not cut:
                        continue
                    was = [i for i in first if i.route not in cut] + [i for i in alt if i.route in cut]; g2 = search(st, poly, routes, hw, more, dist, alt, was, want)
                    if g2:
                        tried.append((g2[0][0][0], len(tried), g2, alt, was, cut, stem))
                        if g2[0][0][0] < 8:
                            break
                lap_ = [t for t in tried if t[6] and t[0] < base_ + 1.5]
                if not (tried and min(tried)[0] < min(base_ - 3, 30)) and lap_:
                    tried = [min(lap_)]; base_ = 99  # as good, and without the lap round the terminal
                if tried and min(tried)[0] < min(base_ - 3, 30):
                    turned = True
                    c_, _, (best, want), alt, was, cut, stem = min(tried); print("  direct", st.name[:20], cut, "stem" if stem else "", round(base_), round(c_)); items[:] = alt; first[:] = was
                    continue
            break
        c, F, how, kind, sp, M, d = best[0]
        if d:
            apply(items, *d, partner)
        hit = {r for r in want if any(i.route == r and i.geometry.intersects(M) for i in items)}
        M = (sp.buffer(hw, quad_segs=32) if sp is not None else Point(M.centroid).buffer(math.sqrt(M.area / math.pi), quad_segs=48)); mk[st.name] = M; cen[st.name] = np.array(M.centroid.coords[0])
        drop_loops(items, M, hit, slot)
        tuck_ends(items, M, hit, slot); clear_rim(items, M, hit, slot)
        drop_crumbs(items, M, hit, slot)
        reach_in(items, M, want | {o for r in want for o in partner.get(r, ())}, slot)
        out[st.name] = (M, kind if sp is not None else "circle", sorted(hit), sp if sp is not None else Point(M.centroid), hw if sp is not None else math.sqrt(M.area / math.pi))
        log.append((st.name[:22], how, kind, "%.0f" % c, " ".join(f"{k}:{w}*{m}" for k, w, m in F)[:260]))
        print("  solved", *log[-1], flush=True)
    if top and not only:
        json.dump({"_kin": {r: sorted(v) for r, v in partner.items()}, **{n: v[2] for n, v in out.items()}}, open(path, "w"))
    return out, log


def redraws(st, poly, want, items, c0, slot, spacing, px, hw, gap, cmax, partner, limit, stop, fine=False):
    class N:
        unit = slot / px

        def __call__(s, a, b):
            return ((a.w + b.w) / 2 + spacing) * px
    need = N(); pr = {r: set(partner[r]) for r in want if partner.get(r)}; grid = (-2.0, -1.0, 0.0, 1.0, 2.0) if fine else (-1.5, -0.5, 0.5, 1.5)
    for R in (3.5, 4.5, 5.5, 7.0, 9.0):
        R *= slot
        if R > gap and R > 3.6 * slot:
            break
        disc, arms, keep = B.cut(items, c0, R, poly, want, slot, pr)
        if not arms or len(arms) > 40:
            continue
        bs = B.bundle(arms, c0, need); heads = [B.head(b) for b in bs]; opts = []
        G = [c0] + [c0 + np.array([i, j]) * slot for i in grid for j in grid]
        G = [g for g in G if math.dist(g, stop) <= limit] or [c0]
        axes = []
        for h in heads + [unit(h - k) for h in heads for k in heads if ang(h, k) > 110]:
            if all(min(ang(h, z), 180 - ang(h, z)) > 6 for z in axes):
                axes.append(h)
        lone = {r: [q for q in arms if q.r == r] for r in {q.r for q in arms}}
        for a in axes[:8]:
            p = B.rot(unit(a)); caps = [(None, ())]
            for r, z in lone.items():
                if len(z) == 2 and all(min(ang(q.v, p), 180 - ang(q.v, p)) < 32 for q in z) and ((z[0].e - c0) @ p) * ((z[1].e - c0) @ p) < 0:
                    caps += [(r, ()), (None, tuple(z))]
                elif len(z) == 1 and min(ang(z[0].v, p), 180 - ang(z[0].v, p)) < 32:
                    caps.append((None, (z[0],)))
            for x, cp in caps[:6]:
                P = B.pill_plan(bs, arms, c0, a, x, need, slot, hw, pr, cp)
                if P is None:
                    continue
                for g in G:
                    if x is None and abs((g - c0) @ P.p) > 1.6 * slot:
                        continue
                    z = B.draw_pill(P, g, hw, slot, need)
                    if not z:
                        continue
                    t = B.finish_x(P, g, hw, slot, P.caps, z[1], z[3]) if P.caps else 0.0
                    if t is None:
                        continue
                    opts.append(((z[0] + t) / 12 + 6 * B.clashes(z[1], z[2], need), "pill", z[3] if z[3].length > 0.3 * slot else None, z[2], dict(z[1])))
        span = lambda b: abs((b[-1].e - b[0].e) @ B.rot(B.head(b))) / 2 + max(q.w for q in b) * px / 2
        circ = []
        for g in G:
            full = max(abs((B.mid(b) - g) @ B.rot(B.head(b))) + span(b) for b in bs) / 0.95; fair = max(1.6 * slot, 1.3 * max(span(b) for b in bs))
            for rad in sorted({min(cmax * slot, R - 0.8 * slot, max(1.6 * slot, z)) for z in (fair, 1.25 * fair, 1.5 * fair, full, *((2.4 * slot, 2.8 * slot, 3.2 * slot, 3.6 * slot, 4.1 * slot) if fine else ()))}):
                z = B.draw_circle(bs, g, rad, slot, need)
                if z:
                    circ.append((z[0] / 12 + 2 * rad / slot + 6 * B.clashes(z[1], z[2], need), "circle", None, z[2], dict(z[1])))
        opts.sort(key=lambda o: o[0]); circ.sort(key=lambda o: o[0])
        for o in opts[: 36 if fine else 9] + circ[: 25 if fine else 5]:
            yield o[1], o[2], o[3], o[4], keep, disc, arms


def without_loops(g, M, slot, box=None):
    """A line's loop from the marker back to itself only helps the driver."""
    ps = parts(g.difference(M)); ring = M.exterior
    on = lambda p, e: ring.distance(Point(p.coords[e])) < 0.03 * slot
    bad = [p for p in ps if 0.6 * slot <= p.length < 45 * slot and on(p, 0) and on(p, -1)]
    # and a line that ends just past the marker ends at the marker
    ends = defaultdict(int)
    for p in ps:
        for e in (0, -1):
            ends[tuple(np.round(p.coords[e], 1))] += 1
    for p in ps:
        for e in (0, -1):
            if on(p, e) and not on(p, -1 - e) and ends[tuple(np.round(p.coords[-1 - e], 1))] == 1 and (box is None or box.exterior.distance(Point(p.coords[-1 - e])) > 0.1 * slot) and p.length < min(18 * slot, max(150.0, 2 * slot)):
                bad.append(p)
    rim = M.buffer(0.8 * slot)
    bad += [p for p in ps if all(p is not b for b in bad) and rim.contains(p) and all(on(p, e) or ends[tuple(np.round(p.coords[e], 1))] == 1 for e in (0, -1))]  # nor does a line creep along the marker's edge
    return bad if len(bad) < len(ps) else []


def parts_(h):
    return [x for x in getattr(h, "geoms", [h]) if not x.is_empty]


def tuck_ends(items, M, routes, slot):
    """A line that ends under the marker ends well inside it, so its round tip doesn't peek out."""
    ring = M.exterior; count = lambda h: len(parts_(h.buffer(0.02 * slot)))
    for r in routes:
        ends = defaultdict(int); mine = [k for k, i in enumerate(items) if i.route == r and i.geometry.distance(M) < slot]
        for k in mine:
            for g in parts(items[k].geometry):
                for e in (0, -1):
                    ends[tuple(np.round(g.coords[e], 1))] += 1
        g = merged([items[k].geometry for k in mine])
        if g.intersection(M).length < 0.9 * slot:
            continue
        for t in [Point(p) for p, n in ends.items() if n == 1]:
            if M.buffer(0.3 * slot).contains(t) and ring.distance(t) < 0.45 * slot:
                z = t.buffer(0.55 * slot)
                if g.difference(z).intersection(M).length < 0.3 * slot or count(g.difference(z)) > count(g):
                    continue
                for k in range(len(items) - 1, -1, -1):
                    if items[k].route == r and items[k].geometry.intersects(z):
                        items[k:k + 1] = [replace(items[k], geometry=x) for x in parts(items[k].geometry.difference(z)) if x.length > 1e-3]


def drop_crumbs(items, M, routes, slot):
    """Remove leftover scraps: short pieces with a loose end that lead nowhere."""
    zone = M.buffer(9 * slot)
    for r in routes:
        g = merged([i.geometry for i in items if i.route == r and i.geometry.intersects(zone)]); ps = parts(g); ends = defaultdict(int)
        for p in ps:
            for e in (0, -1):
                ends[tuple(np.round(p.coords[e], 1))] += 1
        for p in ps:
            free = [ends[tuple(np.round(p.coords[e], 1))] == 1 for e in (0, -1)]
            if p.length < 0.8 * slot and any(free) and not all(free) and not p.intersects(M) and zone.contains(p):
                z = p.buffer(0.03 * slot, cap_style="flat")
                for k in range(len(items) - 1, -1, -1):
                    if items[k].route == r and items[k].geometry.intersects(z):
                        items[k:k + 1] = [replace(items[k], geometry=x) for x in parts(items[k].geometry.difference(z)) if x.length > 0.05 * slot]


def clear_rim(items, M, routes, slot):
    """Under the marker, a line keeps away from the edge except where it comes in."""
    ring = M.exterior; band = M.intersection(ring.buffer(0.45 * slot))
    for r in routes:
        g = merged([i.geometry for i in items if i.route == r and i.geometry.intersects(M)])
        ins = [p for p in getattr(g.intersection(ring), "geoms", [g.intersection(ring)]) if p.geom_type == "Point" and not p.is_empty]
        if not ins:
            continue
        z = band.difference(shapely.union_all([p.buffer(0.9 * slot) for p in ins]))
        if g.intersection(z).length < 0.3 * slot:
            continue
        for k in range(len(items) - 1, -1, -1):
            if items[k].route == r and items[k].geometry.intersects(z):
                items[k:k + 1] = [replace(items[k], geometry=x) for x in parts(items[k].geometry.difference(z)) if x.length > 1e-3]


def reach_in(items, M, routes, slot):
    """A line that stops a hair short of the marker is drawn to it."""
    for r in routes:
        mine = [i for i in items if i.route == r]
        if not mine or any(i.geometry.intersects(M) for i in mine):
            continue
        i = min(mine, key=lambda i: i.geometry.distance(M))
        if i.geometry.distance(M) < 0.7 * slot:
            for e in (0, -1):
                t = Point(i.geometry.coords[e])
                if t.distance(M) < 0.7 * slot and sum(j.geometry.distance(t) < 0.01 * slot for j in mine) == 1:
                    q = np.array(shapely.shortest_line(t, M).coords[-1]); c = np.array(M.centroid.coords[0]); q = q + unit(c - q) * 0.4 * slot
                    items.append(replace(i, geometry=LineString([t.coords[0], q]))); break


def one_strand(items, slot):
    """Where one route is drawn as two strands that nearly touch, draw it once at its full width."""
    from shapely.strtree import STRtree
    by = defaultdict(list); n_ = 0
    for i in items:
        by[i.route].append(i)
    for r, mine in by.items():
        full = max(i.stroke_width for i in mine); thin = [i for i in mine if i.stroke_width < 0.8 * full]
        if len(thin) < 2:
            continue
        segs = []
        for i in mine:
            segs += [(g, i) for g in parts(i.geometry)]
        ends = defaultdict(int); whole = shapely.union_all([shapely.set_precision(g, 0.1) for g, _ in segs]); bits = parts(whole); tree = STRtree(bits); gone = []; fat = []
        for k, g in enumerate(bits):
            if g.length < 0.5 * slot or any(k == x for x in gone):
                continue
            tube = g.buffer(0.8 * slot); near = [m for m in tree.query(tube) if m != k and m not in gone]; a, b = (Point(g.coords[e]) for e in (0, -1))
            if a.distance(b) < 0.5 * slot:
                continue
            rest = shapely.line_merge(shapely.union_all([bits[m] for m in near]).intersection(tube)) if near else None
            if rest is None or rest.is_empty:
                continue  # its two ends must stay joined by another strand that runs right beside it
            if any(z.distance(a) < 0.3 and z.distance(b) < 0.3 for z in shapely.get_parts(shapely.union_all([z.buffer(0.1) for z in parts(rest)]))):
                gone.append(k); fat.append(tube)
        from shapely.ops import substring
        held = set()
        for k, g in enumerate(list(bits)):  # a fork that hugs the other branch before it leaves: one line until it does
            for m in ([] if k in gone else tree.query(g)):
                h = bits[m]
                if m == k or m in gone or k in gone or k in held or m in held or h.length < 1.5 * slot or g.length < 1.5 * slot:
                    continue
                for e in (0, -1):
                    for f in (0, -1):
                        if math.dist(g.coords[e], h.coords[f]) > 0.2:
                            continue
                        a, b = (g if e == 0 else g.reverse()), (h if f == 0 else h.reverse()); t = 0.0
                        while t < min(a.length, 12 * slot) and b.distance(a.interpolate(t)) < 0.45 * slot:
                            t += 0.2 * slot
                        if slot < t < a.length - 0.3 * slot and 0.05 * slot < max(b.distance(a.interpolate(x * t)) for x in (0.3, 0.5, 0.7, 0.9)):
                            z = b.project(a.interpolate(t)); zz = min(max(0.1, z - 0.3 * slot), b.length - 0.1); at_ = b.interpolate(zz).coords[0]; bits[k] = g = LineString([at_, *substring(a, t, a.length).coords]); one, two = substring(b, 0, zz), substring(b, zz, b.length); bits[m] = LineString([*one.coords[:-1], at_]); bits.append(LineString([at_, *two.coords[1:]])); fat.append(substring(b, 0, z).buffer(0.1 * slot, cap_style="flat")); n_ += 1; held |= {k, m}
                            break
                    else:
                        continue
                    break
        if not fat:
            continue
        n_ += len(gone); ws = [(g, i.stroke_width) for g, i in segs]; tpl = mine[0]; wide = shapely.union_all(fat)
        items[:] = [i for i in items if i.route != r]
        for k, g in enumerate(bits):
            if k in gone:
                continue
            m = g.interpolate(0.5, normalized=True); w = max([w for z, w in ws if z.distance(m) < 0.3], default=full); src_ = min(mine, key=lambda i: i.geometry.distance(m))
            for piece, w2 in ((g.intersection(wide), full), (g.difference(wide), w)):
                items += [replace(src_, geometry=x, stroke_width=w2) for x in parts(piece) if x.length > 1e-3]
    return n_


def direct(items, r, st, poly, slot, stem=False):
    """Reduce a route's tangle around a station to the shortest lines from the marker to where it leaves. True if it changed."""
    c = poly.centroid; rad = max(16 * slot, 260.0) if slot < 30 else 20 * slot; box = c.buffer(rad)
    mine = [k for k, i in enumerate(items) if i.route == r and i.geometry.intersects(box)]
    if not mine:
        return False
    g = shapely.union_all([shapely.set_precision(items[k].geometry, 0.1) for k in mine]).intersection(box); segs = parts(g)
    nodes = []

    def key(p):
        for q in nodes:
            if math.dist(p, q) < 0.05 * slot:
                return q
        nodes.append((float(p[0]), float(p[1]))); return nodes[-1]
    near = min(segs, key=lambda q: q.distance(c), default=None)
    if near is None:
        return False
    s = near.project(c); from shapely.ops import substring
    if 0.5 < s < near.length - 0.5:
        segs.remove(near); segs += [substring(near, 0, s), substring(near, s, near.length)]; src = key(near.interpolate(s).coords[0])
    else:
        src = key(near.coords[0] if s <= 0.5 else near.coords[-1])
    adj = defaultdict(list)
    for n, q in enumerate(segs):
        a, b = key(q.coords[0]), key(q.coords[-1]); adj[a].append((b, q.length, n)); adj[b].append((a, q.length, n))
    import heapq
    D = {src: 0.0}; back = {}; h = [(0.0, src)]
    while h:
        d, u = heapq.heappop(h)
        if d > D[u]:
            continue
        for v, w, n in adj[u]:
            if d + w < D.get(v, 1e18) - 1e-6:
                D[v] = d + w; back[v] = (u, n); heapq.heappush(h, (d + w, v))
    out = [p for p in adj if p in D and box.exterior.distance(Point(p)) < 2.0]; use = set()
    if not out:
        return False
    for p in out:
        while p != src:
            p, n = back[p]; use.add(n)
    if stem:  # stop where the way out no longer has a choice: the lap round the terminal goes altogether
        def cut_off(n):
            seen = {src}; todo = [src]
            while todo:
                u = todo.pop()
                for v, _, m in adj[u]:
                    if m != n and v not in seen:
                        seen.add(v); todo.append(v)
            return not any(p in seen for p in out)
        lap = {n for n in use if not cut_off(n)}
        if not lap or sum(segs[n].length for n in lap) > 14 * slot:
            return False
        keepers = use - lap; use = keepers
        # what still hangs together with a way out
        join = set(); todo = list(out)
        while todo:
            u = todo.pop()
            for v, _, m in adj[u]:
                if m in keepers and m not in join:
                    join.add(m); todo.append(v)
        use = join
        if not use:
            return False
    drop = [q for n, q in enumerate(segs) if n not in use and key(q.coords[0]) in D]
    if sum(q.length for q in drop) < 3 * slot:
        return False
    full = max(items[k].stroke_width for k in mine); tpl = max((items[k] for k in mine), key=lambda i: i.stroke_width)
    keep = [q for n, q in enumerate(segs) if n in use or key(q.coords[0]) not in D]; ws = [(items[k].geometry, items[k].stroke_width) for k in mine]
    for k in reversed(mine):
        i = items[k]; items[k:k + 1] = [replace(i, geometry=x) for x in parts(i.geometry.difference(box)) if x.length > 0.05 * slot]
    lost = shapely.union_all(drop)
    for q in keep:
        m = q.interpolate(0.5, normalized=True); w = max([w for z, w in ws if z.distance(m) < 0.3], default=full)
        items.append(replace(tpl, geometry=q, stroke_width=full if stem or m.distance(lost) < 8 * slot else w))
    return True


def drop_loops(items, M, routes, slot):
    for r in routes:
        for p in without_loops(merged([i.geometry for i in items if i.route == r]), M, slot):
            z = p.buffer(0.05 * slot, cap_style="flat")
            for k in range(len(items) - 1, -1, -1):
                i = items[k]
                if i.route == r and i.geometry.intersects(z):
                    items[k:k + 1] = [replace(i, geometry=x) for x in parts(i.geometry.difference(z)) if x.length > 0.05 * slot]


def apply(items, res, keep, disc, rts, partner):
    for k in range(len(items) - 1, -1, -1):
        i = items[k]
        if i.route in rts and i.geometry.intersects(disc):
            items[k:k + 1] = [replace(i, geometry=z) for z in parts(i.geometry.difference(disc)) if z.length > 1e-3]
    items += [replace(i, geometry=g) for i, g in keep if i.route in rts]
    plain = lambda i: {"interline": None} if hasattr(i, "interline") else {}
    by = defaultdict(list)
    for q, l in res.items():
        items.append(replace(q.tpl, geometry=l, stroke_width=q.w, **plain(q.tpl))); by[q.r].append((q, l))
    for r, z in by.items():
        for (q, l), (o, m) in zip(z, z[1:]):
            if math.dist(l.coords[0], m.coords[0]) > 1e-6:
                items.append(replace(q.tpl, geometry=LineString([l.coords[0], m.coords[0]]), **plain(q.tpl)))
