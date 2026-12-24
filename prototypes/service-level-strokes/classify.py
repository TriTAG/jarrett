"""PROTOTYPE, throwaway. Service Level per route per Road Topology edge.

Approximates the rules decided in issues #6 and #12, well enough to style real maps.
"""
import bisect
import collections
import statistics

import numpy as np
from shapely.geometry import LineString, Point

F, A, P, I = "frequent", "all_day", "peak_only", "infrequent"
RANK = {F: 0, A: 1, P: 2, I: 3}
WINDOWS = [(7 * 60, 9 * 60), (9 * 60, 15 * 60), (15 * 60, 18.5 * 60)]
SHORT_M = 300.0
PAIR_M = 1000.0


def _secs(t):
    h, m, s = str(t).split(":")
    return int(h) * 60 + int(m) + int(s) / 60


def _key(u, v, i):
    return (u, v, i) if u <= v else (v, u, i)


def _gaps_ok(times, T):
    for a, b in WINDOWS:
        w = [t for t in times if a <= t <= b]
        if len(w) < 2:
            return False
        gaps = [y - x for x, y in zip(w, w[1:])]
        edge = [w[0] - a, b - w[-1]]
        if statistics.median(gaps) > 1.1 * T or max(gaps + edge) > 2.25 * T:
            return False
    return True


def _midday_ok(times):
    a, b = WINDOWS[1]
    w = [a] + [t for t in times if a <= t <= b] + [b]
    return len(w) > 2 and max(y - x for x, y in zip(w, w[1:])) <= 180


def level(dirs, T):
    dirs = [sorted(d) for d in dirs if d]
    if not dirs or not any(WINDOWS[0][0] <= t <= WINDOWS[2][1] for d in dirs for t in d):
        return I
    if all(_gaps_ok(d, T) for d in dirs):
        return F
    return A if all(_midday_ok(d) for d in dirs) else P


def classify(schedule, G, paths, utm, T, allowed):
    stops = {str(r.stop_id): utm(r.stop_lon, r.stop_lat) for r in schedule.stops.itertuples()}
    st = schedule.stop_times.sort_values(["trip_id", "stop_sequence"])
    trips = {str(t.trip_id): (str(t.route_id), str(t.shape_id), int(t.direction_id or 0))
             for t in schedule.trips.itertuples() if str(t.route_id) in allowed}
    pats = collections.defaultdict(list)
    for tid, g in st.groupby("trip_id", sort=False):
        tid = str(tid)
        if tid in trips and trips[tid][1] in paths:
            ok = g.departure_time.notna()
            pats[(trips[tid][0], trips[tid][1], trips[tid][2], tuple(map(str, g.stop_id[ok])))].append(
                (tid, [_secs(x) for x in g.departure_time[ok]]))
    geo = {}
    # passes[route][edge][direction] = {trip: time}
    passes = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    adj = collections.defaultdict(set)
    for (route, shape, d, seq), tl in pats.items():
        path = paths[shape]
        cum, pts, edges = 0.0, [], []
        for u, v, i in path:
            g = G[u][v][i]["geom"]
            c = list(g.coords)
            if pts:
                if Point(c[0]).distance(Point(pts[-1])) > Point(c[-1]).distance(Point(pts[-1])):
                    c.reverse()
            elif len(path) > 1:
                u2, v2, i2 = path[1]
                g2 = G[u2][v2][i2]["geom"]
                if g2.distance(Point(c[0])) < g2.distance(Point(c[-1])):
                    c.reverse()
            edges.append((_key(u, v, i), cum + g.length / 2))
            geo[_key(u, v, i)] = g
            cum += g.length
            pts += c
        line = LineString(pts)
        pos, last = [], 0.0
        n = len(seq)
        # monotone matching: nearest vertex sample at or after the previous stop
        samp = np.linspace(0, line.length, max(2, int(line.length / 25)))
        xy = np.array([line.interpolate(s).coords[0] for s in samp])
        cost = np.array([np.hypot(*(xy - np.array(stops[s])).T) for s in seq])
        acc = np.empty_like(cost)
        back = np.zeros(cost.shape, int)
        acc[0] = cost[0]
        for k in range(1, n):
            m = np.minimum.accumulate(acc[k - 1])
            idx = np.where(acc[k - 1] == m, np.arange(len(samp)), 0)
            back[k] = np.maximum.accumulate(idx)
            acc[k] = m + cost[k]
        j = int(acc[-1].argmin())
        pos = [0.0] * n
        for k in range(n - 1, -1, -1):
            pos[k] = samp[j]
            j = back[k][j]
        p = np.array(pos) + np.arange(n) * 1e-6
        for a, b in zip(edges, edges[1:]):
            if a[0] != b[0]:
                adj[route].add((a[0], b[0]))
        mids = np.array([m for _, m in edges])
        for tid, times in tl:
            tt = np.interp(mids, p, times)
            for (e, _), t in zip(edges, tt):
                passes[route][e][d].setdefault(tid, float(t))

    levels, summary = {}, {}
    for route, es in passes.items():
        mid = {e: geo[e].interpolate(0.5, normalized=True) for e in es}
        alldirs = {d for e in es.values() for d in e}
        by_dir = {d: [e for e in es if d in es[e]] for d in alldirs}
        full = {}
        for e, dd in es.items():
            full[e] = {d: dict(x) for d, x in dd.items()}
            for d in alldirs - set(dd):  # the other direction runs on another street
                c = [(mid[e].distance(geo[o]), o) for o in by_dir[d]]
                dist, o = min(c, key=lambda x: x[0])
                if dist < PAIR_M:
                    full[e][d] = dict(es[o][d])
        raw = {e: level([list(x.values()) for x in full[e].values()], T) for e in es}
        # stretches: join neighbours whose trips differ by at most 10% in every direction
        par = {e: e for e in es}

        def find(x):
            while par[x] != x:
                x = par[x]
            return x

        for a, b in adj[route]:
            same = all(
                len(set(full[a].get(d, ())) & set(full[b].get(d, ())))
                >= 0.9 * max(len(full[a].get(d, ())), len(full[b].get(d, ())), 1)
                for d in alldirs if full[a].get(d) or full[b].get(d))
            if same:
                par[find(a)] = find(b)
        comps = collections.defaultdict(list)
        for e in es:
            comps[find(e)].append(e)
        lv = {}
        for c in comps.values():
            tot = sum(geo[e].length for e in c)
            for L in (F, A, P, I):
                if sum(geo[e].length for e in c if raw[e] == L) >= 0.1 * tot:
                    break
            for e in c:
                lv[e] = L
        # short pieces take the neighbouring piece's level
        nb = collections.defaultdict(set)
        for a, b in adj[route]:
            nb[a].add(b)
            nb[b].add(a)
        for _ in range(4):
            seen, changed = set(), False
            for e0 in list(es):
                if e0 in seen:
                    continue
                comp, stack = [], [e0]
                seen.add(e0)
                while stack:
                    e = stack.pop()
                    comp.append(e)
                    for o in nb[e]:
                        if o not in seen and lv[o] == lv[e0]:
                            seen.add(o)
                            stack.append(o)
                if sum(geo[e].length for e in comp) < SHORT_M:
                    around = collections.Counter()
                    for e in comp:
                        for o in nb[e]:
                            if o not in comp:
                                around[lv[o]] += geo[o].length
                    if around:
                        L = around.most_common(1)[0][0]
                        for e in comp:
                            lv[e] = L
                        changed = True
            if not changed:
                break
        for e in es:
            levels[(route, e)] = lv[e]
        km = collections.Counter()
        for e in es:
            km[lv[e]] += geo[e].length / 1000
        busiest = max(es, key=lambda e: sum(len(x) for x in full[e].values()))
        summary[route] = (min(lv.values(), key=RANK.get), lv[busiest], {k: round(v, 1) for k, v in km.items()})
    return levels, summary
