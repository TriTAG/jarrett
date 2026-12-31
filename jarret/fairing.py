"""PROTOTYPE: take small wobbles out of road centrelines before routes are laid out side by side.

One small linear program moves every node and vertex by at most ``limit`` slots so that routes
turn as little as possible in total. A true corner costs the same wherever it is, so it stays;
an S-shaped wobble costs two turns and disappears when it is narrower than the limit.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .graph import fullEdge


def fair_centrelines(graph, slot: float, station_catalog=None) -> int:
    # where one spacing is a real distance on the ground, smoothing would lose the line's true course
    limit = float(os.environ.get("FAIRLIM", "1.2")) * slot
    if limit > float(os.environ.get("FAIRMAXM", "1e9")):
        return 0
    ref = float(os.environ.get("FAIRREF", "150")) * slot  # length whose shift by one slot is worth one unit turn
    step = 2.5 * slot
    idx: dict = {}
    pos: list = []

    def var(key, xy):
        if key not in idx:
            idx[key] = len(pos)
            pos.append((float(xy[0]), float(xy[1])))
        return idx[key]

    chains = {}
    nodes_xy = defaultdict(list)
    edges = sorted({fullEdge(e[0]) for e in graph.edges if not graph.edges[e]["junction"]})
    for fe in edges:
        cs = [c[:2] for c in graph.edges[fe]["geom"].coords]
        nodes_xy[fe[0][0]].append(cs[0]); nodes_xy[fe[1][0]].append(cs[-1])
    for fe in edges:
        ed = graph.edges[fe]
        cs = [c[:2] for c in ed["geom"].coords]
        pts = [cs[0]]
        for a, b in zip(cs, cs[1:]):
            n = max(1, math.ceil(math.dist(a, b) / step))
            pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
        ids = []
        for k, p in enumerate(pts):
            if k in (0, len(pts) - 1):
                nd = fe[0][0] if k == 0 else fe[1][0]
                same = math.dist(p, nodes_xy[nd][0]) < 0.05 * slot
                key = ("n", nd) if same else ("e", fe, k)
            else:
                key = ("e", fe, k)
            ids.append(var(key, p))
        chains[fe] = ids
    P = np.array(pos)
    turns = []  # (a, b, c, weight): direction change at b on the way from a to c
    mass = np.zeros(len(P))
    for fe, ids in chains.items():
        w = max(1, len(graph.edges[fe]["routes"]))
        for a, b in zip(ids, ids[1:]):
            L = math.dist(P[a], P[b]); mass[a] += L / 2 * w; mass[b] += L / 2 * w
        turns += [(a, b, c, w) for a, b, c in zip(ids, ids[1:], ids[2:]) if len({a, b, c}) == 3]
    ties = []
    for e in graph.edges:
        ed = graph.edges[e]
        if not ed["junction"]:
            continue
        (n1, k1), (n2, k2) = e[0], e[1]
        f1, f2 = fullEdge(e[0]), fullEdge(e[1])
        if f1 == f2 or f1 not in chains or f2 not in chains:
            continue
        c1 = chains[f1] if f1[0] == e[0] else chains[f1][::-1]
        c2 = chains[f2] if f2[0] == e[1] else chains[f2][::-1]
        w = len(ed.get("routes", ())) + len(ed.get("interlines", ()))
        if not w or len(c1) < 2 or len(c2) < 2:
            continue
        if c1[0] == c2[0]:
            if len({c1[1], c1[0], c2[1]}) == 3:
                turns.append((c1[1], c1[0], c2[1], w))
        else:
            ties.append((c1[0], c2[0], w))
    shut = float(os.environ.get("FAIRSHUT", "0"))  # pull the ends of a link too short to show anything together
    pulls = []
    for fe, ids in chains.items():
        if shut and graph.edges[fe]["geom"].length < min(shut * slot, float(os.environ.get("SHUTM", "1e9"))) and ids[0] != ids[-1]:
            pulls.append((ids[0], ids[-1], float(os.environ.get("SHUTW", "1"))))
    stopw = float(os.environ.get("FAIRSTOP", "0"))  # roads that meet at a station move together
    if stopw and station_catalog is not None:
        for st in station_catalog.stations:
            c = np.array([st.x, st.y]); own = set(st.station_routes)
            conn = station_catalog.connecting_routes_for(st, max_dist=250.0) - own

            def closest(r):
                best = None
                for fe, ids in chains.items():
                    if r in graph.edges[fe]["routes"]:
                        d = np.hypot(*(P[ids] - c).T); k = int(d.argmin())
                        if best is None or d[k] < best[0]:
                            best = (float(d[k]), ids[k])
                return best if best and best[0] < 6.5 * slot + 100 else None

            near_own = [x for x in map(closest, sorted(own)) if x]
            if near_own:
                i = min(near_own)[1]
                for j in {x[1] for x in map(closest, sorted(conn)) if x} - {i}:
                    ties.append((i, j, stopw))
    ties += pulls
    n = len(P); m = len(turns); q = len(ties)
    if not m:
        return 0
    H = np.maximum(np.hypot(*(P[[t[0] for t in turns]] - P[[t[1] for t in turns]]).T), 0.15 * slot)
    K = np.maximum(np.hypot(*(P[[t[2] for t in turns]] - P[[t[1] for t in turns]]).T), 0.15 * slot)
    # vars: dx (n), dy (n), |dx|, |dy| (2n), turn x, turn y (2m), tie x, tie y (2q)
    keep = float(os.environ.get("FAIRKEEP", "0.6"))
    N = 4 * n + 2 * m + 2 * q
    c = np.concatenate([np.zeros(2 * n), np.tile(mass / ref / slot, 2), np.tile([t[3] for t in turns], 2),
                        np.tile([t[2] / slot for t in ties], 2)])
    r, cc, v, b = [], [], [], []

    def add(cols, vals, rhs):
        r.extend([len(b)] * len(cols)); cc.extend(cols); v.extend(vals); b.append(rhs)

    for ax in (0, 1):
        o = ax * n
        for i in range(n):
            for s in (1, -1):
                add((o + i, 2 * n + o + i), (s, -1), 0)
        for k, (i, j, l, _) in enumerate(turns):
            k0 = (P[l, ax] - P[j, ax]) / K[k] - (P[j, ax] - P[i, ax]) / H[k]  # slope out minus slope in
            for s in (1, -1):
                add((o + l, o + j, o + i, 4 * n + ax * m + k),
                    (s / K[k], -s * (1 / K[k] + 1 / H[k]), s / H[k], -1), -s * k0)
        for k, (i, j, _) in enumerate(ties):
            gap = P[i, ax] - P[j, ax] if k >= q - len(pulls) else 0.0
            for s in (1, -1):
                add((o + i, o + j, 4 * n + 2 * m + ax * q + k), (s, -s, -1), -s * gap)

    def hold(i, j, share):  # i and j keep at least this share of their distance
        u = P[j] - P[i]; D = np.linalg.norm(u); u = u / D
        add((j, i, n + j, n + i), (-u[0], u[0], -u[1], u[1]), (1 - share) * D)

    for ids in chains.values():  # no stretch folds back; short links may vanish
        for i, j in zip(ids, ids[1:]):
            D = math.dist(P[i], P[j])
            if D > slot and not (len(ids) == 2 and D < float(os.environ.get("FAIRLINK", "1")) * slot):
                hold(i, j, keep)
    if keep > 0:  # neighbouring roads and the two sides of a loop are not squeezed together
        owner = defaultdict(set)
        for fe, ids in chains.items():
            for i in ids:
                owner[i].add(fe)
        at = {fe: {chains[fe][0], chains[fe][-1]} for fe in chains}
        if os.environ.get("FAIRTOUCH", "1") == "1":  # roads that meet, or meet over a short link, may close up there
            grp = {}

            def find(x):
                while grp.setdefault(x, x) != x:
                    x = grp[x]
                return x

            for fe, ids in chains.items():
                if graph.edges[fe]["geom"].length < float(os.environ.get("FAIRLINK", "1")) * slot:
                    grp[find(ids[0])] = find(ids[-1])
            at = {fe: {find(x) for x in v_} for fe, v_ in at.items()}
            hop_len = float(os.environ.get("FAIRHOP", "0")) * slot  # and roads that converge a little further on
            if hop_len:
                step_to = defaultdict(set)
                for fe, v_ in at.items():
                    if graph.edges[fe]["geom"].length < hop_len:
                        for x in v_:
                            step_to[x] |= v_
                at = {fe: v_.union(*(step_to[x] for x in v_)) for fe, v_ in at.items()}
        else:
            at = {fe: {id(fe)} for fe in at}
        near = defaultdict(set)
        for fe, ids in chains.items():
            for i, j in zip(ids, ids[1:]):
                near[i].add(j); near[j].add(i)
        for i, j in cKDTree(P).query_pairs(float(os.environ.get("FAIRNEAR", "5")) * slot):
            if math.dist(P[i], P[j]) < 0.5 * slot:
                continue
            hop = near[i] | {b_ for a_ in near[i] for b_ in near[a_]}
            if j in hop or owner[i] & owner[j]:
                continue
            if any(at[f_] & at[g_] for f_ in owner[i] for g_ in owner[j]):
                continue
            if os.environ.get("FAIRROOM", "1") == "1":  # only as far apart as their lines need
                D = math.dist(P[i], P[j])
                room = (max(len(graph.edges[f_]["routes"]) for f_ in owner[i])
                        + max(len(graph.edges[f_]["routes"]) for f_ in owner[j])) / 2 * slot + 0.75 * slot
                hold(i, j, min(1.0, room / D))
            else:
                hold(i, j, keep)
    res = linprog(c, A_ub=csc_matrix((v, (r, cc)), shape=(len(b), N)), b_ub=b,
                  bounds=[(-limit, limit)] * (2 * n) + [(0, None)] * (2 * n + 2 * m + 2 * q), method="highs")
    if res.x is None:
        return 0
    out = res.x[: 2 * n].reshape(2, n).T
    Q = P + out
    for fe, ids in chains.items():
        g = LineString(Q[ids]).simplify(0.05 * slot)
        graph.edges[fe]["geom0"] = graph.edges[fe]["geom"]  # where the road really is
        if g.length > 1e-6:
            graph.edges[fe]["geom"] = g
    return int((np.hypot(*out.T) > 0.1 * slot).sum())
