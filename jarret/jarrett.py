"""CLI entrypoint and pipeline for generating simplified frequent transit maps."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path

import network_topology as nt
import networkx as nx
import numpy as np
import pyproj
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .graph import TransitGraph
from .gtfs import DEFAULT_CACHE_DIR, DEFAULT_FEED_URLS, get_shape_points, load_feeds
from .transitmap import SimpleMap
from .util import getDirection

_UTM17_CRS = pyproj.CRS.from_proj4("+proj=utm +zone=17 +ellps=WGS84")
_WGS84_TO_UTM17 = pyproj.Transformer.from_crs("EPSG:4326", _UTM17_CRS, always_xy=True)
_UTM17_TO_WGS84 = pyproj.Transformer.from_crs(_UTM17_CRS, "EPSG:4326", always_xy=True)


def getScheduleAndShapes(
    feeds=DEFAULT_FEED_URLS,
    roadsPath="Roads.geojson.json",
    cacheDir=DEFAULT_CACHE_DIR,
    refresh=False,
):
    """Load GTFS feeds, project shapes to UTM17, and extract terminals and roundabouts."""
    print("Loading GTFS...")
    schedule = load_feeds(feeds, dist_units="m", cache_dir=cacheDir, refresh=refresh)

    linestrings = {}
    terminals = []

    raw_shapes = get_shape_points(schedule)
    print("Calculating {} shapes...".format(len(raw_shapes)))
    for shape_id, shape_pts in raw_shapes.items():
        if len(shape_pts) < 2:
            continue
        points = [list(_WGS84_TO_UTM17.transform(lng, lat)) for lat, lng in shape_pts]
        linestring = LineString(points)
        linestrings[shape_id] = linestring
        for i in (0, -1):
            terminals.append(linestring.coords[i])

    terminals = [Point(p) for p in set(terminals)]

    roundabouts = []
    if roadsPath and Path(roadsPath).exists():
        print("Processing roundabouts...")
        with open(roadsPath, encoding="utf-8") as fp:
            roads = json.load(fp)
        for road in roads["features"]:
            props = road.get("properties") or {}
            if props.get("LifeStatus") == "Retired":
                continue
            if props.get("Roundabout") == "Yes" or props.get("CartoClass") == "Roundabout":
                geom = road.get("geometry")
                if not geom or not geom.get("coordinates"):
                    continue
                coord_lists = (
                    geom["coordinates"]
                    if geom["type"] == "MultiLineString"
                    else [geom["coordinates"]]
                )
                for coords in coord_lists:
                    lngs, lats = zip(*coords)
                    xs, ys = _WGS84_TO_UTM17.transform(lngs, lats)
                    roundabouts.append(LineString(list(zip(xs, ys))))

    return schedule, linestrings, terminals, roundabouts


def pruneShapeEndDefects(
    linestrings,
    minJumpLength=250.0,
    maxTailLength=250.0,
    endpointTolerance=30.0,
    minDeviation=50.0,
):
    """Trim defective straight-line shortcut jumps near the start or end of GTFS shapes.

    GTFS exporters occasionally fail to snap the first or last inter-stop segment of a
    shape to the street network and emit a single straight-line chord directly between
    two stops.  Such a chord has both endpoints on the existing transit network (within
    *endpointTolerance* metres of other shapes) while its interior cuts across empty
    space (at least *minDeviation* metres away from all other shapes) over at least
    *minJumpLength* metres within *maxTailLength* metres of a shape endpoint.
    """
    if len(linestrings) < 2:
        return dict(linestrings)

    sids = list(linestrings.keys())
    lss = [linestrings[sid] for sid in sids]
    tree = STRtree(lss)

    def _within_other(pt: Point, skip_idx: int, radius: float) -> bool:
        for cand_idx in tree.query(pt.buffer(radius)):
            j = int(cand_idx)
            if j != skip_idx and pt.distance(lss[j]) <= radius:
                return True
        return False

    cleaned = {}
    sample_ts = (0.2, 0.35, 0.5, 0.65, 0.8)

    for idx_s, sid in enumerate(sids):
        ls = lss[idx_s]
        coords = list(ls.coords)
        if len(coords) < 3:
            cleaned[sid] = ls
            continue

        clean = [coords[0]]
        for c in coords[1:]:
            if math.hypot(c[0] - clean[-1][0], c[1] - clean[-1][1]) > 1e-3:
                clean.append(c)
        if len(clean) < 3:
            cleaned[sid] = ls
            continue

        cum = [0.0]
        for i in range(len(clean) - 1):
            cum.append(
                cum[-1]
                + math.hypot(clean[i + 1][0] - clean[i][0], clean[i + 1][1] - clean[i][1])
            )
        total = cum[-1]

        def _is_defective_jump(i: int) -> bool:
            if cum[i + 1] - cum[i] < minJumpLength:
                return False
            p0, p1 = clean[i], clean[i + 1]
            if not _within_other(Point(p0), idx_s, endpointTolerance):
                return False
            if not _within_other(Point(p1), idx_s, endpointTolerance):
                return False
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            return any(
                not _within_other(Point(p0[0] + t * dx, p0[1] + t * dy), idx_s, minDeviation)
                for t in sample_ts
            )

        end_idx = len(clean)
        best_end_i = None
        for i in range(len(clean) - 2, 0, -1):
            suffix_len = total - cum[i + 1]
            if suffix_len > maxTailLength:
                break
            if suffix_len <= cum[i] and _is_defective_jump(i):
                best_end_i = i
        if best_end_i is not None and best_end_i >= 1:
            end_idx = best_end_i + 1

        start_idx = 0
        best_start_i = None
        for i in range(0, end_idx - 2):
            prefix_len = cum[i]
            if prefix_len > maxTailLength:
                break
            if prefix_len < total - cum[i + 1] and _is_defective_jump(i):
                best_start_i = i
        if best_start_i is not None and best_start_i + 1 <= end_idx - 2:
            start_idx = best_start_i + 1

        if start_idx > 0 or end_idx < len(clean):
            cleaned[sid] = LineString(clean[start_idx:end_idx])
        else:
            cleaned[sid] = ls

    return cleaned


def _dropped_end_lengths(raw_ls: LineString, clean_ls: LineString) -> tuple[float, float]:
    """Return ``(dropped_prefix_len, dropped_suffix_len)`` between *raw_ls* and *clean_ls*."""
    raw_coords = list(raw_ls.coords)
    c_start = clean_ls.coords[0]
    c_end = clean_ls.coords[-1]

    cum = [0.0]
    for i in range(len(raw_coords) - 1):
        cum.append(
            cum[-1]
            + math.hypot(
                raw_coords[i + 1][0] - raw_coords[i][0],
                raw_coords[i + 1][1] - raw_coords[i][1],
            )
        )
    total = cum[-1]

    drop_prefix = 0.0
    if math.hypot(c_start[0] - raw_coords[0][0], c_start[1] - raw_coords[0][1]) > 1e-3:
        for i, pt in enumerate(raw_coords):
            if math.hypot(pt[0] - c_start[0], pt[1] - c_start[1]) <= 1e-3:
                drop_prefix = cum[i]
                break
        else:
            drop_prefix = float(raw_ls.project(Point(c_start)))

    drop_suffix = 0.0
    if math.hypot(c_end[0] - raw_coords[-1][0], c_end[1] - raw_coords[-1][1]) > 1e-3:
        for i in range(len(raw_coords) - 1, -1, -1):
            pt = raw_coords[i]
            if math.hypot(pt[0] - c_end[0], pt[1] - c_end[1]) <= 1e-3:
                drop_suffix = total - cum[i]
                break
        else:
            drop_suffix = max(0.0, total - float(raw_ls.project(Point(c_end))))

    return drop_prefix, drop_suffix


def prunePathEndDefects(
    G,
    paths,
    rawLinestrings,
    cleanedLinestrings=None,
    maxCutSnapDist=60.0,
):
    """Trim matched paths corresponding to end-defects removed by :func:`pruneShapeEndDefects`.

    When topology and matched paths are loaded from a cache built on untrimmed shapes,
    this trims the defective prefix/suffix edges from each affected path and removes
    any topology edges that become unused as a result.
    """
    if cleanedLinestrings is None:
        cleanedLinestrings = pruneShapeEndDefects(rawLinestrings)

    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}
    dropped_undir: set[tuple[int, int, int]] = set()

    for sid, path in cleaned_paths.items():
        if not path or sid not in rawLinestrings or sid not in cleanedLinestrings:
            continue
        raw_ls = rawLinestrings[sid]
        clean_ls = cleanedLinestrings[sid]
        drop_prefix, drop_suffix = _dropped_end_lengths(raw_ls, clean_ls)

        if drop_suffix > 1e-3 and path:
            cut_x, cut_y = clean_ls.coords[-1]
            end_node = path[-1][1]
            end_dist = math.hypot(G.nodes[end_node]["x"] - cut_x, G.nodes[end_node]["y"] - cut_y)
            if end_dist > maxCutSnapDist:
                dropped_len = 0.0
                best_k = None
                best_score = None
                for k in range(len(path) - 1, 0, -1):
                    u, v, ek = path[k]
                    dropped_len += G[u][v][ek]["geom"].length
                    node = path[k - 1][1]
                    d_pt = math.hypot(G.nodes[node]["x"] - cut_x, G.nodes[node]["y"] - cut_y)
                    if d_pt <= maxCutSnapDist:
                        score = (abs(dropped_len - drop_suffix), d_pt)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_k = k
                if best_k is not None:
                    for u, v, ek in path[best_k:]:
                        dropped_undir.add((min(u, v), max(u, v), ek))
                    path = path[:best_k]

        if drop_prefix > 1e-3 and path:
            cut_x, cut_y = clean_ls.coords[0]
            start_node = path[0][0]
            start_dist = math.hypot(
                G.nodes[start_node]["x"] - cut_x, G.nodes[start_node]["y"] - cut_y
            )
            if start_dist > maxCutSnapDist:
                dropped_len = 0.0
                best_k = None
                best_score = None
                for k in range(1, len(path)):
                    u, v, ek = path[k - 1]
                    dropped_len += G[u][v][ek]["geom"].length
                    node = path[k][0]
                    d_pt = math.hypot(G.nodes[node]["x"] - cut_x, G.nodes[node]["y"] - cut_y)
                    if d_pt <= maxCutSnapDist:
                        score = (abs(dropped_len - drop_prefix), d_pt)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_k = k
                if best_k is not None:
                    for u, v, ek in path[:best_k]:
                        dropped_undir.add((min(u, v), max(u, v), ek))
                    path = path[best_k:]

        cleaned_paths[sid] = path

    if dropped_undir:
        used_undir = {
            (min(u, v), max(u, v), ek)
            for p in cleaned_paths.values()
            for u, v, ek in p
        }
        for u, v, ek in dropped_undir - used_undir:
            if G.has_edge(u, v, key=ek):
                G.remove_edge(u, v, key=ek)
            if G.has_edge(v, u, key=ek):
                G.remove_edge(v, u, key=ek)
        G.remove_nodes_from(list(nx.isolates(G)))

    return G, cleaned_paths


def pruneSpuriousReversals(paths, G, routeLines, maxDistToTurnaround=40.0, minTurnaroundLength=80.0):
    """Strip spurious ``u -> v -> u`` backtracking bounces from matched paths.

    Preserves legitimate out-and-back segments when the raw GTFS shape passes
    within *maxDistToTurnaround* metres of node ``v`` and the segment is at least
    *minTurnaroundLength* metres long.
    """
    cleaned = {}
    for shape_id, path in paths.items():
        seq = list(path)
        ls = routeLines.get(shape_id)
        changed = True
        while changed and len(seq) >= 2:
            changed = False
            for i in range(len(seq) - 1):
                u1, v1, _ = seq[i]
                u2, v2, _ = seq[i + 1]
                if u1 == v2 and v1 == u2:
                    elen = G[u1][v1][seq[i][2]]["geom"].length
                    vx, vy = G.nodes[v1]["x"], G.nodes[v1]["y"]
                    d_to_v = ls.distance(Point(vx, vy)) if ls is not None else float("inf")
                    if d_to_v >= maxDistToTurnaround or elen < minTurnaroundLength:
                        del seq[i : i + 2]
                        changed = True
                        break
        cleaned[shape_id] = seq
    return cleaned


def unpinchParallelCorridorBridges(G, paths, maxBridgeLength=30.0, minParallelDot=0.85):
    """Unpinch short spurious bridge edges fusing two parallel divided-highway carriageways.

    When two degree-3 nodes ``u`` and ``v`` are joined by a short bridge edge and every
    matched path traversing ``u`` or ``v`` splits cleanly into two non-crossing, nearly
    parallel through-pairs ``(a1, b1)`` and ``(a2, b2)`` (with no cross-traffic or
    turns between ``a1/a2`` or ``b1/b2``), remove the pinch bridge and connect ``a1<->b1``
    and ``a2<->b2`` directly.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    candidates = []
    seen = set()
    for u, v, k, ed in G.edges(keys=True, data=True):
        if u >= v or (u, v) in seen:
            continue
        seen.add((u, v))
        if ed["geom"].length > maxBridgeLength:
            continue
        if G.out_degree(u) != 3 or G.out_degree(v) != 3:
            continue
        if len(G[u]) != 3 or len(G[v]) != 3:
            continue
        candidates.append((u, v))

    for u, v in candidates:
        if u not in G or v not in G:
            continue
        if G.out_degree(u) != 3 or G.out_degree(v) != 3 or not G.has_edge(u, v):
            continue
        u_other = [n for n in G[u] if n != v]
        v_other = [n for n in G[v] if n != u]
        if len(u_other) != 2 or len(v_other) != 2 or set(u_other) & set(v_other):
            continue

        pairs = set()
        valid = True
        for path in cleaned_paths.values():
            if not path:
                continue
            if path[0][0] in (u, v) or path[-1][1] in (u, v):
                valid = False
                break
            for idx, (a, b, _) in enumerate(path):
                if (a, b) == (u, v):
                    if idx == 0 or idx == len(path) - 1:
                        valid = False
                        break
                    prev_u, next_v = path[idx - 1][0], path[idx + 1][1]
                    if prev_u not in u_other or next_v not in v_other:
                        valid = False
                        break
                    pairs.add((prev_u, next_v))
                elif (a, b) == (v, u):
                    if idx == 0 or idx == len(path) - 1:
                        valid = False
                        break
                    prev_v, next_u = path[idx - 1][0], path[idx + 1][1]
                    if next_u not in u_other or prev_v not in v_other:
                        valid = False
                        break
                    pairs.add((next_u, prev_v))
                elif b == u and (idx + 1 >= len(path) or path[idx + 1][1] != v):
                    valid = False
                    break
                elif b == v and (idx + 1 >= len(path) or path[idx + 1][1] != u):
                    valid = False
                    break
            if not valid:
                break

        if not valid or len(pairs) != 2:
            continue
        (a1, b1), (a2, b2) = sorted(pairs)
        if a1 == a2 or b1 == b2:
            continue
        if G.has_edge(a1, b1) or G.has_edge(a2, b2):
            continue

        p_a1 = np.array([G.nodes[a1]["x"], G.nodes[a1]["y"]], dtype=float)
        p_b1 = np.array([G.nodes[b1]["x"], G.nodes[b1]["y"]], dtype=float)
        p_a2 = np.array([G.nodes[a2]["x"], G.nodes[a2]["y"]], dtype=float)
        p_b2 = np.array([G.nodes[b2]["x"], G.nodes[b2]["y"]], dtype=float)
        v1 = p_b1 - p_a1
        v2 = p_b2 - p_a2
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            continue
        if abs(float(np.dot(v1 / n1, v2 / n2))) < minParallelDot:
            continue

        ls1 = LineString([tuple(p_a1), tuple(p_b1)])
        ls2 = LineString([tuple(p_a2), tuple(p_b2)])
        if ls1.intersects(ls2):
            continue

        for src, dst, ls in ((a1, b1, ls1), (a2, b2, ls2)):
            G.add_edge(src, dst, key=0, geom=ls, length=ls.length, terminal=False)
            ls_rev = LineString(list(reversed(ls.coords)))
            G.add_edge(dst, src, key=0, geom=ls_rev, length=ls_rev.length, terminal=False)

        replace_fwd = {(a1, u, v, b1): (a1, b1, 0), (a2, u, v, b2): (a2, b2, 0)}
        replace_rev = {(b1, v, u, a1): (b1, a1, 0), (b2, v, u, a2): (b2, a2, 0)}
        for sid, path in cleaned_paths.items():
            new_path = []
            i = 0
            n = len(path)
            while i < n:
                if i + 2 < n:
                    quad = (path[i][0], path[i][1], path[i + 1][1], path[i + 2][1])
                    if path[i + 1][0] == path[i][1] and path[i + 2][0] == path[i + 1][1]:
                        if quad in replace_fwd:
                            new_path.append(replace_fwd[quad])
                            i += 3
                            continue
                        if quad in replace_rev:
                            new_path.append(replace_rev[quad])
                            i += 3
                            continue
                new_path.append(path[i])
                i += 1
            cleaned_paths[sid] = new_path

        G.remove_nodes_from([u, v])

    return G, cleaned_paths


def collapseParallelTransitBypasses(
    G,
    paths,
    schedule=None,
    minLength=50.0,
    maxLength=300.0,
    maxMidDist=45.0,
    minMultiRatio=0.5,
):
    """Merge short single-route parallel bypasses onto their adjacent multi-route street.

    When a transit-only right-of-way (e.g. the ION track beside Courtland Ave at
    Block Line Station) separates by <= *maxMidDist* metres from a parallel
    multi-route street corridor for <= *maxLength* metres and rejoins at both ends,
    reroute the bypass shapes onto the parallel corridor and drop the bypass edge.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_route: dict[str, str] = {}
    if (
        schedule is not None
        and getattr(schedule, "trips", None) is not None
        and not schedule.trips.empty
    ):
        trips = schedule.trips[["shape_id", "route_id"]].dropna().drop_duplicates()
        for row in trips.itertuples(index=False):
            shape_to_route[str(row.shape_id)] = str(row.route_id)

    U = nx.Graph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if d.get("terminal") or u >= v:
            continue
        length = float(d["geom"].length)
        if not U.has_edge(u, v) or length < U[u][v]["length"]:
            U.add_edge(u, v, key=k, geom=d["geom"], length=length, routes=set())

    for sid, p in cleaned_paths.items():
        r = shape_to_route.get(sid, sid)
        for u, v, _ in p:
            a, b = (u, v) if u < v else (v, u)
            if U.has_edge(a, b):
                U[a][b]["routes"].add(r)

    def _cancel_backtracks(seq):
        stack = []
        for edge in seq:
            if stack and stack[-1][0] == edge[1] and stack[-1][1] == edge[0]:
                stack.pop()
            else:
                stack.append(edge)
        return stack

    candidates = [
        (u, v, d)
        for u, v, d in U.edges(data=True)
        if len(d["routes"]) == 1 and minLength <= d["length"] <= maxLength
    ]

    for u, v, d in candidates:
        if not U.has_edge(u, v) or not G.has_edge(u, v):
            continue
        r_only = next(iter(d["routes"]))
        U_tmp = U.copy()
        U_tmp.remove_edge(u, v)
        try:
            alt = nx.shortest_path(U_tmp, u, v, weight="length")
            alt_len = nx.shortest_path_length(U_tmp, u, v, weight="length")
        except nx.NetworkXNoPath:
            continue
        if alt_len > d["length"] * 1.6 + 60.0:
            continue

        alt_coords = []
        multi_len = 0.0
        alt_edges_fwd = []
        valid_alt = True
        for a, b in zip(alt[:-1], alt[1:]):
            if not G.has_edge(a, b):
                valid_alt = False
                break
            k_ab = next(iter(G[a][b]))
            alt_edges_fwd.append((a, b, k_ab))
            ed = U[a][b]
            if len(ed["routes"] - {r_only}) >= 2:
                multi_len += ed["length"]
            pts = list(ed["geom"].coords)
            if alt_coords and (
                math.hypot(pts[0][0] - alt_coords[-1][0], pts[0][1] - alt_coords[-1][1])
                > math.hypot(pts[-1][0] - alt_coords[-1][0], pts[-1][1] - alt_coords[-1][1])
            ):
                pts.reverse()
            alt_coords.extend(pts)

        if not valid_alt or multi_len < minMultiRatio * d["length"] or len(alt_coords) < 2:
            continue

        alt_ls = LineString(alt_coords)
        mid = d["geom"].interpolate(0.5, normalized=True)
        if alt_ls.distance(mid) > maxMidDist:
            continue

        alt_edges_rev = []
        for a, b in zip(reversed(alt[1:]), reversed(alt[:-1])):
            if not G.has_edge(a, b):
                valid_alt = False
                break
            alt_edges_rev.append((a, b, next(iter(G[a][b]))))
        if not valid_alt:
            continue

        for sid, p in cleaned_paths.items():
            if not any((a, b) in ((u, v), (v, u)) for a, b, _ in p):
                continue
            new_p = []
            for a, b, k in p:
                if (a, b) == (u, v):
                    new_p.extend(alt_edges_fwd)
                elif (a, b) == (v, u):
                    new_p.extend(alt_edges_rev)
                else:
                    new_p.append((a, b, k))
            cleaned_paths[sid] = _cancel_backtracks(new_p)

        for a, b in ((u, v), (v, u)):
            if G.has_edge(a, b):
                G.remove_edges_from([(a, b, k) for k in list(G[a][b])])
        U.remove_edge(u, v)

        # Straighten any Voronoi zigzag along the degree-2 interior of *alt* so the
        # merged corridor runs smoothly without stair-step kinks.
        i_start = 0
        while i_start < len(alt) - 2:
            if alt[i_start] not in G:
                i_start += 1
                continue
            j_end = i_start + 1
            while j_end < len(alt) - 1 and alt[j_end] in G and len(G[alt[j_end]]) == 2:
                j_end += 1
            if j_end - i_start >= 2 and alt[j_end] in G:
                chain = alt[i_start : j_end + 1]
                p_a = np.array([G.nodes[chain[0]]["x"], G.nodes[chain[0]]["y"]], dtype=float)
                p_b = np.array([G.nodes[chain[-1]]["x"], G.nodes[chain[-1]]["y"]], dtype=float)
                chord = p_b - p_a
                chord_len = float(np.linalg.norm(chord))
                if chord_len > 20.0:
                    u_c = chord / chord_len
                    projs = []
                    ok = True
                    for mid_n in chain[1:-1]:
                        pm = np.array([G.nodes[mid_n]["x"], G.nodes[mid_n]["y"]], dtype=float)
                        rel = pm - p_a
                        t_m = float(np.dot(rel, u_c))
                        perp = float(np.linalg.norm(rel - t_m * u_c))
                        if perp > 15.0 or t_m <= 1.0 or t_m >= chord_len - 1.0:
                            ok = False
                            break
                        projs.append((mid_n, t_m))
                    if ok and all(projs[k][1] < projs[k + 1][1] for k in range(len(projs) - 1)):
                        for mid_n, t_m in projs:
                            p_new = p_a + t_m * u_c
                            G.nodes[mid_n]["x"] = float(p_new[0])
                            G.nodes[mid_n]["y"] = float(p_new[1])
                        for a_c, b_c in zip(chain[:-1], chain[1:]):
                            pa = (G.nodes[a_c]["x"], G.nodes[a_c]["y"])
                            pb = (G.nodes[b_c]["x"], G.nodes[b_c]["y"])
                            ls_ab = LineString([pa, pb])
                            ls_ba = LineString([pb, pa])
                            if G.has_edge(a_c, b_c):
                                for k_c in G[a_c][b_c]:
                                    G[a_c][b_c][k_c]["geom"] = ls_ab
                                    G[a_c][b_c][k_c]["length"] = ls_ab.length
                            if G.has_edge(b_c, a_c):
                                for k_c in G[b_c][a_c]:
                                    G[b_c][a_c][k_c]["geom"] = ls_ba
                                    G[b_c][a_c][k_c]["length"] = ls_ba.length
            i_start = j_end

    G.remove_nodes_from(list(nx.isolates(G)))
    return G, cleaned_paths


def mergeColinearPassthroughs(G, paths, maxTurnDeg=30.0, maxSpanDeg=45.0):
    """Strip unused terminal stubs and merge gentle degree-2 pass-through nodes.

    Nodes where any matched path starts, ends, branches, or reverses are kept
    intact, as are street corners exceeding *maxTurnDeg* locally or *maxSpanDeg*
    end-to-end across the merged edge.
    """
    G = G.copy()
    term_edges = [
        (u, v, k)
        for u, v, k, d in G.edges(keys=True, data=True)
        if d.get("terminal")
    ]
    G.remove_edges_from(term_edges)
    G.remove_nodes_from(list(nx.isolates(G)))

    cleaned_paths = {sid: list(p) for sid, p in paths.items()}
    cos_turn = math.cos(math.radians(maxTurnDeg))
    cos_span = math.cos(math.radians(maxSpanDeg))

    changed = True
    while changed:
        changed = False
        pinned = set()
        used_nodes = set()
        for p in cleaned_paths.values():
            if not p:
                continue
            pinned.add(p[0][0])
            pinned.add(p[-1][1])
            for e in p:
                used_nodes.add(e[0])
                used_nodes.add(e[1])
            for (u1, v1, _), (u2, v2, _) in zip(p[:-1], p[1:]):
                if v1 != u2 or u1 == v2:
                    pinned.add(v1)

        for w in list(G.nodes()):
            if w in pinned or w not in used_nodes:
                continue
            nbrs = set(G.successors(w)) | set(G.predecessors(w))
            if len(nbrs) != 2 or w in nbrs:
                continue
            n1, n2 = tuple(nbrs)
            if (
                len(G[n1].get(w, {})) != 1
                or len(G[w].get(n2, {})) != 1
                or len(G[n2].get(w, {})) != 1
                or len(G[w].get(n1, {})) != 1
            ):
                continue
            if G.has_edge(n1, n2) or G.has_edge(n2, n1):
                continue

            g1 = G[n1][w][next(iter(G[n1][w]))]["geom"]
            g2 = G[w][n2][next(iter(G[w][n2]))]["geom"]
            _, d1_in = getDirection(g1, False)
            _, d2_in = getDirection(g2, True)
            if float(np.dot(-d1_in, d2_in)) < cos_turn:
                continue
            _, d1_start = getDirection(g1, True)
            _, d2_end = getDirection(g2, False)
            if float(np.dot(d1_start, -d2_end)) < cos_span:
                continue

            coords_12 = list(g1.coords) + list(g2.coords)[1:]
            ls_12 = LineString(coords_12)
            ls_21 = LineString(list(reversed(coords_12)))
            G.add_edge(n1, n2, key=0, geom=ls_12, length=ls_12.length, terminal=False)
            G.add_edge(n2, n1, key=0, geom=ls_21, length=ls_21.length, terminal=False)
            G.remove_node(w)

            for sid, p in cleaned_paths.items():
                new_p = []
                idx = 0
                while idx < len(p):
                    if (
                        idx + 1 < len(p)
                        and p[idx][0] == n1
                        and p[idx][1] == w
                        and p[idx + 1][0] == w
                        and p[idx + 1][1] == n2
                    ):
                        new_p.append((n1, n2, 0))
                        idx += 2
                    elif (
                        idx + 1 < len(p)
                        and p[idx][0] == n2
                        and p[idx][1] == w
                        and p[idx + 1][0] == w
                        and p[idx + 1][1] == n1
                    ):
                        new_p.append((n2, n1, 0))
                        idx += 2
                    else:
                        new_p.append(p[idx])
                        idx += 1
                cleaned_paths[sid] = new_p
            changed = True
            break

    return G, cleaned_paths


def collapseTerminalStations(
    G,
    paths,
    schedule=None,
    minRoutes=3,
    clusterDist=180.0,
    localRadius=110.0,
    maxCyclePerimeter=400.0,
    spurRadius=60.0,
    minOffsetForT=25.0,
    minStemLength=160.0,
):
    """Collapse two-sided multi-route terminal loops into a central hub or T-stub.

    Bus terminals built around two sides of a building (with two boundary
    portals) often have routes looping around both sides and terminating at
    separate bus-bay nodes, producing tangled overlapping paths. This detects
    compact cyclic zones with at least *minRoutes* distinct terminating routes
    and exactly two boundary portals.

    - When the terminal bays sit inline with the two portals (perpendicular
      offset < *minOffsetForT*), the interior loop is replaced by a single
      central hub node ``H`` connected to both portals (``p0 -- H -- p1``).
    - When the terminal bays are offset off the street spine (perpendicular
      offset >= *minOffsetForT*), the interior loop is replaced by a T-junction
      node ``J`` on ``p0 -- p1`` with a perpendicular station stub ``J -- H``
      of length at least *minStemLength*, and all routes serving the zone are
      routed into ``H``.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_routes: dict[str, set[str]] = {}
    if (
        schedule is not None
        and getattr(schedule, "trips", None) is not None
        and not schedule.trips.empty
    ):
        trips = schedule.trips[["shape_id", "route_id"]].dropna().drop_duplicates()
        for row in trips.itertuples(index=False):
            shape_to_routes.setdefault(str(row.shape_id), set()).add(str(row.route_id))

    # Build an undirected weighted simple graph from non-terminal road edges.
    U = nx.Graph()
    for u, v, _, d in G.edges(keys=True, data=True):
        if d.get("terminal"):
            continue
        if u <= v:
            length = d["geom"].length
            if not U.has_edge(u, v) or length < U[u][v]["length"]:
                U.add_edge(u, v, length=length)

    term_routes_at_node: dict[int, set[str]] = {}
    for sid, p in cleaned_paths.items():
        if not p:
            continue
        routes = shape_to_routes.get(sid, {sid})
        for node in (p[0][0], p[-1][1]):
            if node in U:
                term_routes_at_node.setdefault(node, set()).update(routes)

    term_nodes = list(term_routes_at_node)
    cluster_g = nx.Graph()
    cluster_g.add_nodes_from(term_nodes)
    for n in term_nodes:
        dists = nx.single_source_dijkstra_path_length(
            U, n, cutoff=clusterDist, weight="length"
        )
        for m in dists:
            if m in term_routes_at_node and m > n:
                cluster_g.add_edge(n, m)

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1
    collapsed_nodes: set[int] = set()

    for comp in nx.connected_components(cluster_g):
        comp_routes = set()
        for n in comp:
            comp_routes |= term_routes_at_node[n]
        if len(comp_routes) < minRoutes:
            continue

        near: set[int] = set()
        for n in comp:
            if n in U:
                dists = nx.single_source_dijkstra_path_length(
                    U, n, cutoff=localRadius, weight="length"
                )
                near.update(dists)
        sub = U.subgraph(near)
        cycles = [
            cyc
            for cyc in nx.minimum_cycle_basis(sub)
            if sum(U[a][b]["length"] for a, b in zip(cyc, cyc[1:] + [cyc[0]]))
            <= maxCyclePerimeter
            and (set(cyc) & comp)
        ]
        if not cycles:
            continue

        zone: set[int] = set()
        for cyc in cycles:
            zone.update(cyc)
        for n in comp:
            if n in zone or n not in sub:
                continue
            best_path = None
            for z in zone:
                if z not in sub:
                    continue
                try:
                    sp = nx.shortest_path(sub, n, z, weight="length")
                    sp_len = sum(U[a][b]["length"] for a, b in zip(sp[:-1], sp[1:]))
                    if sp_len <= spurRadius and (
                        best_path is None or sp_len < best_path[0]
                    ):
                        best_path = (sp_len, sp)
                except nx.NetworkXNoPath:
                    pass
            if best_path is not None:
                zone.update(best_path[1])

        for zcomp in list(nx.connected_components(U.subgraph(zone))):
            if zcomp & collapsed_nodes or not (zcomp <= set(G.nodes)):
                continue
            z_routes = set()
            for n in zcomp:
                z_routes |= term_routes_at_node.get(n, set())
            if len(z_routes) < minRoutes:
                continue

            portals = sorted(
                n for n in zcomp if any(nbr not in zcomp for nbr in U.neighbors(n))
            )
            # Only collapse two-sided terminal loops (2 portals) into a single
            # straight spine p0 -- H -- p1; multi-portal (>2) hubs create
            # high-degree star junctions with acute angles.
            if len(portals) != 2:
                continue
            interior = zcomp - set(portals)
            if not interior:
                continue

            p0, p1 = portals
            x0, y0 = G.nodes[p0]["x"], G.nodes[p0]["y"]
            x1, y1 = G.nodes[p1]["x"], G.nodes[p1]["y"]
            dx, dy = x1 - x0, y1 - y0
            spine_len = math.hypot(dx, dy)

            use_t = False
            if spine_len > 1e-6 and minOffsetForT is not None:
                ux, uy = dx / spine_len, dy / spine_len
                nx_v, ny_v = -uy, ux
                z_terms = [n for n in zcomp if n in term_routes_at_node]
                cx = sum(G.nodes[n]["x"] for n in z_terms) / len(z_terms)
                cy = sum(G.nodes[n]["y"] for n in z_terms) / len(z_terms)
                along = (cx - x0) * ux + (cy - y0) * uy
                perp = (cx - x0) * nx_v + (cy - y0) * ny_v
                use_t = abs(perp) >= minOffsetForT

            collapsed_nodes.update(zcomp)
            internal_edges = [
                (u, v, k)
                for u, v, k in G.edges(keys=True)
                if u in zcomp and v in zcomp
            ]
            G.remove_edges_from(internal_edges)
            G.remove_nodes_from(interior)

            if not use_t:
                hx = 0.5 * (x0 + x1)
                hy = 0.5 * (y0 + y1)
                hub = next_id
                next_id += 1
                junc = hub
                G.add_node(hub, x=hx, y=hy)

                for portal in portals:
                    px, py = G.nodes[portal]["x"], G.nodes[portal]["y"]
                    ls_ph = LineString([(px, py), (hx, hy)])
                    ls_hp = LineString([(hx, hy), (px, py)])
                    G.add_edge(
                        portal, hub, key=0, geom=ls_ph, length=ls_ph.length, terminal=False
                    )
                    G.add_edge(
                        hub, portal, key=0, geom=ls_hp, length=ls_hp.length, terminal=False
                    )
            else:
                t_clamped = max(0.25 * spine_len, min(0.75 * spine_len, along))
                jx = x0 + t_clamped * ux
                jy = y0 + t_clamped * uy
                stem_len = max(abs(perp), minStemLength)
                sign = 1.0 if perp >= 0 else -1.0
                hx = jx + sign * stem_len * nx_v
                hy = jy + sign * stem_len * ny_v

                junc = next_id
                hub = next_id + 1
                next_id += 2
                G.add_node(junc, x=jx, y=jy)
                G.add_node(hub, x=hx, y=hy)

                for portal in portals:
                    px, py = G.nodes[portal]["x"], G.nodes[portal]["y"]
                    ls_pj = LineString([(px, py), (jx, jy)])
                    ls_jp = LineString([(jx, jy), (px, py)])
                    G.add_edge(
                        portal, junc, key=0, geom=ls_pj, length=ls_pj.length, terminal=False
                    )
                    G.add_edge(
                        junc, portal, key=0, geom=ls_jp, length=ls_jp.length, terminal=False
                    )

                ls_jh = LineString([(jx, jy), (hx, hy)])
                ls_hj = LineString([(hx, hy), (jx, jy)])
                G.add_edge(
                    junc, hub, key=0, geom=ls_jh, length=ls_jh.length, terminal=False
                )
                G.add_edge(
                    hub, junc, key=0, geom=ls_hj, length=ls_hj.length, terminal=False
                )

            for sid, path in cleaned_paths.items():
                if not path:
                    continue
                if not any(u in zcomp or v in zcomp for u, v, _ in path):
                    continue
                new_p = []
                idx = 0
                m = len(path)
                while idx < m:
                    u, v, k = path[idx]
                    if u in zcomp and v in zcomp:
                        run_start = u
                        j = idx
                        while j < m and path[j][0] in zcomp and path[j][1] in zcomp:
                            j += 1
                        run_end = path[j - 1][1]
                        starts_in = idx == 0
                        ends_in = j == m
                        if starts_in and ends_in:
                            pass
                        elif starts_in:
                            if use_t:
                                new_p.append((hub, junc, 0))
                                new_p.append((junc, run_end, 0))
                            else:
                                new_p.append((hub, run_end, 0))
                        elif ends_in:
                            if use_t:
                                new_p.append((run_start, junc, 0))
                                new_p.append((junc, hub, 0))
                            else:
                                new_p.append((run_start, hub, 0))
                        else:
                            if use_t:
                                new_p.append((run_start, junc, 0))
                                new_p.append((junc, hub, 0))
                                new_p.append((hub, junc, 0))
                                new_p.append((junc, run_end, 0))
                            else:
                                new_p.append((run_start, hub, 0))
                                new_p.append((hub, run_end, 0))
                        idx = j
                    else:
                        new_p.append((u, v, k))
                        idx += 1
                cleaned_paths[sid] = new_p

    return G, cleaned_paths


def collapseMultiPortalTerminals(
    G,
    paths,
    schedule=None,
    minRoutes=9,
    minPortals=3,
    clusterDist=180.0,
    euclidClusterDist=80.0,
    localRadius=250.0,
    maxCyclePerimeter=900.0,
    adjCyclePerimeter=400.0,
    spurRadius=60.0,
    platformHalfLength=100.0,
    closePortalDist=55.0,
):
    """Collapse multi-portal all-terminating transit hubs into a mated parallel platform.

    Large multi-portal bus/rail interchanges (e.g. Fairway Station) often have
    buses looping around mall perimeter roads to reach separate bays, creating
    dense crossing webs. When a compact multi-cycle terminal complex has at
    least *minRoutes* terminating routes, at least *minPortals* boundary portals,
    and zero through-running shapes, this replaces the interior with a three-node
    parallel platform ``W -- M -- E`` aligned with the rail/major corridor axis.
    Routes from opposite sides of the hub meet head-to-head at midpoint ``M``.
    """
    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    shape_to_routes: dict[str, set[str]] = {}
    rail_routes: set[str] = set()
    if (
        schedule is not None
        and getattr(schedule, "trips", None) is not None
        and not schedule.trips.empty
    ):
        trips = schedule.trips[["shape_id", "route_id"]].dropna().drop_duplicates()
        for row in trips.itertuples(index=False):
            shape_to_routes.setdefault(str(row.shape_id), set()).add(str(row.route_id))
    if (
        schedule is not None
        and getattr(schedule, "routes", None) is not None
        and not schedule.routes.empty
        and "route_type" in schedule.routes.columns
    ):
        for row in schedule.routes[["route_id", "route_type"]].dropna().itertuples(index=False):
            try:
                if int(row.route_type) in (0, 1, 2):
                    rail_routes.add(str(row.route_id))
            except (TypeError, ValueError):
                pass

    U = nx.Graph()
    for u, v, _, d in G.edges(keys=True, data=True):
        if d.get("terminal"):
            continue
        if u <= v:
            length = d["geom"].length
            if not U.has_edge(u, v) or length < U[u][v]["length"]:
                U.add_edge(u, v, length=length)

    term_routes_at_node: dict[int, set[str]] = {}
    for sid, p in cleaned_paths.items():
        if not p:
            continue
        routes = shape_to_routes.get(sid, {sid})
        for node in (p[0][0], p[-1][1]):
            if node in U:
                term_routes_at_node.setdefault(node, set()).update(routes)

    term_nodes = list(term_routes_at_node)
    cluster_g = nx.Graph()
    cluster_g.add_nodes_from(term_nodes)
    for n in term_nodes:
        dists = nx.single_source_dijkstra_path_length(
            U, n, cutoff=clusterDist, weight="length"
        )
        for m in dists:
            if m in term_routes_at_node and m > n:
                cluster_g.add_edge(n, m)
    if euclidClusterDist > 0:
        for i in range(len(term_nodes)):
            n = term_nodes[i]
            xn, yn = G.nodes[n]["x"], G.nodes[n]["y"]
            for j in range(i + 1, len(term_nodes)):
                m = term_nodes[j]
                if math.hypot(xn - G.nodes[m]["x"], yn - G.nodes[m]["y"]) <= euclidClusterDist:
                    cluster_g.add_edge(n, m)

    def _add_bi_edge(u: int, v: int) -> None:
        p1 = (G.nodes[u]["x"], G.nodes[u]["y"])
        p2 = (G.nodes[v]["x"], G.nodes[v]["y"])
        ls1 = LineString([p1, p2])
        ls2 = LineString([p2, p1])
        G.add_edge(u, v, key=0, geom=ls1, length=ls1.length, terminal=False)
        G.add_edge(v, u, key=0, geom=ls2, length=ls2.length, terminal=False)

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1
    collapsed_nodes: set[int] = set()

    for comp in nx.connected_components(cluster_g):
        comp_routes = set()
        for n in comp:
            comp_routes |= term_routes_at_node[n]
        if len(comp_routes) < minRoutes:
            continue

        near: set[int] = set()
        for n in comp:
            if n in U:
                dists = nx.single_source_dijkstra_path_length(
                    U, n, cutoff=localRadius, weight="length"
                )
                near.update(dists)
        sub = U.subgraph(near)
        all_cycles = []
        for cyc in nx.minimum_cycle_basis(sub, weight="length"):
            # Skip surrounding city blocks that span 2+ external 4-way street intersections
            # (non-terminal nodes with 2+ arterial approaches outside the local neighborhood).
            ext_intersections = [
                n
                for n in cyc
                if n not in comp
                and sum(1 for nbr in U.neighbors(n) if nbr not in sub) >= 2
            ]
            if len(ext_intersections) >= 2:
                continue
            perim = sum(
                U[a][b]["length"] for a, b in zip(cyc, cyc[1:] + [cyc[0]])
            )
            all_cycles.append((cyc, perim))
        cycles = [
            cyc
            for cyc, perim in all_cycles
            if perim <= maxCyclePerimeter and (set(cyc) & comp)
        ]
        if not cycles:
            continue

        zone: set[int] = set()
        for cyc in cycles:
            zone.update(cyc)
        # Absorb adjacent small perimeter loops sharing an edge/2+ nodes with the zone
        # (e.g. driveway entrance triangles at mall corners).
        changed_zone = True
        while changed_zone:
            changed_zone = False
            for cyc, perim in all_cycles:
                cset = set(cyc)
                if perim <= adjCyclePerimeter and not (cset <= zone) and len(cset & zone) >= 2:
                    zone.update(cset)
                    changed_zone = True

        # Include clustered terminal spurs (e.g. adjacent rail platforms connected back
        # at a perimeter road) and short dead-end spurs attached to the zone.
        for max_r, only_comp in ((clusterDist, True), (spurRadius, False)):
            for n in list(near):
                if n in zone or n not in sub:
                    continue
                if only_comp and n not in comp:
                    continue
                if not only_comp and n not in comp and U.degree(n) > 2:
                    continue
                best_path = None
                for z in zone:
                    if z not in sub:
                        continue
                    try:
                        sp = nx.shortest_path(sub, n, z, weight="length")
                        sp_len = sum(U[a][b]["length"] for a, b in zip(sp[:-1], sp[1:]))
                        if sp_len <= max_r and (
                            best_path is None or sp_len < best_path[0]
                        ):
                            best_path = (sp_len, sp)
                    except nx.NetworkXNoPath:
                        pass
                if best_path is not None:
                    # Only absorb non-terminal nodes if they form a dead-end spur (no outside nbrs).
                    if n in comp or all(
                        nbr in zone or nbr in best_path[1] or U.degree(nbr) <= 2
                        for nbr in U.neighbors(n)
                    ):
                        zone.update(best_path[1])

        for zcomp in list(nx.connected_components(U.subgraph(zone))):
            if zcomp & collapsed_nodes or not (zcomp <= set(G.nodes)):
                continue
            z_routes = set()
            for n in zcomp:
                z_routes |= term_routes_at_node.get(n, set())
            if len(z_routes) < minRoutes:
                continue

            portals = sorted(
                n for n in zcomp if any(nbr not in zcomp for nbr in U.neighbors(n))
            )
            if len(portals) < minPortals:
                continue
            interior = zcomp - set(portals)
            if not interior:
                continue

            # Collect portal routes and any through-running portal pairs.
            # Through-running shapes are allowed only if every traversal enters
            # and exits on opposite ends of the mated platform (checked below).
            thru_pairs: list[tuple[int, int]] = []
            portal_routes: dict[int, set[str]] = {p: set() for p in portals}
            for sid, path in cleaned_paths.items():
                if not path:
                    continue
                nodes = [path[0][0]] + [e[1] for e in path]
                if not (set(nodes) & zcomp):
                    continue
                if nodes[0] not in zcomp and nodes[-1] not in zcomp:
                    idx_t = 0
                    m_t = len(path)
                    while idx_t < m_t:
                        if path[idx_t][0] in zcomp and path[idx_t][1] in zcomp:
                            s_p = path[idx_t][0]
                            j_t = idx_t
                            while (
                                j_t < m_t
                                and path[j_t][0] in zcomp
                                and path[j_t][1] in zcomp
                            ):
                                j_t += 1
                            e_p = path[j_t - 1][1]
                            thru_pairs.append((s_p, e_p))
                            idx_t = j_t
                        else:
                            idx_t += 1
                rset = shape_to_routes.get(sid, {sid})
                for u, v, _ in path:
                    if u in zcomp and v not in zcomp and u in portal_routes:
                        portal_routes[u].update(rset)
                    elif v in zcomp and u not in zcomp and v in portal_routes:
                        portal_routes[v].update(rset)

            # Keep only portals actually used by matched routes.
            active_portals = [p for p in portals if portal_routes[p]]
            if len(active_portals) < minPortals:
                continue

            z_terms = [n for n in zcomp if n in term_routes_at_node]
            cx = sum(G.nodes[n]["x"] for n in z_terms) / len(z_terms)
            cy = sum(G.nodes[n]["y"] for n in z_terms) / len(z_terms)

            p_major = max(
                active_portals,
                key=lambda p: (
                    len(portal_routes[p]),
                    math.hypot(G.nodes[p]["x"] - cx, G.nodes[p]["y"] - cy),
                ),
            )
            mx_v = G.nodes[p_major]["x"] - cx
            my_v = G.nodes[p_major]["y"] - cy
            m_len = math.hypot(mx_v, my_v)
            if m_len < 1e-6:
                continue

            # Determine platform axis: prefer incoming rail corridor tangent if present.
            ux, uy = mx_v / m_len, my_v / m_len
            rail_portals = [p for p in active_portals if portal_routes[p] & rail_routes]
            if rail_portals:
                p_rail = rail_portals[0]
                ext_nbrs = [nb for nb in U.neighbors(p_rail) if nb not in zcomp]
                if ext_nbrs:
                    ext = ext_nbrs[0]
                    ek = next(iter(G[ext][p_rail])) if G.has_edge(ext, p_rail) else None
                    if ek is not None:
                        geom = G[ext][p_rail][ek]["geom"]
                        p_back = geom.interpolate(max(0.0, geom.length - 200.0))
                        p_end = geom.interpolate(geom.length)
                        dx_r, dy_r = p_end.x - p_back.x, p_end.y - p_back.y
                        r_len = math.hypot(dx_r, dy_r)
                        if r_len > 1e-6:
                            ux, uy = dx_r / r_len, dy_r / r_len
                            if ux * mx_v + uy * my_v < 0:
                                ux, uy = -ux, -uy

            nx_v, ny_v = -uy, ux
            # Center M longitudinally between the extreme portals along (ux, uy),
            # and shift slightly toward p_major's lateral side (inline fit).
            alongs = [
                (G.nodes[p]["x"] - cx) * ux + (G.nodes[p]["y"] - cy) * uy
                for p in active_portals
            ]
            mid_along = 0.5 * (min(alongs) + max(alongs))
            half_span = 0.5 * (max(alongs) - min(alongs))
            half_len = min(platformHalfLength, max(40.0, 0.8 * half_span))
            major_perp = mx_v * nx_v + my_v * ny_v
            lat_shift = 0.25 * major_perp
            m_x = cx + mid_along * ux + lat_shift * nx_v
            m_y = cy + mid_along * uy + lat_shift * ny_v
            w_x = m_x - half_len * ux
            w_y = m_y - half_len * uy
            e_x = m_x + half_len * ux
            e_y = m_y + half_len * uy

            mid_band = 0.25 * half_len
            east_portals = []
            west_portals = []
            mid_portals = []
            for p in active_portals:
                dx_p = G.nodes[p]["x"] - m_x
                dy_p = G.nodes[p]["y"] - m_y
                proj = dx_p * ux + dy_p * uy
                perp = dx_p * nx_v + dy_p * ny_v
                if abs(proj) <= mid_band or abs(perp) > abs(proj):
                    mid_portals.append(p)
                elif proj > 0:
                    east_portals.append(p)
                else:
                    west_portals.append(p)
            # Assign near-midline portals (e.g. due north/south of M) to balance route counts.
            for p in mid_portals:
                e_cnt = sum(len(portal_routes[q]) for q in east_portals)
                w_cnt = sum(len(portal_routes[q]) for q in west_portals)
                if e_cnt < w_cnt:
                    east_portals.append(p)
                else:
                    west_portals.append(p)
            if not east_portals or not west_portals:
                continue

            # Reject hubs where any through-running shape enters and exits on the
            # same end of the platform (which would create a U-turn at M).
            east_set = set(east_portals)
            west_set = set(west_portals)
            if any(
                not (
                    (s_p in west_set and e_p in east_set)
                    or (s_p in east_set and e_p in west_set)
                )
                for s_p, e_p in thru_pairs
            ):
                continue

            collapsed_nodes.update(zcomp)
            internal_edges = [
                (u, v, k)
                for u, v, k in G.edges(keys=True)
                if u in zcomp and v in zcomp
            ]
            G.remove_edges_from(internal_edges)
            G.remove_nodes_from(interior)

            w_node, m_node, e_node = next_id, next_id + 1, next_id + 2
            next_id += 3
            G.add_node(w_node, x=w_x, y=w_y)
            G.add_node(m_node, x=m_x, y=m_y)
            G.add_node(e_node, x=e_x, y=e_y)
            _add_bi_edge(w_node, m_node)
            _add_bi_edge(m_node, e_node)

            portal_route: dict[int, list[tuple[int, int, int]]] = {}
            for side_portals, end_node in ((west_portals, w_node), (east_portals, e_node)):
                # Chain closely-spaced same-side portals (e.g. adjacent bus & rail entries)
                # through the rail/closer portal to avoid acute star angles at end_node.
                direct = list(side_portals)
                chained: dict[int, int] = {}
                for p in list(direct):
                    if p in chained or p in rail_portals:
                        continue
                    best_host = None
                    best_d = closePortalDist
                    for q in direct:
                        if q == p or q in chained:
                            continue
                        d_pq = math.hypot(
                            G.nodes[p]["x"] - G.nodes[q]["x"],
                            G.nodes[p]["y"] - G.nodes[q]["y"],
                        )
                        if d_pq < best_d:
                            # Prefer chaining onto a rail portal or a portal closer to end_node.
                            d_p_end = math.hypot(
                                G.nodes[p]["x"] - G.nodes[end_node]["x"],
                                G.nodes[p]["y"] - G.nodes[end_node]["y"],
                            )
                            d_q_end = math.hypot(
                                G.nodes[q]["x"] - G.nodes[end_node]["x"],
                                G.nodes[q]["y"] - G.nodes[end_node]["y"],
                            )
                            if q in rail_portals or d_q_end < d_p_end:
                                best_d = d_pq
                                best_host = q
                    if best_host is not None:
                        chained[p] = best_host

                for p in side_portals:
                    if p in chained:
                        host = chained[p]
                        _add_bi_edge(p, host)
                        portal_route[p] = [
                            (p, host, 0),
                            (host, end_node, 0),
                            (end_node, m_node, 0),
                        ]
                    else:
                        _add_bi_edge(p, end_node)
                        portal_route[p] = [(p, end_node, 0), (end_node, m_node, 0)]

            for sid, path in cleaned_paths.items():
                if not path or not any(u in zcomp or v in zcomp for u, v, _ in path):
                    continue
                new_p = []
                idx = 0
                m = len(path)
                while idx < m:
                    u, v, k = path[idx]
                    if u in zcomp and v in zcomp:
                        run_start = u
                        j = idx
                        while j < m and path[j][0] in zcomp and path[j][1] in zcomp:
                            j += 1
                        run_end = path[j - 1][1]
                        starts_in = idx == 0
                        ends_in = j == m
                        if starts_in and not ends_in and run_end in portal_route:
                            new_p.extend(
                                (b, a, k0)
                                for a, b, k0 in reversed(portal_route[run_end])
                            )
                        elif ends_in and not starts_in and run_start in portal_route:
                            new_p.extend(portal_route[run_start])
                        elif not starts_in and not ends_in:
                            if run_start in portal_route and run_end in portal_route:
                                new_p.extend(portal_route[run_start])
                                new_p.extend(
                                    (b, a, k0)
                                    for a, b, k0 in reversed(portal_route[run_end])
                                )
                        idx = j
                    else:
                        new_p.append((u, v, k))
                        idx += 1
                cleaned_paths[sid] = new_p

    return G, cleaned_paths


def collapseRoundabouts(
    G, paths, roundabouts, bufferRadius=15.0, maxApproaches=4, flareMargin=15.0
):
    """Collapse roundabout Voronoi skeleton interiors into single hub intersections.

    The medial-axis skeleton of a buffered roundabout often contains multiple
    short angled edges and dead-end spurs inside the roundabout footprint.
    Replacing every node inside each filled, buffered roundabout polygon with
    a single centroid hub — and trimming each approaching edge at the
    roundabout boundary so it connects cleanly to the hub — eliminates short
    interior stubs and lets :func:`mergeColinearPassthroughs` straighten
    two-way through corridors across roundabouts.

    Approach-flare Y-junctions that sit just outside the buffered roundabout
    polygon (within *flareMargin* metres) and connect to at least two interior
    nodes are absorbed into the roundabout interior before collapsing.

    Roundabouts with more than *maxApproaches* distinct transit approaches are
    skipped to avoid creating high-degree acute-angle star junctions.
    """
    if not roundabouts:
        return G, paths

    G = G.copy()
    cleaned_paths = {sid: list(p) for sid, p in paths.items()}

    rb_union = unary_union([ls.buffer(bufferRadius) for ls in roundabouts])
    if rb_union.is_empty:
        return G, cleaned_paths
    if rb_union.geom_type == "Polygon":
        rb_polys = [rb_union]
    elif rb_union.geom_type == "MultiPolygon":
        rb_polys = list(rb_union.geoms)
    else:
        rb_polys = [g for g in getattr(rb_union, "geoms", []) if g.geom_type == "Polygon"]

    next_id = max((n for n in G.nodes if isinstance(n, int)), default=0) + 1

    for poly in rb_polys:
        filled = Polygon(poly.exterior)
        in_all = {
            n
            for n, d in G.nodes(data=True)
            if filled.contains(Point(d["x"], d["y"]))
        }
        if not in_all:
            continue

        used_nodes: set[int] = set()
        used_edges: set[tuple[int, int]] = set()
        term_nodes: set[int] = set()
        for p in cleaned_paths.values():
            if not p:
                continue
            term_nodes.add(p[0][0])
            term_nodes.add(p[-1][1])
            for u, v, _ in p:
                used_nodes.add(u)
                used_nodes.add(v)
                used_edges.add((min(u, v), max(u, v)))

        used_in = in_all & used_nodes
        if not used_in or (used_in & term_nodes):
            continue

        # Absorb nearby approach-flare Y-junctions that sit just outside the
        # buffered roundabout footprint but connect to >=2 interior nodes.
        while flareMargin > 0:
            nbr_counts: dict[int, int] = {}
            for p in used_in:
                for nbr in set(G.successors(p)) | set(G.predecessors(p)):
                    if nbr in in_all or nbr in term_nodes:
                        continue
                    if (min(p, nbr), max(p, nbr)) not in used_edges:
                        continue
                    nbr_counts[nbr] = nbr_counts.get(nbr, 0) + 1
            absorbed = {
                nbr
                for nbr, cnt in nbr_counts.items()
                if cnt >= 2
                and filled.distance(Point(G.nodes[nbr]["x"], G.nodes[nbr]["y"]))
                <= flareMargin
            }
            if not absorbed:
                break
            in_all |= absorbed
            used_in |= absorbed

        approaches: dict[int, LineString] = {}
        conflict = False
        for p in used_in:
            for nbr in set(G.successors(p)) | set(G.predecessors(p)):
                if nbr in in_all:
                    continue
                if (min(p, nbr), max(p, nbr)) not in used_edges:
                    continue
                if nbr in approaches:
                    conflict = True
                    break
                if G.has_edge(nbr, p):
                    k0 = next(iter(G[nbr][p]))
                    g = G[nbr][p][k0]["geom"]
                else:
                    k0 = next(iter(G[p][nbr]))
                    g = LineString(list(reversed(G[p][nbr][k0]["geom"].coords)))
                approaches[nbr] = g
            if conflict:
                break

        if conflict or len(approaches) < 2 or len(approaches) > maxApproaches:
            continue

        # Skip roundabouts where any path makes a U-turn (exiting back out its entry approach).
        has_uturn = False
        for p in cleaned_paths.values():
            i = 0
            m = len(p)
            while i < m:
                if p[i][0] not in in_all and p[i][1] in in_all:
                    entry = p[i][0]
                    j = i + 1
                    while j < m and p[j][1] in in_all:
                        j += 1
                    if j >= m or p[j][1] == entry:
                        has_uturn = True
                        break
                    i = j + 1
                else:
                    i += 1
            if has_uturn:
                break
        if has_uturn:
            continue

        cx, cy = float(filled.centroid.x), float(filled.centroid.y)
        hub = next_id
        next_id += 1
        G.remove_nodes_from(in_all)
        G.add_node(hub, x=cx, y=cy)

        for out_nbr, g in approaches.items():
            coords = list(g.coords)
            outside = [coords[0]]
            for pt in coords[1:]:
                if filled.contains(Point(pt)):
                    break
                outside.append(pt)
            new_coords = outside + [(cx, cy)]
            ls_in = LineString(new_coords)
            ls_out = LineString(list(reversed(new_coords)))
            G.add_edge(out_nbr, hub, key=0, geom=ls_in, length=ls_in.length, terminal=False)
            G.add_edge(hub, out_nbr, key=0, geom=ls_out, length=ls_out.length, terminal=False)

        for sid, p in cleaned_paths.items():
            if not p or not any(u in in_all or v in in_all for u, v, _ in p):
                continue
            new_p = []
            i = 0
            m = len(p)
            while i < m:
                if p[i][0] not in in_all and p[i][1] in in_all:
                    entry = p[i][0]
                    j = i + 1
                    while j < m and p[j][1] in in_all:
                        j += 1
                    exit_node = p[j][1]
                    new_p.append((entry, hub, 0))
                    new_p.append((hub, exit_node, 0))
                    i = j + 1
                else:
                    new_p.append(p[i])
                    i += 1
            cleaned_paths[sid] = new_p

    return G, cleaned_paths


def getTopologyAndRoutes(
    routeLines,
    terminals,
    supplementaryLines,
    debugFolder=None,
    thickness=8.0,
    minInnerPerimeter=150,
    turnThreshold=10.0,
    scope=35,
    mergeGap=0.0,
):
    """Compute simplified road topology and map-match transit shapes onto it."""
    print("Calculating topology...")
    ls = list(routeLines.values()) + supplementaryLines
    G = nt.getNetworkTopology(
        ls,
        thickness=thickness,
        minInnerPerimeter=minInnerPerimeter,
        splitAtTeriminals=terminals,
        turnThreshold=turnThreshold,
        mergeGap=mergeGap,
    )
    if debugFolder:
        os.makedirs(debugFolder, exist_ok=True)
        with open(os.path.join(debugFolder, "topology.pickle"), "wb") as fp:
            pickle.dump({"G": G, "linestrings": routeLines}, fp)
        features = []
        for u, v, i, data in G.edges(data=True, keys=True):
            coord_list = [
                list(_UTM17_TO_WGS84.transform(x, y))
                for x, y in data["geom"].coords
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"stroke-opacity": 0.25},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coord_list,
                    },
                }
            )
            if G[u][v][i].get("terminal"):
                features[-1]["properties"]["stroke"] = "#F00"
            else:
                features[-1]["properties"]["stroke"] = "#00F"
        data = {"type": "FeatureCollection", "features": features}
        with open(os.path.join(debugFolder, "topology.geojson"), "w", encoding="utf-8") as fp:
            json.dump(data, fp)

    selectedRoutes = routeLines
    print("Calculating paths...")
    paths = nt.getMatchedRoutes(selectedRoutes, G, increment=50, scope=scope)
    paths = pruneSpuriousReversals(paths, G, selectedRoutes)
    G, paths = mergeColinearPassthroughs(G, paths)

    if debugFolder:
        with open(os.path.join(debugFolder, "paths.pickle"), "wb") as fp:
            pickle.dump(paths, fp)
        for shape_id, path in paths.items():
            ls = routeLines[shape_id]
            origShape = {
                "type": "Feature",
                "properties": {"stroke-color": "#00F"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        list(_UTM17_TO_WGS84.transform(x, y))
                        for x, y in ls.coords
                    ],
                },
            }
            features = [origShape]
            for u, v, i in path:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"stroke": "#F00"},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                list(_UTM17_TO_WGS84.transform(x, y))
                                for x, y in G[u][v][i]["geom"].coords
                            ],
                        },
                    }
                )
            data = {"type": "FeatureCollection", "features": features}
            with open(
                os.path.join(debugFolder, "{}.geojson".format(shape_id)),
                "w",
                encoding="utf-8",
            ) as fp:
                json.dump(data, fp)
    return G, paths


def parse_args(argv=None):
    """Parse CLI arguments for the jarrett map generator."""
    parser = argparse.ArgumentParser(
        description="Generate a simplified frequent transit network map."
    )
    parser.add_argument(
        "--feeds",
        nargs="+",
        default=list(DEFAULT_FEED_URLS),
        help="GTFS zip/directory paths or URLs (defaults to Region of Waterloo feeds 1 & 2).",
    )
    parser.add_argument(
        "--roads",
        default="Roads.geojson.json",
        help="Optional roads GeoJSON path for roundabout extraction.",
    )
    parser.add_argument(
        "--output",
        default="test.geojson",
        help="Output GeoJSON path.",
    )
    parser.add_argument(
        "--cache-file",
        default="jarret.pickle",
        help="Pickle file path for caching topology and matched paths.",
    )
    parser.add_argument(
        "--gtfs-cache",
        default=str(DEFAULT_CACHE_DIR),
        help="Directory for caching downloaded GTFS zip archives.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download GTFS feeds even if cached.",
    )
    parser.add_argument(
        "--full-run",
        action="store_true",
        help="Recompute topology and matched routes instead of reading --cache-file.",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Optional directory for writing intermediate debug GeoJSON/pickle files.",
    )
    parser.add_argument(
        "--exclude-shapes",
        nargs="*",
        default=[],
        help="Optional GTFS shape_id values to exclude before building topology.",
    )
    parser.add_argument(
        "--thickness",
        type=float,
        default=8.0,
        help="Corridor buffer thickness (m) for network_topology.",
    )
    parser.add_argument(
        "--min-inner-perimeter",
        type=float,
        default=150.0,
        help="Minimum island perimeter (m) preserved by network_topology.",
    )
    parser.add_argument(
        "--turn-threshold",
        type=float,
        default=10.0,
        help="Minimum bend angle (degrees) preserved during simplification.",
    )
    parser.add_argument(
        "--scope",
        type=float,
        default=35.0,
        help="Candidate search radius (m) for map matching.",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=20.0,
        help="Merge side-by-side corridors separated by a narrow gap up to this "
        "width (m) into one edge; 0 disables.",
    )
    parser.add_argument(
        "--station-routes",
        nargs="*",
        default=["301", "302"],
        help="GTFS route_id values whose stops are rendered as station markers "
        "(default: 301 302; pass --station-routes with no values to disable).",
    )
    parser.add_argument(
        "--extra-stations",
        nargs="*",
        default=[
            "The Boardwalk Station",
            "Conestoga College Doon",
            "Sunrise Centre",
            "Stanley Park",
            "King/University",
        ],
        help="Additional GTFS parent station names or IDs rendered as station markers "
        "(default: The Boardwalk Station, Conestoga College Doon, Sunrise Centre, "
        "Stanley Park, King/University; pass --extra-stations with no values to disable).",
    )
    parser.add_argument(
        "--circular-stations",
        nargs="*",
        default=["Central Station", "King/University"],
        help="Station names rendered as circular interchange hubs encompassing "
        "their intersection (default: 'Central Station', 'King/University').",
    )
    parser.add_argument(
        "--along-route-stations",
        nargs="*",
        default=["University Of Waterloo Station"],
        help="Station names rendered as pills along the station route across "
        "perpendicular connecting bus routes (default: 'University Of Waterloo Station').",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run the GTFS -> topology -> SimpleMap GeoJSON generation pipeline."""
    args = parse_args(argv)
    schedule, linestrings, terminals, roundabouts = getScheduleAndShapes(
        feeds=args.feeds,
        roadsPath=args.roads,
        cacheDir=args.gtfs_cache,
        refresh=args.refresh,
    )
    if args.exclude_shapes:
        excluded = set(args.exclude_shapes)
        linestrings = {k: v for k, v in linestrings.items() if k not in excluded}

    raw_linestrings = linestrings
    linestrings = pruneShapeEndDefects(raw_linestrings)
    terminals = [
        Point(p)
        for p in {
            coord
            for ls in linestrings.values()
            for coord in (ls.coords[0], ls.coords[-1])
        }
    ]

    if args.full_run or not os.path.exists(args.cache_file):
        G, shapePaths = getTopologyAndRoutes(
            linestrings,
            terminals,
            roundabouts,
            args.debug_dir,
            thickness=args.thickness,
            minInnerPerimeter=args.min_inner_perimeter,
            turnThreshold=args.turn_threshold,
            scope=args.scope,
            mergeGap=args.merge_gap,
        )
        with open(args.cache_file, "wb") as fp:
            pickle.dump((G, shapePaths), fp)
    else:
        with open(args.cache_file, "rb") as fp:
            G, shapePaths = pickle.load(fp)

    G, shapePaths = prunePathEndDefects(G, shapePaths, raw_linestrings, linestrings)
    G, shapePaths = collapseTerminalStations(G, shapePaths, schedule)
    G, shapePaths = collapseMultiPortalTerminals(G, shapePaths, schedule)
    G, shapePaths = collapseRoundabouts(G, shapePaths, roundabouts)
    G, shapePaths = unpinchParallelCorridorBridges(G, shapePaths)
    G, shapePaths = collapseParallelTransitBypasses(G, shapePaths, schedule)
    G, shapePaths = mergeColinearPassthroughs(G, shapePaths)
    TG = TransitGraph(G, shapePaths, schedule)
    M = SimpleMap(
        TG,
        stationRoutes=args.station_routes,
        circularStations=args.circular_stations,
        alongRouteStations=args.along_route_stations,
        extraStations=args.extra_stations,
    )
    M.renderAsJson(args.output)


if __name__ == "__main__":
    main()
