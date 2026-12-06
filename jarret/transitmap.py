"""Blah blah."""
import math
import re
import pyproj
import json
import numpy as np
from itertools import product, combinations, count
import shapely
from shapely.geometry import Point, LineString
from shapely.ops import linemerge, substring
from bisect import bisect_left
from scipy.interpolate import interp1d
from pulp import LpProblem, LpVariable, PULP_CBC_CMD, LpStatus, lpSum, value as lpvalue
import networkx as nx
from .gtfs import (
    get_parent_stations,
    get_route_colors,
    get_route_stops,
    get_stop_bounding_box,
)
from .util import firstNode, fullEdge, getDirection, intersection

_STATION_DIR_RE = re.compile(
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$",
    re.IGNORECASE,
)


def _normalize_station_name(name):
    """Strip trailing directional qualifiers (e.g. ' - Northbound') from a stop name."""
    cleaned = _STATION_DIR_RE.sub("", str(name).strip()).strip()
    return cleaned or str(name).strip()


def _canonical_station_key(name):
    """Case-insensitive canonical key normalizing '&' and 'and' for station matching."""
    norm = _normalize_station_name(name).lower()
    norm = re.sub(r"\s*&\s*", " and ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _group_station_stops(raw_stops, utm_proj, max_cluster_dist=250.0):
    """Group directional/platform GTFS stops into distinct physical stations."""
    if not raw_stops:
        return []

    projected = []
    for stop in raw_stops:
        x, y = utm_proj(stop["stop_lon"], stop["stop_lat"])
        projected.append(
            {
                **stop,
                "x": float(x),
                "y": float(y),
                "norm_name": _normalize_station_name(stop["stop_name"]),
            }
        )

    g = nx.Graph()
    g.add_nodes_from(range(len(projected)))
    for i in range(len(projected)):
        si = projected[i]
        for j in range(i + 1, len(projected)):
            sj = projected[j]
            same_parent = (
                si["parent_station"] is not None
                and si["parent_station"] == sj["parent_station"]
            )
            same_name = si["norm_name"].lower() == sj["norm_name"].lower()
            if same_parent or (
                same_name
                and math.hypot(si["x"] - sj["x"], si["y"] - sj["y"]) <= max_cluster_dist
            ):
                g.add_edge(i, j)

    stations = []
    for comp in nx.connected_components(g):
        members = sorted((projected[idx] for idx in comp), key=lambda s: s["stop_id"])
        stations.append(
            {
                "name": members[0]["norm_name"],
                "stop_ids": [m["stop_id"] for m in members],
                "station_routes": sorted({r for m in members for r in m["routes"]}),
                "x": float(np.mean([m["x"] for m in members])),
                "y": float(np.mean([m["y"] for m in members])),
            }
        )
    stations.sort(key=lambda s: (s["name"].lower(), s["stop_ids"][0]))
    return stations


def _cross2d(a, b):
    """Return 2D scalar cross product of vectors *a* and *b*."""
    return float(a[0] * b[1] - a[1] * b[0])


def _junction_route_pairs(junc_edge, nodeA, nodeB):
    """Return ``[(rA, rB, is_interline), ...]`` for all connections across *junc_edge*."""
    pairs = [(r, r, False) for r in junc_edge['routes']]
    for (n1, r1), (n2, r2) in junc_edge.get('interlines', {}):
        if n1 == nodeA and n2 == nodeB:
            pairs.append((r1, r2, True))
        elif n1 == nodeB and n2 == nodeA:
            pairs.append((r2, r1, True))
    return pairs


def _split_polyline_midpoint(pts):
    """Split polyline *pts* at its arc-length midpoint into ``(first_half, second_half)``."""
    if len(pts) < 2:
        return pts, pts
    arr = [np.asarray(p, dtype=float) for p in pts]
    seg_lens = [float(np.linalg.norm(b - a)) for a, b in zip(arr[:-1], arr[1:])]
    total = sum(seg_lens)
    if total < 1e-9:
        return arr, arr
    half = total * 0.5
    acc = 0.0
    for idx, slen in enumerate(seg_lens):
        if acc + slen >= half:
            t = (half - acc) / slen if slen > 1e-9 else 0.0
            mid = arr[idx] + t * (arr[idx + 1] - arr[idx])
            first = arr[: idx + 1] + [mid]
            second = [mid] + arr[idx + 1 :]
            return first, second
        acc += slen
    return arr, arr


def _cubic_bezier_points(p0, p1, p2, p3, steps=10):
    """Sample a cubic Bézier curve from *p0* to *p3* with control points *p1*, *p2*."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    pts = []
    for t in ts:
        u = 1.0 - t
        pts.append(
            (u ** 3) * p0
            + 3.0 * (u ** 2) * t * p1
            + 3.0 * u * (t ** 2) * p2
            + (t ** 3) * p3
        )
    return pts


def _build_junction_points(ptA, dA, ptB, dB, radius, right, angle, maxAngle):
    """Build smooth, non-folding junction points connecting *ptA* to *ptB*.

    Returns ``(pts, used_fallback)`` or ``(None, False)`` when endpoints coincide.
    """
    chord = ptB - ptA
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-3:
        return None, False
    if chord_len < 1.0:
        return [ptA, ptB], False

    sin_angle = abs(np.sin(angle))
    tan_half = np.tan(angle / 2.0)
    corner = None
    if sin_angle >= np.sin(maxAngle) and abs(tan_half) > 1e-9 and abs(_cross2d(dA, dB)) > 1e-9:
        corner = intersection(ptA, dA, ptB, dB)
    if corner is not None and np.isfinite(corner).all():
        setback = radius / tan_half
        delta = abs(setback - radius) / radius
        endA = corner + dA * setback
        endB = corner + dB * setback
        if (
            delta <= 1.0
            and np.dot(endA - ptA, -dA) >= -1e-3
            and np.dot(ptB - endB, dB) >= -1e-3
        ):
            if right:
                dAR = np.array([-dA[1], dA[0]])
                dBR = np.array([dB[1], -dB[0]])
                angleA = np.arctan2(-dAR[1], -dAR[0])
                angleB = np.arctan2(-dBR[1], -dBR[0])
                if angleB > angleA:
                    angleB -= 2.0 * np.pi
            else:
                dAR = np.array([dA[1], -dA[0]])
                dBR = np.array([-dB[1], dB[0]])
                angleA = np.arctan2(-dAR[1], -dAR[0])
                angleB = np.arctan2(-dBR[1], -dBR[0])
                if angleB < angleA:
                    angleB += 2.0 * np.pi
            if abs(angleA - angleB) <= np.pi + 1e-3:
                centre = endA + radius * dAR
                steps = int(abs(angleA - angleB) * 4)
                angles = np.linspace(angleA, angleB, steps + 2)
                pts = [centre + [radius * np.cos(a), radius * np.sin(a)] for a in angles]
                pts.insert(0, ptA)
                pts.append(ptB)
                return pts, False

    # Fallback: C1 cubic Bézier using entry tangent tA = -dA and exit tangent tB = dB.
    u_chord = chord / chord_len
    tA = -dA
    tB = dB
    dotA = float(np.dot(tA, u_chord))
    dotB = float(np.dot(tB, u_chord))
    if dotA > 0.1 and dotB > 0.1:
        handle = chord_len * 0.35
        return _cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True
    if dotA >= -0.2 and dotB >= -0.2 and np.dot(tA, tB) < 0.2:
        handle = min(chord_len * 0.6, max(radius, 5.0))
        return _cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True
    return [ptA, ptB], True


def _min_polyline_dot(pts):
    """Return minimum dot product between consecutive unit segments of *pts*."""
    segs = []
    for p1, p2 in zip(pts[:-1], pts[1:]):
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        length = math.hypot(dx, dy)
        if length > 1e-6:
            segs.append((dx / length, dy / length))
    min_dot = 1.0
    for (ux1, uy1), (ux2, uy2) in zip(segs[:-1], segs[1:]):
        min_dot = min(min_dot, ux1 * ux2 + uy1 * uy2)
    return min_dot


def _curves_strictly_cross(ls1, ls2, endpoint_tol=0.5):
    """Return True if *ls1* and *ls2* cross or intersect away from shared endpoints."""
    if ls1.crosses(ls2):
        return True
    inter = ls1.intersection(ls2)
    if inter.is_empty:
        return False
    endpoints = (ls1.coords[0], ls1.coords[-1], ls2.coords[0], ls2.coords[-1])
    if inter.geom_type == 'Point':
        pts = ((inter.x, inter.y),)
    elif inter.geom_type == 'MultiPoint':
        pts = tuple((p.x, p.y) for p in inter.geoms)
    elif inter.geom_type in ('LineString', 'MultiLineString'):
        return True
    else:
        return False
    for x, y in pts:
        if all(math.hypot(x - ex, y - ey) > endpoint_tol for ex, ey in endpoints):
            return True
    return False


def _slice_edge_geom(geom, trim_start, trim_end):
    """Return *geom* trimmed by *trim_start* at its start and *trim_end* at its end."""
    distances = [LineString([p, q]).length
                 for p, q in zip(geom.coords[:-1], geom.coords[1:])]
    distances = [0.0] + list(np.cumsum(distances))
    x, y = zip(*geom.coords)
    X = interp1d(distances, x)
    Y = interp1d(distances, y)
    starti = bisect_left(distances, trim_start)
    startP = [float(X(trim_start)), float(Y(trim_start))]
    d = geom.length - trim_end
    endi = bisect_left(distances, d)
    endP = [float(X(d)), float(Y(d))]
    coords = [startP] + list(geom.coords)[starti:endi] + [endP]
    return LineString(coords).simplify(1)


def _oriented_offset_curve(centre_geom, offset):
    """Offset *centre_geom* by *offset* and ensure coordinates run start-to-end."""
    if abs(offset) < 1e-6:
        return centre_geom
    geom = centre_geom.offset_curve(offset)
    if geom.is_empty or geom.geom_type != 'LineString':
        return centre_geom
    g0, g1 = geom.coords[0], geom.coords[-1]
    c0, c1 = np.array(centre_geom.coords[0]), np.array(centre_geom.coords[-1])
    if np.linalg.norm(c1 - c0) > 4 * abs(offset):
        direct_dist = np.linalg.norm(np.array(g0) - c0) + np.linalg.norm(np.array(g1) - c1)
        swapped_dist = np.linalg.norm(np.array(g1) - c0) + np.linalg.norm(np.array(g0) - c1)
        keep_order = direct_dist <= swapped_dist
    else:
        keep_order = shapely.geos_version >= (3, 11, 0) or offset >= 0
    if not keep_order:
        return LineString(list(reversed(geom.coords)))
    return geom


def _fit_fillet_off_sibling(str_pts, ptB, dB, radius):
    """Build a *radius* circular fillet peeling off sibling curve *str_pts* onto ray *(ptB, dB)*.

    *str_pts* must be oriented starting at the shared endpoint ``ptA``.
    Returns ``(pts, ls)`` or ``None`` if no valid fillet fits.
    """
    if len(str_pts) < 2:
        return None
    str_arr = [np.asarray(p, dtype=float) for p in str_pts]
    dB = np.asarray(dB, dtype=float)
    ptB = np.asarray(ptB, dtype=float)

    # Intersect line (ptB, dB) with polyline str_arr, tracking cumulative arc length.
    cum = 0.0
    hit = None
    for i in range(len(str_arr) - 1):
        p0, p1 = str_arr[i], str_arr[i + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            continue
        u_seg = seg / seg_len
        denom = _cross2d(u_seg, dB)
        if abs(denom) > 1e-6:
            t_seg = _cross2d(ptB - p0, dB) / denom
            if -1e-6 <= t_seg <= seg_len + 1e-6:
                t_clamped = max(0.0, min(seg_len, t_seg))
                c_pt = p0 + t_clamped * u_seg
                dist_b = float(np.dot(ptB - c_pt, dB))
                if dist_b > 1e-3:
                    hit = (cum + t_clamped, c_pt, -u_seg, dist_b)
                    break
        cum += seg_len

    if hit is None:
        return None

    s_hit, c_pt, d_str, dist_b = hit
    sinAB = _cross2d(d_str, dB)
    cosAB = float(np.dot(d_str, dB))
    angle = float(np.arctan2(abs(sinAB), cosAB))
    tan_half = float(np.tan(angle / 2.0))
    if abs(sinAB) < 1e-6 or abs(tan_half) < 1e-6:
        return None
    setback = radius / tan_half
    eff_setback = min(setback, s_hit, dist_b)
    if eff_setback < 1.0:
        return None

    # Build prefix along str_arr up to s_end = s_hit - eff_setback and capture exact local tangent.
    s_end = max(0.0, s_hit - eff_setback)
    prefix = [str_arr[0]]
    acc = 0.0
    endA = str_arr[0]
    u_end = -d_str
    for i in range(len(str_arr) - 1):
        p0, p1 = str_arr[i], str_arr[i + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            continue
        if acc + seg_len >= s_end - 1e-9:
            frac = max(0.0, min(1.0, (s_end - acc) / seg_len))
            endA = p0 + frac * seg
            u_end = seg / seg_len
            if np.linalg.norm(endA - prefix[-1]) > 1e-6:
                prefix.append(endA)
            break
        prefix.append(p1)
        acc += seg_len

    # Intersect exact tangent at endA with ray (ptB, dB) so the arc starts at endA to machine precision.
    denom2 = _cross2d(u_end, dB)
    if abs(denom2) < 1e-6:
        return None
    d_a = _cross2d(ptB - endA, dB) / denom2
    c_pt2 = endA + d_a * u_end
    d_b = float(np.dot(ptB - c_pt2, dB))
    if d_a <= 1e-3 or d_b <= 1e-3:
        return None

    d_str2 = -u_end
    sinAB2 = _cross2d(d_str2, dB)
    cosAB2 = float(np.dot(d_str2, dB))
    angle2 = float(np.arctan2(abs(sinAB2), cosAB2))
    tan_half2 = float(np.tan(angle2 / 2.0))
    if abs(sinAB2) < 1e-6 or abs(tan_half2) < 1e-6:
        return None
    # Use r_eff so the arc fits inside both d_a and d_b without overshooting ptB.
    setback2 = min(d_a, d_b)
    if setback2 < 1.0:
        return None
    r_eff = setback2 * tan_half2
    arc_start = endA if abs(setback2 - d_a) < 1e-3 else (c_pt2 + d_str2 * setback2)

    right = sinAB2 > 0
    if right:
        dAR = np.array([-d_str2[1], d_str2[0]])
        dBR = np.array([dB[1], -dB[0]])
        angleA = np.arctan2(-dAR[1], -dAR[0])
        angleB = np.arctan2(-dBR[1], -dBR[0])
        if angleB > angleA:
            angleB -= 2.0 * np.pi
    else:
        dAR = np.array([d_str2[1], -d_str2[0]])
        dBR = np.array([-dB[1], dB[0]])
        angleA = np.arctan2(-dAR[1], -dAR[0])
        angleB = np.arctan2(-dBR[1], -dBR[0])
        if angleB < angleA:
            angleB += 2.0 * np.pi
    if abs(angleA - angleB) > np.pi + 1e-3:
        return None

    centre = arc_start + r_eff * dAR
    steps = max(2, int(abs(angleA - angleB) * 4))
    angles = np.linspace(angleA, angleB, steps + 2)
    arc_pts = [centre + np.array([r_eff * np.cos(a), r_eff * np.sin(a)]) for a in angles]
    arc_pts[0] = arc_start

    pts = ([endA] + arc_pts if arc_start is not endA else arc_pts) + [ptB]
    ls = LineString(pts)
    if not ls.is_simple:
        return None
    return pts, ls


def _fit_non_crossing_bezier(ptA, dA, ptB, dB, obstacles):
    """Find a smooth C1 cubic Bézier from *(ptA, -dA)* to *(ptB, dB)* avoiding *obstacles*.

    Returns ``(pts, ls)`` or ``None`` if no valid non-crossing curve exists.
    """
    chord = ptB - ptA
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1.0:
        return None
    tA = -dA
    tB = dB
    best = None
    f0_vals = (0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    f1_vals = (0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    for f0 in f0_vals:
        p1 = ptA + (f0 * chord_len) * tA
        for f1 in f1_vals:
            p2 = ptB - (f1 * chord_len) * tB
            pts = _cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
            ls = LineString(pts)
            if not ls.is_simple:
                continue
            if ls.length / chord_len > 1.55:
                continue
            if _min_polyline_dot(pts) < 0.0:
                continue
            if any(_curves_strictly_cross(ls, obs) for obs in obstacles):
                continue
            score = (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2 + 0.5 * (ls.length / chord_len - 1.0)
            if best is None or score < best[0]:
                best = (score, pts, ls)
    if best is None:
        return None
    return best[1], best[2]


class SimpleMap():
    def __init__(self, transitGraph, thickness=3, spacing=1, minRadius=10,
                 zoom=15, maxAngle=20., stationRoutes=None, circularStations=None,
                 alongRouteStations=None, extraStations=None):
        self.graph = transitGraph.graph.copy()
        self.schedule = transitGraph.schedule
        self.stationRoutes = tuple(str(r) for r in stationRoutes) if stationRoutes else ()
        self.extraStations = (
            tuple(str(s).strip() for s in extraStations if str(s).strip())
            if extraStations
            else ()
        )
        self.circularStations = (
            {str(name).strip().lower() for name in circularStations}
            if circularStations
            else set()
        )
        self.alongRouteStations = (
            {str(name).strip().lower() for name in alongRouteStations}
            if alongRouteStations
            else set()
        )
        self.route_colors = get_route_colors(self.schedule)
        bb = get_stop_bounding_box(self.schedule)
        latitude = (bb[0] + bb[2]) / 2.
        self.pixelSize = (156543.03392 * math.cos(latitude * math.pi / 180.) /
                          (2. ** zoom))
        self.thickness = thickness
        self.spacing = spacing
        self.totalThickness = (thickness + spacing) * self.pixelSize
        self.minRadius = minRadius
        self.maxAngle = np.deg2rad(maxAngle)

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                self.graph.edges[edge]['sequence'] = []
                self.graph.edges[edge]['width'] = 0
                self.graph.edges[edge]['geom'] = self.graph.edges[edge]['geom'].simplify(self.totalThickness / 2.)
        self._align_along_route_station_terminals()
        self._sortRoutes()
        # for route in self.schedule.GetRouteList():
        #     if route.route_color != '':
        #         self._placeRoute(route.route_id)
        self._findOffsets()
        self._separate_parallel_corridors()
        self._collapseEdges()

    def _align_along_route_station_terminals(self):
        """Align nearby bus terminals/interlines to the crossing hub of along-route stations.

        Running this before route ordering and offset calculation keeps the bus
        corridor width constant (preventing stair-step jogs) when a terminating bus
        route overshoots (e.g. route 30), stops short (e.g. route 9), or hands off
        an interline down the road (e.g. 19<->13 along Transit Plaza Road at UW).
        """
        if not self.stationRoutes or not self.alongRouteStations:
            return

        bb = get_stop_bounding_box(self.schedule)
        longitude = (bb[1] + bb[3]) / 2.0
        zone = (int((longitude + 180.0) / 6.0) % 60) + 1
        utm17 = pyproj.Proj(proj="utm", zone=zone, ellps="WGS84")

        raw_stops = get_route_stops(self.schedule, self.stationRoutes)
        stations = _group_station_stops(raw_stops, utm17)
        target_stations = [
            st for st in stations if st["name"].lower() in self.alongRouteStations
        ]
        if not target_stations:
            return

        all_stops_by_key = {}
        for stop in get_route_stops(self.schedule, None):
            sx, sy = utm17(stop["stop_lon"], stop["stop_lat"])
            key = _canonical_station_key(stop["stop_name"])
            all_stops_by_key.setdefault(key, []).append((float(sx), float(sy), stop["routes"]))

        # Build lightweight undirected topology graph over non-junction edges.
        topo_g = nx.MultiGraph()
        pos = {}
        for edge in self.graph.edges:
            if self.graph.edges[edge]["junction"]:
                continue
            fe = fullEdge(edge[0])
            u, v = fe[0][0], fe[1][0]
            geom = self.graph.edges[fe]["geom"]
            pos[u] = np.array(geom.coords[0], dtype=float)
            pos[v] = np.array(geom.coords[-1], dtype=float)
            topo_g.add_edge(u, v, key=fe[0][1][2], fe=fe, length=float(geom.length))

        def _sp_edges(sp):
            edges = []
            for a, b in zip(sp[:-1], sp[1:]):
                best_k = min(topo_g[a][b], key=lambda k: topo_g[a][b][k]["length"])
                edges.append(topo_g[a][b][best_k]["fe"])
            return edges

        def _node_on(fe, topo_id):
            return fe[0] if fe[0][0] == topo_id else fe[1]

        for station in target_stations:
            st_pt = np.array([station["x"], station["y"]], dtype=float)
            sroutes = set(station["station_routes"])
            key = _canonical_station_key(station["name"])
            gtfs_connecting = set()
            for sx, sy, srts in all_stops_by_key.get(key, ()):
                if math.hypot(sx - station["x"], sy - station["y"]) <= 250.0:
                    gtfs_connecting.update(srts)
            connecting_bus = gtfs_connecting - sroutes
            if not connecting_bus:
                continue

            # Find closest topology node incident to both a station route and a connecting bus route.
            hub_topo = None
            hub_dist = 100.0
            for u, p_u in pos.items():
                d = float(np.linalg.norm(p_u - st_pt))
                if d >= hub_dist:
                    continue
                inc_routes = set()
                for _, _, edata in topo_g.edges(u, data=True):
                    inc_routes.update(self.graph.edges[edata["fe"]]["routes"].keys())
                if (inc_routes & sroutes) and (inc_routes & connecting_bus):
                    hub_topo = u
                    hub_dist = d
            if hub_topo is None:
                continue

            # 1. Align dangling terminals of connecting_bus routes to hub_topo.
            dangling = []
            for edge in list(self.graph.edges):
                if self.graph.edges[edge]["junction"]:
                    continue
                fe = fullEdge(edge[0])
                rts = list(self.graph.edges[fe]["routes"].keys())
                for node in fe:
                    u = node[0]
                    if u == hub_topo or u not in pos:
                        continue
                    if float(np.linalg.norm(pos[u] - pos[hub_topo])) > 250.0:
                        continue
                    cont = self._continuing_routes_at_node(node, rts)
                    for r in set(rts) - cont:
                        if r in connecting_bus:
                            dangling.append((r, u, fe))

            for r, d_topo, fe_d in dangling:
                if r not in self.graph.edges[fe_d]["routes"]:
                    continue
                try:
                    sp = nx.shortest_path(topo_g, d_topo, hub_topo, weight="length")
                    sp_len = nx.shortest_path_length(topo_g, d_topo, hub_topo, weight="length")
                except nx.NetworkXNoPath:
                    continue
                if sp_len > 250.0 or len(sp) < 2:
                    continue
                edges_sp = _sp_edges(sp)

                if fe_d == edges_sp[0]:
                    # Overshoot tail: r runs along all edges_sp from hub_topo to d_topo.
                    if not all(r in self.graph.edges[fe]["routes"] for fe in edges_sp):
                        continue
                    # Ensure r doesn't branch off at intermediate nodes.
                    branched = False
                    for idx_m in range(1, len(sp) - 1):
                        vm = sp[idx_m]
                        n_prev = _node_on(edges_sp[idx_m - 1], vm)
                        n_next = _node_on(edges_sp[idx_m], vm)
                        for n_cur, n_keep in ((n_prev, n_next), (n_next, n_prev)):
                            for nbr in self.graph.nodes[n_cur].get("order", ()):
                                if nbr != n_keep and (n_cur, nbr) in self.graph.edges:
                                    if r in self.graph.edges[n_cur, nbr]["routes"]:
                                        branched = True
                    if branched:
                        continue
                    for fe in edges_sp:
                        self.graph.edges[fe]["routes"].pop(r, None)
                        for end_n in fe:
                            for nbr in self.graph.nodes[end_n].get("order", ()):
                                if (end_n, nbr) in self.graph.edges:
                                    self.graph.edges[end_n, nbr]["routes"].pop(r, None)
                else:
                    # Short-stop: r does not yet run on any edge in edges_sp.
                    if any(r in self.graph.edges[fe]["routes"] for fe in edges_sp):
                        continue
                    synth = f"align_{r}_{hub_topo}"
                    prev_node = _node_on(fe_d, d_topo)
                    for idx_e, fe in enumerate(edges_sp):
                        u_a, u_b = sp[idx_e], sp[idx_e + 1]
                        n_in = _node_on(fe, u_a)
                        n_out = _node_on(fe, u_b)
                        direction = 1 if n_in == fe[0] else -1
                        self.graph.edges[fe]["routes"].setdefault(r, []).append((synth, direction))
                        if (prev_node, n_in) in self.graph.edges:
                            jdir = 1 if prev_node[1] < n_in[1] else -1
                            self.graph.edges[prev_node, n_in]["routes"].setdefault(r, []).append(
                                (synth, jdir)
                            )
                        prev_node = n_out

            # 2. Shift nearby interline handoffs (e.g. 19<->13) along the corridor to hub_topo.
            handoffs = []
            for edge in list(self.graph.edges):
                jdata = self.graph.edges[edge]
                if not jdata.get("junction") or not jdata.get("interlines"):
                    continue
                h_topo = edge[0][0]
                if h_topo == hub_topo or h_topo not in pos:
                    continue
                if float(np.linalg.norm(pos[h_topo] - pos[hub_topo])) > 250.0:
                    continue
                for il_key, cnt in list(jdata["interlines"].items()):
                    (n1, r1), (n2, r2) = il_key
                    if r1 in connecting_bus and r2 in connecting_bus and r1 != r2:
                        handoffs.append((h_topo, edge, il_key, n1, r1, n2, r2, cnt))

            for h_topo, j_edge, il_key, n1, r1, n2, r2, cnt in handoffs:
                try:
                    sp = nx.shortest_path(topo_g, h_topo, hub_topo, weight="length")
                    sp_len = nx.shortest_path_length(topo_g, h_topo, hub_topo, weight="length")
                except nx.NetworkXNoPath:
                    continue
                if sp_len > 250.0 or len(sp) < 2:
                    continue
                edges_sp = _sp_edges(sp)
                fe_first = edges_sp[0]
                if fullEdge(n1) == fe_first:
                    r_near, n_near, r_far, n_far = r1, n1, r2, n2
                elif fullEdge(n2) == fe_first:
                    r_near, n_near, r_far, n_far = r2, n2, r1, n1
                else:
                    continue
                if not all(r_near in self.graph.edges[fe]["routes"] for fe in edges_sp):
                    continue
                if any(r_far in self.graph.edges[fe]["routes"] for fe in edges_sp):
                    continue

                # Replace old interline at h_topo with continuous r_far junction.
                self.graph.edges[j_edge]["interlines"].pop(il_key, None)
                jdir = 1 if n_far[1] < n_near[1] else -1
                self.graph.edges[j_edge]["routes"].setdefault(r_far, []).append(
                    (f"align_il_{r_far}_{r_near}", jdir)
                )

                # Move r_near -> r_far along edges_sp and their intermediate junctions.
                for idx_e, fe in enumerate(edges_sp):
                    trips = self.graph.edges[fe]["routes"].pop(r_near, [])
                    self.graph.edges[fe]["routes"].setdefault(r_far, []).extend(trips)
                    if idx_e + 1 < len(edges_sp):
                        vm = sp[idx_e + 1]
                        na = _node_on(fe, vm)
                        nb = _node_on(edges_sp[idx_e + 1], vm)
                        if (na, nb) in self.graph.edges:
                            jtrips = self.graph.edges[na, nb]["routes"].pop(r_near, [])
                            self.graph.edges[na, nb]["routes"].setdefault(r_far, []).extend(jtrips)

                # At hub_topo, convert r_near's through-junction into an r_far<->r_near interline.
                hub_in = _node_on(edges_sp[-1], hub_topo)
                for nbr in self.graph.nodes[hub_in].get("order", ()):
                    if (hub_in, nbr) not in self.graph.edges:
                        continue
                    junc_h = self.graph.edges[hub_in, nbr]
                    if r_near in junc_h["routes"]:
                        junc_h["routes"].pop(r_near, None)
                        il_new = (
                            ((hub_in, r_far), (nbr, r_near))
                            if hub_in <= nbr
                            else ((nbr, r_near), (hub_in, r_far))
                        )
                        junc_h.setdefault("interlines", {})[il_new] = cnt

    def _sortRoutes(self, timeLimit=30):
        def edgeString(edge):
            (a, (a, b, i)), (b, (a, b, i)) = edge
            return '{}_{}_{}'.format(a, b, i)

        edge_routes = {}
        comp_graph = nx.Graph()
        for edge in self.graph.edges:
            currentEdge = self.graph.edges[edge]
            if not currentEdge['junction']:
                canon = fullEdge(edge[0])
                routes = [r for r in sorted(currentEdge['routes'])
                          if self.route_colors.get(r, '') != '']
                if len(routes) <= 1:
                    for r in routes:
                        currentEdge['sequence'].append(r)
                        currentEdge['width'] += self._getTotalThickness(canon, r)
                else:
                    edge_routes[canon] = routes
                    comp_graph.add_node(canon)

        for edge, routes in edge_routes.items():
            rset = set(routes)
            for end in edge:
                for other in self.graph.nodes[end]['order']:
                    otherEdge = fullEdge(other)
                    if otherEdge in edge_routes:
                        other_rset = set(edge_routes[otherEdge])
                        j_pairs = [
                            (rA, rB)
                            for rA, rB, _ in _junction_route_pairs(
                                self.graph.edges[end, other], end, other
                            )
                            if rA in rset and rB in other_rset
                        ]
                        if len(j_pairs) >= 2:
                            comp_graph.add_edge(edge, otherEdge)

        total_obj = 0.0
        for comp_idx, comp in enumerate(sorted(nx.connected_components(comp_graph), key=len, reverse=True)):
            problem = LpProblem(f'route_crossings_{comp_idx}')
            problem += 0, 'Minimize crossings'
            crossings = []
            seq_vars = {}
            pre_vars = {}

            for edge in comp:
                routes = edge_routes[edge]
                N = len(routes)
                estr = 'edge_' + edgeString(edge) + '_{}'
                s = {r: LpVariable(estr.format(r), 0, N - 1, cat='Integer')
                     for r in routes}
                seq_vars[edge] = s
                estr += '_{}'
                pre_vars[edge] = {}
                for (r1, r2) in combinations(routes, 2):
                    pre = LpVariable(estr.format(r1, r2), cat='Binary')
                    pre_vars[edge][r1, r2] = pre
                    problem += s[r1] + 1 <= s[r2] + N * (1 - pre), ''
                    problem += s[r2] + 1 <= s[r1] + N * pre, ''

            c_ctr = count()
            junc_ind = {}
            for edge in comp:
                routes = edge_routes[edge]
                rset = set(routes)
                p_edge = pre_vars[edge]
                for end in edge:
                    currentNode = self.graph.nodes[end]
                    # Prefer pushing unavoidable crossings (e.g. loop reversals)
                    # to turning arms at branching junctions (deg >= 3) rather than
                    # degree-2 bends or straight-through corridors.
                    is_deg2 = len(currentNode['order']) == 1
                    _, d_end = getDirection(self.graph.edges[edge]['geom'], firstNode(end))
                    for other in currentNode['order']:
                        otherEdge = fullEdge(other)
                        if otherEdge not in pre_vars:
                            continue
                        if is_deg2:
                            w_junc = 2.0
                        else:
                            _, d_oth = getDirection(self.graph.edges[otherEdge]['geom'], firstNode(other))
                            w_junc = 1.5 if float(np.dot(d_end, d_oth)) < -0.85 else 1.0
                        p_other = pre_vars[otherEdge]
                        other_rset = set(edge_routes[otherEdge])
                        j_pairs = [
                            (rA, rB)
                            for rA, rB, _ in _junction_route_pairs(
                                self.graph.edges[end, other], end, other
                            )
                            if rA in rset and rB in other_rset
                        ]
                        y = None
                        if len(j_pairs) >= 2:
                            jk = (end, other) if end <= other else (other, end)
                            if jk not in junc_ind:
                                y = LpVariable(f'y_{len(junc_ind)}', 0, 1, cat='Continuous')
                                junc_ind[jk] = y
                                # Small per-junction penalty concentrates unavoidable
                                # loop crossings at one junction instead of scrambling
                                # route order across multiple turns.
                                crossings.append(0.25 * y)
                            y = junc_ind[jk]
                        for (r1_a, r1_b), (r2_a, r2_b) in combinations(j_pairs, 2):
                            if r1_a == r2_a or r1_b == r2_b:
                                continue
                            if r1_a < r2_a:
                                if (r1_a, r2_a) not in p_edge:
                                    continue
                                pa = p_edge[r1_a, r2_a]
                            else:
                                if (r2_a, r1_a) not in p_edge:
                                    continue
                                pa = 1 - p_edge[r2_a, r1_a]
                            if r1_b < r2_b:
                                if (r1_b, r2_b) not in p_other:
                                    continue
                                pb = p_other[r1_b, r2_b]
                            else:
                                if (r2_b, r1_b) not in p_other:
                                    continue
                                pb = 1 - p_other[r2_b, r1_b]
                            c = LpVariable('c_{}'.format(next(c_ctr)), 0, 1, cat='Continuous')
                            if firstNode(end) == firstNode(other):
                                problem += pa + pb - 1 <= c, ''
                                problem += 1 - pa - pb <= c, ''
                            else:
                                problem += pa - pb <= c, ''
                                problem += pb - pa <= c, ''
                            if y is not None:
                                problem += c <= y, ''
                            crossings.append(w_junc * c)
                    order = currentNode['order']
                    idx_map = {o: i for i, o in enumerate(order)}
                    arm_nbr_indices = {}
                    if len(order) >= 3:
                        for o in order:
                            r_to_idxs = {}
                            for o_other in order:
                                if o_other == o or (o, o_other) not in self.graph.edges:
                                    continue
                                for rA, _, _ in _junction_route_pairs(
                                    self.graph.edges[o, o_other], o, o_other
                                ):
                                    r_to_idxs.setdefault(rA, set()).add(idx_map[o_other])
                            arm_nbr_indices[o] = r_to_idxs
                    for o1, o2 in combinations(order, 2):
                        j1 = self.graph.edges[end, o1]
                        j2 = self.graph.edges[end, o2]
                        jr1 = list(dict.fromkeys(
                            (rA, rB) for rA, rB, _ in _junction_route_pairs(j1, end, o1)
                            if rA in rset
                        ))
                        jr2 = list(dict.fromkeys(
                            (rA, rB) for rA, rB, _ in _junction_route_pairs(j2, end, o2)
                            if rA in rset
                        ))
                        i1, i2 = idx_map[o1], idx_map[o2]
                        for (r1, r1_o), (r2, r2_o) in product(jr1, jr2):
                            if r1 == r2:
                                continue
                            # If r2 already crosses end->o1 via another arm before o1,
                            # or r1 already crosses end->o2 via another arm after o2,
                            # the two routes already cross at this intersection; placing
                            # the branching route on the far side peels off its existing
                            # through-line without adding a new crossing.
                            already_crosses = (
                                any(ix < i1 for ix in arm_nbr_indices.get(o2, {}).get(r2_o, ()))
                                or any(ix > i2 for ix in arm_nbr_indices.get(o1, {}).get(r1_o, ()))
                            )
                            w_branch = 0.05 if already_crosses else 0.5
                            reverse = not firstNode(end)
                            if r1 > r2:
                                p = p_edge[r2, r1]
                                reverse = not reverse
                            else:
                                p = p_edge[r1, r2]
                            crossings.append((1 - p) * w_branch if reverse else p * w_branch)

            if crossings:
                problem.setObjective(lpSum(crossings))
                problem.solve(PULP_CBC_CMD(msg=False, timeLimit=timeLimit))
                obj = lpvalue(problem.objective)
                if obj is not None:
                    total_obj += obj

            for edge, s_vars in seq_vars.items():
                currentEdge = self.graph.edges[edge]
                ordered = sorted(
                    [(0.0 if s.value() is None else s.value(), r) for (r, s) in s_vars.items()]
                )
                for _, r in ordered:
                    currentEdge['sequence'].append(r)
                    currentEdge['width'] += self._getTotalThickness(edge, r)
        print('total crossings objective:', total_obj)

    @staticmethod
    def _isThickRoute(route):
        route_str = str(route)
        if route_str in {'7', '301', '302'}:
            return True
        return route_str.isdigit() and 200 <= int(route_str) < 300

    def _getTotalThickness(self, edge, route):
        if self._isThickRoute(route):
            return (2 * self.thickness + self.spacing) * self.pixelSize
        return self.totalThickness

    def _getLineThickness(self, edge, route):
        if self._isThickRoute(route):
            return self.thickness * 2
        return self.thickness

    def _findOffsets(self):
        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                offset = -self.graph.edges[edge]['width'] / 2.
                self.graph.edges[edge]['offsets'] = {}
                for route in self.graph.edges[edge]['sequence']:
                    thickness = self._getTotalThickness(edge, route)
                    offset += thickness / 2.
                    self.graph.edges[edge]['offsets'][route] = 0.0 if abs(offset) < 1e-9 else offset
                    offset += thickness / 2.

    @staticmethod
    def _densify_coords(coords, max_seg=25.0):
        """Subdivide polyline segments longer than *max_seg* metres."""
        out = [np.asarray(coords[0], dtype=float)]
        for p0, p1 in zip(coords[:-1], coords[1:]):
            a = np.asarray(p0, dtype=float)
            b = np.asarray(p1, dtype=float)
            seg_len = float(np.linalg.norm(b - a))
            if seg_len > max_seg:
                steps = int(math.ceil(seg_len / max_seg))
                for k in range(1, steps + 1):
                    out.append(a + (k / steps) * (b - a))
            else:
                out.append(b)
        return out

    @staticmethod
    def _tangent_at_dist(geom, dist):
        """Return unit tangent vector of *geom* at arc-length *dist*."""
        eps = min(2.0, geom.length * 0.1)
        d0 = max(0.0, dist - eps)
        d1 = min(geom.length, dist + eps)
        if d1 - d0 < 1e-6:
            return np.array([1.0, 0.0])
        p0 = np.array(geom.interpolate(d0).coords[0])
        p1 = np.array(geom.interpolate(d1).coords[0])
        v = p1 - p0
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else np.array([1.0, 0.0])

    def _separate_parallel_corridors(self):
        """Push smaller non-touching parallel corridors away from wider bundles to prevent crowding."""
        non_junc = []
        topo_node_edges = {}
        topo_adj = {}
        for edge in self.graph.edges:
            data = self.graph.edges[edge]
            if data['junction'] or data.get('width', 0.0) <= 0.0:
                continue
            fe = fullEdge(edge[0])
            u, v = fe[0][0], fe[1][0]
            topo_node_edges.setdefault(u, []).append(fe)
            topo_node_edges.setdefault(v, []).append(fe)
            topo_adj.setdefault(u, set()).add(v)
            topo_adj.setdefault(v, set()).add(u)
            if data['geom'].length < 1.0:
                continue
            non_junc.append(fe)

        movable_nodes = {
            u
            for u, elist in topo_node_edges.items()
            if len(elist) == 2 and all(self.graph.edges[fe]['geom'].length >= 60.0 for fe in elist)
        }
        bounds = {fe: self.graph.edges[fe]['geom'].bounds for fe in non_junc}
        extra_gap = 0.75 * self.totalThickness

        # Identify crowding wide edges for each smaller edge
        crowders = {}
        for e_small in non_junc:
            d_small = self.graph.edges[e_small]
            w_small = d_small['width']
            g_small = d_small['geom']
            if g_small.length < 60.0:
                continue
            bs = bounds[e_small]
            nodes_s = {e_small[0][0], e_small[1][0]}
            near_nodes_s = set(nodes_s)
            for u in nodes_s:
                near_nodes_s.update(topo_adj.get(u, ()))
            for e_wide in non_junc:
                if e_wide == e_small:
                    continue
                d_wide = self.graph.edges[e_wide]
                w_wide = d_wide['width']
                if w_wide <= w_small + 1e-6:
                    continue
                if d_wide['geom'].length < max(60.0, w_wide):
                    continue
                if not near_nodes_s.isdisjoint({e_wide[0][0], e_wide[1][0]}):
                    continue
                min_clear = 0.5 * (w_wide + w_small) + extra_gap
                bw = bounds[e_wide]
                if (
                    bs[2] + min_clear < bw[0]
                    or bw[2] + min_clear < bs[0]
                    or bs[3] + min_clear < bw[1]
                    or bw[3] + min_clear < bs[1]
                ):
                    continue
                g_wide = d_wide['geom']
                if g_small.distance(g_wide) >= min_clear or g_small.crosses(g_wide):
                    continue
                crowders.setdefault(e_small, []).append((e_wide, min_clear))

        if not crowders:
            return

        node_pushes = {}
        updated_pts = {}
        for e_small, wide_list in crowders.items():
            g_small = self.graph.edges[e_small]['geom']
            pts = self._densify_coords(list(g_small.coords), max_seg=25.0)
            n = len(pts)
            cum_s = [0.0]
            for a, b in zip(pts[:-1], pts[1:]):
                cum_s.append(cum_s[-1] + float(np.linalg.norm(b - a)))
            total_len = cum_s[-1]
            start_fixed = e_small[0][0] not in movable_nodes
            end_fixed = e_small[1][0] not in movable_nodes
            new_pts = [p.copy() for p in pts]
            displaced = [False] * n
            for i, p in enumerate(pts):
                if i == 0 and start_fixed:
                    continue
                if i == n - 1 and end_fixed:
                    continue
                taper = 1.0
                if start_fixed:
                    taper = min(taper, min(1.0, cum_s[i] / 35.0))
                if end_fixed:
                    taper = min(taper, min(1.0, (total_len - cum_s[i]) / 35.0))
                if taper <= 1e-3:
                    continue
                if i == 0:
                    t_s = pts[1] - pts[0]
                elif i == n - 1:
                    t_s = pts[-1] - pts[-2]
                else:
                    t_s = pts[i + 1] - pts[i - 1]
                tn = float(np.linalg.norm(t_s))
                t_s = t_s / tn if tn > 1e-9 else np.array([1.0, 0.0])

                best_push = None
                best_mag = 0.0
                for e_wide, min_clear in wide_list:
                    g_wide = self.graph.edges[e_wide]['geom']
                    s_q = g_wide.project(Point(p))
                    q = np.array(g_wide.interpolate(s_q).coords[0])
                    vec = p - q
                    dist = float(np.linalg.norm(vec))
                    if dist >= min_clear or dist < 1e-3:
                        continue
                    t_w = self._tangent_at_dist(g_wide, s_q)
                    if abs(float(np.dot(t_s, t_w))) < 0.5:
                        continue
                    need = min_clear - dist
                    if need > best_mag:
                        best_mag = need
                        best_push = (vec / dist) * need
                if best_push is not None:
                    if i == 0:
                        u = e_small[0][0]
                        prev = node_pushes.get(u)
                        if prev is None or best_mag > float(np.linalg.norm(prev)):
                            node_pushes[u] = best_push
                    elif i == n - 1:
                        u = e_small[1][0]
                        prev = node_pushes.get(u)
                        if prev is None or best_mag > float(np.linalg.norm(prev)):
                            node_pushes[u] = best_push
                    else:
                        new_pts[i] = p + best_push * taper
                        displaced[i] = True

            if any(displaced) or e_small[0][0] in node_pushes or e_small[1][0] in node_pushes:
                updated_pts[e_small] = (new_pts, displaced)

        # Apply shared degree-2 node displacements to both incident edges first,
        # blending the endpoint push smoothly along each incident edge so interior
        # vertices do not lag behind and form sharp elbows or concave dents.
        for u, push in node_pushes.items():
            push_norm = float(np.linalg.norm(push))
            push_dir = push / push_norm if push_norm > 1e-9 else None
            for fe in topo_node_edges[u]:
                orig_pts = self._densify_coords(list(self.graph.edges[fe]['geom'].coords), max_seg=25.0)
                entry = updated_pts.get(fe)
                if entry is None:
                    pts = [p.copy() for p in orig_pts]
                    disp = [False] * len(pts)
                else:
                    pts, disp = entry
                n = len(pts)
                cum_s = [0.0]
                for a, b in zip(orig_pts[:-1], orig_pts[1:]):
                    cum_s.append(cum_s[-1] + float(np.linalg.norm(b - a)))
                total_len = cum_s[-1]
                if fe[0][0] == u:
                    pts[0] = pts[0] + push
                    if push_dir is not None and total_len > 1e-6:
                        for k in range(1, n - 1):
                            blend = (1.0 - cum_s[k] / total_len) * push_norm
                            existing = float(np.dot(pts[k] - orig_pts[k], push_dir))
                            if blend > existing:
                                pts[k] = pts[k] + (blend - existing) * push_dir
                            disp[k] = True
                if fe[1][0] == u:
                    pts[-1] = pts[-1] + push
                    if push_dir is not None and total_len > 1e-6:
                        for k in range(1, n - 1):
                            blend = (cum_s[k] / total_len) * push_norm
                            existing = float(np.dot(pts[k] - orig_pts[k], push_dir))
                            if blend > existing:
                                pts[k] = pts[k] + (blend - existing) * push_dir
                            disp[k] = True
                updated_pts[fe] = (pts, disp)

        # Smooth displaced interior vertices and moved degree-2 nodes jointly
        # while preserving nominal non-overlapping clearance from crowders.
        node_min_clear = {}
        for u in node_pushes:
            reqs = []
            for fe in topo_node_edges[u]:
                w_s = self.graph.edges[fe]['width']
                for e_wide, _ in crowders.get(fe, ()):
                    w_w = self.graph.edges[e_wide]['width']
                    reqs.append((self.graph.edges[e_wide]['geom'], 0.5 * (w_w + w_s)))
            node_min_clear[u] = reqs

        for _ in range(4):
            for fe, (pts, disp) in updated_pts.items():
                n = len(pts)
                if n >= 3 and any(disp):
                    nxt = [p.copy() for p in pts]
                    for i in range(1, n - 1):
                        if disp[i]:
                            nxt[i] = 0.25 * pts[i - 1] + 0.5 * pts[i] + 0.25 * pts[i + 1]
                    updated_pts[fe] = (nxt, disp)
            for u in node_pushes:
                elist = topo_node_edges[u]
                if len(elist) != 2:
                    continue
                fe1, fe2 = elist
                pts1, _ = updated_pts[fe1]
                pts2, _ = updated_pts[fe2]
                if len(pts1) < 2 or len(pts2) < 2:
                    continue
                i1, nb1 = (0, 1) if fe1[0][0] == u else (-1, -2)
                i2, nb2 = (0, 1) if fe2[0][0] == u else (-1, -2)
                p_u = pts1[i1]
                p_cand = 0.25 * pts1[nb1] + 0.5 * p_u + 0.25 * pts2[nb2]
                pt_cand = Point(p_cand)
                if all(pt_cand.distance(g_w) >= req for g_w, req in node_min_clear.get(u, ())):
                    pts1[i1] = p_cand
                    pts2[i2] = p_cand

        for fe, (pts, _) in updated_pts.items():
            self.graph.edges[fe]['geom'] = LineString([tuple(p) for p in pts]).simplify(self.totalThickness / 2.)

    def _apply_edge_collapses(self, toKill):
        """Collapse short edges in *toKill* that do not share endpoints in this pass."""
        touched = set()
        for edge in toKill:
            A, B = edge
            if A not in self.graph or B not in self.graph or A in touched or B in touched:
                continue
            orderA = list(self.graph.nodes[A]['order'])
            orderB = list(self.graph.nodes[B]['order'])
            if any(o in touched for o in orderA) or any(o in touched for o in orderB):
                continue
            ab_routes = self.graph.edges[A, B]['routes']
            for endA, endB in product(orderA, orderB):
                if endA == endB:
                    continue
                juncA = self.graph.edges[A, endA]
                juncB = self.graph.edges[B, endB]
                routesA = juncA['routes']
                routesB = juncB['routes']
                bpA = juncA.get('block_pairs', {})
                bpB = juncB.get('block_pairs', {})
                routes = {}
                block_pairs = {}
                for r in set(routesA).intersection(routesB).intersection(ab_routes):
                    tripsA = {t[0] for t in routesA[r]}
                    tripsB = {t[0] for t in routesB[r]}
                    common = tripsA.intersection(tripsB)
                    if common:
                        merged_trips = set(common)
                        merged_bp = set()
                        for t1, t2 in bpA.get(r, set()) | bpB.get(r, set()):
                            if t1 in common or t2 in common:
                                merged_trips.add(t1)
                                merged_trips.add(t2)
                                merged_bp.add((t1, t2))
                        routes[r] = [(tid, 1) for tid in sorted(merged_trips)]
                        if merged_bp:
                            block_pairs[r] = merged_bp
                    elif not routesA[r] or not routesB[r]:
                        routes[r] = []
                interlines = {}
                pairsA = [
                    (r_end, r_ab)
                    for r_end, r_ab, _ in _junction_route_pairs(
                        juncA, endA, A
                    )
                    if r_ab in ab_routes
                ]
                pairsB = [
                    (r_ab, r_end)
                    for r_ab, r_end, _ in _junction_route_pairs(
                        juncB, B, endB
                    )
                    if r_ab in ab_routes
                ]
                for r_endA, r_ab1 in pairsA:
                    for r_ab2, r_endB in pairsB:
                        if r_ab1 == r_ab2 and r_endA != r_endB:
                            key = (
                                ((endA, r_endA), (endB, r_endB))
                                if endA <= endB
                                else ((endB, r_endB), (endA, r_endA))
                            )
                            interlines[key] = interlines.get(key, 0) + 1
                if (endA, endB) not in self.graph.edges:
                    self.graph.add_edge(
                        endA,
                        endB,
                        junction=True,
                        routes=routes,
                        interlines=interlines,
                        block_pairs=block_pairs,
                    )
                else:
                    if routes:
                        existing = self.graph.edges[endA, endB]['routes']
                        for r, tlist in routes.items():
                            existing.setdefault(r, []).extend(tlist)
                    if block_pairs:
                        existing_bp = self.graph.edges[endA, endB].setdefault('block_pairs', {})
                        for r, bps in block_pairs.items():
                            existing_bp.setdefault(r, set()).update(bps)
                    if interlines:
                        existing_il = self.graph.edges[endA, endB].setdefault('interlines', {})
                        for k, cnt in interlines.items():
                            existing_il[k] = existing_il.get(k, 0) + cnt
            for endA in orderA:
                order = self.graph.nodes[endA]['order']
                i = order.index(A)
                replacement = [n for n in orderB if n != endA and n not in order]
                self.graph.nodes[endA]['order'] = order[0:i] + replacement + order[i+1:]
            for endB in orderB:
                order = self.graph.nodes[endB]['order']
                i = order.index(B)
                replacement = [n for n in orderA if n != endB and n not in order]
                self.graph.nodes[endB]['order'] = order[0:i] + replacement + order[i+1:]
            self.graph.remove_nodes_from(edge)
            touched.update([A, B, *orderA, *orderB])

    def _run_trim_collapses(self):
        """Iteratively trim and collapse edges whose combined endpoint trims exceed length."""
        while True:
            toKill = []
            for edge in self.graph.edges:
                currentEdge = self.graph.edges[edge]
                if not currentEdge['junction']:
                    A, B = edge
                    trimA = self._calcEdgeTrim(A, currentEdge)
                    trimB = self._calcEdgeTrim(B, currentEdge)
                    self.graph.nodes[A]['trim'] = trimA
                    self.graph.nodes[B]['trim'] = trimB
                    length = currentEdge['geom'].length
                    if trimA + trimB > length:
                        ab_routes = set(currentEdge['routes'])
                        contA = self._continuing_routes_at_node(A, ab_routes)
                        contB = self._continuing_routes_at_node(B, ab_routes)
                        termA = ab_routes - contA
                        termB = ab_routes - contB
                        min_keep = min(2.0, 0.1 * length)
                        # Preserve a short terminal arrival segment when a route enters
                        # from one end and terminates at the other, so collapsing the
                        # edge does not drop that route before the terminal hub.
                        if termB and (termB & contA) and not termA and trimA + min_keep < length:
                            self.graph.nodes[B]['trim'] = max(0.0, length - trimA - min_keep)
                            continue
                        if termA and (termA & contB) and not termB and trimB + min_keep < length:
                            self.graph.nodes[A]['trim'] = max(0.0, length - trimB - min_keep)
                            continue
                        toKill.append(edge)
                    elif length - (trimA + trimB) < 5.0:
                        ordA = self.graph.nodes[A].get('order', ())
                        ordB = self.graph.nodes[B].get('order', ())
                        if ordA and ordB and (len(ordA) == 1 or len(ordB) == 1):
                            ab_routes = set(currentEdge['routes'])
                            contA = self._continuing_routes_at_node(A, ab_routes)
                            contB = self._continuing_routes_at_node(B, ab_routes)
                            if ab_routes <= contA and ab_routes <= contB:
                                toKill.append(edge)
            if not toKill:
                break
            self._apply_edge_collapses(toKill)

    def _resolve_reversal_trims(self):
        """Synchronize trims on surviving junctions whose endpoints still double back."""
        for _ in range(8):
            to_kill = []
            fixes = 0
            for edge in list(self.graph.edges):
                if edge not in self.graph.edges or not self.graph.edges[edge]['junction']:
                    continue
                if not self.graph.edges[edge]['routes'] and not self.graph.edges[edge].get('interlines'):
                    continue
                A, B = edge
                eA, eB = fullEdge(A), fullEdge(B)
                gA, gB = self.graph.edges[eA]['geom'], self.graph.edges[eB]['geom']
                otherA = eA[1] if A == eA[0] else eA[0]
                otherB = eB[1] if B == eB[0] else eB[0]
                tA = self.graph.nodes[A]['trim']
                tB = self.graph.nodes[B]['trim']
                remA = gA.length - self.graph.nodes[otherA]['trim']
                remB = gB.length - self.graph.nodes[otherB]['trim']
                posA = tA if firstNode(A) else max(0.0, gA.length - tA)
                posB = tB if firstNode(B) else max(0.0, gB.length - tB)
                pA = np.array(gA.interpolate(min(max(0.0, posA), gA.length)).coords[0])
                pB = np.array(gB.interpolate(min(max(0.0, posB), gB.length)).coords[0])
                _, dA = getDirection(gA, firstNode(A))
                _, dB = getDirection(gB, firstNode(B))
                diff = pB - pA
                dist = float(np.linalg.norm(diff))
                if dist < 2.0:
                    continue
                projA = float(np.dot(diff, dA))
                projB = float(np.dot(-diff, dB))
                if projA / dist > 0.25:
                    if tA + projA < remA - 5.0:
                        self.graph.nodes[A]['trim'] = tA + projA
                        fixes += 1
                    elif eA not in to_kill:
                        to_kill.append(eA)
                if projB / dist > 0.25:
                    if tB + projB < remB - 5.0:
                        self.graph.nodes[B]['trim'] = tB + projB
                        fixes += 1
                    elif eB not in to_kill:
                        to_kill.append(eB)
            if to_kill:
                self._apply_edge_collapses(to_kill)
                self._run_trim_collapses()
            elif fixes == 0:
                break

    def _are_non_crossing_at_node(self, node, r1, o1, r2, o2):
        """Return True if curves *(node, r1) -> o1* and *(node, r2) -> o2* do not need to cross."""
        if o1 == o2:
            return True
        order = self.graph.nodes[node]['order']
        if o1 not in order or o2 not in order:
            return False
        edge_data = self.graph.edges[fullEdge(node)]
        if r1 not in edge_data['offsets'] or r2 not in edge_data['offsets']:
            return False
        off1 = edge_data['offsets'][r1]
        off2 = edge_data['offsets'][r2]
        if not firstNode(node):
            off1, off2 = -off1, -off2
        i1, i2 = order.index(o1), order.index(o2)
        return (i1 < i2 and off1 > off2) or (i1 > i2 and off1 < off2)

    def _target_curve_spacing(self, node, r1, r2):
        """Return the nominal center-to-center spacing between *r1* and *r2* leaving *node*."""
        fe = fullEdge(node)
        edge_data = self.graph.edges[fe]
        sep = abs(edge_data['offsets'][r1] - edge_data['offsets'][r2])
        min_pair = 0.5 * (
            self._getTotalThickness(fe, r1) + self._getTotalThickness(fe, r2)
        )
        return min(sep, min_pair)

    def _resolve_branch_clearances(self):
        """Trim branch endpoints whose offset segment is crossed or pinched by a sibling junction."""
        for _ in range(2):
            seg_geoms = {}
            node_points = {}
            node_dirs = {}
            for edge in self.graph.edges:
                if self.graph.edges[edge]['junction']:
                    continue
                A, B = fullEdge(edge[0])
                currentEdge = self.graph.edges[edge]
                trimA = self.graph.nodes[A]['trim']
                trimB = self.graph.nodes[B]['trim']
                if trimA + trimB >= currentEdge['geom'].length - 1e-3:
                    continue
                trimmed = _slice_edge_geom(currentEdge['geom'], trimA, trimB)
                centreGeom = trimmed.simplify(self.totalThickness / 2.)
                _, node_dirs[A] = getDirection(centreGeom, True)
                _, node_dirs[B] = getDirection(centreGeom, False)
                node_points[A] = {}
                node_points[B] = {}
                for route in currentEdge['sequence']:
                    geom = _oriented_offset_curve(centreGeom, currentEdge['offsets'][route])
                    node_points[A][route] = geom.coords[0]
                    node_points[B][route] = geom.coords[-1]
                    seg_geoms[(fullEdge(A), route)] = geom

            junc_curves = self._build_junction_curves(node_points, node_dirs)
            by_node_route = {}
            by_node = {}
            for key, info in junc_curves.items():
                by_node_route.setdefault((info['A'], info['routeA']), []).append((key, info['B'], info['routeB']))
                by_node_route.setdefault((info['B'], info['routeB']), []).append((key, info['A'], info['routeA']))
                by_node.setdefault(info['A'], []).append((key, info['routeA'], info['B'], info['routeB']))
                by_node.setdefault(info['B'], []).append((key, info['routeB'], info['A'], info['routeA']))

            extra_trims = {}
            for (_, route), inc in by_node_route.items():
                if len(inc) < 2:
                    continue
                for (k1, o1, ro1), (k2, o2, ro2) in combinations(inc, 2):
                    for (kj, _, _), (_, ok, rok) in (((k1, o1, ro1), (k2, o2, ro2)), ((k2, o2, ro2), (k1, o1, ro1))):
                        c_ls = junc_curves[kj]['ls']
                        seg_key = (fullEdge(ok), rok)
                        if seg_key not in seg_geoms:
                            continue
                        s_ls = seg_geoms[seg_key]
                        if not _curves_strictly_cross(c_ls, s_ls):
                            continue
                        inter = c_ls.intersection(s_ls)
                        if inter.geom_type == 'Point':
                            ipts = (inter,)
                        elif inter.geom_type == 'MultiPoint':
                            ipts = tuple(inter.geoms)
                        elif inter.geom_type == 'LineString':
                            ipts = (inter.interpolate(0.0), inter.interpolate(1.0, normalized=True))
                        else:
                            continue
                        max_s = 0.0
                        for p in ipts:
                            proj = s_ls.project(p)
                            dist_from_ok = proj if firstNode(ok) else (s_ls.length - proj)
                            if dist_from_ok < s_ls.length * 0.5:
                                max_s = max(max_s, dist_from_ok)
                        if max_s > 0.0:
                            need = max_s + max(self.minRadius * 1.5, 15.0)
                            extra_trims[ok] = max(extra_trims.get(ok, 0.0), need)

            for node, inc in by_node.items():
                if len(inc) < 2:
                    continue
                for (k1, r1, o1, ro1), (k2, r2, o2, ro2) in combinations(inc, 2):
                    if r1 == r2 or o1 == o2:
                        continue
                    if not self._are_non_crossing_at_node(node, r1, o1, r2, o2):
                        continue
                    target_sep = self._target_curve_spacing(node, r1, r2)
                    if junc_curves[k1]['ls'].distance(junc_curves[k2]['ls']) >= target_sep * 0.75:
                        continue
                    for (k_bez, o_bez, ro_bez), (k_other, _, _) in (
                        ((k1, o1, ro1), (k2, o2, ro2)),
                        ((k2, o2, ro2), (k1, o1, ro1)),
                    ):
                        if not junc_curves[k_bez]['used_fallback']:
                            continue
                        if o_bez not in node_points or ro_bez not in node_points[o_bez]:
                            continue
                        other_ls = junc_curves[k_other]['ls']
                        if Point(node_points[o_bez][ro_bez]).distance(other_ls) >= target_sep * 0.9:
                            continue
                        seg_key = (fullEdge(o_bez), ro_bez)
                        if seg_key not in seg_geoms:
                            continue
                        s_ls = seg_geoms[seg_key]
                        inter = s_ls.intersection(other_ls.buffer(target_sep))
                        if inter.is_empty:
                            continue
                        if inter.geom_type == 'Point':
                            ipts = [inter]
                        elif inter.geom_type == 'LineString':
                            ipts = [Point(inter.coords[0]), Point(inter.coords[-1])]
                        elif hasattr(inter, 'geoms'):
                            ipts = []
                            for g in inter.geoms:
                                if g.geom_type == 'Point':
                                    ipts.append(g)
                                elif g.geom_type == 'LineString':
                                    ipts.extend([Point(g.coords[0]), Point(g.coords[-1])])
                        else:
                            continue
                        max_allowed = min(s_ls.length * 0.4, target_sep * 2.5)
                        max_s = 0.0
                        for p in ipts:
                            proj = s_ls.project(p)
                            dist_from_o = proj if firstNode(o_bez) else (s_ls.length - proj)
                            if dist_from_o < max_allowed:
                                max_s = max(max_s, dist_from_o)
                        if max_s > 0.0:
                            need = max_s + self.minRadius
                            extra_trims[o_bez] = max(extra_trims.get(o_bez, 0.0), need)

            if not extra_trims:
                break
            applied = False
            for node, extra in extra_trims.items():
                fe = fullEdge(node)
                other = fe[1] if node == fe[0] else fe[0]
                g_len = self.graph.edges[fe]['geom'].length
                cur_trim = self.graph.nodes[node]['trim']
                other_trim = self.graph.nodes[other]['trim']
                if cur_trim + extra + other_trim < g_len - 5.0:
                    self.graph.nodes[node]['trim'] = cur_trim + extra
                    applied = True
            if not applied:
                break

    def _required_corner_trim(self, node, other, junc_edge, radius):
        """Return the trim required at *node* for a circular corner of *radius* to *other*."""
        T = np.array([[0, 1], [-1, 0]])
        ce = self.graph.edges[fullEdge(node)]
        oe = self.graph.edges[fullEdge(other)]
        endA, dA = getDirection(ce['geom'], firstNode(node))
        endO, dO = getDirection(oe['geom'], firstNode(other))
        cosAO = np.dot(dA, dO)
        sinAO = _cross2d(dA, dO)
        if abs(sinAO) < 1e-9:
            return 0.0
        tAO2 = abs(sinAO) / max(1.0 + cosAO, 1e-300)
        setback = radius / tAO2
        req = 0.0
        for rA, rO, _ in _junction_route_pairs(self.graph.edges[junc_edge], node, other):
            if rA not in ce['offsets'] or rO not in oe['offsets']:
                continue
            offA = ce['offsets'][rA] if firstNode(node) else -ce['offsets'][rA]
            offO = oe['offsets'][rO] if firstNode(other) else -oe['offsets'][rO]
            pA = endA + offA * np.dot(dA, T)
            pO = endO + offO * np.dot(dO, T)
            adjustment = _cross2d(pO - pA, dO) / sinAO
            req = max(req, max(0.0, setback + adjustment))
        return req

    def _resolve_pinched_corners(self):
        """Widen the smaller-bundle turning corner when opposite turns collide or pinch a middle route."""
        def _widen_corner(candidates, deficit, node_dirs):
            for k_widen in candidates:
                junc_edge = k_widen[0]
                u, v = junc_edge
                if u not in node_dirs or v not in node_dirs:
                    continue
                d_u, d_v = node_dirs[u], node_dirs[v]
                angle = float(np.arctan2(abs(_cross2d(d_u, d_v)), np.dot(d_u, d_v)))
                if not (np.deg2rad(35.0) <= angle <= np.deg2rad(145.0)):
                    continue
                apex_factor = 1.0 / math.sin(angle / 2.0) - 1.0
                if apex_factor < 0.1:
                    continue
                cur_extra_r = self.graph.edges[junc_edge].get('extra_radius', 0.0)
                delta_r = deficit / apex_factor
                target_extra_r = min(60.0, cur_extra_r + delta_r)

                # Cap extra_radius so neither leg is over-trimmed
                tan_half = math.tan(angle / 2.0)
                for w, opp in ((u, v), (v, u)):
                    fe = fullEdge(w)
                    other_end = fe[1] if w == fe[0] else fe[0]
                    g_len = self.graph.edges[fe]['geom'].length
                    max_trim = g_len - self.graph.nodes[other_end]['trim'] - max(15.0, g_len * 0.25)
                    req = self._required_corner_trim(w, opp, junc_edge, self.minRadius + target_extra_r)
                    if req > max_trim:
                        excess = req - max_trim
                        target_extra_r = min(target_extra_r, max(cur_extra_r, target_extra_r - excess * tan_half))

                if target_extra_r <= cur_extra_r + 1.0:
                    continue
                req_u = self._required_corner_trim(u, v, junc_edge, self.minRadius + target_extra_r)
                req_v = self._required_corner_trim(v, u, junc_edge, self.minRadius + target_extra_r)
                self.graph.edges[junc_edge]['extra_radius'] = target_extra_r
                self.graph.nodes[u]['trim'] = max(self.graph.nodes[u]['trim'], req_u)
                self.graph.nodes[v]['trim'] = max(self.graph.nodes[v]['trim'], req_v)
                return True
            return False

        for _ in range(2):
            node_points = {}
            node_dirs = {}
            for edge in self.graph.edges:
                if self.graph.edges[edge]['junction']:
                    continue
                A, B = fullEdge(edge[0])
                currentEdge = self.graph.edges[edge]
                trimA = self.graph.nodes[A]['trim']
                trimB = self.graph.nodes[B]['trim']
                if trimA + trimB >= currentEdge['geom'].length - 1e-3:
                    continue
                trimmed = _slice_edge_geom(currentEdge['geom'], trimA, trimB)
                centreGeom = trimmed.simplify(self.totalThickness / 2.)
                _, node_dirs[A] = getDirection(centreGeom, True)
                _, node_dirs[B] = getDirection(centreGeom, False)
                node_points[A] = {}
                node_points[B] = {}
                for route in currentEdge['sequence']:
                    geom = _oriented_offset_curve(centreGeom, currentEdge['offsets'][route])
                    node_points[A][route] = geom.coords[0]
                    node_points[B][route] = geom.coords[-1]

            junc_curves = self._build_junction_curves(node_points, node_dirs)
            by_node = {}
            by_vertex = {}
            for key, info in junc_curves.items():
                by_node.setdefault(info['A'], []).append((key, info['routeA'], info['B']))
                by_node.setdefault(info['B'], []).append((key, info['routeB'], info['A']))
                if not info['used_fallback'] and info['A'][0] == info['B'][0]:
                    d_a, d_b = node_dirs[info['A']], node_dirs[info['B']]
                    ang = float(np.arctan2(abs(_cross2d(d_a, d_b)), np.dot(d_a, d_b)))
                    if np.deg2rad(35.0) <= ang <= np.deg2rad(145.0):
                        by_vertex.setdefault(info['A'][0], []).append((key, info))

            widened = False

            # Pass 1: middle straight-through route pinched between two opposite turning corners.
            for k_mid, info in junc_curves.items():
                if not info['used_fallback']:
                    continue
                A, B = info['A'], info['B']
                rA, rB = info['routeA'], info['routeB']
                seqA = self.graph.edges[fullEdge(A)]['sequence']
                seqB = self.graph.edges[fullEdge(B)]['sequence']
                if rA not in seqA or rB not in seqB:
                    continue
                idxA, idxB = seqA.index(rA), seqB.index(rB)

                nbrs_A = [
                    (k, o, self._target_curve_spacing(A, rA, r))
                    for k, r, o in by_node.get(A, ())
                    if k != k_mid
                    and r != rA
                    and o != B
                    and not junc_curves[k]['used_fallback']
                    and r in seqA
                    and abs(seqA.index(r) - idxA) == 1
                    and self._are_non_crossing_at_node(A, rA, B, r, o)
                ]
                nbrs_B = [
                    (k, o, self._target_curve_spacing(B, rB, r))
                    for k, r, o in by_node.get(B, ())
                    if k != k_mid
                    and r != rB
                    and o != A
                    and not junc_curves[k]['used_fallback']
                    and r in seqB
                    and abs(seqB.index(r) - idxB) == 1
                    and self._are_non_crossing_at_node(B, rB, A, r, o)
                ]

                for (k1, o1, sep1), (k2, o2, sep2) in product(nbrs_A, nbrs_B):
                    if o1 == o2:
                        continue
                    ls1, ls2 = junc_curves[k1]['ls'], junc_curves[k2]['ls']
                    gap = ls1.distance(ls2)
                    needed = sep1 + sep2
                    if gap >= needed * 0.9:
                        continue
                    d1 = info['ls'].distance(ls1)
                    d2 = info['ls'].distance(ls2)
                    if min(d1, d2) >= min(sep1, sep2) * 0.85:
                        continue

                    candidates = sorted(
                        (k1, k2),
                        key=lambda k: (
                            junc_curves[k]['n_routes'],
                            self.graph.edges[k[0]].get('extra_radius', 0.0),
                        ),
                    )
                    if _widen_corner(candidates, needed - gap, node_dirs):
                        widened = True

            # Pass 2: two opposite non-crossing turning corners at the same intersection
            # colliding or overlapping directly (without a middle straight-through route).
            worst_by_junc_pair = {}
            for items in by_vertex.values():
                if len(items) < 2:
                    continue
                for (k1, i1), (k2, i2) in combinations(items, 2):
                    A1, B1 = i1['A'], i1['B']
                    A2, B2 = i2['A'], i2['B']
                    if not {A1, B1}.isdisjoint({A2, B2}):
                        continue
                    order = self.graph.nodes[A1]['order']
                    if B1 not in order or A2 not in order or B2 not in order:
                        continue
                    ib = order.index(B1)
                    ia2 = order.index(A2)
                    ib2 = order.index(B2)
                    if not ((ia2 < ib and ib2 < ib) or (ia2 > ib and ib2 > ib)):
                        continue
                    sep = 0.5 * (
                        self._getTotalThickness(fullEdge(A1), i1['routeA'])
                        + self._getTotalThickness(fullEdge(A2), i2['routeA'])
                    )
                    gap = i1['ls'].distance(i2['ls'])
                    if gap >= sep * 0.9:
                        continue
                    deficit = sep - gap
                    jp = (k1[0], k2[0]) if k1[0] <= k2[0] else (k2[0], k1[0])
                    prev = worst_by_junc_pair.get(jp)
                    if prev is None or deficit > prev[0]:
                        worst_by_junc_pair[jp] = (deficit, k1, k2)

            for deficit, k1, k2 in worst_by_junc_pair.values():
                candidates = sorted(
                    (k1, k2),
                    key=lambda k: (
                        junc_curves[k]['n_routes'],
                        self.graph.edges[k[0]].get('extra_radius', 0.0),
                    ),
                )
                if _widen_corner(candidates, deficit, node_dirs):
                    widened = True

            if not widened:
                break

    def _resolve_corner_overshoots(self):
        """Increase trims when post-trim simplification sharpens a corner and causes inner routes to overshoot."""
        for _ in range(2):
            node_points = {}
            node_dirs = {}
            for edge in self.graph.edges:
                if self.graph.edges[edge]['junction']:
                    continue
                A, B = fullEdge(edge[0])
                currentEdge = self.graph.edges[edge]
                trimA = self.graph.nodes[A]['trim']
                trimB = self.graph.nodes[B]['trim']
                if trimA + trimB >= currentEdge['geom'].length - 1e-3:
                    continue
                trimmed = _slice_edge_geom(currentEdge['geom'], trimA, trimB)
                centreGeom = trimmed.simplify(self.totalThickness / 2.)
                _, node_dirs[A] = getDirection(centreGeom, True)
                _, node_dirs[B] = getDirection(centreGeom, False)
                node_points[A] = {}
                node_points[B] = {}
                for route in currentEdge['sequence']:
                    geom = _oriented_offset_curve(centreGeom, currentEdge['offsets'][route])
                    node_points[A][route] = geom.coords[0]
                    node_points[B][route] = geom.coords[-1]

            extra_trims = {}
            for edge in self.graph.edges:
                if not self.graph.edges[edge]['junction']:
                    continue
                A, B = edge
                if A not in node_points or B not in node_points:
                    continue
                currentEdge = self.graph.edges[edge]
                edgeA = self.graph.edges[fullEdge(A)]
                edgeB = self.graph.edges[fullEdge(B)]
                dA = node_dirs[A]
                dB = node_dirs[B]
                sinAB = _cross2d(dA, dB)
                cosAB = float(np.dot(dA, dB))
                angle = float(np.arctan2(abs(sinAB), cosAB))
                if abs(np.sin(angle)) < np.sin(self.maxAngle) or abs(sinAB) <= 1e-9:
                    continue
                tan_half = float(np.tan(angle / 2.0))
                if abs(tan_half) <= 1e-9:
                    continue

                seqA = list(edgeA['sequence'])
                seqB = list(edgeB['sequence'])
                if firstNode(A) == firstNode(B):
                    seqB.reverse()
                right = sinAB > 0
                if right and firstNode(A) or not right and not firstNode(A):
                    seqA.reverse()
                    seqB.reverse()
                raw_pairs = [
                    (rA, rB)
                    for rA, rB, _ in _junction_route_pairs(currentEdge, A, B)
                    if rA in edgeA['offsets'] and rB in edgeB['offsets']
                    and rA in node_points[A] and rB in node_points[B]
                ]
                if not raw_pairs:
                    continue
                rA_set = {rA for rA, _ in raw_pairs}
                rB_set = {rB for _, rB in raw_pairs}
                routesA = [r for r in seqA if r in rA_set]
                routesB = [r for r in seqB if r in rB_set]
                if not routesA or not routesB:
                    continue
                offsetA0 = edgeA['offsets'][routesA[0]]
                offsetB0 = edgeB['offsets'][routesB[0]]
                base_r = self.minRadius + currentEdge.get('extra_radius', 0.0)
                idxA = {r: i for i, r in enumerate(routesA)}
                idxB = {r: i for i, r in enumerate(routesB)}
                for rA, rB in raw_pairs:
                    radius = self._junction_curve_radius(
                        edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, raw_pairs, rA, rB, base_r
                    )
                    setback = radius / tan_half
                    if abs(setback - radius) / radius > 1.0:
                        continue
                    ptA = np.array(node_points[A][rA])
                    ptB = np.array(node_points[B][rB])
                    corner = intersection(ptA, dA, ptB, dB)
                    if corner is None or not np.isfinite(corner).all():
                        continue
                    endA = corner + dA * setback
                    endB = corner + dB * setback
                    overA = float(np.dot(endA - ptA, dA))
                    overB = float(np.dot(endB - ptB, dB))
                    if cosAB < -0.85 and min(overA, overB) < -self.minRadius:
                        continue
                    if 0.5 < overA <= 50.0:
                        extra_trims[A] = max(extra_trims.get(A, 0.0), overA + 1.0)
                    if 0.5 < overB <= 50.0:
                        extra_trims[B] = max(extra_trims.get(B, 0.0), overB + 1.0)

            if not extra_trims:
                break
            applied = False
            for node, extra in extra_trims.items():
                fe = fullEdge(node)
                other = fe[1] if node == fe[0] else fe[0]
                g_len = self.graph.edges[fe]['geom'].length
                cur_trim = self.graph.nodes[node]['trim']
                other_trim = self.graph.nodes[other]['trim']
                if cur_trim + extra + other_trim < g_len - 5.0:
                    self.graph.nodes[node]['trim'] = cur_trim + extra
                    applied = True
            if not applied:
                break

    def _balance_t_stub_radii(self):
        """Widen the smaller-bundle turn at asymmetric dead-end T-stubs to balance both fans."""
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            fe = fullEdge(edge[0])
            hub_end = None
            j_end = None
            for end in fe:
                if len(self.graph.nodes[end]['order']) == 0:
                    hub_end = end
                    j_end = fe[1] if end == fe[0] else fe[0]
                    break
            if hub_end is None or j_end is None:
                continue

            nbrs = self.graph.nodes[j_end]['order']
            if len(nbrs) != 2:
                continue
            leg1, leg2 = nbrs
            if (leg1, j_end) not in self.graph.edges or (leg2, j_end) not in self.graph.edges:
                continue

            fe_stub = fullEdge(j_end)
            fe1 = fullEdge(leg1)
            fe2 = fullEdge(leg2)
            _, d_j = getDirection(self.graph.edges[fe_stub]['geom'], firstNode(j_end))
            _, d1 = getDirection(self.graph.edges[fe1]['geom'], firstNode(leg1))
            _, d2 = getDirection(self.graph.edges[fe2]['geom'], firstNode(leg2))
            if float(np.dot(d1, d2)) > -0.7:
                continue
            if abs(float(np.dot(d1, d_j))) > 0.5 or abs(float(np.dot(d2, d_j))) > 0.5:
                continue

            r1 = {rA for rA, _, _ in _junction_route_pairs(self.graph.edges[leg1, j_end], leg1, j_end)}
            r2 = {rA for rA, _, _ in _junction_route_pairs(self.graph.edges[leg2, j_end], leg2, j_end)}
            shared = r1 & r2
            if len(shared) < 2:
                continue

            w1 = self.graph.edges[fe1].get('width', 0.0)
            w2 = self.graph.edges[fe2].get('width', 0.0)
            width_diff = abs(w1 - w2)
            if width_diff < self.totalThickness:
                continue

            small_leg = leg1 if w1 < w2 else leg2
            junc_edge = (small_leg, j_end) if (small_leg, j_end) in self.graph.edges else (j_end, small_leg)
            cur_extra_r = self.graph.edges[junc_edge].get('extra_radius', 0.0)
            target_extra_r = min(50.0, max(cur_extra_r, 0.7 * width_diff))
            if target_extra_r <= cur_extra_r + 1.0:
                continue

            d_s = d1 if small_leg == leg1 else d2
            angle = float(np.arctan2(abs(_cross2d(d_s, d_j)), np.dot(d_s, d_j)))
            tan_half = math.tan(angle / 2.0)
            if tan_half <= 1e-6:
                continue

            # Cap extra_radius so neither the approach leg nor the stub is over-trimmed
            for w, opp in ((small_leg, j_end), (j_end, small_leg)):
                fe_w = fullEdge(w)
                other_end = fe_w[1] if w == fe_w[0] else fe_w[0]
                g_len = self.graph.edges[fe_w]['geom'].length
                max_trim = g_len - self.graph.nodes[other_end]['trim'] - max(20.0, g_len * 0.15)
                req = self._required_corner_trim(w, opp, junc_edge, self.minRadius + target_extra_r)
                if req > max_trim:
                    excess = req - max_trim
                    target_extra_r = min(
                        target_extra_r,
                        max(cur_extra_r, target_extra_r - excess * tan_half),
                    )

            if target_extra_r <= cur_extra_r + 1.0:
                continue
            req_s = self._required_corner_trim(small_leg, j_end, junc_edge, self.minRadius + target_extra_r)
            req_j = self._required_corner_trim(j_end, small_leg, junc_edge, self.minRadius + target_extra_r)
            self.graph.edges[junc_edge]['extra_radius'] = target_extra_r
            self.graph.nodes[small_leg]['trim'] = max(self.graph.nodes[small_leg]['trim'], req_s)
            self.graph.nodes[j_end]['trim'] = max(self.graph.nodes[j_end]['trim'], req_j)

    def _collapseEdges(self):
        self._run_trim_collapses()
        self._resolve_reversal_trims()
        self._resolve_corner_overshoots()
        self._resolve_branch_clearances()
        self._resolve_pinched_corners()
        self._balance_t_stub_radii()

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                A, B = fullEdge(edge[0])
                geom = _slice_edge_geom(
                    self.graph.edges[edge]['geom'],
                    self.graph.nodes[A]['trim'],
                    self.graph.nodes[B]['trim'],
                )
                self.graph.edges[edge]['geom'] = geom


    def _calcEdgeTrim(self, A, currentEdge):
        T = np.array([[0, 1], [-1, 0]])
        trimA = 0
        endA, dA = getDirection(currentEdge['geom'], firstNode(A))
        # if firstNode(A):
        #     coordsA = np.array(currentEdge['geom'].coords[:2])
        # else:
        #     coordsA = np.array(currentEdge['geom'].coords[-1:-3:-1])
        # dA = np.diff(coordsA, axis=0)
        # dA /= np.linalg.norm(dA)
        # dA = np.squeeze(dA)
        self.graph.nodes[A]['dir'] = dA
        for other in self.graph.nodes[A]['order']:
            if (A, other) in self.graph.edges:
                otherEdge = self.graph.edges[fullEdge(other)]
                for rA, rO, _ in _junction_route_pairs(self.graph.edges[A, other], A, other):
                    if rA not in currentEdge['offsets'] or rO not in otherEdge['offsets']:
                        continue
                    if firstNode(A):
                        offsetA = currentEdge['offsets'][rA]
                    else:
                        offsetA = -currentEdge['offsets'][rA]
                    pA = (endA + offsetA * np.dot(dA, T))

                    endO, dO = getDirection(otherEdge['geom'], firstNode(other))
                    if firstNode(other):
                    #     coordsO = np.array(otherEdge['geom'].coords[:2])
                        offsetO = otherEdge['offsets'][rO]
                    else:
                    #     coordsO = np.array(otherEdge['geom'].coords[-1:-3:-1])
                        offsetO = -otherEdge['offsets'][rO]
                    #
                    # dO = np.diff(coordsO, axis=0)
                    # dO /= np.linalg.norm(dO)
                    # dO = np.squeeze(dO)
                    pO = (endO + offsetO * np.dot(dO, T))
                    cosAO = np.dot(dA, dO)
                    sinAO = _cross2d(dA, dO)
                    angle = np.arctan2(abs(sinAO), cosAO)
                    self.graph.edges[A, other]['angle'] = angle
                    use_straight_trim = np.sin(self.maxAngle) > np.sin(angle)
                    if not use_straight_trim:
                        tAO2 = abs(sinAO) / max(1 + cosAO, 1e-300)  # trig ids!
                        setback = self.minRadius / tAO2
                        adjustment = _cross2d(pO - pA, dO) / sinAO
                        other_adjustment = _cross2d(pO - pA, dA) / sinAO
                        if cosAO < -0.85 and (setback + adjustment < 0.0 or setback + other_adjustment < 0.0):
                            use_straight_trim = True
                    if use_straight_trim:
                        lat_shift = abs(_cross2d(pO - pA, dA))
                        along = float(np.dot(pO - pA, dA))
                        radius = self.minRadius
                        needed = np.sqrt(
                            max(0.0, radius ** 2.0 - max(0.0, radius - lat_shift * 0.5) ** 2.0)
                        ) * 1.1
                        center_lat = abs(_cross2d(endO - endA, dA))
                        s_curve_need = min(center_lat * 1.25, currentEdge['geom'].length * 0.3)
                        needed = max(needed, s_curve_need)
                        trim = max(0.0, needed + along * 0.5)
                    else:
                        trim = max(0.0, setback + adjustment)
                    trimA = max(trimA, trim)
        return trimA

    @staticmethod
    def _junction_curve_radius(edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r):
        """Return corner radius for *(rA, rB)*, skipping nesting expansion when curves cross."""
        ia, ib = idxA.get(rA), idxB.get(rB)
        if ia is not None and ib is not None:
            crosses = any(
                (ia - idxA[oA]) * (ib - idxB[oB]) < 0
                for oA, oB in pair_list
                if oA in idxA and oB in idxB
            )
            if crosses:
                return base_r
        offsetA = abs(offsetA0 - edgeA['offsets'][rA])
        offsetB = abs(offsetB0 - edgeB['offsets'][rB])
        return base_r + min(offsetA, offsetB)

    def _build_junction_curves(self, node_points, node_dirs):
        """Build initial junction curves keyed by ``(edge, route_or_pair)``."""
        junc_curves = {}
        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                continue
            A, B = edge
            if A not in node_points or B not in node_points:
                continue
            currentEdge = self.graph.edges[edge]
            edgeA = self.graph.edges[fullEdge(A)]
            edgeB = self.graph.edges[fullEdge(B)]
            seqA = list(edgeA['sequence'])
            seqB = list(edgeB['sequence'])
            if firstNode(A) == firstNode(B):
                seqB.reverse()
            dA = node_dirs[A]
            dB = node_dirs[B]
            sinAB = _cross2d(dA, dB)
            cosAB = np.dot(dA, dB)
            angle = np.arctan2(abs(sinAB), cosAB)
            right = sinAB > 0
            if right and firstNode(A) or not right and not firstNode(A):
                seqA.reverse()
                seqB.reverse()
            raw_pairs = [
                (rA, rB, is_il)
                for rA, rB, is_il in _junction_route_pairs(currentEdge, A, B)
                if rA in edgeA['offsets'] and rB in edgeB['offsets']
            ]
            if not raw_pairs:
                continue
            rA_set = {rA for rA, _, _ in raw_pairs}
            rB_set = {rB for _, rB, _ in raw_pairs}
            routesA = [r for r in seqA if r in rA_set]
            routesB = [r for r in seqB if r in rB_set]
            if not routesA or not routesB:
                continue
            offsetA0 = edgeA['offsets'][routesA[0]]
            offsetB0 = edgeB['offsets'][routesB[0]]
            base_r = self.minRadius + currentEdge.get('extra_radius', 0.0)
            idxA = {r: i for i, r in enumerate(routesA)}
            idxB = {r: i for i, r in enumerate(routesB)}
            pair_list = [(rA, rB) for rA, rB, _ in raw_pairs]
            for rA, rB, is_il in raw_pairs:
                if rA not in node_points[A] or rB not in node_points[B]:
                    continue
                radius = self._junction_curve_radius(
                    edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r
                )
                ptA = np.array(node_points[A][rA])
                ptB = np.array(node_points[B][rB])
                pts, used_fallback = _build_junction_points(
                    ptA, dA, ptB, dB, radius, right, angle, self.maxAngle
                )
                if pts is None:
                    continue
                curve_key = (edge, (rA, rB) if is_il else rA)
                junc_curves[curve_key] = {
                    'pts': pts,
                    'ls': LineString(pts),
                    'used_fallback': used_fallback,
                    'A': A,
                    'B': B,
                    'routeA': rA,
                    'routeB': rB,
                    'is_interline': is_il,
                    'ptA': ptA,
                    'ptB': ptB,
                    'dA': dA,
                    'dB': dB,
                    'edgeA': edgeA,
                    'edgeB': edgeB,
                    'n_routes': len(raw_pairs),
                }
        return junc_curves

    @staticmethod
    def _curves_topologically_cross(info1, info2):
        """Return True if two curves on the same junction edge reverse relative route order."""
        seqA = list(info1['edgeA']['sequence'])
        seqB = list(info1['edgeB']['sequence'])
        if firstNode(info1['A']) == firstNode(info1['B']):
            seqB.reverse()
        r1a, r1b = info1['routeA'], info1['routeB']
        r2a, r2b = info2['routeA'], info2['routeB']
        if r1a not in seqA or r2a not in seqA or r1b not in seqB or r2b not in seqB:
            return False
        return (seqA.index(r1a) - seqA.index(r2a)) * (seqB.index(r1b) - seqB.index(r2b)) < 0

    def _resolve_branch_crossings(self, junc_curves, seg_geoms):
        """Adjust colliding sibling branch junctions so same-route branches diverge smoothly."""
        by_node_route = {}
        by_junc = {}
        for key, info in junc_curves.items():
            edge = key[0]
            by_node_route.setdefault((info['A'], info['routeA']), []).append((key, info['B'], info['routeB']))
            by_node_route.setdefault((info['B'], info['routeB']), []).append((key, info['A'], info['routeA']))
            by_junc.setdefault(edge, []).append(key)

        # Pass 1: peel circular-arc turns cleanly off curved straight-through siblings at minRadius.
        filleted = set()
        fillet_hosts = set()
        for (shared_node, _), inc in by_node_route.items():
            if len(inc) < 2:
                continue
            for (k1, _, _), (k2, _, _) in combinations(inc, 2):
                if not _curves_strictly_cross(junc_curves[k1]['ls'], junc_curves[k2]['ls']):
                    continue
                for k_adj, k_other_pair in ((k1, k2), (k2, k1)):
                    info = junc_curves[k_adj]
                    info_sib = junc_curves[k_other_pair]
                    if info['used_fallback'] or not info_sib['used_fallback']:
                        continue
                    edge_adj = k_adj[0]
                    str_pts = (
                        info_sib['pts']
                        if shared_node == info_sib['A']
                        else list(reversed(info_sib['pts']))
                    )
                    if shared_node == info['A']:
                        fillet = _fit_fillet_off_sibling(
                            str_pts, info['ptB'], info['dB'], self.minRadius
                        )
                    elif shared_node == info['B']:
                        fillet = _fit_fillet_off_sibling(
                            str_pts, info['ptA'], info['dA'], self.minRadius
                        )
                        if fillet is not None:
                            rev_pts = list(reversed(fillet[0]))
                            fillet = (rev_pts, LineString(rev_pts))
                    else:
                        fillet = None
                    if fillet is None:
                        continue
                    obstacles = [info_sib['ls']]
                    for end_node, end_route in ((info['A'], info['routeA']), (info['B'], info['routeB'])):
                        own_seg = (fullEdge(end_node), end_route)
                        if own_seg in seg_geoms:
                            obstacles.append(seg_geoms[own_seg])
                    for k_other in by_junc.get(edge_adj, ()):
                        if k_other != k_adj and not self._curves_topologically_cross(info, junc_curves[k_other]):
                            obstacles.append(junc_curves[k_other]['ls'])
                    fillet_tail = LineString(fillet[0][1:]) if len(fillet[0]) >= 3 else fillet[1]
                    if not any(fillet_tail.crosses(obs) for obs in obstacles):
                        info['pts'], info['ls'] = fillet
                        info['used_fallback'] = False
                        filleted.add(k_adj)
                        fillet_hosts.add(k_other_pair)
                        break

        # Pass 2: Bézier fallback for any remaining sibling-branch crossings.
        for (_, _), inc in by_node_route.items():
            if len(inc) < 2:
                continue
            for (k1, _, _), (k2, _, _) in combinations(inc, 2):
                if k1 in filleted or k2 in filleted:
                    continue
                if not _curves_strictly_cross(junc_curves[k1]['ls'], junc_curves[k2]['ls']):
                    continue
                order = sorted(
                    (k1, k2),
                    key=lambda k: (junc_curves[k]['n_routes'], 0 if junc_curves[k]['used_fallback'] else 1),
                )
                for k_adj in order:
                    info = junc_curves[k_adj]
                    edge_adj = k_adj[0]
                    obstacles = []
                    for end_node, end_route in ((info['A'], info['routeA']), (info['B'], info['routeB'])):
                        own_seg = (fullEdge(end_node), end_route)
                        if own_seg in seg_geoms:
                            obstacles.append(seg_geoms[own_seg])
                        for k_sib, o_sib, ro_sib in by_node_route.get((end_node, end_route), ()):
                            if k_sib != k_adj:
                                obstacles.append(junc_curves[k_sib]['ls'])
                            sib_seg = (fullEdge(o_sib), ro_sib)
                            if sib_seg in seg_geoms:
                                obstacles.append(seg_geoms[sib_seg])
                    for k_other in by_junc.get(edge_adj, ()):
                        if k_other != k_adj and not self._curves_topologically_cross(info, junc_curves[k_other]):
                            obstacles.append(junc_curves[k_other]['ls'])
                    fitted = _fit_non_crossing_bezier(
                        info['ptA'], info['dA'], info['ptB'], info['dB'], obstacles
                    )
                    if fitted is not None:
                        info['pts'], info['ls'] = fitted
                        info['used_fallback'] = True
                        break

        by_node = {}
        for key, info in junc_curves.items():
            by_node.setdefault(info['A'], []).append((key, info['routeA'], info['B'], info['routeB']))
            by_node.setdefault(info['B'], []).append((key, info['routeB'], info['A'], info['routeA']))

        for _ in range(3):
            moved = False
            for k_adj, info in junc_curves.items():
                if not info['used_fallback'] or k_adj in fillet_hosts:
                    continue
                refs = []
                seen_refs = set()
                for end_node, end_route, opp_node in (
                    (info['A'], info['routeA'], info['B']),
                    (info['B'], info['routeB'], info['A']),
                ):
                    seq = self.graph.edges[fullEdge(end_node)]['sequence']
                    if end_route not in seq:
                        continue
                    idx = seq.index(end_route)
                    for k_other, r_other, o_other, _ in by_node.get(end_node, ()):
                        if k_other == k_adj or r_other == end_route or k_other in seen_refs:
                            continue
                        if r_other not in seq or abs(seq.index(r_other) - idx) != 1:
                            continue
                        if o_other == opp_node:
                            if self._curves_topologically_cross(info, junc_curves[k_other]):
                                continue
                        elif not self._are_non_crossing_at_node(end_node, end_route, opp_node, r_other, o_other):
                            continue
                        seen_refs.add(k_other)
                        refs.append((junc_curves[k_other]['ls'], self._target_curve_spacing(end_node, end_route, r_other)))
                if not refs:
                    continue
                cur_min_ratio = min(info['ls'].distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6)
                if cur_min_ratio >= 0.92:
                    continue
                sibling_obs = [
                    junc_curves[k_sib]['ls']
                    for end_node, end_route in ((info['A'], info['routeA']), (info['B'], info['routeB']))
                    for k_sib, _, _ in by_node_route.get((end_node, end_route), ())
                    if k_sib != k_adj
                ]
                ptA, dA, ptB, dB = info['ptA'], info['dA'], info['ptB'], info['dB']
                chord_len = float(np.linalg.norm(ptB - ptA))
                if chord_len < 1.0:
                    continue
                tA, tB = -dA, dB
                best = None
                for f0 in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                    p1 = ptA + (f0 * chord_len) * tA
                    for f1 in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                        p2 = ptB - (f1 * chord_len) * tB
                        pts = _cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
                        ls = LineString(pts)
                        if not ls.is_simple or ls.length / chord_len > 1.35:
                            continue
                        if _min_polyline_dot(pts) < 0.2:
                            continue
                        if any(_curves_strictly_cross(ls, obs) for obs in sibling_obs):
                            continue
                        min_ratio = min(ls.distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6)
                        if min_ratio <= cur_min_ratio + 0.03:
                            continue
                        deficit = max(0.0, 1.0 - min_ratio)
                        score = deficit * 100.0 + (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2
                        if best is None or score < best[0]:
                            best = (score, pts, ls)
                if best is not None:
                    info['pts'], info['ls'] = best[1], best[2]
                    moved = True
            if not moved:
                break

    @staticmethod
    def _transect_signed_distance(transect, geom, p0, n):
        """Return signed normal distance where *transect* intersects *geom*, or None."""
        if not transect.intersects(geom):
            return None
        inter = transect.intersection(geom)
        if inter.is_empty:
            return None
        if inter.geom_type == 'Point':
            pts = (np.array([inter.x, inter.y]),)
        elif inter.geom_type == 'MultiPoint':
            pts = tuple(np.array([p.x, p.y]) for p in inter.geoms)
        else:
            return None
        best_pt = min(pts, key=lambda q: abs(float(np.dot(q - p0, n))))
        return float(np.dot(best_pt - p0, n)), best_pt

    def _continuing_routes_at_node(self, node, routes):
        """Return subset of *routes* that continue through any junction incident to *node*."""
        rset = set(routes)
        cont = set()
        for nbr in self.graph.nodes[node].get("order", ()):
            if (node, nbr) not in self.graph.edges:
                continue
            junc = self.graph.edges[node, nbr]
            cont.update(rset & set(junc.get("routes", ())))
            for (n1, r1), (n2, r2) in junc.get("interlines", {}):
                if n1 == node and r1 in rset:
                    cont.add(r1)
                elif n2 == node and r2 in rset:
                    cont.add(r2)
        return cont

    def _is_dead_end_node(self, node, routes):
        """Return True if none of *routes* continue through any junction incident to *node*."""
        return len(self._continuing_routes_at_node(node, routes)) == 0

    def _find_head_to_head_hub(
        self, fe_anchor, centre_geom, proj_s, sroutes, edge_centres, max_dist=150.0, max_gap=40.0
    ):
        """Return ``(node, nb, fe_opp)`` if *fe_anchor* meets an opposing bundle at a terminal hub."""
        seq_a = self.graph.edges[fe_anchor]["sequence"]
        best = None
        for idx, node in enumerate(fe_anchor):
            dist_to_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
            if dist_to_end > max_dist:
                continue
            nbrs = self.graph.nodes[node].get("order", ())
            if len(nbrs) != 1:
                continue
            nb = nbrs[0]
            fe_opp = fullEdge(nb)
            if fe_opp == fe_anchor or fe_opp not in edge_centres:
                continue
            seq_b = self.graph.edges[fe_opp]["sequence"]
            if not seq_b:
                continue
            term_a = set(seq_a) - self._continuing_routes_at_node(node, seq_a)
            term_b = set(seq_b) - self._continuing_routes_at_node(nb, seq_b)
            if not ((term_a & sroutes) or (term_b & sroutes) or (term_a and term_b)):
                continue

            cg_opp = edge_centres[fe_opp]
            p_a = np.array(centre_geom.coords[0 if idx == 0 else -1], dtype=float)
            p_b = np.array(cg_opp.coords[0 if nb == fe_opp[0] else -1], dtype=float)
            if float(np.linalg.norm(p_b - p_a)) > max_gap:
                continue
            t_a = self._tangent_at_dist(centre_geom, 0.0 if idx == 0 else centre_geom.length)
            t_b = self._tangent_at_dist(cg_opp, 0.0 if nb == fe_opp[0] else cg_opp.length)
            if abs(float(np.dot(t_a, t_b))) < 0.85:
                continue
            if best is None or dist_to_end < best[0]:
                best = (dist_to_end, node, nb, fe_opp)
        return None if best is None else best[1:]

    def _trim_dead_end_tail_at_station(self, route_features, route, tip_pt, poly, utm17):
        """Trim a route's dead-end tail past *poly* starting from dangling tip *tip_pt*.

        Returns a set of indices in *route_features* to remove (and may clip a
        partially-inside boundary segment in-place).
        """
        r_indices = [
            idx
            for idx, feat in enumerate(route_features)
            if feat["geometry"]["type"] == "LineString"
            and feat["properties"].get("route") == route
        ]
        if not r_indices:
            return set()

        pts_by_idx = {}
        for idx in r_indices:
            coords = route_features[idx]["geometry"]["coordinates"]
            pts = [np.array(utm17(lon, lat), dtype=float) for lon, lat in coords]
            pts_by_idx[idx] = pts

        # Find the feature whose endpoint is closest to tip_pt.
        best_start = None
        for idx, pts in pts_by_idx.items():
            for end_i, p in ((0, pts[0]), (-1, pts[-1])):
                d = float(np.linalg.norm(p - tip_pt))
                if best_start is None or d < best_start[0]:
                    best_start = (d, idx, end_i)
        if best_start is None or best_start[0] > 5.0:
            return set()

        to_remove = set()
        cur_idx = best_start[1]
        cur_tip_end = best_start[2]
        reached_poly = False

        while cur_idx is not None:
            pts = pts_by_idx[cur_idx]
            ls = LineString(pts)
            other_pt = pts[-1] if cur_tip_end == 0 else pts[0]
            tip_p = pts[0] if cur_tip_end == 0 else pts[-1]

            if poly.contains(Point(tip_p)):
                reached_poly = True
                break

            if ls.intersects(poly):
                reached_poly = True
                # If the far end toward the main network is already inside poly,
                # this entire tail segment sticks out past the pill — drop it.
                if poly.contains(Point(other_pt)):
                    to_remove.add(cur_idx)
                break

            to_remove.add(cur_idx)

            # Find remaining features of *route* connected to other_pt, absorbing
            # any degenerate zero-length junction connectors at other_pt.
            nbrs = []
            for idx2, pts2 in pts_by_idx.items():
                if idx2 in to_remove:
                    continue
                d0 = float(np.linalg.norm(pts2[0] - other_pt))
                d1 = float(np.linalg.norm(pts2[-1] - other_pt))
                if d0 <= 1.0 and d1 <= 1.0:
                    to_remove.add(idx2)
                    continue
                if d0 <= 1.0:
                    nbrs.append((idx2, 0))
                elif d1 <= 1.0:
                    nbrs.append((idx2, -1))
            if len(nbrs) != 1:
                break
            cur_idx, cur_tip_end = nbrs[0]

        if not reached_poly or len(to_remove) >= len(r_indices):
            return set()
        return to_remove

    def _shift_interline_handoff_to_station(
        self, route_features, r_near, r_far, handoff_pt, poly, r_line, utm17
    ):
        """Shift an interline handoff ``r_near <-> r_far`` to meet right inside *poly*.

        Walks along *r_near* from *handoff_pt* to the segment crossing *poly*,
        recoloring the intervening segments to *r_far* and splitting the crossing
        segment at *r_line* so *r_near* and *r_far* meet cleanly inside the pill.
        """
        r_indices = [
            idx
            for idx, feat in enumerate(route_features)
            if feat["geometry"]["type"] == "LineString"
            and feat["properties"].get("route") == r_near
        ]
        if not r_indices:
            return False

        pts_by_idx = {}
        for idx in r_indices:
            coords = route_features[idx]["geometry"]["coordinates"]
            pts_by_idx[idx] = [np.array(utm17(lon, lat), dtype=float) for lon, lat in coords]

        best_start = None
        for idx, pts in pts_by_idx.items():
            for end_i, p in ((0, pts[0]), (-1, pts[-1])):
                d = float(np.linalg.norm(p - handoff_pt))
                if best_start is None or d < best_start[0]:
                    best_start = (d, idx, end_i)
        if best_start is None or best_start[0] > 5.0:
            return False

        chain = []
        visited = set()
        cur_idx = best_start[1]
        cur_end = best_start[2]
        split_info = None

        while cur_idx is not None:
            visited.add(cur_idx)
            pts = pts_by_idx[cur_idx]
            ls = LineString(pts)
            other_pt = pts[-1] if cur_end == 0 else pts[0]

            if ls.intersects(poly):
                split_info = (cur_idx, cur_end, pts, ls)
                break

            chain.append(cur_idx)
            nbrs = []
            for idx2, pts2 in pts_by_idx.items():
                if idx2 in visited:
                    continue
                d0 = float(np.linalg.norm(pts2[0] - other_pt))
                d1 = float(np.linalg.norm(pts2[-1] - other_pt))
                if d0 <= 1.0 and d1 <= 1.0:
                    visited.add(idx2)
                    chain.append(idx2)
                    continue
                if d0 <= 1.0:
                    nbrs.append((idx2, 0))
                elif d1 <= 1.0:
                    nbrs.append((idx2, -1))
            if len(nbrs) != 1:
                break
            cur_idx, cur_end = nbrs[0]

        if split_info is None:
            return False

        far_color = "#" + self.route_colors.get(r_far, "666666")
        far_thick = self._getLineThickness(None, r_far)

        for idx in chain:
            props = route_features[idx]["properties"]
            props["route"] = r_far
            props["stroke"] = far_color
            props["stroke-width"] = far_thick

        sp_idx, sp_end, sp_pts, sp_ls = split_info
        # Split sp_ls at its intersection with r_line (or the inside-pill midpoint)
        # so the half facing the handoff becomes r_far and the far half stays r_near.
        if r_line is not None and sp_ls.intersects(r_line):
            inter = sp_ls.intersection(r_line)
            if inter.geom_type == "Point":
                split_pt = inter
            elif inter.geom_type == "MultiPoint":
                split_pt = inter.geoms[0]
            else:
                split_pt = sp_ls.interpolate(sp_ls.project(poly.centroid))
        else:
            inter_poly = sp_ls.intersection(poly)
            if not inter_poly.is_empty:
                split_pt = sp_ls.interpolate(sp_ls.project(inter_poly.centroid))
            else:
                split_pt = sp_ls.interpolate(sp_ls.project(poly.centroid))

        s_split = float(sp_ls.project(split_pt))
        if 1e-3 < s_split < sp_ls.length - 1e-3:
            part_a = substring(sp_ls, 0.0, s_split)
            part_b = substring(sp_ls, s_split, sp_ls.length)
            # cur_end == 0 means coords[0] faces the handoff (so part_a becomes r_far);
            # cur_end == -1 means coords[-1] faces the handoff (so part_b becomes r_far).
            far_geom, near_geom = (part_a, part_b) if sp_end == 0 else (part_b, part_a)
            near_coords = [list(utm17(*c, inverse=True)) for c in near_geom.coords]
            far_coords = [list(utm17(*c, inverse=True)) for c in far_geom.coords]
            route_features[sp_idx]["geometry"]["coordinates"] = near_coords
            far_props = dict(route_features[sp_idx]["properties"])
            far_props["route"] = r_far
            far_props["stroke"] = far_color
            far_props["stroke-width"] = far_thick
            route_features.append(
                {
                    "type": "Feature",
                    "properties": far_props,
                    "geometry": {"type": "LineString", "coordinates": far_coords},
                }
            )
        elif (sp_end == 0 and s_split >= sp_ls.length - 1e-3) or (
            sp_end == -1 and s_split <= 1e-3
        ):
            props = route_features[sp_idx]["properties"]
            props["route"] = r_far
            props["stroke"] = far_color
            props["stroke-width"] = far_thick
        return True

    def _build_along_route_station(
        self, station, cpt, sroutes, base_cap_radius, all_stops_by_key,
        utm17, seg_geoms, route_features,
    ):
        """Build a station pill running along the station's route across perpendicular buses.

        Also extends short-stopping dangling bus stubs to meet the pill and trims
        overshooting dead-end bus tails past the pill (e.g. routes 9 and 30 at UW).
        """
        r_parts = []
        for feat in route_features:
            if feat["geometry"]["type"] != "LineString":
                continue
            if feat["properties"].get("route") not in sroutes:
                continue
            ls = LineString([utm17(lon, lat) for lon, lat in feat["geometry"]["coordinates"]])
            if ls.distance(cpt) <= 150.0:
                r_parts.append(ls)
        if not r_parts:
            return None, set()

        merged = linemerge(r_parts)
        if merged.geom_type == "MultiLineString":
            r_line = min(merged.geoms, key=lambda g: g.distance(cpt))
        else:
            r_line = merged

        key = _canonical_station_key(station["name"])
        gtfs_connecting = set()
        for sx, sy, srts in all_stops_by_key.get(key, ()):
            if math.hypot(sx - station["x"], sy - station["y"]) <= 250.0:
                gtfs_connecting.update(srts)
        connecting_bus = gtfs_connecting - sroutes

        crossings_s = []
        hit_routes = set(sroutes)
        for feat in route_features:
            if feat["geometry"]["type"] != "LineString":
                continue
            r = feat["properties"].get("route")
            if r not in connecting_bus:
                continue
            ls = LineString([utm17(lon, lat) for lon, lat in feat["geometry"]["coordinates"]])
            if ls.distance(cpt) > 150.0 or not ls.intersects(r_line):
                continue
            inter = ls.intersection(r_line)
            if inter.geom_type == "Point":
                crossings_s.append(float(r_line.project(inter)))
                hit_routes.add(r)
            elif inter.geom_type == "MultiPoint":
                for p in inter.geoms:
                    crossings_s.append(float(r_line.project(p)))
                hit_routes.add(r)

        # Find dangling terminal tips for connecting_bus routes within 250m of cpt.
        dangling_tips = []
        for edge in self.graph.edges:
            if self.graph.edges[edge]["junction"]:
                continue
            fe = fullEdge(edge[0])
            seq = self.graph.edges[fe]["sequence"]
            for end_idx, node in enumerate(fe):
                cont = self._continuing_routes_at_node(node, seq)
                for r in set(seq) - cont:
                    if r not in connecting_bus:
                        continue
                    g = seg_geoms.get((fe, r))
                    if g is None:
                        continue
                    tip = np.array(g.coords[0 if end_idx == 0 else -1], dtype=float)
                    if float(np.linalg.norm(tip - np.array([cpt.x, cpt.y]))) <= 250.0:
                        dangling_tips.append((r, fe, end_idx, tip, g))

        # Extend dangling bus stubs that stop short of r_line (e.g. route 9 or route 30 at UW).
        extended_routes = set()
        initial_hit_routes = set(hit_routes)
        curved_dangling = {}
        for r, fe, end_idx, tip, g in dangling_tips:
            if r in initial_hit_routes:
                continue
            coords = list(g.coords)
            if len(coords) < 2:
                continue
            p_prev = np.array(coords[1] if end_idx == 0 else coords[-2], dtype=float)
            d_vec = tip - p_prev
            d_len = float(np.linalg.norm(d_vec))
            if d_len < 1e-6:
                continue
            d_out = d_vec / d_len
            ray = LineString([tip, tip + 150.0 * d_out])
            pt_hit = None
            if ray.intersects(r_line):
                inter = ray.intersection(r_line)
                if inter.geom_type == "Point":
                    pt_hit = np.array([inter.x, inter.y], dtype=float)
                elif inter.geom_type == "MultiPoint":
                    pt_hit = min(
                        (np.array([p.x, p.y], dtype=float) for p in inter.geoms),
                        key=lambda q: float(np.linalg.norm(q - tip)),
                    )
            if pt_hit is None:
                if r_line.distance(Point(tip)) <= 80.0:
                    curved_dangling.setdefault(r, []).append((fe, end_idx, tip, d_out, g))
                continue

            crossings_s.append(float(r_line.project(Point(pt_hit))))
            hit_routes.add(r)
            extended_routes.add(r)

            # Extend the matching rendered feature in route_features straight to pt_hit.
            lon_hit, lat_hit = utm17(pt_hit[0], pt_hit[1], inverse=True)
            for feat in route_features:
                if (
                    feat["geometry"]["type"] != "LineString"
                    or feat["properties"].get("junction")
                    or feat["properties"].get("route") != r
                ):
                    continue
                fcoords = feat["geometry"]["coordinates"]
                p0_f = np.array(utm17(*fcoords[0]), dtype=float)
                p1_f = np.array(utm17(*fcoords[-1]), dtype=float)
                if float(np.linalg.norm(p0_f - tip)) <= 1.0:
                    fcoords.insert(0, [lon_hit, lat_hit])
                    break
                if float(np.linalg.norm(p1_f - tip)) <= 1.0:
                    fcoords.append([lon_hit, lat_hit])
                    break

        # For dangling routes whose approach is parallel to r_line (e.g. route 30 on Ring Rd),
        # curve them smoothly into the outer end of the crossing bundle via C1 cubic Beziers.
        for r, tips_list in curved_dangling.items():
            if not crossings_s:
                continue
            s_min_cur, s_max_cur = min(crossings_s), max(crossings_s)
            mean_s = float(np.mean([r_line.project(Point(t[2])) for t in tips_list]))
            if mean_s <= 0.5 * (s_min_cur + s_max_cur):
                s_tgt = max(0.0, s_min_cur - self.totalThickness)
            else:
                s_tgt = min(r_line.length, s_max_cur + self.totalThickness)
            p_tgt = np.array(r_line.interpolate(s_tgt).coords[0], dtype=float)
            t_r = self._tangent_at_dist(r_line, s_tgt)
            t_in = np.array([-t_r[1], t_r[0]], dtype=float)
            mean_tip = np.mean([t[2] for t in tips_list], axis=0)
            if float(np.dot(t_in, p_tgt - mean_tip)) < 0:
                t_in = -t_in

            crossings_s.append(s_tgt)
            hit_routes.add(r)
            extended_routes.add(r)

            for fe, end_idx, tip, d_out, g in tips_list:
                # Find the matching rendered feature in route_features.
                for feat in route_features:
                    if (
                        feat["geometry"]["type"] != "LineString"
                        or feat["properties"].get("junction")
                        or feat["properties"].get("route") != r
                    ):
                        continue
                    fcoords = feat["geometry"]["coordinates"]
                    fpts = [np.array(utm17(lon, lat), dtype=float) for lon, lat in fcoords]
                    if float(np.linalg.norm(fpts[0] - tip)) <= 1.0:
                        at_start = True
                    elif float(np.linalg.norm(fpts[-1] - tip)) <= 1.0:
                        at_start = False
                    else:
                        continue

                    # If the segment overshot past p_tgt along d_out, clip it back so
                    # the curve turns smoothly into p_tgt without doubling back.
                    ls_f = LineString(fpts)
                    along = float(np.dot(p_tgt - tip, d_out))
                    clip_back = max(0.0, 20.0 - along)
                    if clip_back > 1.0 and ls_f.length > clip_back + 10.0:
                        if at_start:
                            ls_clipped = substring(ls_f, clip_back, ls_f.length)
                            base_pts = [np.array(c, dtype=float) for c in ls_clipped.coords]
                            p_curve_start = base_pts[0]
                            d_cur = base_pts[0] - base_pts[1]
                        else:
                            ls_clipped = substring(ls_f, 0.0, ls_f.length - clip_back)
                            base_pts = [np.array(c, dtype=float) for c in ls_clipped.coords]
                            p_curve_start = base_pts[-1]
                            d_cur = base_pts[-1] - base_pts[-2]
                        dn = float(np.linalg.norm(d_cur))
                        d_start = d_cur / dn if dn > 1e-6 else d_out
                    else:
                        base_pts = fpts
                        p_curve_start = tip
                        d_start = d_out

                    chord = float(np.linalg.norm(p_tgt - p_curve_start))
                    h = 0.45 * chord
                    bez = _cubic_bezier_points(
                        p_curve_start,
                        p_curve_start + h * d_start,
                        p_tgt - h * t_in,
                        p_tgt,
                        steps=16,
                    )
                    if at_start:
                        new_pts = list(reversed(bez[1:])) + base_pts
                    else:
                        new_pts = base_pts + bez[1:]
                    feat["geometry"]["coordinates"] = [
                        list(utm17(p[0], p[1], inverse=True)) for p in new_pts
                    ]
                    break

        if not crossings_s:
            return None, set()

        s_min, s_max = min(crossings_s), max(crossings_s)
        if s_max - s_min < 1e-3:
            poly = r_line.interpolate(s_min).buffer(base_cap_radius, quad_segs=16)
        else:
            spine = substring(r_line, s_min, s_max)
            poly = spine.buffer(base_cap_radius, cap_style=1, quad_segs=16)

        # Trim overshooting dead-end bus tails past the pill (e.g. route 30 at UW).
        # At most one (the shortest) dead-end tail per route is trimmed so a short
        # route is never deleted from both ends.
        removed_indices = set()
        best_trim_by_route = {}
        for r, fe, end_idx, tip, g in dangling_tips:
            if r in hit_routes and r not in extended_routes and not poly.contains(Point(tip)):
                cand = self._trim_dead_end_tail_at_station(route_features, r, tip, poly, utm17)
                if cand:
                    d_tip = float(poly.distance(Point(tip)))
                    if r not in best_trim_by_route or d_tip < best_trim_by_route[r][0]:
                        best_trim_by_route[r] = (d_tip, cand)
        for _, cand in best_trim_by_route.values():
            removed_indices.update(cand)

        # Shift interlined route handoffs (e.g. 19<->13 at UW) so both routes meet
        # cleanly right inside the station pill instead of handing off down the road.
        shifted_interlines = set()
        for feat in list(route_features):
            il = feat.get("properties", {}).get("interline")
            if not il or "<->" not in str(il):
                continue
            r1, r2 = str(il).split("<->", 1)
            il_key = tuple(sorted((r1, r2)))
            if il_key in shifted_interlines:
                continue
            if (r1 in hit_routes and r2 in connecting_bus and r2 not in hit_routes):
                r_near, r_far = r1, r2
            elif (r2 in hit_routes and r1 in connecting_bus and r1 not in hit_routes):
                r_near, r_far = r2, r1
            else:
                continue
            ls = LineString([utm17(lon, lat) for lon, lat in feat["geometry"]["coordinates"]])
            if ls.distance(cpt) > 150.0:
                continue
            # Find the shared handoff midpoint between the two interline half-curves.
            if feat["properties"].get("route") != r_near:
                continue
            # The endpoint of r_near's interline half-curve that touches r_far's half-curve
            # is the handoff point.
            f_pts = [np.array(utm17(lon, lat), dtype=float) for lon, lat in feat["geometry"]["coordinates"]]
            handoff_pt = None
            for feat2 in route_features:
                if (
                    feat2 is feat
                    or feat2.get("properties", {}).get("interline") != il
                    or feat2.get("properties", {}).get("route") != r_far
                ):
                    continue
                f2_pts = [np.array(utm17(lon, lat), dtype=float) for lon, lat in feat2["geometry"]["coordinates"]]
                for p_a in (f_pts[0], f_pts[-1]):
                    for p_b in (f2_pts[0], f2_pts[-1]):
                        if float(np.linalg.norm(p_a - p_b)) <= 1.0:
                            handoff_pt = p_a
                            break
                    if handoff_pt is not None:
                        break
                if handoff_pt is not None:
                    break
            if handoff_pt is not None:
                if self._shift_interline_handoff_to_station(
                    route_features, r_near, r_far, handoff_pt, poly, r_line, utm17
                ):
                    shifted_interlines.add(il_key)
                    hit_routes.add(r_far)

        ring_coords = [list(utm17(*c, inverse=True)) for c in poly.exterior.coords]
        station_feat = {
            "type": "Feature",
            "properties": {
                "station": True,
                "name": station["name"],
                "stop_ids": station["stop_ids"],
                "station_routes": station["station_routes"],
                "routes": sorted(hit_routes),
                "stroke": "#1e293b",
                "stroke-width": 2,
                "stroke-opacity": 1,
                "fill": "#ffffff",
                "fill-opacity": 1,
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [ring_coords],
            },
        }
        return station_feat, removed_indices

    def _clip_station_dangling_overshoots(
        self, route_features, station_features, utm17, max_overshoot=120.0
    ):
        """Clip short dead-end route tips past a station pill, or shift nearby interline handoffs into the pill."""
        if not route_features or not station_features:
            return

        by_route = {}
        for idx, feat in enumerate(route_features):
            if feat["geometry"]["type"] != "LineString":
                continue
            r = feat["properties"].get("route")
            if r is None:
                continue
            pts = [np.array(utm17(lon, lat), dtype=float) for lon, lat in feat["geometry"]["coordinates"]]
            if len(pts) < 2:
                continue
            by_route.setdefault(r, []).append((idx, pts, LineString(pts)))

        for st in station_features:
            poly = shapely.geometry.Polygon(
                [utm17(lon, lat) for lon, lat in st["geometry"]["coordinates"][0]]
            )
            for r in list(st["properties"].get("routes", ())):
                segs = by_route.get(r, ())
                for pos_i, (idx, pts, ls) in enumerate(segs):
                    if not ls.intersects(poly):
                        continue
                    for end_i, p_tip in ((0, pts[0]), (-1, pts[-1])):
                        if poly.contains(Point(p_tip)):
                            continue
                        deg = sum(
                            1
                            for idx2, pts2, _ in segs
                            if idx2 != idx
                            and (
                                float(np.linalg.norm(pts2[0] - p_tip)) <= 1.0
                                or float(np.linalg.norm(pts2[-1] - p_tip)) <= 1.0
                            )
                        )
                        if deg != 0:
                            continue
                        if poly.distance(Point(p_tip)) > max_overshoot:
                            continue
                        # Check whether p_tip is an interline handoff to another route
                        # rather than a true dead-end overshoot.
                        other_hits = []
                        for r2, segs2 in by_route.items():
                            if r2 == r:
                                continue
                            for idx2, pts2, _ in segs2:
                                if (
                                    float(np.linalg.norm(pts2[0] - p_tip)) <= 1.0
                                    or float(np.linalg.norm(pts2[-1] - p_tip)) <= 1.0
                                ):
                                    other_hits.append((r2, idx2))
                        inter = ls.intersection(poly)
                        if inter.is_empty:
                            continue
                        # Split at the midpoint of the inside-pill portion.
                        s_mid = float(ls.project(inter.centroid))
                        if end_i == 0 and s_mid < ls.length - 1e-3:
                            clipped = substring(ls, s_mid, ls.length)
                            handoff_stub = substring(ls, 0.0, s_mid) if s_mid > 1e-3 else None
                        elif end_i == -1 and s_mid > 1e-3:
                            clipped = substring(ls, 0.0, s_mid)
                            handoff_stub = substring(ls, s_mid, ls.length) if s_mid < ls.length - 1e-3 else None
                        else:
                            continue

                        if other_hits:
                            other_routes = {r2 for r2, _ in other_hits}
                            if len(other_routes) != 1 or handoff_stub is None:
                                # Non-trivial multi-route junction; do not sever it.
                                continue
                            r_other = next(iter(other_routes))
                            stub_pts = [np.array(c, dtype=float) for c in handoff_stub.coords]
                            new_idx = len(route_features)
                            route_features.append(
                                {
                                    "type": "Feature",
                                    "properties": {
                                        "route": r_other,
                                        "stroke": "#" + self.route_colors.get(r_other, "666666"),
                                        "stroke-width": self._getLineThickness(None, r_other),
                                        "stroke-opacity": 1,
                                    },
                                    "geometry": {
                                        "type": "LineString",
                                        "coordinates": [
                                            list(utm17(p[0], p[1], inverse=True)) for p in stub_pts
                                        ],
                                    },
                                }
                            )
                            by_route.setdefault(r_other, []).append((new_idx, stub_pts, handoff_stub))
                            st_routes = set(st["properties"].get("routes", ()))
                            st_routes.add(r_other)
                            st["properties"]["routes"] = sorted(st_routes)

                        new_pts = [np.array(c, dtype=float) for c in clipped.coords]
                        route_features[idx]["geometry"]["coordinates"] = [
                            list(utm17(p[0], p[1], inverse=True)) for p in new_pts
                        ]
                        segs[pos_i] = (idx, new_pts, clipped)
                        break

    def _shift_nearby_interlines_to_stations(
        self, route_features, station_features, utm17, max_dist=150.0
    ):
        """Shift nearby interline handoffs into a station pill when one route hits the pill and the other belongs to it."""
        if not route_features or not station_features:
            return

        shifted_global = set()
        for st in station_features:
            poly = shapely.geometry.Polygon(
                [utm17(lon, lat) for lon, lat in st["geometry"]["coordinates"][0]]
            )
            st_routes = set(st["properties"].get("routes", ())) | set(
                st["properties"].get("station_routes", ())
            )
            hit_routes = set()
            for feat in route_features:
                if feat["geometry"]["type"] != "LineString":
                    continue
                r = feat["properties"].get("route")
                if r is None:
                    continue
                ls = LineString(
                    [utm17(lon, lat) for lon, lat in feat["geometry"]["coordinates"]]
                )
                if ls.intersects(poly):
                    hit_routes.add(r)

            for feat in list(route_features):
                if feat["geometry"]["type"] != "LineString":
                    continue
                il = feat.get("properties", {}).get("interline")
                if not il or "<->" not in str(il):
                    continue
                r1, r2 = str(il).split("<->", 1)
                il_key = tuple(sorted((r1, r2)))
                if il_key in shifted_global:
                    continue
                if r1 in hit_routes and r2 in st_routes and r2 not in hit_routes:
                    r_near, r_far = r1, r2
                elif r2 in hit_routes and r1 in st_routes and r1 not in hit_routes:
                    r_near, r_far = r2, r1
                else:
                    continue
                if feat["properties"].get("route") != r_near:
                    continue
                f_pts = [
                    np.array(utm17(lon, lat), dtype=float)
                    for lon, lat in feat["geometry"]["coordinates"]
                ]
                ls = LineString(f_pts)
                if ls.distance(poly) > max_dist:
                    continue
                handoff_pt = None
                for feat2 in route_features:
                    if (
                        feat2 is feat
                        or feat2.get("properties", {}).get("interline") != il
                        or feat2.get("properties", {}).get("route") != r_far
                    ):
                        continue
                    f2_pts = [
                        np.array(utm17(lon, lat), dtype=float)
                        for lon, lat in feat2["geometry"]["coordinates"]
                    ]
                    for p_a in (f_pts[0], f_pts[-1]):
                        for p_b in (f2_pts[0], f2_pts[-1]):
                            if float(np.linalg.norm(p_a - p_b)) <= 1.0:
                                handoff_pt = p_a
                                break
                        if handoff_pt is not None:
                            break
                    if handoff_pt is not None:
                        break
                if handoff_pt is not None:
                    if self._shift_interline_handoff_to_station(
                        route_features, r_near, r_far, handoff_pt, poly, None, utm17
                    ):
                        shifted_global.add(il_key)
                        hit_routes.add(r_far)

    def _get_stations(self, utm17):
        """Return grouped stations from ``self.stationRoutes`` plus ``self.extraStations``."""
        stations = []
        if self.stationRoutes:
            raw_stops = get_route_stops(self.schedule, self.stationRoutes)
            stations.extend(_group_station_stops(raw_stops, utm17))
        if self.extraStations:
            existing_keys = {_canonical_station_key(st["name"]) for st in stations}
            for pst in get_parent_stations(self.schedule, self.extraStations):
                x, y = utm17(pst["stop_lon"], pst["stop_lat"])
                key = _canonical_station_key(pst["stop_name"])
                if key in existing_keys:
                    continue
                if any(
                    math.hypot(float(x) - st["x"], float(y) - st["y"]) <= 150.0
                    for st in stations
                ):
                    continue
                stations.append(
                    {
                        "name": pst["stop_name"],
                        "stop_ids": pst["child_stop_ids"],
                        "station_routes": pst["routes"],
                        "x": float(x),
                        "y": float(y),
                    }
                )
                existing_keys.add(key)
        stations.sort(key=lambda s: (s["name"].lower(), s["stop_ids"][0] if s["stop_ids"] else ""))
        return stations

    def _build_station_features(
        self, utm17, edge_centres, seg_geoms, junc_curves=None, route_features=None,
        max_snap_dist=500.0,
    ):
        """Build GeoJSON Polygon pill/circle features for configured stations."""
        if not self.stationRoutes and not self.extraStations:
            return []
        stations = self._get_stations(utm17)
        if not stations:
            return []

        station_features = []
        max_adjacent_gap = 1.5 * self.totalThickness

        # Index all GTFS stops by canonical station name so single-route stations
        # (e.g. R&T, Northfield, Mill) can discover same-name connecting bus routes.
        all_stops_by_key = {}
        for stop in get_route_stops(self.schedule, None):
            sx, sy = utm17(stop["stop_lon"], stop["stop_lat"])
            key = _canonical_station_key(stop["stop_name"])
            all_stops_by_key.setdefault(key, []).append((float(sx), float(sy), stop["routes"]))

        for station in stations:
            cpt = Point(station["x"], station["y"])
            sroutes = set(station["station_routes"])

            best = None
            for fe, cgeom in edge_centres.items():
                ed = self.graph.edges[fe]
                matching = sroutes & set(ed["sequence"])
                if not matching:
                    continue
                for r in matching:
                    g = seg_geoms.get((fe, r))
                    if g is None:
                        continue
                    dist = g.distance(cpt)
                    if best is None or dist < best[0]:
                        best = (dist, fe, cgeom)
            if best is None or best[0] > max_snap_dist:
                continue

            _, fe_anchor, centre_geom = best
            ed = self.graph.edges[fe_anchor]
            seq = ed["sequence"]
            if not seq:
                continue

            proj_s = centre_geom.project(cpt)

            # When a single-route spur turns off a richer multi-route corridor right at
            # the station (e.g. Waterloo Public Square turning off King St), anchor to
            # the multi-route corridor so the pill spans the connecting bus routes.
            if len(seq) == 1:
                best_promo = None
                for idx, node in enumerate(fe_anchor):
                    d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                    if d_end > 25.0:
                        continue
                    for nb in self.graph.nodes[node].get("order", ()):
                        fe_nb = fullEdge(nb)
                        if fe_nb == fe_anchor or fe_nb not in edge_centres:
                            continue
                        seq_nb = self.graph.edges[fe_nb]["sequence"]
                        if len(seq_nb) > len(seq) and (sroutes & set(seq_nb)):
                            cand = (len(seq_nb), -d_end, fe_nb, edge_centres[fe_nb])
                            if best_promo is None or cand[:2] > best_promo[:2]:
                                best_promo = cand
                if best_promo is not None:
                    fe_anchor = best_promo[2]
                    centre_geom = best_promo[3]
                    ed = self.graph.edges[fe_anchor]
                    seq = ed["sequence"]
                    proj_s = centre_geom.project(cpt)

            max_thick_anchor = max(self._getLineThickness(fe_anchor, r) for r in seq)
            base_cap_radius = (max_thick_anchor / 2.0 + self.spacing) * self.pixelSize

            # Along-route station pill crossing perpendicular bus routes (e.g. UW Station)
            if (
                station["name"].lower() in self.alongRouteStations
                and route_features is not None
            ):
                along_feat, removed = self._build_along_route_station(
                    station,
                    cpt,
                    sroutes,
                    base_cap_radius,
                    all_stops_by_key,
                    utm17,
                    seg_geoms,
                    route_features,
                )
                if along_feat is not None:
                    if removed:
                        for idx_rm in sorted(removed, reverse=True):
                            del route_features[idx_rm]
                    station_features.append(along_feat)
                    continue

            # Circular interchange marker (e.g. Central Station at King & Victoria)
            if station["name"].lower() in self.circularStations:
                best_junc = None
                for idx, node in enumerate(fe_anchor):
                    d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                    nbrs = [
                        nb
                        for nb in self.graph.nodes[node].get("order", ())
                        if fullEdge(nb) in edge_centres
                    ]
                    if d_end <= 100.0 and len(nbrs) >= 2:
                        if best_junc is None or d_end < best_junc[0]:
                            best_junc = (d_end, idx, node, nbrs)

                if best_junc is not None:
                    _, j_idx, j_node, j_nbrs = best_junc
                    arm_edges = {fe_anchor}
                    arm_pts = [
                        np.array(centre_geom.coords[0 if j_idx == 0 else -1], dtype=float)
                    ]
                    all_arm_routes = set(seq)
                    junc_nodes = {j_node}
                    for nb in j_nbrs:
                        fe_nb = fullEdge(nb)
                        arm_edges.add(fe_nb)
                        junc_nodes.add(nb)
                        cg_nb = edge_centres[fe_nb]
                        arm_pts.append(
                            np.array(
                                cg_nb.coords[0 if nb == fe_nb[0] else -1], dtype=float
                            )
                        )
                        all_arm_routes.update(self.graph.edges[fe_nb]["sequence"])
                    p_center = np.mean(arm_pts, axis=0)

                    # Collect incident rendered geometries (arm segments + junction curves)
                    # and center the circle on their actual pairwise route-crossing points.
                    inc_lines = []
                    for fe_arm in arm_edges:
                        for r in self.graph.edges[fe_arm]["sequence"]:
                            g = seg_geoms.get((fe_arm, r))
                            if g is not None:
                                inc_lines.append((r, g))
                    if junc_curves:
                        for info in junc_curves.values():
                            if info["A"] in junc_nodes or info["B"] in junc_nodes:
                                inc_lines.append((info["routeA"], info["ls"]))
                                if info["routeB"] != info["routeA"]:
                                    inc_lines.append((info["routeB"], info["ls"]))

                    cross_pts = []
                    for i_c in range(len(inc_lines)):
                        r1, ls1 = inc_lines[i_c]
                        for j_c in range(i_c + 1, len(inc_lines)):
                            r2, ls2 = inc_lines[j_c]
                            if r1 == r2 or not ls1.crosses(ls2):
                                continue
                            inter = ls1.intersection(ls2)
                            if inter.geom_type == "Point":
                                cross_pts.append(np.array([inter.x, inter.y], dtype=float))
                            elif inter.geom_type == "MultiPoint":
                                for pt_i in inter.geoms:
                                    cross_pts.append(np.array([pt_i.x, pt_i.y], dtype=float))
                    if cross_pts:
                        p_center = np.mean(cross_pts, axis=0)

                    center_pt = Point(p_center)
                    route_min_dists = {}
                    for r, ls in inc_lines:
                        if r in all_arm_routes:
                            d = ls.distance(center_pt)
                            if r not in route_min_dists or d < route_min_dists[r]:
                                route_min_dists[r] = d

                    local_dists = [d for d in route_min_dists.values() if d <= 55.0]
                    max_r_dist = max(local_dists or list(route_min_dists.values()), default=0.0)
                    circle_radius = max(base_cap_radius, max_r_dist + 0.5 * base_cap_radius)
                    poly = center_pt.buffer(circle_radius, quad_segs=32)
                    connected_routes = sorted(
                        {r for r, ls in inc_lines if ls.intersects(poly)} | sroutes
                    )
                else:
                    p_center = np.array(centre_geom.interpolate(proj_s).coords[0], dtype=float)
                    circle_radius = max(base_cap_radius, 0.5 * ed["width"] + 0.5 * base_cap_radius)
                    poly = Point(p_center).buffer(circle_radius, quad_segs=32)
                    connected_routes = sorted(set(seq) | sroutes)

                ring_coords = [list(utm17(*c, inverse=True)) for c in poly.exterior.coords]
                station_features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "station": True,
                            "name": station["name"],
                            "stop_ids": station["stop_ids"],
                            "station_routes": station["station_routes"],
                            "routes": connected_routes,
                            "stroke": "#1e293b",
                            "stroke-width": 2,
                            "stroke-opacity": 1,
                            "fill": "#ffffff",
                            "fill-opacity": 1,
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [ring_coords],
                        },
                    }
                )
                continue

            margin = min(base_cap_radius, centre_geom.length / 2.0)
            dead_a = self._is_dead_end_node(fe_anchor[0], seq)
            dead_b = self._is_dead_end_node(fe_anchor[1], seq)
            dead_snap_max = 150.0
            hub = self._find_head_to_head_hub(
                fe_anchor, centre_geom, proj_s, sroutes, edge_centres, max_dist=dead_snap_max
            )

            connected = []
            anchor_edges = {fe_anchor}
            if hub is not None:
                hub_node, opp_node, fe_opp = hub
                anchor_edges.add(fe_opp)
                cg_opp = edge_centres[fe_opp]
                p_a = np.array(
                    centre_geom.coords[0 if hub_node == fe_anchor[0] else -1], dtype=float
                )
                p_b = np.array(
                    cg_opp.coords[0 if opp_node == fe_opp[0] else -1], dtype=float
                )
                p0 = 0.5 * (p_a + p_b)
                t = self._tangent_at_dist(
                    centre_geom, 0.0 if hub_node == fe_anchor[0] else centre_geom.length
                )
                n = np.array([-t[1], t[0]], dtype=float)
                for fe_cur, node_cur in ((fe_anchor, hub_node), (fe_opp, opp_node)):
                    is_start = node_cur == fe_cur[0]
                    for r in self.graph.edges[fe_cur]["sequence"]:
                        g = seg_geoms.get((fe_cur, r))
                        if g is None:
                            continue
                        pt = np.array(g.coords[0 if is_start else -1], dtype=float)
                        signed_d = float(np.dot(pt - p0, n))
                        thick_px = self._getLineThickness(fe_cur, r)
                        hw = 0.5 * thick_px * self.pixelSize
                        connected.append((signed_d, hw, thick_px, r))
                search_radius = max(
                    120.0,
                    max(ed["width"], self.graph.edges[fe_opp]["width"]) + 6.0 * self.totalThickness,
                )
                transect = LineString([p0 - search_radius * n, p0 + search_radius * n])
            else:
                if dead_a and not dead_b and proj_s <= dead_snap_max:
                    s = 0.0
                elif dead_b and not dead_a and (centre_geom.length - proj_s) <= dead_snap_max:
                    s = centre_geom.length
                else:
                    s = max(margin, min(centre_geom.length - margin, proj_s))
                p0 = np.array(centre_geom.interpolate(s).coords[0], dtype=float)
                t = self._tangent_at_dist(centre_geom, s)
                n = np.array([-t[1], t[0]], dtype=float)

                search_radius = max(120.0, ed["width"] + 6.0 * self.totalThickness)
                transect = LineString([p0 - search_radius * n, p0 + search_radius * n])

                for r in seq:
                    thick_px = self._getLineThickness(fe_anchor, r)
                    hw = 0.5 * thick_px * self.pixelSize
                    expected_d = float(ed["offsets"][r])
                    g = seg_geoms.get((fe_anchor, r))
                    hit = self._transect_signed_distance(transect, g, p0, n) if g is not None else None
                    if hit is not None and abs(hit[0] - expected_d) <= 2.0 * self.totalThickness:
                        signed_d = hit[0]
                    else:
                        signed_d = expected_d
                    connected.append((signed_d, hw, thick_px, r))

            candidates = []
            for (fe2, r2), g2 in seg_geoms.items():
                if fe2 in anchor_edges:
                    continue
                hit = self._transect_signed_distance(transect, g2, p0, n)
                if hit is None:
                    continue
                signed_d, ipt = hit
                s2 = g2.project(Point(ipt))
                t2 = self._tangent_at_dist(g2, s2)
                if abs(float(np.dot(t, t2))) < 0.7:
                    continue
                thick2 = self._getLineThickness(fe2, r2)
                hw2 = 0.5 * thick2 * self.pixelSize
                candidates.append((signed_d, hw2, thick2, r2))

            env_min = min(d - hw for d, hw, _, _ in connected)
            env_max = max(d + hw for d, hw, _, _ in connected)
            changed = True
            while changed and candidates:
                changed = False
                remaining = []
                for cand in candidates:
                    d, hw, _, _ = cand
                    if d + hw >= env_min and d - hw <= env_max:
                        gap = 0.0
                    elif d < env_min:
                        gap = env_min - (d + hw)
                    else:
                        gap = (d - hw) - env_max
                    if gap <= max_adjacent_gap:
                        connected.append(cand)
                        env_min = min(env_min, d - hw)
                        env_max = max(env_max, d + hw)
                        changed = True
                    else:
                        remaining.append(cand)
                candidates = remaining

            max_thick = max(item[2] for item in connected)
            cap_radius = (max_thick / 2.0 + self.spacing) * self.pixelSize
            d_min = min(item[0] for item in connected)
            d_max = max(item[0] for item in connected)
            p_start = p0 + d_min * n
            p_end = p0 + d_max * n
            connected_routes = sorted({item[3] for item in connected} | sroutes)

            # If the station still only covers its own route(s) (no bus routes yet),
            # check for GTFS stops sharing the same canonical station name nearby
            # (e.g. R&T Park, Northfield, Mill) and bridge to those connecting routes.
            if set(connected_routes) <= sroutes:
                key = _canonical_station_key(station["name"])
                gtfs_connecting = set()
                for sx, sy, srts in all_stops_by_key.get(key, ()):
                    if math.hypot(sx - station["x"], sy - station["y"]) <= 250.0:
                        gtfs_connecting.update(srts)
                missing_bus = gtfs_connecting - sroutes
                if missing_bus:
                    # 1. Prefer a nearby shared corridor carrying both station & bus routes
                    #    (e.g. Northfield Dr carrying 19, 9, 301).
                    best_shared = None
                    for fe_sh, cg_sh in edge_centres.items():
                        seq_sh = self.graph.edges[fe_sh]["sequence"]
                        sh_set = set(seq_sh)
                        if not (sh_set & sroutes) or not (missing_bus <= sh_set):
                            continue
                        d_sh = cg_sh.distance(cpt)
                        if d_sh <= 150.0:
                            cand = (len(sh_set & missing_bus), -d_sh, fe_sh, cg_sh)
                            if best_shared is None or cand[:2] > best_shared[:2]:
                                best_shared = cand
                    if best_shared is not None:
                        _, _, fe_sh, cg_sh = best_shared
                        ed_sh = self.graph.edges[fe_sh]
                        seq_sh = ed_sh["sequence"]
                        sh_margin = min(base_cap_radius, cg_sh.length / 2.0)
                        s_sh = max(sh_margin, min(cg_sh.length - sh_margin, cg_sh.project(cpt)))
                        p_sh = np.array(cg_sh.interpolate(s_sh).coords[0], dtype=float)
                        t_sh = self._tangent_at_dist(cg_sh, s_sh)
                        n_sh = np.array([-t_sh[1], t_sh[0]], dtype=float)
                        offs_sh = [float(ed_sh["offsets"][r]) for r in seq_sh]
                        max_thick = max(self._getLineThickness(fe_sh, r) for r in seq_sh)
                        cap_radius = (max_thick / 2.0 + self.spacing) * self.pixelSize
                        p_start = p_sh + min(offs_sh) * n_sh
                        p_end = p_sh + max(offs_sh) * n_sh
                        connected_routes = sorted(set(seq_sh) | sroutes)
                    else:
                        # 2. Otherwise bridge directly from p0 to the nearest rendered
                        #    segments of the missing connecting bus routes (e.g. R&T, Mill).
                        p0_pt = Point(p0)
                        bus_hits = {}
                        for (fe_b, r_b), g_b in seg_geoms.items():
                            if r_b not in missing_bus:
                                continue
                            d_b = g_b.distance(p0_pt)
                            if d_b <= 150.0:
                                pt_b = np.array(
                                    g_b.interpolate(g_b.project(p0_pt)).coords[0],
                                    dtype=float,
                                )
                                if r_b not in bus_hits or d_b < bus_hits[r_b][0]:
                                    bus_hits[r_b] = (d_b, pt_b)
                        if bus_hits:
                            _, far_pt = max(bus_hits.values(), key=lambda item: item[0])
                            p_start = p0
                            p_end = far_pt
                            connected_routes = sorted(set(connected_routes) | set(bus_hits))

            if float(np.linalg.norm(p_end - p_start)) < 1e-3:
                poly = Point(p_start).buffer(cap_radius, quad_segs=16)
            else:
                poly = LineString([p_start, p_end]).buffer(cap_radius, cap_style=1, quad_segs=16)

            ring_coords = [list(utm17(*c, inverse=True)) for c in poly.exterior.coords]
            station_features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "station": True,
                        "name": station["name"],
                        "stop_ids": station["stop_ids"],
                        "station_routes": station["station_routes"],
                        "routes": connected_routes,
                        "stroke": "#1e293b",
                        "stroke-width": 2,
                        "stroke-opacity": 1,
                        "fill": "#ffffff",
                        "fill-opacity": 1,
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [ring_coords],
                    },
                }
            )
        if route_features is not None:
            self._shift_nearby_interlines_to_stations(route_features, station_features, utm17)
            self._clip_station_dangling_overshoots(route_features, station_features, utm17)
        return station_features

    def renderAsJson(self, filename):
        bb = get_stop_bounding_box(self.schedule)
        longitude = (bb[1] + bb[3]) / 2.
        zone = (int((longitude + 180)/6) % 60) + 1
        utm17 = pyproj.Proj(proj='utm', zone=zone, ellps='WGS84')
        features = []
        seg_geoms = {}
        edge_centres = {}
        node_points = {}
        node_dirs = {}

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                A, B = fullEdge(edge[0])
                currentEdge = self.graph.edges[edge]
                self.graph.nodes[A]['points'] = {}
                self.graph.nodes[B]['points'] = {}
                node_points[A] = self.graph.nodes[A]['points']
                node_points[B] = self.graph.nodes[B]['points']
                centreGeom = currentEdge['geom'].simplify(self.totalThickness / 2.)
                edge_centres[fullEdge(A)] = centreGeom
                __, self.graph.nodes[A]['dir'] = getDirection(centreGeom, True)
                __, self.graph.nodes[B]['dir'] = getDirection(centreGeom, False)
                node_dirs[A] = self.graph.nodes[A]['dir']
                node_dirs[B] = self.graph.nodes[B]['dir']
                for route in currentEdge['sequence']:
                    route_color = self.route_colors.get(route, '666666')
                    offset = currentEdge['offsets'][route]
                    geom = _oriented_offset_curve(centreGeom, offset)
                    self.graph.nodes[A]['points'][route] = geom.coords[0]
                    self.graph.nodes[B]['points'][route] = geom.coords[-1]
                    seg_geoms[(fullEdge(A), route)] = geom
                    coord_list = [list(utm17(*c, inverse=True))
                                  for c in geom.coords]
                    features.append({"type": "Feature",
                                     "properties": {
                                            'stroke-width': self._getLineThickness(edge, route),
                                            'stroke': '#' + route_color,
                                            'stroke-opacity': 1,
                                            'route': route,
                                            'sides': str(list(self.graph.edges[edge]['sides'].items()))
                                        },
                                     "geometry": {
                                        "type": "LineString",
                                        "coordinates": coord_list
                                     }})

        junc_curves = self._build_junction_curves(node_points, node_dirs)
        self._resolve_branch_crossings(junc_curves, seg_geoms)

        for _, info in junc_curves.items():
            rA, rB = info['routeA'], info['routeB']
            filler = 'bezier' if info['used_fallback'] else ''
            valid_pts = [pt for pt in info['pts'] if pt[0] < 1e29]
            if len(valid_pts) < 2:
                continue
            colorA = self.route_colors.get(rA, '666666')
            colorB = self.route_colors.get(rB, '666666')
            thickA = self._getLineThickness(info['edgeA'], rA)
            thickB = self._getLineThickness(info['edgeB'], rB)
            if not info['is_interline'] or rA == rB:
                coord_list = [list(utm17(*pt, inverse=True)) for pt in valid_pts]
                props = {
                    'stroke-width': min(thickA, thickB),
                    'stroke': '#' + colorA,
                    'stroke-opacity': 1,
                    'route': rA,
                    'junction': True,
                    'angles': filler,
                }
                if info['is_interline']:
                    props['interline'] = f'{rA}<->{rB}'
                features.append({"type": "Feature",
                                 "properties": props,
                                 "geometry": {
                                    "type": "LineString",
                                    "coordinates": coord_list
                                 }})
            else:
                ptsA, ptsB = _split_polyline_midpoint(valid_pts)
                for half_pts, col, thick, route in (
                    (ptsA, colorA, thickA, rA),
                    (ptsB, colorB, thickB, rB),
                ):
                    if len(half_pts) < 2:
                        continue
                    coord_list = [list(utm17(*pt, inverse=True)) for pt in half_pts]
                    features.append({"type": "Feature",
                                     "properties": {
                                            'stroke-width': thick,
                                            'stroke': '#' + col,
                                            'stroke-opacity': 1,
                                            'route': route,
                                            'junction': True,
                                            'angles': filler,
                                            'interline': f'{rA}<->{rB}',
                                        },
                                     "geometry": {
                                        "type": "LineString",
                                        "coordinates": coord_list
                                     }})

        features.extend(
            self._build_station_features(
                utm17, edge_centres, seg_geoms, junc_curves, route_features=features
            )
        )

        data = {"type": "FeatureCollection",
                "features": features}
        with open(filename, 'w') as fp:
            json.dump(data, fp)
