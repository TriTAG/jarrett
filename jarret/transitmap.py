"""Blah blah."""
import math
import json
import numpy as np
from itertools import combinations, product
import shapely
from shapely.geometry import Point, LineString
from bisect import bisect_left
from scipy.interpolate import interp1d
import networkx as nx
from .corridors import (
    LayoutConfig,
    _densify_coords,
    _tangent_at_dist,
    find_offsets,
    junction_route_pairs as _junction_route_pairs,
    layout_corridors,
    separate_parallel_corridors,
    sort_routes,
)
from .gtfs import (
    get_route_colors,
    get_route_stops,
    get_stop_bounding_box,
)
from .scene import (
    JunctionCurve,
    MapScene,
    RouteStroke,
    StationMarker,
    _continuing_routes_at_node as _scene_continuing_routes_at_node,
    assemble_scene,
    canonical_station_key as _canonical_station_key,
    group_station_stops as _group_station_stops,
    index_stops_by_canonical_key,
    make_utm_projector,
    normalize_station_name as _normalize_station_name,
)
from .util import firstNode, fullEdge, getDirection, intersection


def _cross2d(a, b):
    """Return 2D scalar cross product of vectors *a* and *b*."""
    return float(a[0] * b[1] - a[1] * b[0])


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
        self.utm = make_utm_projector(self.schedule)
        self._all_stops_by_key = None
        bb = get_stop_bounding_box(self.schedule)
        latitude = (bb[0] + bb[2]) / 2.
        self.pixelSize = (156543.03392 * math.cos(latitude * math.pi / 180.) /
                          (2. ** zoom))
        self.thickness = thickness
        self.spacing = spacing
        self.totalThickness = (thickness + spacing) * self.pixelSize
        self.minRadius = minRadius
        self.maxAngle = np.deg2rad(maxAngle)
        self.config = LayoutConfig(
            thickness=thickness,
            spacing=spacing,
            pixel_size=self.pixelSize,
            min_radius=minRadius,
            max_angle=float(self.maxAngle),
        )

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                self.graph.edges[edge]['sequence'] = []
                self.graph.edges[edge]['width'] = 0
                self.graph.edges[edge]['geom'] = self.graph.edges[edge]['geom'].simplify(self.totalThickness / 2.)
        self._align_along_route_station_terminals()
        layout_corridors(self.graph, self.route_colors, self.config)
        self._collapseEdges()

    def _layout_config(self) -> LayoutConfig:
        cfg = getattr(self, "config", None)
        if cfg is not None:
            return cfg
        thickness = getattr(self, "thickness", 3)
        spacing = getattr(self, "spacing", 1)
        if hasattr(self, "pixelSize"):
            pixel_size = self.pixelSize
        elif hasattr(self, "totalThickness"):
            pixel_size = self.totalThickness / (thickness + spacing)
        else:
            pixel_size = 1.0
        return LayoutConfig(
            thickness=thickness,
            spacing=spacing,
            pixel_size=pixel_size,
            min_radius=getattr(self, "minRadius", 10),
            max_angle=float(getattr(self, "maxAngle", np.deg2rad(20.0))),
        )

    def _get_all_stops_by_key(self):
        if self._all_stops_by_key is None:
            self._all_stops_by_key = index_stops_by_canonical_key(self.schedule, self.utm)
        return self._all_stops_by_key

    def _align_along_route_station_terminals(self):
        """Align nearby bus terminals/interlines to the crossing hub of along-route stations.

        Running this before route ordering and offset calculation keeps the bus
        corridor width constant (preventing stair-step jogs) when a terminating bus
        route overshoots (e.g. route 30), stops short (e.g. route 9), or hands off
        an interline down the road (e.g. 19<->13 along Transit Plaza Road at UW).
        """
        if not self.stationRoutes or not self.alongRouteStations:
            return

        raw_stops = get_route_stops(self.schedule, self.stationRoutes)
        stations = _group_station_stops(raw_stops, self.utm)
        target_stations = [
            st for st in stations if st["name"].lower() in self.alongRouteStations
        ]
        if not target_stations:
            return

        all_stops_by_key = self._get_all_stops_by_key()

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
        return sort_routes(self.graph, self.route_colors, self._layout_config(), time_limit=timeLimit)

    @staticmethod
    def _isThickRoute(route):
        return LayoutConfig.is_thick_route(route)

    def _getTotalThickness(self, edge, route):
        return self._layout_config().route_total_thickness(route)

    def _getLineThickness(self, edge, route):
        return self._layout_config().route_line_thickness(route)

    def _findOffsets(self):
        find_offsets(self.graph, self._layout_config())

    @staticmethod
    def _densify_coords(coords, max_seg=25.0):
        return _densify_coords(coords, max_seg=max_seg)

    @staticmethod
    def _tangent_at_dist(geom, dist):
        return _tangent_at_dist(geom, dist)

    def _separate_parallel_corridors(self):
        separate_parallel_corridors(self.graph, self._layout_config())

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

    def _continuing_routes_at_node(self, node, routes):
        """Return subset of *routes* that continue through any junction incident to *node*."""
        return _scene_continuing_routes_at_node(self.graph, node, routes)

    def build_scene(self) -> MapScene:
        """Build the planar (UTM) MapScene containing Route Strokes, Junction Curves, and Station Markers."""
        strokes = []
        junctions = []
        seg_geoms = {}
        edge_centres = {}
        node_points = {}
        node_dirs = {}

        for edge in self.graph.edges:
            if not self.graph.edges[edge]["junction"]:
                A, B = fullEdge(edge[0])
                currentEdge = self.graph.edges[edge]
                self.graph.nodes[A]["points"] = {}
                self.graph.nodes[B]["points"] = {}
                node_points[A] = self.graph.nodes[A]["points"]
                node_points[B] = self.graph.nodes[B]["points"]
                centreGeom = currentEdge["geom"].simplify(self.totalThickness / 2.0)
                edge_centres[fullEdge(A)] = centreGeom
                __, self.graph.nodes[A]["dir"] = getDirection(centreGeom, True)
                __, self.graph.nodes[B]["dir"] = getDirection(centreGeom, False)
                node_dirs[A] = self.graph.nodes[A]["dir"]
                node_dirs[B] = self.graph.nodes[B]["dir"]
                sides_str = str(list(self.graph.edges[edge]["sides"].items()))
                for route in currentEdge["sequence"]:
                    route_color = self.route_colors.get(route, "666666")
                    offset = currentEdge["offsets"][route]
                    geom = _oriented_offset_curve(centreGeom, offset)
                    self.graph.nodes[A]["points"][route] = geom.coords[0]
                    self.graph.nodes[B]["points"][route] = geom.coords[-1]
                    seg_geoms[(fullEdge(A), route)] = geom
                    strokes.append(
                        RouteStroke(
                            route=route,
                            geometry=geom,
                            stroke_color="#" + route_color,
                            stroke_width=self._getLineThickness(edge, route),
                            stroke_opacity=1,
                            sides=sides_str,
                        )
                    )

        junc_curves = self._build_junction_curves(node_points, node_dirs)
        self._resolve_branch_crossings(junc_curves, seg_geoms)

        for _, info in junc_curves.items():
            rA, rB = info["routeA"], info["routeB"]
            filler = "bezier" if info["used_fallback"] else ""
            valid_pts = [pt for pt in info["pts"] if pt[0] < 1e29]
            if len(valid_pts) < 2:
                continue
            colorA = self.route_colors.get(rA, "666666")
            colorB = self.route_colors.get(rB, "666666")
            thickA = self._getLineThickness(info["edgeA"], rA)
            thickB = self._getLineThickness(info["edgeB"], rB)
            interline = (rA, rB) if info["is_interline"] else None
            if not info["is_interline"] or rA == rB:
                junctions.append(
                    JunctionCurve(
                        route=rA,
                        geometry=LineString(valid_pts),
                        stroke_color="#" + colorA,
                        stroke_width=min(thickA, thickB),
                        stroke_opacity=1,
                        angles=filler,
                        interline=interline,
                    )
                )
            else:
                ptsA, ptsB = _split_polyline_midpoint(valid_pts)
                for half_pts, col, thick, route in (
                    (ptsA, colorA, thickA, rA),
                    (ptsB, colorB, thickB, rB),
                ):
                    if len(half_pts) < 2:
                        continue
                    junctions.append(
                        JunctionCurve(
                            route=route,
                            geometry=LineString(half_pts),
                            stroke_color="#" + col,
                            stroke_width=thick,
                            stroke_opacity=1,
                            angles=filler,
                            interline=interline,
                        )
                    )

        all_stops_by_key = (
            self._get_all_stops_by_key()
            if (self.stationRoutes or self.extraStations)
            else None
        )
        return assemble_scene(
            strokes=strokes,
            junctions=junctions,
            graph=self.graph,
            schedule=self.schedule,
            utm=self.utm,
            edge_centres=edge_centres,
            seg_geoms=seg_geoms,
            junc_curves=junc_curves,
            route_colors=self.route_colors,
            line_thickness_fn=self._getLineThickness,
            pixel_size=self.pixelSize,
            spacing=self.spacing,
            total_thickness=self.totalThickness,
            station_routes=self.stationRoutes,
            extra_stations=self.extraStations,
            circular_stations=self.circularStations,
            along_route_stations=self.alongRouteStations,
            all_stops_by_key=all_stops_by_key,
        )

    def renderAsJson(self, filename):
        data = self.build_scene().to_geojson()
        with open(filename, "w") as fp:
            json.dump(data, fp)
