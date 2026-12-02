"""Blah blah."""
import math
import pyproj
import json
import numpy as np
from itertools import product, combinations, count
import shapely
from shapely.geometry import Point, LineString
from bisect import bisect_left
from scipy.interpolate import interp1d
from pulp import LpProblem, LpVariable, PULP_CBC_CMD, LpStatus, lpSum, value as lpvalue
import networkx as nx
from .gtfs import get_route_colors, get_stop_bounding_box
from .util import firstNode, fullEdge, getDirection, intersection


def _cross2d(a, b):
    """Return 2D scalar cross product of vectors *a* and *b*."""
    return float(a[0] * b[1] - a[1] * b[0])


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
    f0_vals = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    f1_vals = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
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
                 zoom=15, maxAngle=20.):
        self.graph = transitGraph.graph.copy()
        self.schedule = transitGraph.schedule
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
        self._sortRoutes()
        # for route in self.schedule.GetRouteList():
        #     if route.route_color != '':
        #         self._placeRoute(route.route_id)
        self._findOffsets()
        self._collapseEdges()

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
                        j_routes = [r for r in self.graph.edges[end, other]['routes']
                                    if r in rset and r in edge_routes[otherEdge]]
                        if len(j_routes) >= 2:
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
            for edge in comp:
                routes = edge_routes[edge]
                rset = set(routes)
                p_edge = pre_vars[edge]
                for end in edge:
                    currentNode = self.graph.nodes[end]
                    for other in currentNode['order']:
                        otherEdge = fullEdge(other)
                        if otherEdge not in pre_vars:
                            continue
                        p_other = pre_vars[otherEdge]
                        j_routes = [r for r in self.graph.edges[end, other]['routes'] if r in rset]
                        for r1, r2 in combinations(j_routes, 2):
                            if r2 < r1:
                                r1, r2 = r2, r1
                            if (r1, r2) not in p_edge or (r1, r2) not in p_other:
                                continue
                            c = LpVariable('c_{}'.format(next(c_ctr)), 0, 1, cat='Continuous')
                            if firstNode(end) == firstNode(other):
                                problem += p_edge[r1, r2] + p_other[r1, r2] - 1 <= c, ''
                                problem += 1 - p_edge[r1, r2] - p_other[r1, r2] <= c, ''
                            else:
                                problem += p_edge[r1, r2] - p_other[r1, r2] <= c, ''
                                problem += p_other[r1, r2] - p_edge[r1, r2] <= c, ''
                            crossings.append(c)
                    for o1, o2 in combinations(currentNode['order'], 2):
                        j1 = self.graph.edges[end, o1]
                        j2 = self.graph.edges[end, o2]
                        jr1 = [r for r in j1['routes'] if r in rset]
                        jr2 = [r for r in j2['routes'] if r in rset]
                        for r1, r2 in product(jr1, jr2):
                            if r1 == r2:
                                continue
                            reverse = not firstNode(end)
                            if r1 > r2:
                                p = p_edge[r2, r1]
                                reverse = not reverse
                            else:
                                p = p_edge[r1, r2]
                            crossings.append((1 - p) * 0.5 if reverse else p * 0.5)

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
                routesA = self.graph.edges[A, endA]['routes']
                routesB = self.graph.edges[B, endB]['routes']
                routes = {}
                for r in set(routesA).intersection(routesB).intersection(ab_routes):
                    tripsA = {t[0] for t in routesA[r]}
                    tripsB = {t[0] for t in routesB[r]}
                    common = tripsA.intersection(tripsB)
                    if common:
                        routes[r] = [(tid, 1) for tid in sorted(common)]
                    elif not routesA[r] or not routesB[r]:
                        routes[r] = []
                if (endA, endB) not in self.graph.edges:
                    self.graph.add_edge(endA, endB, junction=True, routes=routes)
                elif routes:
                    existing = self.graph.edges[endA, endB]['routes']
                    for r, tlist in routes.items():
                        existing.setdefault(r, []).extend(tlist)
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
                    totalTrim = 0
                    for A in edge:
                        trim = self._calcEdgeTrim(A, currentEdge)
                        self.graph.nodes[A]['trim'] = trim
                        totalTrim += trim
                    if totalTrim > currentEdge['geom'].length:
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
                if not self.graph.edges[edge]['routes']:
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

    def _resolve_branch_clearances(self):
        """Trim branch endpoints whose offset segment is crossed by a sibling junction."""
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
            for (edge, route), info in junc_curves.items():
                by_node_route.setdefault((info['A'], route), []).append((edge, info['B']))
                by_node_route.setdefault((info['B'], route), []).append((edge, info['A']))

            extra_trims = {}
            for (_, route), inc in by_node_route.items():
                if len(inc) < 2:
                    continue
                for (e1, o1), (e2, o2) in combinations(inc, 2):
                    for (ej, _), (_, ok) in (((e1, o1), (e2, o2)), ((e2, o2), (e1, o1))):
                        c_ls = junc_curves[(ej, route)]['ls']
                        seg_key = (fullEdge(ok), route)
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

    def _collapseEdges(self):
        self._run_trim_collapses()
        self._resolve_reversal_trims()
        self._resolve_branch_clearances()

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
                for route in self.graph.edges[A, other]['routes']:
                    if route not in currentEdge['offsets']:
                        continue
                    otherEdge = self.graph.edges[fullEdge(other)]
                    if firstNode(A):
                        offsetA = currentEdge['offsets'][route]
                    else:
                        offsetA = -currentEdge['offsets'][route]
                    pA = (endA + offsetA * np.dot(dA, T))

                    endO, dO = getDirection(otherEdge['geom'], firstNode(other))
                    if firstNode(other):
                    #     coordsO = np.array(otherEdge['geom'].coords[:2])
                        offsetO = otherEdge['offsets'][route]
                    else:
                    #     coordsO = np.array(otherEdge['geom'].coords[-1:-3:-1])
                        offsetO = -otherEdge['offsets'][route]
                    #
                    # dO = np.diff(coordsO, axis=0)
                    # dO /= np.linalg.norm(dO)
                    # dO = np.squeeze(dO)
                    pO = (endO + offsetO * np.dot(dO, T))
                    cosAO = np.dot(dA, dO)
                    sinAO = _cross2d(dA, dO)
                    angle = np.arctan2(abs(sinAO), cosAO)
                    self.graph.edges[A, other]['angle'] = angle
                    if np.sin(self.maxAngle) > np.sin(angle):
                        lat_shift = abs(_cross2d(pO - pA, dA))
                        along = float(np.dot(pO - pA, dA))
                        radius = self.minRadius
                        needed = np.sqrt(
                            max(0.0, radius ** 2.0 - max(0.0, radius - lat_shift * 0.5) ** 2.0)
                        ) * 1.1
                        trim = max(0.0, needed + along * 0.5)
                    else:
                        tAO2 = abs(sinAO) / max(1 + cosAO, 1e-300)  # trig ids!
                        setback = self.minRadius / tAO2
                        adjustment = _cross2d(pO - pA, dO) / sinAO
                        trim = max(0.0, setback + adjustment)
                    trimA = max(trimA, trim)
        return trimA

    def _build_junction_curves(self, node_points, node_dirs):
        """Build initial junction curves keyed by ``(edge, route)``."""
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
            routesA = [r for r in seqA if r in currentEdge['routes']]
            routesB = [r for r in seqB if r in currentEdge['routes']]
            routes = [r for r in currentEdge['routes']
                      if r in routesA and r in routesB]
            if not routes:
                continue
            offsetA0 = edgeA['offsets'][routesA[0]]
            offsetB0 = edgeB['offsets'][routesB[0]]
            radii = {}
            for r in routes:
                offsetA = abs(offsetA0 - edgeA['offsets'][r])
                offsetB = abs(offsetB0 - edgeB['offsets'][r])
                radii[r] = self.minRadius + min(offsetA, offsetB)
            for route in routes:
                if route not in node_points[A] or route not in node_points[B]:
                    continue
                ptA = np.array(node_points[A][route])
                ptB = np.array(node_points[B][route])
                pts, used_fallback = _build_junction_points(
                    ptA, dA, ptB, dB, radii[route], right, angle, self.maxAngle
                )
                if pts is None:
                    continue
                junc_curves[(edge, route)] = {
                    'pts': pts,
                    'ls': LineString(pts),
                    'used_fallback': used_fallback,
                    'A': A,
                    'B': B,
                    'ptA': ptA,
                    'ptB': ptB,
                    'dA': dA,
                    'dB': dB,
                    'edgeA': edgeA,
                    'edgeB': edgeB,
                    'n_routes': len(routes),
                }
        return junc_curves

    def _resolve_branch_crossings(self, junc_curves, seg_geoms):
        """Adjust colliding sibling branch junctions so same-route branches diverge smoothly."""
        by_node_route = {}
        by_junc = {}
        for (edge, route), info in junc_curves.items():
            by_node_route.setdefault((info['A'], route), []).append((edge, info['B']))
            by_node_route.setdefault((info['B'], route), []).append((edge, info['A']))
            by_junc.setdefault(edge, []).append(route)

        for (_, route), inc in by_node_route.items():
            if len(inc) < 2:
                continue
            for (e1, _), (e2, _) in combinations(inc, 2):
                k1, k2 = (e1, route), (e2, route)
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
                    for end_node in (info['A'], info['B']):
                        own_seg = (fullEdge(end_node), route)
                        if own_seg in seg_geoms:
                            obstacles.append(seg_geoms[own_seg])
                        for e_sib, o_sib in by_node_route.get((end_node, route), ()):
                            if e_sib != edge_adj:
                                obstacles.append(junc_curves[(e_sib, route)]['ls'])
                            sib_seg = (fullEdge(o_sib), route)
                            if sib_seg in seg_geoms:
                                obstacles.append(seg_geoms[sib_seg])
                    for r_other in by_junc.get(edge_adj, ()):
                        if r_other != route:
                            obstacles.append(junc_curves[(edge_adj, r_other)]['ls'])
                    fitted = _fit_non_crossing_bezier(
                        info['ptA'], info['dA'], info['ptB'], info['dB'], obstacles
                    )
                    if fitted is not None:
                        info['pts'], info['ls'] = fitted
                        info['used_fallback'] = True
                        break

    def renderAsJson(self, filename):
        bb = get_stop_bounding_box(self.schedule)
        longitude = (bb[1] + bb[3]) / 2.
        zone = (int((longitude + 180)/6) % 60) + 1
        utm17 = pyproj.Proj(proj='utm', zone=zone, ellps='WGS84')
        features = []
        seg_geoms = {}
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

        for (edge, route), info in junc_curves.items():
            route_color = self.route_colors.get(route, '666666')
            filler = 'bezier' if info['used_fallback'] else ''
            coord_list = [list(utm17(*pt, inverse=True))
                          for pt in info['pts'] if pt[0] < 1e29]
            thickness = min(self._getLineThickness(info['edgeA'], route),
                            self._getLineThickness(info['edgeB'], route))
            features.append({"type": "Feature",
                             "properties": {
                                    'stroke-width': thickness,
                                    'stroke': '#' + route_color,
                                    'stroke-opacity': 1,
                                    'angles': filler
                                },
                             "geometry": {
                                "type": "LineString",
                                "coordinates": coord_list
                             }})

        data = {"type": "FeatureCollection",
                "features": features}
        with open(filename, 'w') as fp:
            json.dump(data, fp)
