"""Junction curve synthesis: circular-arc/Bezier curve construction and branch-crossing resolution."""
from itertools import combinations
import math
import numpy as np
import shapely
from shapely.geometry import LineString

from .corridors import LayoutConfig, junction_route_pairs
from .util import firstNode, fullEdge, intersection


def _cross2d(a, b):
    """Return 2D scalar cross product of vectors *a* and *b*."""
    return float(a[0] * b[1] - a[1] * b[0])


def split_polyline_midpoint(pts):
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


def cubic_bezier_points(p0, p1, p2, p3, steps=10):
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


def build_junction_points(ptA, dA, ptB, dB, radius, right, angle, max_angle):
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
    if sin_angle >= np.sin(max_angle) and abs(tan_half) > 1e-9 and abs(_cross2d(dA, dB)) > 1e-9:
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

    u_chord = chord / chord_len
    tA = -dA
    tB = dB
    dotA = float(np.dot(tA, u_chord))
    dotB = float(np.dot(tB, u_chord))
    if dotA > 0.1 and dotB > 0.1:
        handle = chord_len * 0.35
        return cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True
    if dotA >= -0.2 and dotB >= -0.2 and np.dot(tA, tB) < 0.2:
        handle = min(chord_len * 0.6, max(radius, 5.0))
        return cubic_bezier_points(ptA, ptA + handle * tA, ptB - handle * tB, ptB), True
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


def curves_strictly_cross(ls1, ls2, endpoint_tol=0.5):
    """Return True if *ls1* and *ls2* cross or intersect away from shared endpoints."""
    if ls1.crosses(ls2):
        return True
    inter = ls1.intersection(ls2)
    if inter.is_empty:
        return False
    endpoints = (ls1.coords[0], ls1.coords[-1], ls2.coords[0], ls2.coords[-1])
    if inter.geom_type == "Point":
        pts = ((inter.x, inter.y),)
    elif inter.geom_type == "MultiPoint":
        pts = tuple((p.x, p.y) for p in inter.geoms)
    elif inter.geom_type in ("LineString", "MultiLineString"):
        return True
    else:
        return False
    for x, y in pts:
        if all(math.hypot(x - ex, y - ey) > endpoint_tol for ex, ey in endpoints):
            return True
    return False


def oriented_offset_curve(centre_geom, offset):
    """Offset *centre_geom* by *offset* and ensure coordinates run start-to-end."""
    if abs(offset) < 1e-6:
        return centre_geom
    geom = centre_geom.offset_curve(offset)
    if geom.is_empty or geom.geom_type != "LineString":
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


def fit_fillet_off_sibling(str_pts, ptB, dB, radius):
    """Build a *radius* circular fillet peeling off sibling curve *str_pts* onto ray *(ptB, dB)*.

    *str_pts* must be oriented starting at the shared endpoint ``ptA``.
    Returns ``(pts, ls)`` or ``None`` if no valid fillet fits.
    """
    if len(str_pts) < 2:
        return None
    str_arr = [np.asarray(p, dtype=float) for p in str_pts]
    dB = np.asarray(dB, dtype=float)
    ptB = np.asarray(ptB, dtype=float)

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
    """Find a smooth C1 cubic Bézier from *(ptA, -dA)* to *(ptB, dB)* avoiding *obstacles*."""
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
            pts = cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
            ls = LineString(pts)
            if not ls.is_simple:
                continue
            if ls.length / chord_len > 1.55:
                continue
            if _min_polyline_dot(pts) < 0.0:
                continue
            if any(curves_strictly_cross(ls, obs) for obs in obstacles):
                continue
            score = (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2 + 0.5 * (ls.length / chord_len - 1.0)
            if best is None or score < best[0]:
                best = (score, pts, ls)
    if best is None:
        return None
    return best[1], best[2]


def are_non_crossing_at_node(graph, node, r1, o1, r2, o2):
    """Return True if curves *(node, r1) -> o1* and *(node, r2) -> o2* do not need to cross."""
    if o1 == o2:
        return True
    order = graph.nodes[node]["order"]
    if o1 not in order or o2 not in order:
        return False
    edge_data = graph.edges[fullEdge(node)]
    if r1 not in edge_data["offsets"] or r2 not in edge_data["offsets"]:
        return False
    off1 = edge_data["offsets"][r1]
    off2 = edge_data["offsets"][r2]
    if not firstNode(node):
        off1, off2 = -off1, -off2
    i1, i2 = order.index(o1), order.index(o2)
    return (i1 < i2 and off1 > off2) or (i1 > i2 and off1 < off2)


def target_curve_spacing(graph, node, r1, r2, config: LayoutConfig):
    """Return the nominal center-to-center spacing between *r1* and *r2* leaving *node*."""
    fe = fullEdge(node)
    edge_data = graph.edges[fe]
    sep = abs(edge_data["offsets"][r1] - edge_data["offsets"][r2])
    min_pair = 0.5 * (
        config.route_total_thickness(r1) + config.route_total_thickness(r2)
    )
    return min(sep, min_pair)


def junction_curve_radius(edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r):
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
    offsetA = abs(offsetA0 - edgeA["offsets"][rA])
    offsetB = abs(offsetB0 - edgeB["offsets"][rB])
    return base_r + min(offsetA, offsetB)


def curves_topologically_cross(info1, info2):
    """Return True if two curves on the same junction edge reverse relative route order."""
    seqA = list(info1["edgeA"]["sequence"])
    seqB = list(info1["edgeB"]["sequence"])
    if firstNode(info1["A"]) == firstNode(info1["B"]):
        seqB.reverse()
    r1a, r1b = info1["routeA"], info1["routeB"]
    r2a, r2b = info2["routeA"], info2["routeB"]
    if r1a not in seqA or r2a not in seqA or r1b not in seqB or r2b not in seqB:
        return False
    return (seqA.index(r1a) - seqA.index(r2a)) * (seqB.index(r1b) - seqB.index(r2b)) < 0


def build_junction_curves(graph, node_points, node_dirs, config: LayoutConfig):
    """Build initial junction curves keyed by ``(edge, route_or_pair)``."""
    junc_curves = {}
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            continue
        A, B = edge
        if A not in node_points or B not in node_points:
            continue
        current_edge = graph.edges[edge]
        edgeA = graph.edges[fullEdge(A)]
        edgeB = graph.edges[fullEdge(B)]
        seqA = list(edgeA["sequence"])
        seqB = list(edgeB["sequence"])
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
            for rA, rB, is_il in junction_route_pairs(current_edge, A, B)
            if rA in edgeA["offsets"] and rB in edgeB["offsets"]
        ]
        if not raw_pairs:
            continue
        rA_set = {rA for rA, _, _ in raw_pairs}
        rB_set = {rB for _, rB, _ in raw_pairs}
        routesA = [r for r in seqA if r in rA_set]
        routesB = [r for r in seqB if r in rB_set]
        if not routesA or not routesB:
            continue
        offsetA0 = edgeA["offsets"][routesA[0]]
        offsetB0 = edgeB["offsets"][routesB[0]]
        base_r = config.min_radius + current_edge.get("extra_radius", 0.0)
        idxA = {r: i for i, r in enumerate(routesA)}
        idxB = {r: i for i, r in enumerate(routesB)}
        pair_list = [(rA, rB) for rA, rB, _ in raw_pairs]
        for rA, rB, is_il in raw_pairs:
            if rA not in node_points[A] or rB not in node_points[B]:
                continue
            radius = junction_curve_radius(
                edgeA, edgeB, offsetA0, offsetB0, idxA, idxB, pair_list, rA, rB, base_r
            )
            ptA = np.array(node_points[A][rA])
            ptB = np.array(node_points[B][rB])
            pts, used_fallback = build_junction_points(
                ptA, dA, ptB, dB, radius, right, angle, config.max_angle
            )
            if pts is None:
                continue
            curve_key = (edge, (rA, rB) if is_il else rA)
            junc_curves[curve_key] = {
                "pts": pts,
                "ls": LineString(pts),
                "used_fallback": used_fallback,
                "A": A,
                "B": B,
                "routeA": rA,
                "routeB": rB,
                "is_interline": is_il,
                "ptA": ptA,
                "ptB": ptB,
                "dA": dA,
                "dB": dB,
                "edgeA": edgeA,
                "edgeB": edgeB,
                "n_routes": len(raw_pairs),
            }
    return junc_curves


def resolve_branch_crossings(graph, junc_curves, seg_geoms, config: LayoutConfig):
    """Adjust colliding sibling branch junctions so same-route branches diverge smoothly."""
    by_node_route = {}
    by_junc = {}
    for key, info in junc_curves.items():
        edge = key[0]
        by_node_route.setdefault((info["A"], info["routeA"]), []).append(
            (key, info["B"], info["routeB"])
        )
        by_node_route.setdefault((info["B"], info["routeB"]), []).append(
            (key, info["A"], info["routeA"])
        )
        by_junc.setdefault(edge, []).append(key)

    filleted = set()
    fillet_hosts = set()
    for (shared_node, _), inc in by_node_route.items():
        if len(inc) < 2:
            continue
        for (k1, _, _), (k2, _, _) in combinations(inc, 2):
            if not curves_strictly_cross(junc_curves[k1]["ls"], junc_curves[k2]["ls"]):
                continue
            for k_adj, k_other_pair in ((k1, k2), (k2, k1)):
                info = junc_curves[k_adj]
                info_sib = junc_curves[k_other_pair]
                if info["used_fallback"] or not info_sib["used_fallback"]:
                    continue
                edge_adj = k_adj[0]
                str_pts = (
                    info_sib["pts"]
                    if shared_node == info_sib["A"]
                    else list(reversed(info_sib["pts"]))
                )
                if shared_node == info["A"]:
                    fillet = fit_fillet_off_sibling(
                        str_pts, info["ptB"], info["dB"], config.min_radius
                    )
                elif shared_node == info["B"]:
                    fillet = fit_fillet_off_sibling(
                        str_pts, info["ptA"], info["dA"], config.min_radius
                    )
                    if fillet is not None:
                        rev_pts = list(reversed(fillet[0]))
                        fillet = (rev_pts, LineString(rev_pts))
                else:
                    fillet = None
                if fillet is None:
                    continue
                obstacles = [info_sib["ls"]]
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                ):
                    own_seg = (fullEdge(end_node), end_route)
                    if own_seg in seg_geoms:
                        obstacles.append(seg_geoms[own_seg])
                for k_other in by_junc.get(edge_adj, ()):
                    if k_other != k_adj and not curves_topologically_cross(
                        info, junc_curves[k_other]
                    ):
                        obstacles.append(junc_curves[k_other]["ls"])
                fillet_tail = LineString(fillet[0][1:]) if len(fillet[0]) >= 3 else fillet[1]
                if not any(fillet_tail.crosses(obs) for obs in obstacles):
                    info["pts"], info["ls"] = fillet
                    info["used_fallback"] = False
                    filleted.add(k_adj)
                    fillet_hosts.add(k_other_pair)
                    break

    for (_, _), inc in by_node_route.items():
        if len(inc) < 2:
            continue
        for (k1, _, _), (k2, _, _) in combinations(inc, 2):
            if k1 in filleted or k2 in filleted:
                continue
            if not curves_strictly_cross(junc_curves[k1]["ls"], junc_curves[k2]["ls"]):
                continue
            order = sorted(
                (k1, k2),
                key=lambda k: (
                    junc_curves[k]["n_routes"],
                    0 if junc_curves[k]["used_fallback"] else 1,
                ),
            )
            for k_adj in order:
                info = junc_curves[k_adj]
                edge_adj = k_adj[0]
                obstacles = []
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                ):
                    own_seg = (fullEdge(end_node), end_route)
                    if own_seg in seg_geoms:
                        obstacles.append(seg_geoms[own_seg])
                    for k_sib, o_sib, ro_sib in by_node_route.get((end_node, end_route), ()):
                        if k_sib != k_adj:
                            obstacles.append(junc_curves[k_sib]["ls"])
                        sib_seg = (fullEdge(o_sib), ro_sib)
                        if sib_seg in seg_geoms:
                            obstacles.append(seg_geoms[sib_seg])
                for k_other in by_junc.get(edge_adj, ()):
                    if k_other != k_adj and not curves_topologically_cross(
                        info, junc_curves[k_other]
                    ):
                        obstacles.append(junc_curves[k_other]["ls"])
                fitted = _fit_non_crossing_bezier(
                    info["ptA"], info["dA"], info["ptB"], info["dB"], obstacles
                )
                if fitted is not None:
                    info["pts"], info["ls"] = fitted
                    info["used_fallback"] = True
                    break

    by_node = {}
    for key, info in junc_curves.items():
        by_node.setdefault(info["A"], []).append(
            (key, info["routeA"], info["B"], info["routeB"])
        )
        by_node.setdefault(info["B"], []).append(
            (key, info["routeB"], info["A"], info["routeA"])
        )

    for _ in range(3):
        moved = False
        for k_adj, info in junc_curves.items():
            if not info["used_fallback"] or k_adj in fillet_hosts:
                continue
            refs = []
            seen_refs = set()
            for end_node, end_route, opp_node in (
                (info["A"], info["routeA"], info["B"]),
                (info["B"], info["routeB"], info["A"]),
            ):
                seq = graph.edges[fullEdge(end_node)]["sequence"]
                if end_route not in seq:
                    continue
                idx = seq.index(end_route)
                for k_other, r_other, o_other, _ in by_node.get(end_node, ()):
                    if k_other == k_adj or r_other == end_route or k_other in seen_refs:
                        continue
                    if r_other not in seq or abs(seq.index(r_other) - idx) != 1:
                        continue
                    if o_other == opp_node:
                        if curves_topologically_cross(info, junc_curves[k_other]):
                            continue
                    elif not are_non_crossing_at_node(
                        graph, end_node, end_route, opp_node, r_other, o_other
                    ):
                        continue
                    seen_refs.add(k_other)
                    refs.append(
                        (
                            junc_curves[k_other]["ls"],
                            target_curve_spacing(graph, end_node, end_route, r_other, config),
                        )
                    )
            if not refs:
                continue
            cur_min_ratio = min(
                info["ls"].distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6
            )
            if cur_min_ratio >= 0.92:
                continue
            sibling_obs = [
                junc_curves[k_sib]["ls"]
                for end_node, end_route in (
                    (info["A"], info["routeA"]),
                    (info["B"], info["routeB"]),
                )
                for k_sib, _, _ in by_node_route.get((end_node, end_route), ())
                if k_sib != k_adj
            ]
            ptA, dA, ptB, dB = info["ptA"], info["dA"], info["ptB"], info["dB"]
            chord_len = float(np.linalg.norm(ptB - ptA))
            if chord_len < 1.0:
                continue
            tA, tB = -dA, dB
            best = None
            for f0 in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                p1 = ptA + (f0 * chord_len) * tA
                for f1 in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                    p2 = ptB - (f1 * chord_len) * tB
                    pts = cubic_bezier_points(ptA, p1, p2, ptB, steps=14)
                    ls = LineString(pts)
                    if not ls.is_simple or ls.length / chord_len > 1.35:
                        continue
                    if _min_polyline_dot(pts) < 0.2:
                        continue
                    if any(curves_strictly_cross(ls, obs) for obs in sibling_obs):
                        continue
                    min_ratio = min(
                        ls.distance(ref_ls) / sep for ref_ls, sep in refs if sep > 1e-6
                    )
                    if min_ratio <= cur_min_ratio + 0.03:
                        continue
                    deficit = max(0.0, 1.0 - min_ratio)
                    score = deficit * 100.0 + (f0 - 0.35) ** 2 + (f1 - 0.35) ** 2
                    if best is None or score < best[0]:
                        best = (score, pts, ls)
            if best is not None:
                info["pts"], info["ls"] = best[1], best[2]
                moved = True
        if not moved:
            break
