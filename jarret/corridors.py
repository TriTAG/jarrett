"""Corridor layout: route ordering (ILP), transverse offsets, and parallel corridor separation."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, count, product
import math
import networkx as nx
import numpy as np
from pulp import LpProblem, LpVariable, PULP_CBC_CMD, lpSum, value as lpvalue
from shapely.geometry import LineString, Point

from .config import RouteStyleRule, StationMarkerStyle, StyleConfig
from .util import firstNode, fullEdge, getDirection, tangent_at_dist as _tangent_at_dist


def resolve_route_styles(
    route_metadata: Mapping[str, Mapping[str, object]],
    style: StyleConfig,
) -> tuple[dict[str, float], dict[str, str]]:
    """Evaluate cascading Route Style Rules for every route in *route_metadata*.

    Returns ``(route_widths, route_colors)`` keyed by ``route_id`` (colors without leading ``#``).
    Rules are applied in order on top of base defaults (last-match-wins per property).
    """
    widths: dict[str, float] = {}
    colors: dict[str, str] = {}
    for route_id, info in route_metadata.items():
        identifiers: list[str] = []
        short_name = info.get("route_short_name")
        if short_name is not None:
            identifiers.append(str(short_name))
        if route_id not in identifiers:
            identifiers.append(route_id)
        route_type = info.get("route_type")
        route_type_int = route_type if isinstance(route_type, int) else None

        width = float(style.thickness)
        gtfs_color = info.get("route_color")
        color = str(gtfs_color) if gtfs_color else style.fallback_color

        for rule in style.route_rules:
            if rule.matches(identifiers, route_type=route_type_int):
                if rule.width is not None:
                    width = float(rule.width)
                elif rule.width_multiplier is not None:
                    width = float(style.thickness) * float(rule.width_multiplier)
                if rule.color is not None:
                    color = rule.color

        widths[route_id] = width
        colors[route_id] = color
    return widths, colors


def pixel_size_for_zoom(latitude: float, reference_zoom: float) -> float:
    """Return ground metres per 512 px tile pixel at *latitude* and *reference_zoom*."""
    return 156543.03392 * math.cos(math.radians(latitude)) / (2.0 ** reference_zoom)


@dataclass(frozen=True)
class LayoutConfig:
    """Resolved visual and geometric parameters shared across all layout and scene stages."""

    thickness: float = 3
    spacing: float = 1
    pixel_size: float = 1.0
    min_radius: float = 10
    max_angle: float = math.radians(20.0)
    route_widths: Mapping[str, float] = field(default_factory=dict)
    route_colors: Mapping[str, str] = field(default_factory=dict)
    fallback_color: str = "666666"
    station_marker: StationMarkerStyle = field(default_factory=StationMarkerStyle)

    @classmethod
    def from_style(
        cls,
        style: StyleConfig,
        route_metadata: Mapping[str, Mapping[str, object]],
        latitude: float,
        *,
        reference_zoom: float | None = None,
    ) -> "LayoutConfig":
        """Resolve *style* and *route_metadata* into ground-metre layout parameters."""
        zoom = style.zoom if reference_zoom is None else reference_zoom
        route_widths, route_colors = resolve_route_styles(route_metadata, style)
        return cls(
            thickness=style.thickness,
            spacing=style.spacing,
            pixel_size=pixel_size_for_zoom(latitude, zoom),
            min_radius=style.min_radius,
            max_angle=math.radians(style.max_angle),
            route_widths=route_widths,
            route_colors=route_colors,
            fallback_color=style.fallback_color,
            station_marker=style.station_marker,
        )

    @property
    def total_thickness(self) -> float:
        return (self.thickness + self.spacing) * self.pixel_size

    def route_line_thickness(self, route) -> float:
        return self.route_widths.get(str(route), self.thickness)

    def route_total_thickness(self, route) -> float:
        return (self.route_line_thickness(route) + self.spacing) * self.pixel_size

    def route_color(self, route) -> str:
        """Return resolved hex color (without leading ``#``) for *route*."""
        return self.route_colors.get(str(route), self.fallback_color)

    def route_hex_color(self, route) -> str:
        """Return resolved CSS hex color (with leading ``#``) for *route*."""
        return "#" + self.route_color(route)


def junction_route_pairs(junc_edge, nodeA, nodeB):
    """Yield ``(route_on_A, route_on_B, is_interline)`` for a junction edge."""
    for r in junc_edge.get("routes", ()):
        yield r, r, False
    for (n1, r1), (n2, r2) in junc_edge.get("interlines", {}):
        if n1 == nodeA and n2 == nodeB:
            yield r1, r2, True
        elif n1 == nodeB and n2 == nodeA:
            yield r2, r1, True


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


def sort_routes(graph, config: LayoutConfig, time_limit=30):
    """Order routes on every corridor edge via ILP to minimize junction crossings."""
    def edge_string(edge):
        (a, (a, b, i)), (b, (a, b, i)) = edge
        return "{}_{}_{}".format(a, b, i)

    edge_routes = {}
    comp_graph = nx.Graph()
    for edge in graph.edges:
        current_edge = graph.edges[edge]
        if not current_edge["junction"]:
            canon = fullEdge(edge[0])
            routes = [
                r for r in sorted(current_edge["routes"])
                if config.route_colors.get(r, "") != ""
            ]
            if len(routes) <= 1:
                for r in routes:
                    current_edge["sequence"].append(r)
                    current_edge["width"] += config.route_total_thickness(r)
            else:
                edge_routes[canon] = routes
                comp_graph.add_node(canon)

    for edge, routes in edge_routes.items():
        rset = set(routes)
        for end in edge:
            for other in graph.nodes[end]["order"]:
                other_edge = fullEdge(other)
                if other_edge in edge_routes:
                    other_rset = set(edge_routes[other_edge])
                    j_pairs = [
                        (rA, rB)
                        for rA, rB, _ in junction_route_pairs(
                            graph.edges[end, other], end, other
                        )
                        if rA in rset and rB in other_rset
                    ]
                    if len(j_pairs) >= 2:
                        comp_graph.add_edge(edge, other_edge)

    total_obj = 0.0
    for comp_idx, comp in enumerate(
        sorted(nx.connected_components(comp_graph), key=len, reverse=True)
    ):
        problem = LpProblem(f"route_crossings_{comp_idx}")
        problem += 0, "Minimize crossings"
        crossings = []
        seq_vars = {}
        pre_vars = {}

        for edge in comp:
            routes = edge_routes[edge]
            n_routes = len(routes)
            estr = "edge_" + edge_string(edge) + "_{}"
            s = {
                r: LpVariable(estr.format(r), 0, n_routes - 1, cat="Integer")
                for r in routes
            }
            seq_vars[edge] = s
            estr += "_{}"
            pre_vars[edge] = {}
            for r1, r2 in combinations(routes, 2):
                pre = LpVariable(estr.format(r1, r2), cat="Binary")
                pre_vars[edge][r1, r2] = pre
                problem += s[r1] + 1 <= s[r2] + n_routes * (1 - pre), ""
                problem += s[r2] + 1 <= s[r1] + n_routes * pre, ""

        c_ctr = count()
        junc_ind = {}
        for edge in comp:
            routes = edge_routes[edge]
            rset = set(routes)
            p_edge = pre_vars[edge]
            for end in edge:
                current_node = graph.nodes[end]
                is_deg2 = len(current_node["order"]) == 1
                _, d_end = getDirection(graph.edges[edge]["geom"], firstNode(end))
                for other in current_node["order"]:
                    other_edge = fullEdge(other)
                    if other_edge not in pre_vars:
                        continue
                    if is_deg2:
                        w_junc = 2.0
                    else:
                        _, d_oth = getDirection(
                            graph.edges[other_edge]["geom"], firstNode(other)
                        )
                        w_junc = 1.5 if float(np.dot(d_end, d_oth)) < -0.85 else 1.0
                    p_other = pre_vars[other_edge]
                    other_rset = set(edge_routes[other_edge])
                    j_pairs = [
                        (rA, rB)
                        for rA, rB, _ in junction_route_pairs(
                            graph.edges[end, other], end, other
                        )
                        if rA in rset and rB in other_rset
                    ]
                    y = None
                    if len(j_pairs) >= 2:
                        jk = (end, other) if end <= other else (other, end)
                        if jk not in junc_ind:
                            y = LpVariable(f"y_{len(junc_ind)}", 0, 1, cat="Continuous")
                            junc_ind[jk] = y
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
                        c = LpVariable("c_{}".format(next(c_ctr)), 0, 1, cat="Continuous")
                        if firstNode(end) == firstNode(other):
                            problem += pa + pb - 1 <= c, ""
                            problem += 1 - pa - pb <= c, ""
                        else:
                            problem += pa - pb <= c, ""
                            problem += pb - pa <= c, ""
                        if y is not None:
                            problem += c <= y, ""
                        crossings.append(w_junc * c)

                order = current_node["order"]
                idx_map = {o: i for i, o in enumerate(order)}
                arm_nbr_indices = {}
                if len(order) >= 3:
                    for o in order:
                        r_to_idxs = {}
                        for o_other in order:
                            if o_other == o or (o, o_other) not in graph.edges:
                                continue
                            for rA, _, _ in junction_route_pairs(
                                graph.edges[o, o_other], o, o_other
                            ):
                                r_to_idxs.setdefault(rA, set()).add(idx_map[o_other])
                        arm_nbr_indices[o] = r_to_idxs
                for o1, o2 in combinations(order, 2):
                    j1 = graph.edges[end, o1]
                    j2 = graph.edges[end, o2]
                    jr1 = list(
                        dict.fromkeys(
                            (rA, rB)
                            for rA, rB, _ in junction_route_pairs(j1, end, o1)
                            if rA in rset
                        )
                    )
                    jr2 = list(
                        dict.fromkeys(
                            (rA, rB)
                            for rA, rB, _ in junction_route_pairs(j2, end, o2)
                            if rA in rset
                        )
                    )
                    i1, i2 = idx_map[o1], idx_map[o2]
                    for (r1, r1_o), (r2, r2_o) in product(jr1, jr2):
                        if r1 == r2:
                            continue
                        already_crosses = any(
                            ix < i1 for ix in arm_nbr_indices.get(o2, {}).get(r2_o, ())
                        ) or any(
                            ix > i2 for ix in arm_nbr_indices.get(o1, {}).get(r1_o, ())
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
            problem.solve(PULP_CBC_CMD(msg=False, timeLimit=time_limit))
            obj = lpvalue(problem.objective)
            if obj is not None:
                total_obj += obj

        for edge, s_vars in seq_vars.items():
            current_edge = graph.edges[edge]
            ordered = sorted(
                [(0.0 if s.value() is None else s.value(), r) for (r, s) in s_vars.items()]
            )
            for _, r in ordered:
                current_edge["sequence"].append(r)
                current_edge["width"] += config.route_total_thickness(r)
    print("total crossings objective:", total_obj)
    return total_obj


def find_offsets(graph, config: LayoutConfig):
    """Compute signed transverse offsets for every route along each corridor edge."""
    for edge in graph.edges:
        if not graph.edges[edge]["junction"]:
            offset = -graph.edges[edge]["width"] / 2.0
            graph.edges[edge]["offsets"] = {}
            for route in graph.edges[edge]["sequence"]:
                thickness = config.route_total_thickness(route)
                offset += thickness / 2.0
                graph.edges[edge]["offsets"][route] = (
                    0.0 if abs(offset) < 1e-9 else offset
                )
                offset += thickness / 2.0


def separate_parallel_corridors(graph, config: LayoutConfig):
    """Push smaller non-touching parallel corridors away from wider bundles to prevent crowding."""
    non_junc = []
    topo_node_edges = {}
    topo_adj = {}
    for edge in graph.edges:
        data = graph.edges[edge]
        if data["junction"] or data.get("width", 0.0) <= 0.0:
            continue
        fe = fullEdge(edge[0])
        u, v = fe[0][0], fe[1][0]
        topo_node_edges.setdefault(u, []).append(fe)
        topo_node_edges.setdefault(v, []).append(fe)
        topo_adj.setdefault(u, set()).add(v)
        topo_adj.setdefault(v, set()).add(u)
        if data["geom"].length < 1.0:
            continue
        non_junc.append(fe)

    movable_nodes = {
        u
        for u, elist in topo_node_edges.items()
        if len(elist) == 2 and all(graph.edges[fe]["geom"].length >= 60.0 for fe in elist)
    }
    bounds = {fe: graph.edges[fe]["geom"].bounds for fe in non_junc}
    extra_gap = 0.75 * config.total_thickness

    crowders = {}
    for e_small in non_junc:
        d_small = graph.edges[e_small]
        w_small = d_small["width"]
        g_small = d_small["geom"]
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
            d_wide = graph.edges[e_wide]
            w_wide = d_wide["width"]
            if w_wide <= w_small + 1e-6:
                continue
            if d_wide["geom"].length < max(60.0, w_wide):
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
            g_wide = d_wide["geom"]
            if g_small.distance(g_wide) >= min_clear or g_small.crosses(g_wide):
                continue
            crowders.setdefault(e_small, []).append((e_wide, min_clear))

    if not crowders:
        return

    node_pushes = {}
    updated_pts = {}
    for e_small, wide_list in crowders.items():
        g_small = graph.edges[e_small]["geom"]
        pts = _densify_coords(list(g_small.coords), max_seg=25.0)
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
                g_wide = graph.edges[e_wide]["geom"]
                s_q = g_wide.project(Point(p))
                q = np.array(g_wide.interpolate(s_q).coords[0])
                vec = p - q
                dist = float(np.linalg.norm(vec))
                if dist >= min_clear or dist < 1e-3:
                    continue
                t_w = _tangent_at_dist(g_wide, s_q)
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

    for u, push in node_pushes.items():
        push_norm = float(np.linalg.norm(push))
        push_dir = push / push_norm if push_norm > 1e-9 else None
        for fe in topo_node_edges[u]:
            orig_pts = _densify_coords(list(graph.edges[fe]["geom"].coords), max_seg=25.0)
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

    node_min_clear = {}
    for u in node_pushes:
        reqs = []
        for fe in topo_node_edges[u]:
            w_s = graph.edges[fe]["width"]
            for e_wide, _ in crowders.get(fe, ()):
                w_w = graph.edges[e_wide]["width"]
                reqs.append((graph.edges[e_wide]["geom"], 0.5 * (w_w + w_s)))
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
        graph.edges[fe]["geom"] = LineString([tuple(p) for p in pts]).simplify(
            config.total_thickness / 2.0
        )


def layout_corridors(graph, config: LayoutConfig, time_limit=30):
    """Run full corridor layout: route ordering, transverse offsets, and parallel separation."""
    sort_routes(graph, config, time_limit=time_limit)
    find_offsets(graph, config)
    separate_parallel_corridors(graph, config)
