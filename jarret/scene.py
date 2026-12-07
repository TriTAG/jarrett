"""Planar (UTM) Map Scene representation, station placement, and GeoJSON export."""
from dataclasses import dataclass, replace
import math
import re
import networkx as nx
import numpy as np
import pyproj
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, substring

from .gtfs import get_parent_stations, get_route_stops, get_stop_bounding_box
from .util import fullEdge

_STATION_DIR_RE = re.compile(
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$",
    re.IGNORECASE,
)


def make_utm_projector(schedule):
    """Build a WGS84 UTM projector centered on *schedule*'s stop bounding box."""
    bb = get_stop_bounding_box(schedule)
    longitude = (bb[1] + bb[3]) / 2.0
    zone = (int((longitude + 180.0) / 6.0) % 60) + 1
    return pyproj.Proj(proj="utm", zone=zone, ellps="WGS84")


def normalize_station_name(name):
    """Strip trailing directional qualifiers (e.g. ' - Northbound') from a stop name."""
    cleaned = _STATION_DIR_RE.sub("", str(name).strip()).strip()
    return cleaned or str(name).strip()


def canonical_station_key(name):
    """Case-insensitive canonical key normalizing '&' and 'and' for station matching."""
    norm = normalize_station_name(name).lower()
    norm = re.sub(r"\s*&\s*", " and ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def group_station_stops(raw_stops, utm_proj, max_cluster_dist=250.0):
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
                "norm_name": normalize_station_name(stop["stop_name"]),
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


def index_stops_by_canonical_key(schedule, utm_proj):
    """Index all GTFS stops in *schedule* by canonical station name in planar UTM."""
    by_key = {}
    for stop in get_route_stops(schedule, None):
        sx, sy = utm_proj(stop["stop_lon"], stop["stop_lat"])
        key = canonical_station_key(stop["stop_name"])
        by_key.setdefault(key, []).append((float(sx), float(sy), stop["routes"]))
    return by_key


def _cubic_bezier_points(p0, p1, p2, p3, steps=10):
    """Sample a cubic Bezier curve from p0 to p3 with control points p1, p2."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p3 = np.asarray(p3, dtype=float)
    ts = np.linspace(0.0, 1.0, steps + 1)
    return [
        ((1 - t) ** 3) * p0
        + 3 * ((1 - t) ** 2) * t * p1
        + 3 * (1 - t) * (t ** 2) * p2
        + (t ** 3) * p3
        for t in ts
    ]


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


def _transect_signed_distance(transect, geom, p0, n):
    """Return signed normal distance where *transect* intersects *geom*, or None."""
    if not transect.intersects(geom):
        return None
    inter = transect.intersection(geom)
    if inter.is_empty:
        return None
    if inter.geom_type == "Point":
        pts = (np.array([inter.x, inter.y]),)
    elif inter.geom_type == "MultiPoint":
        pts = tuple(np.array([p.x, p.y]) for p in inter.geoms)
    else:
        return None
    best_pt = min(pts, key=lambda q: abs(float(np.dot(q - p0, n))))
    return float(np.dot(best_pt - p0, n)), best_pt


def _continuing_routes_at_node(graph, node, routes):
    """Return subset of *routes* that continue through any junction incident to *node*."""
    rset = set(routes)
    cont = set()
    for nbr in graph.nodes[node].get("order", ()):
        if (node, nbr) not in graph.edges:
            continue
        junc = graph.edges[node, nbr]
        cont.update(rset & set(junc.get("routes", ())))
        for (n1, r1), (n2, r2) in junc.get("interlines", {}):
            if n1 == node and r1 in rset:
                cont.add(r1)
            elif n2 == node and r2 in rset:
                cont.add(r2)
    return cont


def _is_dead_end_node(graph, node, routes):
    """Return True if none of *routes* continue through any junction incident to *node*."""
    return len(_continuing_routes_at_node(graph, node, routes)) == 0


def _find_head_to_head_hub(
    graph, fe_anchor, centre_geom, proj_s, sroutes, edge_centres, max_dist=150.0, max_gap=40.0
):
    """Return ``(node, nb, fe_opp)`` if *fe_anchor* meets an opposing bundle at a terminal hub."""
    seq_a = graph.edges[fe_anchor]["sequence"]
    best = None
    for idx, node in enumerate(fe_anchor):
        dist_to_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
        if dist_to_end > max_dist:
            continue
        nbrs = graph.nodes[node].get("order", ())
        if len(nbrs) != 1:
            continue
        nb = nbrs[0]
        fe_opp = fullEdge(nb)
        if fe_opp == fe_anchor or fe_opp not in edge_centres:
            continue
        seq_b = graph.edges[fe_opp]["sequence"]
        if not seq_b:
            continue
        term_a = set(seq_a) - _continuing_routes_at_node(graph, node, seq_a)
        term_b = set(seq_b) - _continuing_routes_at_node(graph, nb, seq_b)
        if not ((term_a & sroutes) or (term_b & sroutes) or (term_a and term_b)):
            continue

        cg_opp = edge_centres[fe_opp]
        p_a = np.array(centre_geom.coords[0 if idx == 0 else -1], dtype=float)
        p_b = np.array(cg_opp.coords[0 if nb == fe_opp[0] else -1], dtype=float)
        if float(np.linalg.norm(p_b - p_a)) > max_gap:
            continue
        t_a = _tangent_at_dist(centre_geom, 0.0 if idx == 0 else centre_geom.length)
        t_b = _tangent_at_dist(cg_opp, 0.0 if nb == fe_opp[0] else cg_opp.length)
        if abs(float(np.dot(t_a, t_b))) < 0.85:
            continue
        if best is None or dist_to_end < best[0]:
            best = (dist_to_end, node, nb, fe_opp)
    return None if best is None else best[1:]


@dataclass
class RouteStroke:
    """A single planar offset polyline for one transit route along a street corridor."""

    route: str
    geometry: LineString
    stroke_color: str
    stroke_width: float
    stroke_opacity: float = 1
    sides: str | None = None


@dataclass
class JunctionCurve:
    """A planar connecting polyline bridging two corridor endpoints at a junction."""

    route: str
    geometry: LineString
    stroke_color: str
    stroke_width: float
    stroke_opacity: float = 1
    angles: str = ""
    interline: tuple[str, str] | None = None


@dataclass
class StationMarker:
    """A planar station pill or circular hub polygon spanning its served and connecting routes."""

    name: str
    polygon: Polygon
    stop_ids: list[str]
    station_routes: list[str]
    routes: list[str]
    stroke_color: str = "#1e293b"
    stroke_width: float = 2
    stroke_opacity: float = 1
    fill_color: str = "#ffffff"
    fill_opacity: float = 1


@dataclass
class MapScene:
    """Planar (UTM) transit map scene before WGS84 projection and GeoJSON export."""

    strokes: list[RouteStroke]
    junctions: list[JunctionCurve]
    stations: list[StationMarker]
    utm: pyproj.Proj

    def to_geojson(self):
        """Project this planar scene to WGS84 and return a GeoJSON FeatureCollection dict."""
        features = []
        for stroke in self.strokes:
            coords = [list(self.utm(*c, inverse=True)) for c in stroke.geometry.coords]
            props = {
                "stroke-width": stroke.stroke_width,
                "stroke": stroke.stroke_color,
                "stroke-opacity": stroke.stroke_opacity,
                "route": stroke.route,
            }
            if stroke.sides is not None:
                props["sides"] = stroke.sides
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )

        for curve in self.junctions:
            coords = [list(self.utm(*c, inverse=True)) for c in curve.geometry.coords]
            props = {
                "stroke-width": curve.stroke_width,
                "stroke": curve.stroke_color,
                "stroke-opacity": curve.stroke_opacity,
                "route": curve.route,
                "junction": True,
                "angles": curve.angles,
            }
            if curve.interline is not None:
                props["interline"] = f"{curve.interline[0]}<->{curve.interline[1]}"
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )

        for station in self.stations:
            ring_coords = [
                list(self.utm(*c, inverse=True)) for c in station.polygon.exterior.coords
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "station": True,
                        "name": station.name,
                        "stop_ids": station.stop_ids,
                        "station_routes": station.station_routes,
                        "routes": station.routes,
                        "stroke": station.stroke_color,
                        "stroke-width": station.stroke_width,
                        "stroke-opacity": station.stroke_opacity,
                        "fill": station.fill_color,
                        "fill-opacity": station.fill_opacity,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring_coords]},
                }
            )

        return {"type": "FeatureCollection", "features": features}


def _line_pts(item):
    return [np.array(c, dtype=float) for c in item.geometry.coords]


def _trim_dead_end_tail_at_station(line_items, route, tip_pt, poly):
    """Trim a route's dead-end tail past *poly* starting from dangling tip *tip_pt*."""
    r_indices = [idx for idx, item in enumerate(line_items) if item.route == route]
    if not r_indices:
        return set()

    pts_by_idx = {idx: _line_pts(line_items[idx]) for idx in r_indices}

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
        ls = line_items[cur_idx].geometry
        other_pt = pts[-1] if cur_tip_end == 0 else pts[0]
        tip_p = pts[0] if cur_tip_end == 0 else pts[-1]

        if poly.contains(Point(tip_p)):
            reached_poly = True
            break

        if ls.intersects(poly):
            reached_poly = True
            if poly.contains(Point(other_pt)):
                to_remove.add(cur_idx)
            break

        to_remove.add(cur_idx)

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
    line_items, r_near, r_far, handoff_pt, poly, r_line, route_colors, line_thickness_fn
):
    """Shift an interline handoff ``r_near <-> r_far`` to meet right inside *poly*."""
    r_indices = [idx for idx, item in enumerate(line_items) if item.route == r_near]
    if not r_indices:
        return False

    pts_by_idx = {idx: _line_pts(line_items[idx]) for idx in r_indices}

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
        ls = line_items[cur_idx].geometry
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

    far_color = "#" + route_colors.get(r_far, "666666")
    far_thick = line_thickness_fn(None, r_far)

    for idx in chain:
        item = line_items[idx]
        item.route = r_far
        item.stroke_color = far_color
        item.stroke_width = far_thick

    sp_idx, sp_end, _, sp_ls = split_info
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
        far_geom, near_geom = (part_a, part_b) if sp_end == 0 else (part_b, part_a)
        sp_item = line_items[sp_idx]
        sp_item.geometry = near_geom
        far_item = replace(
            sp_item,
            route=r_far,
            geometry=far_geom,
            stroke_color=far_color,
            stroke_width=far_thick,
        )
        line_items.append(far_item)
    elif (sp_end == 0 and s_split >= sp_ls.length - 1e-3) or (
        sp_end == -1 and s_split <= 1e-3
    ):
        sp_item = line_items[sp_idx]
        sp_item.route = r_far
        sp_item.stroke_color = far_color
        sp_item.stroke_width = far_thick
    return True


def _build_along_route_station(
    graph,
    station,
    cpt,
    sroutes,
    base_cap_radius,
    all_stops_by_key,
    seg_geoms,
    line_items,
    total_thickness,
    route_colors,
    line_thickness_fn,
):
    """Build a station pill running along the station's route across perpendicular buses."""
    r_parts = [
        item.geometry
        for item in line_items
        if item.route in sroutes and item.geometry.distance(cpt) <= 150.0
    ]
    if not r_parts:
        return None, set()

    merged = linemerge(r_parts)
    if merged.geom_type == "MultiLineString":
        r_line = min(merged.geoms, key=lambda g: g.distance(cpt))
    else:
        r_line = merged

    key = canonical_station_key(station["name"])
    gtfs_connecting = set()
    for sx, sy, srts in all_stops_by_key.get(key, ()):
        if math.hypot(sx - station["x"], sy - station["y"]) <= 250.0:
            gtfs_connecting.update(srts)
    connecting_bus = gtfs_connecting - sroutes

    crossings_s = []
    hit_routes = set(sroutes)
    for item in line_items:
        r = item.route
        if r not in connecting_bus:
            continue
        ls = item.geometry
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

    dangling_tips = []
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        fe = fullEdge(edge[0])
        seq = graph.edges[fe]["sequence"]
        for end_idx, node in enumerate(fe):
            cont = _continuing_routes_at_node(graph, node, seq)
            for r in set(seq) - cont:
                if r not in connecting_bus:
                    continue
                g = seg_geoms.get((fe, r))
                if g is None:
                    continue
                tip = np.array(g.coords[0 if end_idx == 0 else -1], dtype=float)
                if float(np.linalg.norm(tip - np.array([cpt.x, cpt.y]))) <= 250.0:
                    dangling_tips.append((r, fe, end_idx, tip, g))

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

        for item in line_items:
            if not isinstance(item, RouteStroke) or item.route != r:
                continue
            fcoords = list(item.geometry.coords)
            p0_f = np.array(fcoords[0], dtype=float)
            p1_f = np.array(fcoords[-1], dtype=float)
            if float(np.linalg.norm(p0_f - tip)) <= 1.0:
                item.geometry = LineString([(float(pt_hit[0]), float(pt_hit[1]))] + fcoords)
                break
            if float(np.linalg.norm(p1_f - tip)) <= 1.0:
                item.geometry = LineString(fcoords + [(float(pt_hit[0]), float(pt_hit[1]))])
                break

    for r, tips_list in curved_dangling.items():
        if not crossings_s:
            continue
        s_min_cur, s_max_cur = min(crossings_s), max(crossings_s)
        mean_s = float(np.mean([r_line.project(Point(t[2])) for t in tips_list]))
        if mean_s <= 0.5 * (s_min_cur + s_max_cur):
            s_tgt = max(0.0, s_min_cur - total_thickness)
        else:
            s_tgt = min(r_line.length, s_max_cur + total_thickness)
        p_tgt = np.array(r_line.interpolate(s_tgt).coords[0], dtype=float)
        t_r = _tangent_at_dist(r_line, s_tgt)
        t_in = np.array([-t_r[1], t_r[0]], dtype=float)
        mean_tip = np.mean([t[2] for t in tips_list], axis=0)
        if float(np.dot(t_in, p_tgt - mean_tip)) < 0:
            t_in = -t_in

        crossings_s.append(s_tgt)
        hit_routes.add(r)
        extended_routes.add(r)

        for fe, end_idx, tip, d_out, g in tips_list:
            for item in line_items:
                if not isinstance(item, RouteStroke) or item.route != r:
                    continue
                fpts = _line_pts(item)
                if float(np.linalg.norm(fpts[0] - tip)) <= 1.0:
                    at_start = True
                elif float(np.linalg.norm(fpts[-1] - tip)) <= 1.0:
                    at_start = False
                else:
                    continue

                ls_f = item.geometry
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
                item.geometry = LineString([(float(p[0]), float(p[1])) for p in new_pts])
                break

    if not crossings_s:
        return None, set()

    s_min, s_max = min(crossings_s), max(crossings_s)
    if s_max - s_min < 1e-3:
        poly = r_line.interpolate(s_min).buffer(base_cap_radius, quad_segs=16)
    else:
        spine = substring(r_line, s_min, s_max)
        poly = spine.buffer(base_cap_radius, cap_style=1, quad_segs=16)

    removed_indices = set()
    best_trim_by_route = {}
    for r, fe, end_idx, tip, g in dangling_tips:
        if r in hit_routes and r not in extended_routes and not poly.contains(Point(tip)):
            cand = _trim_dead_end_tail_at_station(line_items, r, tip, poly)
            if cand:
                d_tip = float(poly.distance(Point(tip)))
                if r not in best_trim_by_route or d_tip < best_trim_by_route[r][0]:
                    best_trim_by_route[r] = (d_tip, cand)
    for _, cand in best_trim_by_route.values():
        removed_indices.update(cand)

    shifted_interlines = set()
    for item in list(line_items):
        if not isinstance(item, JunctionCurve) or item.interline is None:
            continue
        r1, r2 = item.interline
        il_key = tuple(sorted((r1, r2)))
        if il_key in shifted_interlines:
            continue
        if r1 in hit_routes and r2 in connecting_bus and r2 not in hit_routes:
            r_near, r_far = r1, r2
        elif r2 in hit_routes and r1 in connecting_bus and r1 not in hit_routes:
            r_near, r_far = r2, r1
        else:
            continue
        if item.geometry.distance(cpt) > 150.0:
            continue
        if item.route != r_near:
            continue
        f_pts = _line_pts(item)
        handoff_pt = None
        for item2 in line_items:
            if (
                item2 is item
                or not isinstance(item2, JunctionCurve)
                or item2.interline != item.interline
                or item2.route != r_far
            ):
                continue
            f2_pts = _line_pts(item2)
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
            if _shift_interline_handoff_to_station(
                line_items,
                r_near,
                r_far,
                handoff_pt,
                poly,
                r_line,
                route_colors,
                line_thickness_fn,
            ):
                shifted_interlines.add(il_key)
                hit_routes.add(r_far)

    marker = StationMarker(
        name=station["name"],
        polygon=poly,
        stop_ids=station["stop_ids"],
        station_routes=station["station_routes"],
        routes=sorted(hit_routes),
    )
    return marker, removed_indices


def _shift_nearby_interlines_to_stations(
    line_items, stations, route_colors, line_thickness_fn, max_dist=150.0
):
    """Shift nearby interline handoffs into a station pill when one route hits the pill and the other belongs to it."""
    if not line_items or not stations:
        return

    shifted_global = set()
    for st in stations:
        poly = st.polygon
        st_routes = set(st.routes) | set(st.station_routes)
        hit_routes = {
            item.route for item in line_items if item.geometry.intersects(poly)
        }

        for item in list(line_items):
            if not isinstance(item, JunctionCurve) or item.interline is None:
                continue
            r1, r2 = item.interline
            il_key = tuple(sorted((r1, r2)))
            if il_key in shifted_global:
                continue
            if r1 in hit_routes and r2 in st_routes and r2 not in hit_routes:
                r_near, r_far = r1, r2
            elif r2 in hit_routes and r1 in st_routes and r1 not in hit_routes:
                r_near, r_far = r2, r1
            else:
                continue
            if item.route != r_near:
                continue
            if item.geometry.distance(poly) > max_dist:
                continue
            f_pts = _line_pts(item)
            handoff_pt = None
            for item2 in line_items:
                if (
                    item2 is item
                    or not isinstance(item2, JunctionCurve)
                    or item2.interline != item.interline
                    or item2.route != r_far
                ):
                    continue
                f2_pts = _line_pts(item2)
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
                if _shift_interline_handoff_to_station(
                    line_items,
                    r_near,
                    r_far,
                    handoff_pt,
                    poly,
                    None,
                    route_colors,
                    line_thickness_fn,
                ):
                    shifted_global.add(il_key)
                    hit_routes.add(r_far)


def _clip_station_dangling_overshoots(
    line_items, stations, route_colors, line_thickness_fn, max_overshoot=120.0
):
    """Clip short dead-end route tips past a station pill, or shift nearby interline handoffs into the pill."""
    if not line_items or not stations:
        return

    by_route = {}
    for idx, item in enumerate(line_items):
        pts = _line_pts(item)
        if len(pts) < 2:
            continue
        by_route.setdefault(item.route, []).append((idx, pts, item.geometry))

    for st in stations:
        poly = st.polygon
        for r in list(st.routes):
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
                    s_mid = float(ls.project(inter.centroid))
                    if end_i == 0 and s_mid < ls.length - 1e-3:
                        clipped = substring(ls, s_mid, ls.length)
                        handoff_stub = substring(ls, 0.0, s_mid) if s_mid > 1e-3 else None
                    elif end_i == -1 and s_mid > 1e-3:
                        clipped = substring(ls, 0.0, s_mid)
                        handoff_stub = (
                            substring(ls, s_mid, ls.length)
                            if s_mid < ls.length - 1e-3
                            else None
                        )
                    else:
                        continue

                    if other_hits:
                        other_routes = {r2 for r2, _ in other_hits}
                        if len(other_routes) != 1 or handoff_stub is None:
                            continue
                        r_other = next(iter(other_routes))
                        stub_pts = [np.array(c, dtype=float) for c in handoff_stub.coords]
                        new_idx = len(line_items)
                        line_items.append(
                            RouteStroke(
                                route=r_other,
                                geometry=handoff_stub,
                                stroke_color="#" + route_colors.get(r_other, "666666"),
                                stroke_width=line_thickness_fn(None, r_other),
                                stroke_opacity=1,
                                sides=None,
                            )
                        )
                        by_route.setdefault(r_other, []).append(
                            (new_idx, stub_pts, handoff_stub)
                        )
                        st.routes = sorted(set(st.routes) | {r_other})

                    new_pts = [np.array(c, dtype=float) for c in clipped.coords]
                    line_items[idx].geometry = clipped
                    segs[pos_i] = (idx, new_pts, clipped)
                    break


def _resolve_stations(schedule, utm, station_routes, extra_stations):
    """Return grouped stations from *station_routes* plus *extra_stations*."""
    stations = []
    if station_routes:
        raw_stops = get_route_stops(schedule, station_routes)
        stations.extend(group_station_stops(raw_stops, utm))
    if extra_stations:
        existing_keys = {canonical_station_key(st["name"]) for st in stations}
        for pst in get_parent_stations(schedule, extra_stations):
            x, y = utm(pst["stop_lon"], pst["stop_lat"])
            key = canonical_station_key(pst["stop_name"])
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
    stations.sort(
        key=lambda s: (s["name"].lower(), s["stop_ids"][0] if s["stop_ids"] else "")
    )
    return stations


def assemble_scene(
    *,
    strokes,
    junctions,
    graph,
    schedule,
    utm,
    edge_centres,
    seg_geoms,
    junc_curves,
    route_colors,
    line_thickness_fn,
    pixel_size,
    spacing,
    total_thickness,
    station_routes=(),
    extra_stations=(),
    circular_stations=frozenset(),
    along_route_stations=frozenset(),
    all_stops_by_key=None,
    max_snap_dist=500.0,
):
    """Place Station Markers, shift nearby interlines, and clip dangling overshoots in UTM."""
    line_items = list(strokes) + list(junctions)
    station_markers = []

    if station_routes or extra_stations:
        stations = _resolve_stations(schedule, utm, station_routes, extra_stations)
        if stations:
            max_adjacent_gap = 1.5 * total_thickness
            if all_stops_by_key is None:
                all_stops_by_key = index_stops_by_canonical_key(schedule, utm)

            for station in stations:
                cpt = Point(station["x"], station["y"])
                sroutes = set(station["station_routes"])

                best = None
                for fe, cgeom in edge_centres.items():
                    ed = graph.edges[fe]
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
                ed = graph.edges[fe_anchor]
                seq = ed["sequence"]
                if not seq:
                    continue

                proj_s = centre_geom.project(cpt)

                if len(seq) == 1:
                    best_promo = None
                    for idx, node in enumerate(fe_anchor):
                        d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                        if d_end > 25.0:
                            continue
                        for nb in graph.nodes[node].get("order", ()):
                            fe_nb = fullEdge(nb)
                            if fe_nb == fe_anchor or fe_nb not in edge_centres:
                                continue
                            seq_nb = graph.edges[fe_nb]["sequence"]
                            if len(seq_nb) > len(seq) and (sroutes & set(seq_nb)):
                                cand = (len(seq_nb), -d_end, fe_nb, edge_centres[fe_nb])
                                if best_promo is None or cand[:2] > best_promo[:2]:
                                    best_promo = cand
                    if best_promo is not None:
                        fe_anchor = best_promo[2]
                        centre_geom = best_promo[3]
                        ed = graph.edges[fe_anchor]
                        seq = ed["sequence"]
                        proj_s = centre_geom.project(cpt)

                max_thick_anchor = max(line_thickness_fn(fe_anchor, r) for r in seq)
                base_cap_radius = (max_thick_anchor / 2.0 + spacing) * pixel_size

                if station["name"].lower() in along_route_stations:
                    along_marker, removed = _build_along_route_station(
                        graph,
                        station,
                        cpt,
                        sroutes,
                        base_cap_radius,
                        all_stops_by_key,
                        seg_geoms,
                        line_items,
                        total_thickness,
                        route_colors,
                        line_thickness_fn,
                    )
                    if along_marker is not None:
                        if removed:
                            for idx_rm in sorted(removed, reverse=True):
                                del line_items[idx_rm]
                        station_markers.append(along_marker)
                        continue

                if station["name"].lower() in circular_stations:
                    best_junc = None
                    for idx, node in enumerate(fe_anchor):
                        d_end = proj_s if idx == 0 else (centre_geom.length - proj_s)
                        nbrs = [
                            nb
                            for nb in graph.nodes[node].get("order", ())
                            if fullEdge(nb) in edge_centres
                        ]
                        if d_end <= 100.0 and len(nbrs) >= 2:
                            if best_junc is None or d_end < best_junc[0]:
                                best_junc = (d_end, idx, node, nbrs)

                    if best_junc is not None:
                        _, j_idx, j_node, j_nbrs = best_junc
                        arm_edges = {fe_anchor}
                        arm_pts = [
                            np.array(
                                centre_geom.coords[0 if j_idx == 0 else -1], dtype=float
                            )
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
                                    cg_nb.coords[0 if nb == fe_nb[0] else -1],
                                    dtype=float,
                                )
                            )
                            all_arm_routes.update(graph.edges[fe_nb]["sequence"])
                        p_center = np.mean(arm_pts, axis=0)

                        if len(arm_pts) == 4:
                            ch1 = LineString([arm_pts[0], arm_pts[2]])
                            ch2 = LineString([arm_pts[1], arm_pts[3]])
                            if ch1.intersects(ch2):
                                inter_ch = ch1.intersection(ch2)
                                if inter_ch.geom_type == "Point":
                                    p_center = np.array(
                                        [inter_ch.x, inter_ch.y], dtype=float
                                    )

                        inc_lines = []
                        for fe_arm in arm_edges:
                            for r in graph.edges[fe_arm]["sequence"]:
                                g = seg_geoms.get((fe_arm, r))
                                if g is not None:
                                    inc_lines.append((r, g))
                        if junc_curves:
                            for info in junc_curves.values():
                                if info["A"] in junc_nodes or info["B"] in junc_nodes:
                                    inc_lines.append((info["routeA"], info["ls"]))
                                    if info["routeB"] != info["routeA"]:
                                        inc_lines.append((info["routeB"], info["ls"]))

                        center_pt = Point(p_center)
                        route_min_dists = {}
                        for r, ls in inc_lines:
                            if r in all_arm_routes:
                                d = ls.distance(center_pt)
                                if r not in route_min_dists or d < route_min_dists[r]:
                                    route_min_dists[r] = d

                        max_r_dist = max(route_min_dists.values(), default=0.0)
                        circle_radius = max(
                            base_cap_radius, max_r_dist + 0.5 * base_cap_radius
                        )
                        poly = center_pt.buffer(circle_radius, quad_segs=32)
                        connected_routes = sorted(
                            {r for r, ls in inc_lines if ls.intersects(poly)} | sroutes
                        )
                    else:
                        p_center = np.array(
                            centre_geom.interpolate(proj_s).coords[0], dtype=float
                        )
                        circle_radius = max(
                            base_cap_radius, 0.5 * ed["width"] + 0.5 * base_cap_radius
                        )
                        poly = Point(p_center).buffer(circle_radius, quad_segs=32)
                        connected_routes = sorted(set(seq) | sroutes)

                    station_markers.append(
                        StationMarker(
                            name=station["name"],
                            polygon=poly,
                            stop_ids=station["stop_ids"],
                            station_routes=station["station_routes"],
                            routes=connected_routes,
                        )
                    )
                    continue

                margin = min(base_cap_radius, centre_geom.length / 2.0)
                dead_a = _is_dead_end_node(graph, fe_anchor[0], seq)
                dead_b = _is_dead_end_node(graph, fe_anchor[1], seq)
                dead_snap_max = 150.0
                hub = _find_head_to_head_hub(
                    graph,
                    fe_anchor,
                    centre_geom,
                    proj_s,
                    sroutes,
                    edge_centres,
                    max_dist=dead_snap_max,
                )

                connected = []
                anchor_edges = {fe_anchor}
                if hub is not None:
                    hub_node, opp_node, fe_opp = hub
                    anchor_edges.add(fe_opp)
                    cg_opp = edge_centres[fe_opp]
                    p_a = np.array(
                        centre_geom.coords[0 if hub_node == fe_anchor[0] else -1],
                        dtype=float,
                    )
                    p_b = np.array(
                        cg_opp.coords[0 if opp_node == fe_opp[0] else -1], dtype=float
                    )
                    p0 = 0.5 * (p_a + p_b)
                    t = _tangent_at_dist(
                        centre_geom,
                        0.0 if hub_node == fe_anchor[0] else centre_geom.length,
                    )
                    n = np.array([-t[1], t[0]], dtype=float)
                    for fe_cur, node_cur in ((fe_anchor, hub_node), (fe_opp, opp_node)):
                        is_start = node_cur == fe_cur[0]
                        for r in graph.edges[fe_cur]["sequence"]:
                            g = seg_geoms.get((fe_cur, r))
                            if g is None:
                                continue
                            pt = np.array(g.coords[0 if is_start else -1], dtype=float)
                            signed_d = float(np.dot(pt - p0, n))
                            thick_px = line_thickness_fn(fe_cur, r)
                            hw = 0.5 * thick_px * pixel_size
                            connected.append((signed_d, hw, thick_px, r))
                    search_radius = max(
                        120.0,
                        max(ed["width"], graph.edges[fe_opp]["width"])
                        + 6.0 * total_thickness,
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
                    t = _tangent_at_dist(centre_geom, s)
                    n = np.array([-t[1], t[0]], dtype=float)

                    search_radius = max(120.0, ed["width"] + 6.0 * total_thickness)
                    transect = LineString([p0 - search_radius * n, p0 + search_radius * n])

                    for r in seq:
                        thick_px = line_thickness_fn(fe_anchor, r)
                        hw = 0.5 * thick_px * pixel_size
                        expected_d = float(ed["offsets"][r])
                        g = seg_geoms.get((fe_anchor, r))
                        hit = (
                            _transect_signed_distance(transect, g, p0, n)
                            if g is not None
                            else None
                        )
                        if hit is not None and abs(hit[0] - expected_d) <= 2.0 * total_thickness:
                            signed_d = hit[0]
                        else:
                            signed_d = expected_d
                        connected.append((signed_d, hw, thick_px, r))

                candidates = []
                for (fe2, r2), g2 in seg_geoms.items():
                    if fe2 in anchor_edges:
                        continue
                    hit = _transect_signed_distance(transect, g2, p0, n)
                    if hit is None:
                        continue
                    signed_d, ipt = hit
                    s2 = g2.project(Point(ipt))
                    t2 = _tangent_at_dist(g2, s2)
                    if abs(float(np.dot(t, t2))) < 0.7:
                        continue
                    thick2 = line_thickness_fn(fe2, r2)
                    hw2 = 0.5 * thick2 * pixel_size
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
                cap_radius = (max_thick / 2.0 + spacing) * pixel_size
                d_min = min(item[0] for item in connected)
                d_max = max(item[0] for item in connected)
                p_start = p0 + d_min * n
                p_end = p0 + d_max * n
                connected_routes = sorted({item[3] for item in connected} | sroutes)

                if set(connected_routes) <= sroutes:
                    key = canonical_station_key(station["name"])
                    gtfs_connecting = set()
                    for sx, sy, srts in all_stops_by_key.get(key, ()):
                        if math.hypot(sx - station["x"], sy - station["y"]) <= 250.0:
                            gtfs_connecting.update(srts)
                    missing_bus = gtfs_connecting - sroutes
                    if missing_bus:
                        best_shared = None
                        for fe_sh, cg_sh in edge_centres.items():
                            seq_sh = graph.edges[fe_sh]["sequence"]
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
                            ed_sh = graph.edges[fe_sh]
                            seq_sh = ed_sh["sequence"]
                            sh_margin = min(base_cap_radius, cg_sh.length / 2.0)
                            s_sh = max(
                                sh_margin,
                                min(cg_sh.length - sh_margin, cg_sh.project(cpt)),
                            )
                            p_sh = np.array(
                                cg_sh.interpolate(s_sh).coords[0], dtype=float
                            )
                            t_sh = _tangent_at_dist(cg_sh, s_sh)
                            n_sh = np.array([-t_sh[1], t_sh[0]], dtype=float)
                            offs_sh = [float(ed_sh["offsets"][r]) for r in seq_sh]
                            max_thick = max(
                                line_thickness_fn(fe_sh, r) for r in seq_sh
                            )
                            cap_radius = (max_thick / 2.0 + spacing) * pixel_size
                            p_start = p_sh + min(offs_sh) * n_sh
                            p_end = p_sh + max(offs_sh) * n_sh
                            connected_routes = sorted(set(seq_sh) | sroutes)
                        else:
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
                                _, far_pt = max(
                                    bus_hits.values(), key=lambda item: item[0]
                                )
                                p_start = p0
                                p_end = far_pt
                                connected_routes = sorted(
                                    set(connected_routes) | set(bus_hits)
                                )

                if float(np.linalg.norm(p_end - p_start)) < 1e-3:
                    poly = Point(p_start).buffer(cap_radius, quad_segs=16)
                else:
                    poly = LineString([p_start, p_end]).buffer(
                        cap_radius, cap_style=1, quad_segs=16
                    )

                station_markers.append(
                    StationMarker(
                        name=station["name"],
                        polygon=poly,
                        stop_ids=station["stop_ids"],
                        station_routes=station["station_routes"],
                        routes=connected_routes,
                    )
                )

            _shift_nearby_interlines_to_stations(
                line_items, station_markers, route_colors, line_thickness_fn
            )
            _clip_station_dangling_overshoots(
                line_items, station_markers, route_colors, line_thickness_fn
            )

    final_strokes = [item for item in line_items if isinstance(item, RouteStroke)]
    final_junctions = [item for item in line_items if isinstance(item, JunctionCurve)]
    return MapScene(
        strokes=final_strokes,
        junctions=final_junctions,
        stations=station_markers,
        utm=utm,
    )
