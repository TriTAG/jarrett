"""Blah blah."""
import math
import json
import numpy as np
from shapely.geometry import Point, LineString
import networkx as nx
from .config import StyleConfig
from .corridors import LayoutConfig, layout_corridors, resolve_route_styles
from .gtfs import (
    get_route_colors,
    get_route_metadata,
    get_stop_bounding_box,
    resolve_route_ids,
)
from .scene import (
    JunctionCurve,
    MapScene,
    RouteStroke,
    StationMarker,
    _continuing_routes_at_node as _scene_continuing_routes_at_node,
    assemble_scene,
    make_utm_projector,
)
from .stations import StationCatalog
from .junctions import (
    build_junction_curves,
    oriented_offset_curve as _oriented_offset_curve,
    resolve_branch_crossings,
    split_polyline_midpoint as _split_polyline_midpoint,
)
from .trimming import trim_and_collapse_edges
from .util import fullEdge, getDirection


class SimpleMap():
    def __init__(self, transitGraph, thickness=3, spacing=1, minRadius=10,
                 zoom=15, maxAngle=20., stationRoutes=None, circularStations=None,
                 alongRouteStations=None, extraStations=None, style=None,
                 directionalSuffixPattern=None):
        self.graph = transitGraph.clone_graph()
        self.schedule = transitGraph.schedule
        if style is None:
            style = StyleConfig(
                thickness=thickness,
                spacing=spacing,
                min_radius=minRadius,
                max_angle=maxAngle,
                zoom=zoom,
            )
        self.style = style
        self.stationRoutes = (
            tuple(resolve_route_ids(self.schedule, [str(r) for r in stationRoutes]))
            if stationRoutes
            else ()
        )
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
        route_meta = get_route_metadata(self.schedule)
        route_widths, self.route_colors = resolve_route_styles(route_meta, style)
        self.utm = make_utm_projector(self.schedule)
        self.station_catalog = StationCatalog.from_schedule(
            self.schedule,
            self.utm,
            station_routes=self.stationRoutes,
            extra_stations=self.extraStations,
            directional_suffix_pattern=directionalSuffixPattern,
        )
        bb = get_stop_bounding_box(self.schedule)
        latitude = (bb[0] + bb[2]) / 2.
        self.pixelSize = (156543.03392 * math.cos(latitude * math.pi / 180.) /
                          (2. ** style.zoom))
        self.thickness = style.thickness
        self.spacing = style.spacing
        self.totalThickness = (style.thickness + style.spacing) * self.pixelSize
        self.minRadius = style.min_radius
        self.maxAngle = np.deg2rad(style.max_angle)
        self.config = LayoutConfig(
            thickness=style.thickness,
            spacing=style.spacing,
            pixel_size=self.pixelSize,
            min_radius=style.min_radius,
            max_angle=float(self.maxAngle),
            route_widths=route_widths,
        )

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                self.graph.edges[edge]['sequence'] = []
                self.graph.edges[edge]['width'] = 0
                self.graph.edges[edge]['geom'] = self.graph.edges[edge]['geom'].simplify(self.totalThickness / 2.)
        self._align_along_route_station_terminals()
        layout_corridors(self.graph, self.route_colors, self.config)
        trim_and_collapse_edges(self.graph, self.config)

    def _align_along_route_station_terminals(self):
        """Align nearby bus terminals/interlines to the crossing hub of along-route stations.

        Running this before route ordering and offset calculation keeps the bus
        corridor width constant (preventing stair-step jogs) when a terminating bus
        route overshoots (e.g. route 30), stops short (e.g. route 9), or hands off
        an interline down the road (e.g. 19<->13 along Transit Plaza Road at UW).
        """
        if not self.stationRoutes or not self.alongRouteStations:
            return

        target_stations = [
            st
            for st in self.station_catalog.stations
            if st.from_station_routes and st.name.lower() in self.alongRouteStations
        ]
        if not target_stations:
            return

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
            st_pt = np.array([station.x, station.y], dtype=float)
            sroutes = set(station.station_routes)
            gtfs_connecting = self.station_catalog.connecting_routes_for(
                station, max_dist=250.0
            )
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
                for route in currentEdge["sequence"]:
                    route_color = self.route_colors.get(route, self.style.fallback_color)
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
                            stroke_width=self.config.route_line_thickness(route),
                            stroke_opacity=1,
                        )
                    )

        junc_curves = build_junction_curves(self.graph, node_points, node_dirs, self.config)
        resolve_branch_crossings(self.graph, junc_curves, seg_geoms, self.config)

        for _, info in junc_curves.items():
            rA, rB = info["routeA"], info["routeB"]
            filler = "bezier" if info["used_fallback"] else ""
            valid_pts = [pt for pt in info["pts"] if pt[0] < 1e29]
            if len(valid_pts) < 2:
                continue
            colorA = self.route_colors.get(rA, self.style.fallback_color)
            colorB = self.route_colors.get(rB, self.style.fallback_color)
            thickA = self.config.route_line_thickness(rA)
            thickB = self.config.route_line_thickness(rB)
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
            line_thickness_fn=lambda _edge, r: self.config.route_line_thickness(r),
            pixel_size=self.pixelSize,
            spacing=self.spacing,
            total_thickness=self.totalThickness,
            station_routes=self.stationRoutes,
            extra_stations=self.extraStations,
            circular_stations=self.circularStations,
            along_route_stations=self.alongRouteStations,
            station_catalog=self.station_catalog,
            station_marker_style=self.style.station_marker,
            fallback_color=self.style.fallback_color,
        )

    def renderAsJson(self, filename):
        data = self.build_scene().to_geojson()
        with open(filename, "w") as fp:
            json.dump(data, fp)
