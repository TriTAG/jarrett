import networkx as nx
import math
from itertools import combinations, cycle
import pandas as pd
from .gtfs import get_trip_start_times
from .util import edgeKey, firstNode, fullEdge, getDirection


class TransitGraph():
    """Representation of transit routes to help facilitate mapping."""

    def __init__(self, graph, paths, schedule):
        """Construct graph from topology, matched routes, and schedule."""
        self.graph = nx.Graph()
        self.schedule = schedule
        print('build graph')
        self._buildGraph(graph)
        print('map trips to graph')
        self._mapTripsToGraph(paths)
        # print('compute order')
        # self._computeOrder()

    def _buildGraph(self, graph):
        for u in graph:
            connections = []
            directions = []
            for v in graph[u]:
                for i in graph[u][v]:
                    a, b, i = edgeKey(u, v, i)
                    A, B = (a, (a, b, i)), (b, (a, b, i))
                    geom = graph[a][b][i]['geom'].simplify(1e-3)
                    if (A, B) not in self.graph.edges:
                        self.graph.add_edge(A, B, geom=geom,
                                            junction=False, routes={},
                                            sides={})
                    connections.append((a, b, i))
                    __, d = getDirection(geom, firstNode((u, (a, b, i))))
                    #print A, B, d
                    directions.append(math.atan2(d[1], d[0]))
                    self.graph.nodes[(u, (a, b, i))]['order'] = []
            for A, B in combinations(connections, 2):
                self.graph.add_edge((u, A), (u, B), junction=True, routes={}, interlines={})

            curA = None
            numDirs = 0
            for d, A in cycle(sorted(zip(directions, connections))):
                if curA is None:
                    if numDirs == len(connections):
                        break
                    curA = A
                    numDirs += 1
                elif A == curA:
                    curA = None
                else:
                    self.graph.nodes[(u, curA)]['order'].append((u, A))
                # Code review from Junia, 15 months:
                # msvv      x      Qqgg      ygA

    def _mapTripsToGraph(self, paths):
        """Determine which routes run along which segments."""
        if self.schedule.trips is None or self.schedule.trips.empty:
            return
        for trip in self.schedule.trips.itertuples(index=False):
            shape_id = None if pd.isna(trip.shape_id) else str(trip.shape_id)
            if not shape_id or shape_id not in paths:
                continue
            route = str(trip.route_id)
            trip_id = str(trip.trip_id)
            lastNode = None
            for (u, v, i) in paths[shape_id]:
                a, b, i = edgeKey(u, v, i)
                A, B = (a, (a, b, i)), (b, (a, b, i))
                if route not in self.graph.edges[A, B]['routes']:
                    self.graph.edges[A, B]['routes'][route] = []
                trips = self.graph.edges[A, B]['routes'][route]
                if lastNode and lastNode[1] == (a, b, i):
                    trips[-1] = (trip_id, 0)
                else:
                    if u == a:
                        trips.append((trip_id, 1))
                    else:
                        trips.append((trip_id, -1))
                    if lastNode:
                        c, C = lastNode
                        if route not in self.graph.edges[(c, C), (u, (a, b, i))]['routes']:
                            self.graph.edges[(c, C), (u, (a, b, i))]['routes'][route] = []
                        trips = self.graph.edges[(c, C), (u, (a, b, i))]['routes'][route]
                        if C < (a, b, i):
                            trips.append((trip_id, 1))
                        else:
                            trips.append((trip_id, -1))
                lastNode = (v, (a, b, i))
        self._linkBlocks(paths)
        self._linkInterlines(paths)
        self._linkRapidTransitExtensions()
        self._linkHeadToTailEnds()

    @staticmethod
    def _interline_key(nodeA, rA, nodeB, rB):
        """Canonical undirected key for an interline connection between *(nodeA, rA)* and *(nodeB, rB)*."""
        if nodeA <= nodeB:
            return ((nodeA, rA), (nodeB, rB))
        return ((nodeB, rB), (nodeA, rA))

    def _add_interline(self, nodeA, rA, nodeB, rB, count=1):
        """Record an interline link between *(nodeA, rA)* and *(nodeB, rB)* on junction *(nodeA, nodeB)*."""
        if nodeA == nodeB or (nodeA, nodeB) not in self.graph.edges:
            return
        junc = self.graph.edges[nodeA, nodeB]
        if not junc.get('junction'):
            return
        interlines = junc.setdefault('interlines', {})
        key = self._interline_key(nodeA, rA, nodeB, rB)
        interlines[key] = interlines.get(key, 0) + count

    def _is_dangling_end(self, route, end):
        """Return True if *route* runs on *fullEdge(end)* and has no junction connection at *end*."""
        fe = fullEdge(end)
        if route not in self.graph.edges[fe]['routes']:
            return False
        for nbr in self.graph.nodes[end]['order']:
            if (end, nbr) not in self.graph.edges:
                continue
            junc = self.graph.edges[end, nbr]
            if route in junc['routes']:
                return False
            for (n1, r1), (n2, r2) in junc.get('interlines', {}):
                if (n1 == end and r1 == route) or (n2 == end and r2 == route):
                    return False
        return True

    def _remove_route_from_edge(self, route, ek):
        """Remove *route* from topology edge *ek* and all junctions incident to its endpoints."""
        A, B = (ek[0], ek), (ek[1], ek)
        self.graph.edges[A, B]['routes'].pop(route, None)
        for end in (A, B):
            for nbr in self.graph.nodes[end]['order']:
                if (end, nbr) in self.graph.edges:
                    self.graph.edges[end, nbr]['routes'].pop(route, None)

    def _linkInterlines(self, paths, max_dist=120.0, max_gap=80.0):
        """Detect interlined routes with nearby dangling ends and connect them cleanly.

        Handles three geometric configurations for interlined dangling-end pairs:
        - MEET: both routes already terminate at the same node on distinct edges.
        - OVERLAP: opposite-direction one-way stubs overlap along a short path; trims the
          redundant overlap so the two routes meet head-on at a single handoff node.
        - GAP: two dangling ends come close along the topology without meeting; bridges
          the short gap and links them at the meeting node.
        """
        if self.schedule.trips is None or self.schedule.trips.empty:
            return
        if 'block_id' not in self.schedule.trips.columns:
            return

        # Build lightweight undirected topology graph and node coordinates from self.graph.
        topo_g = nx.MultiGraph()
        pos = {}
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            A, B = fullEdge(edge[0])
            u, ek = A
            v, _ = B
            geom = self.graph.edges[A, B]['geom']
            pos[u] = geom.coords[0]
            pos[v] = geom.coords[-1]
            topo_g.add_edge(u, v, key=ek[2], ek=ek, length=geom.length)

        # Collect cross-route block transitions and their handoff locations.
        start_times = get_trip_start_times(self.schedule)
        blocks = {}
        for trip in self.schedule.trips.itertuples(index=False):
            if pd.isna(trip.block_id) or str(trip.block_id).strip() == '':
                continue
            shape_id = None if pd.isna(trip.shape_id) else str(trip.shape_id)
            if not shape_id or shape_id not in paths or not paths[shape_id]:
                continue
            blocks.setdefault(str(trip.block_id), []).append(trip)

        trans_locs = {}
        handoff_radius = max(max_dist, 150.0)
        for trips in blocks.values():
            trips = sorted(trips, key=lambda t: start_times.get(str(t.trip_id), 0.0))
            for t1, t2 in zip(trips[:-1], trips[1:]):
                r1, r2 = str(t1.route_id), str(t2.route_id)
                if r1 == r2:
                    continue
                p1, p2 = paths[str(t1.shape_id)], paths[str(t2.shape_id)]
                v, x = p1[-1][1], p2[0][0]
                if v not in pos or x not in pos:
                    continue
                if math.hypot(pos[v][0] - pos[x][0], pos[v][1] - pos[x][1]) <= handoff_radius:
                    mid = ((pos[v][0] + pos[x][0]) * 0.5, (pos[v][1] + pos[x][1]) * 0.5)
                    trans_locs.setdefault((r1, r2), []).append(mid)

        if not trans_locs:
            return

        # Enumerate all dangling ends.
        dangling = []
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            for end in edge:
                for r in list(self.graph.edges[edge]['routes']):
                    if self._is_dangling_end(r, end):
                        dangling.append((r, end))

        # Score and classify candidate dangling-end pairs.
        candidates = []
        for i in range(len(dangling)):
            r1, end1 = dangling[i]
            u1, ek1 = end1
            if u1 not in pos:
                continue
            n1 = len(self.graph.edges[fullEdge(end1)]['routes'][r1])
            for j in range(i + 1, len(dangling)):
                r2, end2 = dangling[j]
                if r1 == r2:
                    continue
                u2, ek2 = end2
                if u2 not in pos:
                    continue
                dist = math.hypot(pos[u1][0] - pos[u2][0], pos[u1][1] - pos[u2][1])
                if dist > max_dist:
                    continue
                n2 = len(self.graph.edges[fullEdge(end2)]['routes'][r2])
                mx = (pos[u1][0] + pos[u2][0]) * 0.5
                my = (pos[u1][1] + pos[u2][1]) * 0.5
                c12 = sum(
                    1 for px, py in trans_locs.get((r1, r2), ())
                    if math.hypot(px - mx, py - my) <= handoff_radius
                )
                c21 = sum(
                    1 for px, py in trans_locs.get((r2, r1), ())
                    if math.hypot(px - mx, py - my) <= handoff_radius
                )
                if c12 + c21 == 0:
                    continue
                f1 = c12 / max(n1, 1)
                f2 = c21 / max(n2, 1)
                if not ((c12 > 0 and c21 > 0 and max(f1, f2) >= 0.25) or max(f1, f2) >= 0.5):
                    continue

                if u1 == u2:
                    if ek1 != ek2:
                        candidates.append((f1 + f2, -dist, 'MEET', r1, end1, r2, end2, None, None, c12 + c21))
                    continue

                try:
                    sp = nx.shortest_path(topo_g, u1, u2, weight='length')
                    sp_len = nx.shortest_path_length(topo_g, u1, u2, weight='length')
                except nx.NetworkXNoPath:
                    continue
                if sp_len > max_dist:
                    continue

                sp_eks = []
                for a, b in zip(sp[:-1], sp[1:]):
                    best_k = min(topo_g[a][b], key=lambda k: topo_g[a][b][k]['length'])
                    sp_eks.append(topo_g[a][b][best_k]['ek'])

                # Check OVERLAP: opposite-direction one-way stubs along sp.
                if ek1 == sp_eks[0] and ek2 == sp_eks[-1]:
                    all_arriving = True
                    all_departing = True
                    valid_overlap = True
                    for (a, b), ek in zip(zip(sp[:-1], sp[1:]), sp_eks):
                        rds = self.graph.edges[fullEdge((a, ek))]['routes']
                        if r1 not in rds or r2 not in rds:
                            valid_overlap = False
                            break
                        exp_r1_arr = 1 if b == ek[0] else -1
                        exp_r2_arr = 1 if a == ek[0] else -1
                        d1 = {dr for _, dr in rds[r1]}
                        d2 = {dr for _, dr in rds[r2]}
                        if d1 != {exp_r1_arr} or d2 != {exp_r2_arr}:
                            all_arriving = False
                        if d1 != {-exp_r1_arr} or d2 != {-exp_r2_arr}:
                            all_departing = False
                    if valid_overlap and (all_arriving or all_departing):
                        # Intermediate nodes must not branch r1 or r2 off sp.
                        for idx_mid in range(1, len(sp) - 1):
                            vm = sp[idx_mid]
                            ek_prev, ek_next = sp_eks[idx_mid - 1], sp_eks[idx_mid]
                            n_prev, n_next = (vm, ek_prev), (vm, ek_next)
                            for rr in (r1, r2):
                                for nbr in self.graph.nodes[n_prev]['order']:
                                    if nbr != n_next and (n_prev, nbr) in self.graph.edges:
                                        if rr in self.graph.edges[n_prev, nbr]['routes']:
                                            valid_overlap = False
                                for nbr in self.graph.nodes[n_next]['order']:
                                    if nbr != n_prev and (n_next, nbr) in self.graph.edges:
                                        if rr in self.graph.edges[n_next, nbr]['routes']:
                                            valid_overlap = False
                        # Both routes must continue past the opposite end of the overlap.
                        if valid_overlap:
                            r1_cont = [
                                nbr for nbr in self.graph.nodes[(u2, sp_eks[-1])]['order']
                                if ((u2, sp_eks[-1]), nbr) in self.graph.edges
                                and r1 in self.graph.edges[(u2, sp_eks[-1]), nbr]['routes']
                            ]
                            r2_cont = [
                                nbr for nbr in self.graph.nodes[(u1, sp_eks[0])]['order']
                                if ((u1, sp_eks[0]), nbr) in self.graph.edges
                                and r2 in self.graph.edges[(u1, sp_eks[0]), nbr]['routes']
                            ]
                            if r1_cont and r2_cont:
                                candidates.append(
                                    (f1 + f2, -sp_len, 'OVERLAP', r1, end1, r2, end2, sp, sp_eks, c12 + c21)
                                )
                                continue

                # Check GAP: short path between dangling ends where neither route runs.
                if sp_len <= max_gap and ek1 != sp_eks[0] and ek2 != sp_eks[-1]:
                    if all(
                        r1 not in self.graph.edges[fullEdge((a, ek))]['routes']
                        and r2 not in self.graph.edges[fullEdge((a, ek))]['routes']
                        for a, ek in zip(sp[:-1], sp_eks)
                    ):
                        candidates.append(
                            (f1 + f2, -sp_len, 'GAP', r1, end1, r2, end2, sp, sp_eks, c12 + c21)
                        )

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        used = set()
        for _, _, kind, r1, end1, r2, end2, sp, sp_eks, cnt in candidates:
            if (r1, end1) in used or (r2, end2) in used:
                continue
            if not (self._is_dangling_end(r1, end1) and self._is_dangling_end(r2, end2)):
                continue

            if kind == 'MEET':
                self._add_interline(end1, r1, end2, r2, count=cnt)
                used.add((r1, end1))
                used.add((r2, end2))

            elif kind == 'OVERLAP':
                m = len(sp_eks)
                if m >= 2:
                    # Pick intermediate node with highest degree, tie-breaking by midpoint distance.
                    cum = [0.0]
                    for a, ek in zip(sp[:-1], sp_eks):
                        cum.append(cum[-1] + self.graph.edges[fullEdge((a, ek))]['geom'].length)
                    half = cum[-1] * 0.5
                    k_split = max(
                        range(1, m),
                        key=lambda idx: (topo_g.degree(sp[idx]), -abs(cum[idx] - half)),
                    )
                else:
                    # Single overlap edge: prefer higher-degree endpoint, else deterministic split.
                    d0 = topo_g.degree(sp[0])
                    d1 = topo_g.degree(sp[1])
                    if d0 > d1:
                        k_split = 0
                    elif d1 > d0:
                        k_split = 1
                    else:
                        k_split = 1 if sp[1] >= sp[0] else 0

                h = sp[k_split]
                if k_split < m:
                    r1_cont_nodes = [(h, sp_eks[k_split])]
                else:
                    r1_cont_nodes = [
                        nbr for nbr in self.graph.nodes[(h, sp_eks[-1])]['order']
                        if ((h, sp_eks[-1]), nbr) in self.graph.edges
                        and r1 in self.graph.edges[(h, sp_eks[-1]), nbr]['routes']
                    ]
                if k_split > 0:
                    r2_cont_nodes = [(h, sp_eks[k_split - 1])]
                else:
                    r2_cont_nodes = [
                        nbr for nbr in self.graph.nodes[(h, sp_eks[0])]['order']
                        if ((h, sp_eks[0]), nbr) in self.graph.edges
                        and r2 in self.graph.edges[(h, sp_eks[0]), nbr]['routes']
                    ]

                for ek in sp_eks[:k_split]:
                    self._remove_route_from_edge(r1, ek)
                for ek in sp_eks[k_split:]:
                    self._remove_route_from_edge(r2, ek)

                for n1 in r1_cont_nodes:
                    for n2 in r2_cont_nodes:
                        self._add_interline(n1, r1, n2, r2, count=cnt)
                used.add((r1, end1))
                used.add((r2, end2))

            elif kind == 'GAP':
                # Re-verify r1 is not yet on sp before extending across the gap.
                if any(
                    r1 in self.graph.edges[fullEdge((a, ek))]['routes']
                    for a, ek in zip(sp[:-1], sp_eks)
                ):
                    continue
                synth_tid = f'interline_{r1}_{r2}'
                prev_node = end1
                for (a, b), ek in zip(zip(sp[:-1], sp[1:]), sp_eks):
                    fe = fullEdge((a, ek))
                    direction = 1 if a == ek[0] else -1
                    self.graph.edges[fe]['routes'].setdefault(r1, []).append((synth_tid, direction))
                    cur_in = (a, ek)
                    if (prev_node, cur_in) in self.graph.edges:
                        jdir = 1 if prev_node[1] < ek else -1
                        self.graph.edges[prev_node, cur_in]['routes'].setdefault(r1, []).append(
                            (synth_tid, jdir)
                        )
                    prev_node = (b, ek)
                self._add_interline(prev_node, r1, end2, r2, count=cnt)
                used.add((r1, end1))
                used.add((r2, end2))

    def _linkRapidTransitExtensions(self):
        """Link rail routes with matching-brand rapid bus extensions meeting at the same node."""
        routes_df = getattr(self.schedule, 'routes', None)
        if routes_df is None or routes_df.empty:
            return
        if 'route_type' not in routes_df.columns or 'route_long_name' not in routes_df.columns:
            return

        rail_prefix: dict[str, str] = {}
        bus_prefix: dict[str, str] = {}
        for row in routes_df[['route_id', 'route_type', 'route_long_name']].dropna().itertuples(index=False):
            rid = str(row.route_id)
            name = str(row.route_long_name).strip()
            if not name:
                continue
            prefix = name.split()[0].lower()
            try:
                rtype = int(row.route_type)
            except (TypeError, ValueError):
                continue
            if rtype in (0, 1, 2):
                rail_prefix[rid] = prefix
            elif rtype == 3:
                bus_prefix[rid] = prefix

        if not rail_prefix:
            return

        dangling_by_node: dict[int, list[tuple[str, tuple]]] = {}
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            for end in edge:
                for r in self.graph.edges[edge]['routes']:
                    if (r in rail_prefix or r in bus_prefix) and self._is_dangling_end(r, end):
                        dangling_by_node.setdefault(end[0], []).append((r, end))

        for node_id, items in dangling_by_node.items():
            rails = [(r, end) for r, end in items if r in rail_prefix]
            buses = [(r, end) for r, end in items if r in bus_prefix]
            for r_rail, end_rail in rails:
                pref = rail_prefix[r_rail]
                for r_bus, end_bus in buses:
                    if bus_prefix[r_bus] == pref and end_rail[1] != end_bus[1]:
                        if self._is_dangling_end(r_rail, end_rail) and self._is_dangling_end(r_bus, end_bus):
                            self._add_interline(end_rail, r_rail, end_bus, r_bus, count=100)

    def _linkBlocks(self, paths):
        if self.schedule.trips is None or self.schedule.trips.empty:
            return
        has_block = 'block_id' in self.schedule.trips.columns
        if not has_block:
            return
        start_times = get_trip_start_times(self.schedule)
        blocks = {}
        for trip in self.schedule.trips.itertuples(index=False):
            if pd.isna(trip.block_id) or str(trip.block_id).strip() == '':
                continue
            shape_id = None if pd.isna(trip.shape_id) else str(trip.shape_id)
            if not shape_id or shape_id not in paths:
                continue
            bid = str(trip.block_id)
            blocks.setdefault(bid, []).append(trip)
        for bid, trips in blocks.items():
            trips = sorted(trips, key=lambda t: start_times.get(str(t.trip_id), 0.0))
            for t1, t2 in zip(trips[:-1], trips[1:]):
                p1 = paths[str(t1.shape_id)]
                p2 = paths[str(t2.shape_id)]
                if not p1 or not p2:
                    continue
                u, v, i = p1[-1]
                x, y, j = p2[0]
                r1 = str(t1.route_id)
                r2 = str(t2.route_id)
                if (r1 == r2 and v == x and
                   (u, v, i) != (x, y, j) and u != y):
                    A = edgeKey(u, v, i)
                    B = edgeKey(x, y, j)
                    junc = self.graph.edges[(v, A), (x, B)]
                    jtrips = junc['routes'].setdefault(r1, [])
                    tid1, tid2 = str(t1.trip_id), str(t2.trip_id)
                    direction = 1 if A < B else -1
                    jtrips.append((tid1, direction))
                    jtrips.append((tid2, direction))
                    junc.setdefault('block_pairs', {}).setdefault(r1, set()).add((tid1, tid2))

    def _linkHeadToTailEnds(self, max_gap=80.0):
        """Close same-route loops where one arriving and one departing dangling end meet or sit across a short gap."""
        by_route_node = {}
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            for end in edge:
                ek = end[1]
                for r, trips in self.graph.edges[edge]['routes'].items():
                    if not trips or not self._is_dangling_end(r, end):
                        continue
                    arr_tids = [tid for tid, d in trips if (d == -1 if end[0] == ek[0] else d == 1)]
                    dep_tids = [tid for tid, d in trips if (d == 1 if end[0] == ek[0] else d == -1)]
                    if arr_tids and not dep_tids:
                        by_route_node.setdefault((r, end[0]), ([], []))[0].append((end, arr_tids))
                    elif dep_tids and not arr_tids:
                        by_route_node.setdefault((r, end[0]), ([], []))[1].append((end, dep_tids))

        for (r, _), (arr_ends, dep_ends) in by_route_node.items():
            if len(arr_ends) != 1 or len(dep_ends) != 1:
                continue
            (end_arr, arr_tids), (end_dep, dep_tids) = arr_ends[0], dep_ends[0]
            if end_arr == end_dep or (end_arr, end_dep) not in self.graph.edges:
                continue
            junc = self.graph.edges[end_arr, end_dep]
            if not junc.get('junction'):
                continue
            direction = 1 if end_arr[1] < end_dep[1] else -1
            jtrips = junc['routes'].setdefault(r, [])
            bp = junc.setdefault('block_pairs', {}).setdefault(r, set())
            n = max(len(arr_tids), len(dep_tids))
            for idx in range(n):
                t1 = arr_tids[idx % len(arr_tids)]
                t2 = dep_tids[idx % len(dep_tids)]
                jtrips.append((t1, direction))
                jtrips.append((t2, direction))
                bp.add((t1, t2))

        if max_gap <= 0:
            return

        # Bridge remaining same-route arriving/departing dangling ends separated by a
        # short unused topology path (e.g. adjacent arrival/departure bays at a terminal).
        rem_arr: dict[str, list[tuple[tuple, list[str]]]] = {}
        rem_dep: dict[str, list[tuple[tuple, list[str]]]] = {}
        for (r, _), (arr_ends, dep_ends) in by_route_node.items():
            for end_a, arr_tids in arr_ends:
                if self._is_dangling_end(r, end_a):
                    rem_arr.setdefault(r, []).append((end_a, arr_tids))
            for end_d, dep_tids in dep_ends:
                if self._is_dangling_end(r, end_d):
                    rem_dep.setdefault(r, []).append((end_d, dep_tids))

        cand_routes = sorted(set(rem_arr) & set(rem_dep))
        if not cand_routes:
            return

        topo_g = nx.MultiGraph()
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            A, B = fullEdge(edge[0])
            u, ek = A
            v, _ = B
            topo_g.add_edge(u, v, key=ek[2], ek=ek, length=self.graph.edges[A, B]['geom'].length)

        for r in cand_routes:
            candidates = []
            for end_arr, arr_tids in rem_arr[r]:
                ua = end_arr[0]
                if ua not in topo_g:
                    continue
                for end_dep, dep_tids in rem_dep[r]:
                    ud = end_dep[0]
                    if ua == ud or ud not in topo_g:
                        continue
                    try:
                        sp = nx.shortest_path(topo_g, ua, ud, weight='length')
                        sp_len = nx.shortest_path_length(topo_g, ua, ud, weight='length')
                    except nx.NetworkXNoPath:
                        continue
                    if sp_len > max_gap:
                        continue
                    sp_eks = []
                    for a, b in zip(sp[:-1], sp[1:]):
                        best_k = min(topo_g[a][b], key=lambda k: topo_g[a][b][k]['length'])
                        sp_eks.append(topo_g[a][b][best_k]['ek'])
                    if end_arr[1] == sp_eks[0] or end_dep[1] == sp_eks[-1]:
                        continue
                    if any(
                        r in self.graph.edges[fullEdge((a, ek))]['routes']
                        for a, ek in zip(sp[:-1], sp_eks)
                    ):
                        continue
                    candidates.append((sp_len, end_arr, arr_tids, end_dep, dep_tids, sp, sp_eks))

            candidates.sort(key=lambda item: item[0])
            used = set()
            for _, end_arr, arr_tids, end_dep, dep_tids, sp, sp_eks in candidates:
                if end_arr in used or end_dep in used:
                    continue
                if not (self._is_dangling_end(r, end_arr) and self._is_dangling_end(r, end_dep)):
                    continue
                if any(
                    r in self.graph.edges[fullEdge((a, ek))]['routes']
                    for a, ek in zip(sp[:-1], sp_eks)
                ):
                    continue

                n = max(len(arr_tids), len(dep_tids))
                prev_node = end_arr
                for (a, b), ek in zip(zip(sp[:-1], sp[1:]), sp_eks):
                    fe = fullEdge((a, ek))
                    direction = 1 if a == ek[0] else -1
                    etrips = self.graph.edges[fe]['routes'].setdefault(r, [])
                    for idx in range(n):
                        etrips.append((arr_tids[idx % len(arr_tids)], direction))
                    cur_in = (a, ek)
                    if (prev_node, cur_in) in self.graph.edges:
                        jdir = 1 if prev_node[1] < ek else -1
                        jtrips = self.graph.edges[prev_node, cur_in]['routes'].setdefault(r, [])
                        for idx in range(n):
                            jtrips.append((arr_tids[idx % len(arr_tids)], jdir))
                    prev_node = (b, ek)

                if (prev_node, end_dep) in self.graph.edges:
                    junc = self.graph.edges[prev_node, end_dep]
                    if junc.get('junction'):
                        jdir = 1 if prev_node[1] < end_dep[1] else -1
                        jtrips = junc['routes'].setdefault(r, [])
                        bp = junc.setdefault('block_pairs', {}).setdefault(r, set())
                        for idx in range(n):
                            t1 = arr_tids[idx % len(arr_tids)]
                            t2 = dep_tids[idx % len(dep_tids)]
                            jtrips.append((t1, jdir))
                            jtrips.append((t2, jdir))
                            bp.add((t1, t2))

                used.add(end_arr)
                used.add(end_dep)



    def _computeOrder(self):
        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                routes = self.graph.edges[edge]['routes']
                for route1, route2 in combinations(routes, 2):
                    if not (route1, route2) in self.graph.edges[edge]['sides']:
                        self._compareRoutes(edge, route1, route2)

    def _compareRoutes(self, startEdge, route1, route2):
        total = 0
        visited = {}
        startEdge = fullEdge(startEdge[0])
        queue = [(startEdge, 1)]
        while queue:
            (A, B), direction = queue.pop()
            if (A, B) in visited:
                continue
            visited[A, B] = direction
            total -= direction * self._getSideVotes(A, route1, route2)
            total += direction * self._getSideVotes(B, route1, route2)

            a, (u, v, i) = A
            for nextNode in self.graph.nodes[A]['order']:
                nextEdge = fullEdge(nextNode)
                if (route1 in self.graph.edges[nextEdge]['routes'] and
                        route2 in self.graph.edges[nextEdge]['routes']):
                    if firstNode(nextNode):
                        queue.insert(0, (nextEdge, -direction))
                    else:
                        queue.insert(0, (nextEdge, direction))

            b, (u, v, i) = B
            for nextNode in self.graph.nodes[B]['order']:
                nextEdge = fullEdge(nextNode)
                if (route1 in self.graph.edges[nextEdge]['routes'] and
                        route2 in self.graph.edges[nextEdge]['routes']):
                    if firstNode(nextNode):
                        queue.insert(0, (nextEdge, direction))
                    else:
                        queue.insert(0, (nextEdge, -direction))

        if total >= 0:  # break ties in favour of right
            side = 1
        else:
            side = -1
        for edge, direction in visited.items():
            self.graph.edges[edge]['sides'][route1, route2] = side * direction
            self.graph.edges[edge]['sides'][route2, route1] = -side * direction

    def _getSideVotes(self, node, route1, route2):
        """Determine orientation of route 1 to 2 at junction.

        positive if 1 right of 2 looking out from an end node
        negative if 1 left of 2 looking out from an end node
        negative if 1 right of 2 looking out from a start node
        positive if 1 left of 2 looking out from a start node
        """
        n, (u, v, i) = node
        tot = 0
        found1 = []
        found2 = []
        for i, turn in enumerate(self.graph.nodes[node]['order']):
            routes = self.graph.edges[node, turn]['routes']
            if route1 in routes:
                found1.append(i)
            if route2 in routes:
                found2.append(i)

        for a in found1:
            for b in found2:
                if a < b:
                    tot += 1
                elif b < a:
                    tot -= 1

        return tot
