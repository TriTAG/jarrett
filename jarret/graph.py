import copy
import logging
import math
import time
from collections.abc import Collection
from itertools import combinations, cycle

import networkx as nx
import numpy as np
import pandas as pd

from .gtfs import OFF_DAY_TRIP_COL, get_trip_start_times, resolve_route_ids
from .log import format_duration
from .util import edgeKey, firstNode, fullEdge, getDirection

logger = logging.getLogger(__name__)


def _off_day_trip_ids(trips_df: pd.DataFrame) -> frozenset[str]:
    """Return trip_ids loaded from a day other than ``service_date``.

    Read directly from the DataFrame rather than ``itertuples()`` because Python
    namedtuples rename field names starting with an underscore.
    """
    if OFF_DAY_TRIP_COL not in trips_df.columns:
        return frozenset()
    mask = trips_df[OFF_DAY_TRIP_COL].fillna(False).astype(bool)
    return frozenset(trips_df.loc[mask, "trip_id"].astype(str))


def interline_key(nodeA, rA, nodeB, rB):
    """Canonical undirected key for an Interline connection between *(nodeA, rA)* and *(nodeB, rB)*."""
    if nodeA <= nodeB:
        return ((nodeA, rA), (nodeB, rB))
    return ((nodeB, rB), (nodeA, rA))


def junction_route_pairs(junc_edge, nodeA, nodeB):
    """Yield ``(route_on_A, route_on_B, is_interline)`` for a junction edge."""
    for r in junc_edge.get("routes", ()):
        yield r, r, False
    for (n1, r1), (n2, r2) in junc_edge.get("interlines", {}):
        if n1 == nodeA and n2 == nodeB:
            yield r1, r2, True
        elif n1 == nodeB and n2 == nodeA:
            yield r2, r1, True


def continuing_routes_at_node(graph, node, routes):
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


def is_dangling_end(graph, route, end):
    """Return True if *route* runs on *fullEdge(end)* and has no junction connection at *end*."""
    fe = fullEdge(end)
    if route not in graph.edges[fe]["routes"]:
        return False
    return route not in continuing_routes_at_node(graph, end, (route,))


def remove_route_from_edge(graph, route, fe):
    """Remove *route* from corridor half-edge pair *fe* and all junctions incident to its endpoints."""
    A, B = fe
    graph.edges[A, B]["routes"].pop(route, None)
    for end in (A, B):
        for nbr in graph.nodes[end].get("order", ()):
            if (end, nbr) in graph.edges:
                graph.edges[end, nbr]["routes"].pop(route, None)
                graph.edges[end, nbr].get("passes", {}).pop(route, None)


def add_junction_pass(junc, route, trip_id, endA, visitA, endB, visitB):
    """Record that *trip_id* crosses *junc* from its *visitA*-th edge visit to its *visitB*-th.

    A trip may run along the same edge several times (e.g. in and out of a loop), so its id
    alone does not tell which way in belongs to which way out; the visit numbers do.
    """
    trip_passes = junc.setdefault("passes", {}).setdefault(route, {}).setdefault(trip_id, set())
    trip_passes.add(frozenset(((endA, visitA), (endB, visitB))))


def build_topology_projection(graph):
    """Project non-junction corridor edges into an undirected MultiGraph and endpoint coordinates."""
    topo_g = nx.MultiGraph()
    pos = {}
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        A, B = fullEdge(edge[0])
        u, ek = A
        v, _ = B
        geom = graph.edges[A, B]["geom"]
        pos[u] = geom.coords[0]
        pos[v] = geom.coords[-1]
        topo_g.add_edge(u, v, key=ek[2], ek=ek, fe=(A, B), length=float(geom.length))
    return topo_g, pos


class TransitGraph():
    """Representation of transit routes to help facilitate mapping."""

    def __init__(
        self,
        graph,
        paths,
        schedule,
        manual_interlines=(),
        allowed_routes: Collection[str] | None = None,
    ):
        """Construct graph from topology, matched routes, and schedule."""
        self.graph = nx.Graph()
        self.schedule = schedule
        self.manual_interlines = tuple(manual_interlines)
        self.allowed_routes = (
            None
            if allowed_routes is None
            else frozenset(str(r) for r in allowed_routes)
        )
        self._edge_trip_counts: dict[tuple[tuple, str], int] = {}
        t0 = time.perf_counter()
        self._buildGraph(graph)
        logger.debug(
            "Built half-edge graph (%d edges) (%s)",
            self.graph.number_of_edges(),
            format_duration(time.perf_counter() - t0),
        )
        t1 = time.perf_counter()
        self._mapTripsToGraph(paths)
        logger.debug(
            "Mapped %d shapes to graph (%s)",
            len(paths),
            format_duration(time.perf_counter() - t1),
        )

    def clone_graph(self):
        """Return an independent deep copy of the internal half-edge graph."""
        return copy.deepcopy(self.graph)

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
                                            junction=False, routes={})
                        if graph.nodes[a].get("level_split"):
                            self.graph.nodes[A]["level_split"] = True
                        if graph.nodes[b].get("level_split"):
                            self.graph.nodes[B]["level_split"] = True
                    connections.append((a, b, i))
                    __, d = getDirection(geom, firstNode((u, (a, b, i))))
                    #print A, B, d
                    directions.append(math.atan2(d[1], d[0]))
                    self.graph.nodes[(u, (a, b, i))]['order'] = []
                    if graph.nodes[u].get("level_split"):
                        self.graph.nodes[(u, (a, b, i))]["level_split"] = True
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
        rep_tid: dict[tuple[str, str], str] = {}
        pattern_counts: dict[tuple[str, str], int] = {}
        for trip in self.schedule.trips.itertuples(index=False):
            shape_id = None if pd.isna(trip.shape_id) else str(trip.shape_id)
            if not shape_id or shape_id not in paths:
                continue
            route = str(trip.route_id)
            if self.allowed_routes is not None and route not in self.allowed_routes:
                continue
            pattern_key = (route, shape_id)
            if pattern_key not in rep_tid:
                rep_tid[pattern_key] = str(trip.trip_id)
                pattern_counts[pattern_key] = 1
            else:
                pattern_counts[pattern_key] += 1

        self._edge_trip_counts = {}
        for (route, shape_id), trip_id in rep_tid.items():
            count = pattern_counts[(route, shape_id)]
            lastNode = None
            visit = 0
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
                    count_key = (fullEdge(A), route)
                    self._edge_trip_counts[count_key] = (
                        self._edge_trip_counts.get(count_key, 0) + count
                    )
                    if lastNode:
                        visit += 1
                        c, C = lastNode
                        add_junction_pass(
                            self.graph.edges[(c, C), (u, (a, b, i))],
                            route,
                            trip_id,
                            (c, C),
                            visit - 1,
                            (u, (a, b, i)),
                            visit,
                        )
                        if route not in self.graph.edges[(c, C), (u, (a, b, i))]['routes']:
                            self.graph.edges[(c, C), (u, (a, b, i))]['routes'][route] = []
                        trips = self.graph.edges[(c, C), (u, (a, b, i))]['routes'][route]
                        if C < (a, b, i):
                            trips.append((trip_id, 1))
                        else:
                            trips.append((trip_id, -1))
                lastNode = (v, (a, b, i))

        start_times = (
            get_trip_start_times(self.schedule)
            if 'block_id' in self.schedule.trips.columns
            else None
        )
        self._linkBlocks(paths, rep_tid=rep_tid, start_times=start_times)
        self._linkHeadToTailEnds()
        self._linkInterlines(paths, start_times=start_times)
        self._linkManualInterlines(self.manual_interlines)

    @staticmethod
    def _interline_key(nodeA, rA, nodeB, rB):
        """Canonical undirected key for an interline connection between *(nodeA, rA)* and *(nodeB, rB)*."""
        return interline_key(nodeA, rA, nodeB, rB)

    def _add_interline(self, nodeA, rA, nodeB, rB, count=1):
        """Record an interline link between *(nodeA, rA)* and *(nodeB, rB)* on junction *(nodeA, nodeB)*."""
        if nodeA == nodeB or (nodeA, nodeB) not in self.graph.edges:
            return
        junc = self.graph.edges[nodeA, nodeB]
        if not junc.get('junction'):
            return
        interlines = junc.setdefault('interlines', {})
        key = interline_key(nodeA, rA, nodeB, rB)
        interlines[key] = interlines.get(key, 0) + count

    def _is_dangling_end(self, route, end):
        """Return True if *route* runs on *fullEdge(end)* and has no junction connection at *end*."""
        return is_dangling_end(self.graph, route, end)

    def _remove_route_from_edge(self, route, ek):
        """Remove *route* from topology edge *ek* and all junctions incident to its endpoints."""
        remove_route_from_edge(self.graph, route, ((ek[0], ek), (ek[1], ek)))

    def _linkInterlines(self, paths, max_dist=120.0, max_gap=80.0, *, start_times=None):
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
        topo_g, pos = build_topology_projection(self.graph)

        # Collect cross-route block transitions and their handoff locations.
        if start_times is None:
            start_times = get_trip_start_times(self.schedule)
        off_day_ids = _off_day_trip_ids(self.schedule.trips)
        blocks = {}
        for trip in self.schedule.trips.itertuples(index=False):
            if str(trip.trip_id) in off_day_ids:
                continue
            if pd.isna(trip.block_id) or str(trip.block_id).strip() == '':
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
                if self.allowed_routes is not None and (
                    r1 not in self.allowed_routes or r2 not in self.allowed_routes
                ):
                    continue
                s1 = None if pd.isna(t1.shape_id) else str(t1.shape_id)
                s2 = None if pd.isna(t2.shape_id) else str(t2.shape_id)
                if not s1 or not s2 or s1 not in paths or s2 not in paths:
                    continue
                p1, p2 = paths[s1], paths[s2]
                if not p1 or not p2:
                    continue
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
        dijk_cache: dict[int, tuple[dict[int, float], dict[int, list[int]]]] = {}
        for i in range(len(dangling)):
            r1, end1 = dangling[i]
            u1, ek1 = end1
            if u1 not in pos:
                continue
            fe1 = fullEdge(end1)
            n1 = self._edge_trip_counts.get((fe1, r1), len(self.graph.edges[fe1]['routes'][r1]))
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
                fe2 = fullEdge(end2)
                n2 = self._edge_trip_counts.get((fe2, r2), len(self.graph.edges[fe2]['routes'][r2]))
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

                if u1 not in dijk_cache:
                    dijk_cache[u1] = nx.single_source_dijkstra(
                        topo_g, u1, cutoff=max_dist, weight='length'
                    )
                dists, sp_paths = dijk_cache[u1]
                if u2 not in dists:
                    continue
                sp_len = dists[u2]
                sp = sp_paths[u2]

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

    def _linkManualInterlines(self, manual_interlines):
        """Link configured route pairs whose dangling ends meet at the same node."""
        if not manual_interlines:
            return

        resolved_pairs: set[tuple[str, str]] = set()
        for ref_a, ref_b in manual_interlines:
            ids_a = resolve_route_ids(self.schedule, [ref_a])
            ids_b = resolve_route_ids(self.schedule, [ref_b])
            if not ids_a or not ids_b:
                missing = [ref for ref, ids in ((ref_a, ids_a), (ref_b, ids_b)) if not ids]
                logger.warning(
                    "Manual interline (%r, %r) did not match route(s) %s in schedule",
                    ref_a,
                    ref_b,
                    missing,
                )
                continue
            for ra in ids_a:
                for rb in ids_b:
                    if self.allowed_routes is not None and (
                        ra not in self.allowed_routes or rb not in self.allowed_routes
                    ):
                        logger.debug(
                            "Skipping manual interline (%s, %s) due to band route filter",
                            ra,
                            rb,
                        )
                        continue
                    if ra != rb:
                        pair = (ra, rb) if ra < rb else (rb, ra)
                        resolved_pairs.add(pair)

        if not resolved_pairs:
            return

        target_routes = {r for pair in resolved_pairs for r in pair}
        dangling_by_node: dict[int, list[tuple[str, tuple]]] = {}
        for edge in self.graph.edges:
            if self.graph.edges[edge]['junction']:
                continue
            for end in edge:
                for r in self.graph.edges[edge]['routes']:
                    if r in target_routes and self._is_dangling_end(r, end):
                        dangling_by_node.setdefault(end[0], []).append((r, end))

        for _, items in dangling_by_node.items():
            for ra, rb in sorted(resolved_pairs):
                ends_a = [end for r, end in items if r == ra]
                ends_b = [end for r, end in items if r == rb]
                for end_a in ends_a:
                    for end_b in ends_b:
                        if end_a[1] != end_b[1]:
                            if self._is_dangling_end(ra, end_a) and self._is_dangling_end(rb, end_b):
                                self._add_interline(end_a, ra, end_b, rb, count=100)

    def _linkBlocks(self, paths, *, rep_tid=None, start_times=None):
        if self.schedule.trips is None or self.schedule.trips.empty:
            return
        has_block = 'block_id' in self.schedule.trips.columns
        if not has_block:
            return
        if start_times is None:
            start_times = get_trip_start_times(self.schedule)
        off_day_ids = _off_day_trip_ids(self.schedule.trips)
        blocks = {}
        for trip in self.schedule.trips.itertuples(index=False):
            if str(trip.trip_id) in off_day_ids:
                continue
            if pd.isna(trip.block_id) or str(trip.block_id).strip() == '':
                continue
            bid = str(trip.block_id)
            blocks.setdefault(bid, []).append(trip)
        seen_links: set[tuple[str, str, str]] = set()
        for bid, trips in blocks.items():
            trips = sorted(trips, key=lambda t: start_times.get(str(t.trip_id), 0.0))
            for t1, t2 in zip(trips[:-1], trips[1:]):
                r1 = str(t1.route_id)
                r2 = str(t2.route_id)
                if self.allowed_routes is not None and (
                    r1 not in self.allowed_routes or r2 not in self.allowed_routes
                ):
                    continue
                s1 = None if pd.isna(t1.shape_id) else str(t1.shape_id)
                s2 = None if pd.isna(t2.shape_id) else str(t2.shape_id)
                if not s1 or not s2 or s1 not in paths or s2 not in paths:
                    continue
                p1 = paths[s1]
                p2 = paths[s2]
                if not p1 or not p2:
                    continue
                u, v, i = p1[-1]
                x, y, j = p2[0]
                if (r1 == r2 and v == x and
                   (u, v, i) != (x, y, j) and u != y):
                    if rep_tid is not None:
                        link_key = (r1, s1, s2)
                        if link_key in seen_links:
                            continue
                        seen_links.add(link_key)
                        tid1 = rep_tid.get((r1, s1), str(t1.trip_id))
                        tid2 = rep_tid.get((r1, s2), str(t2.trip_id))
                    else:
                        tid1, tid2 = str(t1.trip_id), str(t2.trip_id)
                    A = edgeKey(u, v, i)
                    B = edgeKey(x, y, j)
                    junc = self.graph.edges[(v, A), (x, B)]
                    jtrips = junc['routes'].setdefault(r1, [])
                    direction = 1 if A < B else -1
                    jtrips.append((tid1, direction))
                    jtrips.append((tid2, direction))
                    junc.setdefault('block_pairs', {}).setdefault(r1, set()).add((tid1, tid2))

    def _linkHeadToTailEnds(self, max_gap=80.0):
        """Close same-route loops where one arriving and one departing dangling end meet or sit across a short gap."""
        by_route_node = {}
        both_by_route_node = {}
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
                    elif arr_tids and dep_tids:
                        both_by_route_node.setdefault((r, end[0]), []).append((end, arr_tids, dep_tids))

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

        for (r, _), ends in both_by_route_node.items():
            if len(ends) != 2:
                continue
            (end1, arr1, _), (end2, _, dep2) = ends[0], ends[1]
            if end1 == end2 or (end1, end2) not in self.graph.edges:
                continue
            junc = self.graph.edges[end1, end2]
            if not junc.get('junction'):
                continue
            direction = 1 if end1[1] < end2[1] else -1
            jtrips = junc['routes'].setdefault(r, [])
            bp = junc.setdefault('block_pairs', {}).setdefault(r, set())
            n = max(len(arr1), len(dep2))
            for idx in range(n):
                t1 = arr1[idx % len(arr1)]
                t2 = dep2[idx % len(dep2)]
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

        topo_g, pos = build_topology_projection(self.graph)
        dijk_cache: dict[int, tuple[dict[int, float], dict[int, list[int]]]] = {}

        for r in cand_routes:
            candidates = []
            for end_arr, arr_tids in rem_arr[r]:
                ua = end_arr[0]
                if ua not in topo_g or ua not in pos:
                    continue
                for end_dep, dep_tids in rem_dep[r]:
                    ud = end_dep[0]
                    if ua == ud or ud not in topo_g or ud not in pos:
                        continue
                    if math.hypot(pos[ua][0] - pos[ud][0], pos[ua][1] - pos[ud][1]) > max_gap:
                        continue
                    if ua not in dijk_cache:
                        dijk_cache[ua] = nx.single_source_dijkstra(
                            topo_g, ua, cutoff=max_gap, weight='length'
                        )
                    dists, sp_paths = dijk_cache[ua]
                    if ud not in dists:
                        continue
                    sp_len = dists[ud]
                    sp = sp_paths[ud]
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


def align_along_route_station_terminals(graph, station_catalog, along_route_stations):
    """Align nearby bus terminals/interlines to the crossing hub of along-route stations.

    Running this before route ordering and offset calculation keeps the bus
    corridor width constant (preventing stair-step jogs) when a terminating bus
    route overshoots (e.g. route 30), stops short (e.g. route 9), or hands off
    an interline down the road (e.g. 19<->13 along Transit Plaza Road at UW).
    """
    if not along_route_stations or station_catalog is None or not station_catalog.stations:
        return

    along_names = {str(name).strip().lower() for name in along_route_stations if str(name).strip()}
    if not along_names:
        return

    target_stations = [
        st
        for st in station_catalog.stations
        if st.from_station_routes and st.name.lower() in along_names
    ]
    if not target_stations:
        return

    topo_g, raw_pos = build_topology_projection(graph)
    pos = {u: np.array(pt, dtype=float) for u, pt in raw_pos.items()}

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
        gtfs_connecting = station_catalog.connecting_routes_for(station, max_dist=250.0)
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
                inc_routes.update(graph.edges[edata["fe"]]["routes"].keys())
            if (inc_routes & sroutes) and (inc_routes & connecting_bus):
                hub_topo = u
                hub_dist = d
        if hub_topo is None:
            continue

        # 1. Align dangling terminals of connecting_bus routes to hub_topo.
        dangling = []
        for edge in list(graph.edges):
            if graph.edges[edge]["junction"]:
                continue
            fe = fullEdge(edge[0])
            rts = list(graph.edges[fe]["routes"].keys())
            for node in fe:
                u = node[0]
                if u == hub_topo or u not in pos:
                    continue
                if float(np.linalg.norm(pos[u] - pos[hub_topo])) > 250.0:
                    continue
                cont = continuing_routes_at_node(graph, node, rts)
                for r in set(rts) - cont:
                    if r in connecting_bus:
                        dangling.append((r, u, fe))

        for r, d_topo, fe_d in dangling:
            if r not in graph.edges[fe_d]["routes"]:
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
                if not all(r in graph.edges[fe]["routes"] for fe in edges_sp):
                    continue
                # Ensure r doesn't branch off at intermediate nodes.
                branched = False
                for idx_m in range(1, len(sp) - 1):
                    vm = sp[idx_m]
                    n_prev = _node_on(edges_sp[idx_m - 1], vm)
                    n_next = _node_on(edges_sp[idx_m], vm)
                    for n_cur, n_keep in ((n_prev, n_next), (n_next, n_prev)):
                        for nbr in graph.nodes[n_cur].get("order", ()):
                            if nbr != n_keep and (n_cur, nbr) in graph.edges:
                                if r in graph.edges[n_cur, nbr]["routes"]:
                                    branched = True
                if branched:
                    continue
                for fe in edges_sp:
                    remove_route_from_edge(graph, r, fe)
            else:
                # Short-stop: r does not yet run on any edge in edges_sp.
                if any(r in graph.edges[fe]["routes"] for fe in edges_sp):
                    continue
                synth = f"align_{r}_{hub_topo}"
                prev_node = _node_on(fe_d, d_topo)
                for idx_e, fe in enumerate(edges_sp):
                    u_a, u_b = sp[idx_e], sp[idx_e + 1]
                    n_in = _node_on(fe, u_a)
                    n_out = _node_on(fe, u_b)
                    direction = 1 if n_in == fe[0] else -1
                    graph.edges[fe]["routes"].setdefault(r, []).append((synth, direction))
                    if (prev_node, n_in) in graph.edges:
                        jdir = 1 if prev_node[1] < n_in[1] else -1
                        graph.edges[prev_node, n_in]["routes"].setdefault(r, []).append(
                            (synth, jdir)
                        )
                    prev_node = n_out

        # 2. Shift nearby interline handoffs (e.g. 19<->13) along the corridor to hub_topo.
        handoffs = []
        for edge in list(graph.edges):
            jdata = graph.edges[edge]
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
            if not all(r_near in graph.edges[fe]["routes"] for fe in edges_sp):
                continue
            if any(r_far in graph.edges[fe]["routes"] for fe in edges_sp):
                continue

            # Replace old interline at h_topo with continuous r_far junction.
            graph.edges[j_edge]["interlines"].pop(il_key, None)
            jdir = 1 if n_far[1] < n_near[1] else -1
            graph.edges[j_edge]["routes"].setdefault(r_far, []).append(
                (f"align_il_{r_far}_{r_near}", jdir)
            )

            # Move r_near -> r_far along edges_sp and their intermediate junctions.
            for idx_e, fe in enumerate(edges_sp):
                trips = graph.edges[fe]["routes"].pop(r_near, [])
                graph.edges[fe]["routes"].setdefault(r_far, []).extend(trips)
                if idx_e + 1 < len(edges_sp):
                    vm = sp[idx_e + 1]
                    na = _node_on(fe, vm)
                    nb = _node_on(edges_sp[idx_e + 1], vm)
                    if (na, nb) in graph.edges:
                        jtrips = graph.edges[na, nb]["routes"].pop(r_near, [])
                        graph.edges[na, nb]["routes"].setdefault(r_far, []).extend(jtrips)

            # At hub_topo, convert r_near's through-junction into an r_far<->r_near interline.
            hub_in = _node_on(edges_sp[-1], hub_topo)
            for nbr in graph.nodes[hub_in].get("order", ()):
                if (hub_in, nbr) not in graph.edges:
                    continue
                junc_h = graph.edges[hub_in, nbr]
                if r_near in junc_h["routes"]:
                    junc_h["routes"].pop(r_near, None)
                    il_new = interline_key(hub_in, r_far, nbr, r_near)
                    junc_h.setdefault("interlines", {})[il_new] = cnt
