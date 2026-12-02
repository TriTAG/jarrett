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
                self.graph.add_edge((u, A), (u, B), junction=True, routes={})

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
                    if r1 not in self.graph.edges[(v, A), (x, B)]['routes']:
                        self.graph.edges[(v, A), (x, B)]['routes'][r1] = []
                    jtrips = self.graph.edges[(v, A), (x, B)]['routes'][r1]
                    if A < B:
                        jtrips.append((str(t1.trip_id), 1))
                    else:
                        jtrips.append((str(t2.trip_id), -1))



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
