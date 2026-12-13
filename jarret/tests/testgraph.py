import json
import os
import tempfile
import unittest

import gtfs_kit as gk
import networkx as nx
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString

from ..graph import (
    TransitGraph,
    build_topology_projection,
    continuing_routes_at_node,
    interline_key,
    is_dangling_end,
    junction_route_pairs,
    remove_route_from_edge,
)
from ..transitmap import SimpleMap
from ..util import getDirection

rawCoords = {
    70: [-80.48768520355225, 43.436623180360456],
    71: [-80.4828143119812, 43.43501829815333],
    80: [-80.48313617706299, 43.43871102166051],
    81: [-80.45167922973633, 43.45578498947261],
    82: [-80.45167922973633, 43.450426525819836],
    83: [-80.4627513885498, 43.454258498771445],
    84: [-80.4887580871582, 43.44101691191008],
    85: [-80.48536777496338, 43.4357506283238],
    88: [-80.44163703918457, 43.46793323547617],
    89: [-80.43580055236816, 43.45796562363117],
    90: [-80.47626972198485, 43.44394588902309],
    91: [-80.45687198638915, 43.452638507312024],
    92: [-80.44343948364258, 43.46220205946993],
    93: [-80.45643210411072, 43.449265982046676],
    94: [-80.4572582244873, 43.45746719989944],
    100: [-80.46712875366211, 43.45017728339725],
    101: [-80.44803142547607, 43.46740374743117],
    102: [-80.43631553649902, 43.464133277299865],
}

edgeNodes = [
    (70, 80), (70, 84), (70, 85),
    (71, 80), (71, 85),
    (80, 84), (80, 85), (80, 90),
    (81, 91), (81, 92),
    (82, 91), (82, 93),
    (83, 91), (83, 94),
    (88, 92),
    (89, 92),
    (90, 100),
    (91, 93), (91, 94), (91, 100),
    (92, 101), (92, 102),
    (93, 100),
]


class SideTestCase(unittest.TestCase):

    def test_SimpleMap_does_not_mutate_TransitGraph(self):
        TG = TransitGraph(self.G, self.paths, self.schedule)
        orig_nodes = set(TG.graph.nodes)
        orig_orders = {n: list(TG.graph.nodes[n]['order']) for n in TG.graph.nodes}
        orig_routes = {
            e: {r: list(v) for r, v in TG.graph.edges[e]['routes'].items()}
            for e in TG.graph.edges
        }

        scene1 = SimpleMap(TG).build_scene()
        scene2 = SimpleMap(TG).build_scene()

        self.assertEqual(set(TG.graph.nodes), orig_nodes)
        for n, order in orig_orders.items():
            self.assertEqual(TG.graph.nodes[n]['order'], order)
            self.assertNotIn('trim', TG.graph.nodes[n])
        for e, routes in orig_routes.items():
            self.assertEqual(TG.graph.edges[e]['routes'], routes)
            self.assertNotIn('sequence', TG.graph.edges[e])
            self.assertNotIn('offsets', TG.graph.edges[e])
        self.assertEqual(len(scene1.strokes), len(scene2.strokes))
        self.assertEqual(len(scene1.junctions), len(scene2.junctions))

    def test_half_edge_graph_primitives(self):
        e1 = (0, 1, 0)
        e2 = (1, 2, 0)
        n0, n1a = (0, e1), (1, e1)
        n1b, n2 = (1, e2), (2, e2)
        g = nx.Graph()
        g.add_node(n0, order=[])
        g.add_node(n1a, order=[n1b])
        g.add_node(n1b, order=[n1a])
        g.add_node(n2, order=[])
        g.add_edge(n0, n1a, junction=False, routes={'7': [('t1', 1)], '8': [('t2', 1)]},
                   geom=LineString([(0.0, 0.0), (100.0, 0.0)]))
        g.add_edge(n1b, n2, junction=False, routes={'7': [('t1', 1)], '12': [('t3', 1)]},
                   geom=LineString([(100.0, 0.0), (200.0, 0.0)]))
        il_k = interline_key(n1a, '8', n1b, '12')
        self.assertEqual(il_k, interline_key(n1b, '12', n1a, '8'))
        g.add_edge(n1a, n1b, junction=True, routes={'7': [('t1', 1)]}, interlines={il_k: 1})

        pairs = list(junction_route_pairs(g.edges[n1a, n1b], n1a, n1b))
        self.assertIn(('7', '7', False), pairs)
        self.assertIn(('8', '12', True), pairs)
        self.assertEqual(continuing_routes_at_node(g, n1a, ['7', '8']), {'7', '8'})
        self.assertTrue(is_dangling_end(g, '7', n0))
        self.assertFalse(is_dangling_end(g, '8', n1a))

        topo_g, pos = build_topology_projection(g)
        self.assertEqual(set(topo_g.nodes), {0, 1, 2})
        self.assertEqual(pos[1], (100.0, 0.0))

        remove_route_from_edge(g, '7', (n0, n1a))
        self.assertNotIn('7', g.edges[n0, n1a]['routes'])
        self.assertNotIn('7', g.edges[n1a, n1b]['routes'])

    def test_Render(self):
        TG = TransitGraph(self.G, self.paths, self.schedule)
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                M = SimpleMap(TG)
                out_path = os.path.join(tmpdir, 'test2.geojson')
                M.renderAsJson(out_path)
            finally:
                os.chdir(orig_cwd)
            with open(out_path, encoding='utf-8') as fp:
                rendered = json.load(fp)
        self.assertEqual(rendered['type'], 'FeatureCollection')
        self.assertGreater(len(rendered['features']), 0)
        for feat in rendered['features']:
            self.assertEqual(feat['geometry']['type'], 'LineString')
            self.assertGreaterEqual(len(feat['geometry']['coordinates']), 2)

    def test_getDirection(self):
        utm17 = pyproj.Proj(proj='utm', zone=17, ellps='WGS84')
        coords = [
            [-80.39754230401647, 43.38375068307302],
            [-80.39810758481725, 43.384572962650516],
            [-80.39811104771799, 43.38457870240967],
            [-80.39811370377276, 43.38458466655962],
            [-80.39811552619042, 43.384590794941516],
            [-80.39811649658843, 43.38459702573992],
            [-80.39811660517837, 43.38460329610637],
            [-80.39811585086464, 43.38460954279318],
            [-80.39802435560486, 43.38508973765457],
            [-80.39802298762613, 43.38509515308006],
            [-80.39802097076965, 43.385100459539885],
            [-80.39801832072203, 43.385105615761304],
            [-80.39801505809473, 43.38511058164007],
            [-80.39771385589908, 43.38552147743032],
            [-80.3977372041496, 43.38582115009315],
        ]
        line = LineString([utm17(*c) for c in coords])
        __, dA = getDirection(line, True)
        __, dB = getDirection(line, False)
        A = np.array(line.coords[0])
        B = np.array(line.coords[-1])
        features = []
        features.append({
            "type": "Feature",
            "properties": {
                'stroke-width': 3,
                'stroke': '#00ff00',
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [list(utm17(*c, inverse=True)) for c in line.parallel_offset(10).coords[:]],
            },
        })
        features.append({
            "type": "Feature",
            "properties": {
                'stroke-width': 3,
                'stroke': '#ff0000',
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [list(utm17(*c, inverse=True)) for c in [list(A), list(A + dA * 100)]],
            },
        })
        features.append({
            "type": "Feature",
            "properties": {
                'stroke-width': 3,
                'stroke': '#ff0000',
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [list(utm17(*c, inverse=True)) for c in [list(B), list(B + dB * 100)]],
            },
        })
        data = {"type": "FeatureCollection", "features": features}
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, 'test3.geojson')
            with open(out_path, 'w', encoding='utf-8') as fp:
                json.dump(data, fp)
            with open(out_path, encoding='utf-8') as fp:
                loaded = json.load(fp)
        self.assertEqual(len(loaded['features']), 3)

    def setUp(self):
        utm17 = pyproj.Proj(proj='utm', zone=17, ellps='WGS84')

        lc = {k: utm17(*v) for k, v in rawCoords.items()}
        G = nx.MultiDiGraph()
        for e1, e2 in edgeNodes:
            G.add_edge(e1, e2, geom=LineString([lc[e1], lc[e2]]))
            G.add_edge(e2, e1, geom=LineString([lc[e2], lc[e1]]))
        self.G = G

        self.paths = {
            'shape1': [(85, 80, 0), (80, 90, 0), (90, 100, 0), (100, 91, 0),
                       (91, 81, 0), (81, 92, 0), (92, 89, 0)],
            'shape2': [(84, 80, 0), (80, 90, 0), (90, 100, 0), (100, 91, 0),
                       (91, 81, 0), (81, 92, 0), (92, 101, 0)],
            'shape3': [(84, 80, 0), (80, 90, 0), (90, 100, 0), (100, 91, 0),
                       (91, 81, 0), (81, 92, 0), (92, 89, 0)],
            'shape4': [(85, 80, 0), (80, 90, 0), (90, 100, 0), (100, 91, 0),
                       (91, 81, 0), (81, 92, 0), (92, 101, 0)],
            'shape5': [(102, 92, 0), (92, 81, 0), (81, 91, 0), (91, 100, 0),
                       (100, 90, 0), (90, 80, 0), (80, 85, 0), (85, 70, 0),
                       (70, 80, 0)],
            'shape6': [(94, 91, 0), (91, 100, 0), (100, 90, 0), (90, 80, 0),
                       (80, 71, 0), (71, 85, 0), (85, 80, 0)],
            'shape7': [(89, 92, 0), (92, 81, 0), (81, 91, 0), (91, 93, 0),
                       (93, 82, 0), (82, 91, 0), (91, 83, 0), (83, 94, 0),
                       (94, 91, 0), (91, 100, 0)],
        }
        colours = {
            'shape1': 'ff0000',
            'shape2': '00ff00',
            'shape3': '0000ff',
            'shape4': 'ff00ff',
            'shape5': '669900',
            'shape6': '996600',
            'shape7': '990066',
        }

        agency = pd.DataFrame([{
            'agency_id': 'mikes_bus',
            'agency_name': "Mike's bus",
            'agency_url': 'http://google.com',
            'agency_timezone': 'America/Toronto',
        }])
        stops = pd.DataFrame([
            {'stop_id': 'stop1', 'stop_name': 'Dummy stop 1', 'stop_lat': 43.45, 'stop_lon': -80.46},
            {'stop_id': 'stop2', 'stop_name': 'Dummy stop 2', 'stop_lat': 43.45, 'stop_lon': -80.47},
        ])
        routes = pd.DataFrame([
            {
                'route_id': p,
                'agency_id': 'mikes_bus',
                'route_short_name': p,
                'route_long_name': f'Route {p}',
                'route_type': 3,
                'route_color': colours[p],
            }
            for p in self.paths
        ])
        trips = pd.DataFrame([
            {
                'route_id': p,
                'service_id': 'svc1',
                'trip_id': f'trip_{p}',
                'trip_headsign': 'To Downtown',
                'shape_id': p,
                'block_id': None,
            }
            for p in self.paths
        ])
        stop_times = pd.DataFrame([
            item
            for p in self.paths
            for item in (
                {
                    'trip_id': f'trip_{p}',
                    'arrival_time': '09:00:00',
                    'departure_time': '09:00:00',
                    'stop_id': 'stop1',
                    'stop_sequence': 1,
                },
                {
                    'trip_id': f'trip_{p}',
                    'arrival_time': '09:15:00',
                    'departure_time': '09:15:00',
                    'stop_id': 'stop2',
                    'stop_sequence': 2,
                },
            )
        ])
        shapes = pd.DataFrame([
            {
                'shape_id': p,
                'shape_pt_lat': rawCoords[node_id][1],
                'shape_pt_lon': rawCoords[node_id][0],
                'shape_pt_sequence': seq,
            }
            for p, path in self.paths.items()
            for seq, node_id in enumerate([path[0][0]] + [e[1] for e in path], start=1)
        ])

        self.schedule = gk.Feed(
            dist_units='m',
            agency=agency,
            stops=stops,
            routes=routes,
            trips=trips,
            stop_times=stop_times,
            shapes=shapes,
        )


if __name__ == '__main__':
    unittest.main()
