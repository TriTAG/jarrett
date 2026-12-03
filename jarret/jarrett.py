"""CLI entrypoint and pipeline for generating simplified frequent transit maps."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path

import network_topology as nt
import networkx as nx
import numpy as np
import pyproj
from shapely.geometry import LineString, Point

from .graph import TransitGraph
from .gtfs import DEFAULT_CACHE_DIR, DEFAULT_FEED_URLS, get_shape_points, load_feeds
from .transitmap import SimpleMap
from .util import getDirection

_UTM17_CRS = pyproj.CRS.from_proj4("+proj=utm +zone=17 +ellps=WGS84")
_WGS84_TO_UTM17 = pyproj.Transformer.from_crs("EPSG:4326", _UTM17_CRS, always_xy=True)
_UTM17_TO_WGS84 = pyproj.Transformer.from_crs(_UTM17_CRS, "EPSG:4326", always_xy=True)


def getScheduleAndShapes(
    feeds=DEFAULT_FEED_URLS,
    roadsPath="Roads.geojson.json",
    cacheDir=DEFAULT_CACHE_DIR,
    refresh=False,
):
    """Load GTFS feeds, project shapes to UTM17, and extract terminals and roundabouts."""
    print("Loading GTFS...")
    schedule = load_feeds(feeds, dist_units="m", cache_dir=cacheDir, refresh=refresh)

    linestrings = {}
    terminals = []

    raw_shapes = get_shape_points(schedule)
    print("Calculating {} shapes...".format(len(raw_shapes)))
    for shape_id, shape_pts in raw_shapes.items():
        if len(shape_pts) < 2:
            continue
        points = [list(_WGS84_TO_UTM17.transform(lng, lat)) for lat, lng in shape_pts]
        linestring = LineString(points)
        linestrings[shape_id] = linestring
        for i in (0, -1):
            terminals.append(linestring.coords[i])

    terminals = [Point(p) for p in set(terminals)]

    roundabouts = []
    if roadsPath and Path(roadsPath).exists():
        print("Processing roundabouts...")
        with open(roadsPath, encoding="utf-8") as fp:
            roads = json.load(fp)
        for road in roads["features"]:
            if road["properties"].get("CartoClass") == "Roundabout":
                lngs, lats = zip(*road["geometry"]["coordinates"])
                xs, ys = _WGS84_TO_UTM17.transform(lngs, lats)
                roundabouts.append(LineString(list(zip(xs, ys))))

    return schedule, linestrings, terminals, roundabouts


def pruneSpuriousReversals(paths, G, routeLines, maxDistToTurnaround=40.0, minTurnaroundLength=80.0):
    """Strip spurious ``u -> v -> u`` backtracking bounces from matched paths.

    Preserves legitimate out-and-back segments when the raw GTFS shape passes
    within *maxDistToTurnaround* metres of node ``v`` and the segment is at least
    *minTurnaroundLength* metres long.
    """
    cleaned = {}
    for shape_id, path in paths.items():
        seq = list(path)
        ls = routeLines.get(shape_id)
        changed = True
        while changed and len(seq) >= 2:
            changed = False
            for i in range(len(seq) - 1):
                u1, v1, _ = seq[i]
                u2, v2, _ = seq[i + 1]
                if u1 == v2 and v1 == u2:
                    elen = G[u1][v1][seq[i][2]]["geom"].length
                    vx, vy = G.nodes[v1]["x"], G.nodes[v1]["y"]
                    d_to_v = ls.distance(Point(vx, vy)) if ls is not None else float("inf")
                    if d_to_v >= maxDistToTurnaround or elen < minTurnaroundLength:
                        del seq[i : i + 2]
                        changed = True
                        break
        cleaned[shape_id] = seq
    return cleaned


def mergeColinearPassthroughs(G, paths, maxTurnDeg=30.0, maxSpanDeg=45.0):
    """Strip unused terminal stubs and merge gentle degree-2 pass-through nodes.

    Nodes where any matched path starts, ends, branches, or reverses are kept
    intact, as are street corners exceeding *maxTurnDeg* locally or *maxSpanDeg*
    end-to-end across the merged edge.
    """
    G = G.copy()
    term_edges = [
        (u, v, k)
        for u, v, k, d in G.edges(keys=True, data=True)
        if d.get("terminal")
    ]
    G.remove_edges_from(term_edges)
    G.remove_nodes_from(list(nx.isolates(G)))

    cleaned_paths = {sid: list(p) for sid, p in paths.items()}
    cos_turn = math.cos(math.radians(maxTurnDeg))
    cos_span = math.cos(math.radians(maxSpanDeg))

    changed = True
    while changed:
        changed = False
        pinned = set()
        used_nodes = set()
        for p in cleaned_paths.values():
            if not p:
                continue
            pinned.add(p[0][0])
            pinned.add(p[-1][1])
            for e in p:
                used_nodes.add(e[0])
                used_nodes.add(e[1])
            for (u1, v1, _), (u2, v2, _) in zip(p[:-1], p[1:]):
                if v1 != u2 or u1 == v2:
                    pinned.add(v1)

        for w in list(G.nodes()):
            if w in pinned or w not in used_nodes:
                continue
            nbrs = set(G.successors(w)) | set(G.predecessors(w))
            if len(nbrs) != 2 or w in nbrs:
                continue
            n1, n2 = tuple(nbrs)
            if (
                len(G[n1].get(w, {})) != 1
                or len(G[w].get(n2, {})) != 1
                or len(G[n2].get(w, {})) != 1
                or len(G[w].get(n1, {})) != 1
            ):
                continue
            if G.has_edge(n1, n2) or G.has_edge(n2, n1):
                continue

            g1 = G[n1][w][next(iter(G[n1][w]))]["geom"]
            g2 = G[w][n2][next(iter(G[w][n2]))]["geom"]
            _, d1_in = getDirection(g1, False)
            _, d2_in = getDirection(g2, True)
            if float(np.dot(-d1_in, d2_in)) < cos_turn:
                continue
            _, d1_start = getDirection(g1, True)
            _, d2_end = getDirection(g2, False)
            if float(np.dot(d1_start, -d2_end)) < cos_span:
                continue

            coords_12 = list(g1.coords) + list(g2.coords)[1:]
            ls_12 = LineString(coords_12)
            ls_21 = LineString(list(reversed(coords_12)))
            G.add_edge(n1, n2, key=0, geom=ls_12, length=ls_12.length, terminal=False)
            G.add_edge(n2, n1, key=0, geom=ls_21, length=ls_21.length, terminal=False)
            G.remove_node(w)

            for sid, p in cleaned_paths.items():
                new_p = []
                idx = 0
                while idx < len(p):
                    if (
                        idx + 1 < len(p)
                        and p[idx][0] == n1
                        and p[idx][1] == w
                        and p[idx + 1][0] == w
                        and p[idx + 1][1] == n2
                    ):
                        new_p.append((n1, n2, 0))
                        idx += 2
                    elif (
                        idx + 1 < len(p)
                        and p[idx][0] == n2
                        and p[idx][1] == w
                        and p[idx + 1][0] == w
                        and p[idx + 1][1] == n1
                    ):
                        new_p.append((n2, n1, 0))
                        idx += 2
                    else:
                        new_p.append(p[idx])
                        idx += 1
                cleaned_paths[sid] = new_p
            changed = True
            break

    return G, cleaned_paths


def getTopologyAndRoutes(
    routeLines,
    terminals,
    supplementaryLines,
    debugFolder=None,
    thickness=8.0,
    minInnerPerimeter=150,
    turnThreshold=10.0,
    scope=35,
    mergeGap=0.0,
):
    """Compute simplified road topology and map-match transit shapes onto it."""
    print("Calculating topology...")
    ls = list(routeLines.values()) + supplementaryLines
    G = nt.getNetworkTopology(
        ls,
        thickness=thickness,
        minInnerPerimeter=minInnerPerimeter,
        splitAtTeriminals=terminals,
        turnThreshold=turnThreshold,
        mergeGap=mergeGap,
    )
    if debugFolder:
        os.makedirs(debugFolder, exist_ok=True)
        with open(os.path.join(debugFolder, "topology.pickle"), "wb") as fp:
            pickle.dump({"G": G, "linestrings": routeLines}, fp)
        features = []
        for u, v, i, data in G.edges(data=True, keys=True):
            coord_list = [
                list(_UTM17_TO_WGS84.transform(x, y))
                for x, y in data["geom"].coords
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"stroke-opacity": 0.25},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coord_list,
                    },
                }
            )
            if G[u][v][i].get("terminal"):
                features[-1]["properties"]["stroke"] = "#F00"
            else:
                features[-1]["properties"]["stroke"] = "#00F"
        data = {"type": "FeatureCollection", "features": features}
        with open(os.path.join(debugFolder, "topology.geojson"), "w", encoding="utf-8") as fp:
            json.dump(data, fp)

    selectedRoutes = routeLines
    print("Calculating paths...")
    paths = nt.getMatchedRoutes(selectedRoutes, G, increment=50, scope=scope)
    paths = pruneSpuriousReversals(paths, G, selectedRoutes)
    G, paths = mergeColinearPassthroughs(G, paths)

    if debugFolder:
        with open(os.path.join(debugFolder, "paths.pickle"), "wb") as fp:
            pickle.dump(paths, fp)
        for shape_id, path in paths.items():
            ls = routeLines[shape_id]
            origShape = {
                "type": "Feature",
                "properties": {"stroke-color": "#00F"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        list(_UTM17_TO_WGS84.transform(x, y))
                        for x, y in ls.coords
                    ],
                },
            }
            features = [origShape]
            for u, v, i in path:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"stroke": "#F00"},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                list(_UTM17_TO_WGS84.transform(x, y))
                                for x, y in G[u][v][i]["geom"].coords
                            ],
                        },
                    }
                )
            data = {"type": "FeatureCollection", "features": features}
            with open(
                os.path.join(debugFolder, "{}.geojson".format(shape_id)),
                "w",
                encoding="utf-8",
            ) as fp:
                json.dump(data, fp)
    return G, paths


def parse_args(argv=None):
    """Parse CLI arguments for the jarrett map generator."""
    parser = argparse.ArgumentParser(
        description="Generate a simplified frequent transit network map."
    )
    parser.add_argument(
        "--feeds",
        nargs="+",
        default=list(DEFAULT_FEED_URLS),
        help="GTFS zip/directory paths or URLs (defaults to Region of Waterloo feeds 1 & 2).",
    )
    parser.add_argument(
        "--roads",
        default="Roads.geojson.json",
        help="Optional roads GeoJSON path for roundabout extraction.",
    )
    parser.add_argument(
        "--output",
        default="test.geojson",
        help="Output GeoJSON path.",
    )
    parser.add_argument(
        "--cache-file",
        default="jarret.pickle",
        help="Pickle file path for caching topology and matched paths.",
    )
    parser.add_argument(
        "--gtfs-cache",
        default=str(DEFAULT_CACHE_DIR),
        help="Directory for caching downloaded GTFS zip archives.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download GTFS feeds even if cached.",
    )
    parser.add_argument(
        "--full-run",
        action="store_true",
        help="Recompute topology and matched routes instead of reading --cache-file.",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Optional directory for writing intermediate debug GeoJSON/pickle files.",
    )
    parser.add_argument(
        "--exclude-shapes",
        nargs="*",
        default=[],
        help="Optional GTFS shape_id values to exclude before building topology.",
    )
    parser.add_argument(
        "--thickness",
        type=float,
        default=8.0,
        help="Corridor buffer thickness (m) for network_topology.",
    )
    parser.add_argument(
        "--min-inner-perimeter",
        type=float,
        default=150.0,
        help="Minimum island perimeter (m) preserved by network_topology.",
    )
    parser.add_argument(
        "--turn-threshold",
        type=float,
        default=10.0,
        help="Minimum bend angle (degrees) preserved during simplification.",
    )
    parser.add_argument(
        "--scope",
        type=float,
        default=35.0,
        help="Candidate search radius (m) for map matching.",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=20.0,
        help="Merge side-by-side corridors separated by a narrow gap up to this "
        "width (m) into one edge; 0 disables.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run the GTFS -> topology -> SimpleMap GeoJSON generation pipeline."""
    args = parse_args(argv)
    schedule, linestrings, terminals, roundabouts = getScheduleAndShapes(
        feeds=args.feeds,
        roadsPath=args.roads,
        cacheDir=args.gtfs_cache,
        refresh=args.refresh,
    )
    if args.exclude_shapes:
        excluded = set(args.exclude_shapes)
        linestrings = {k: v for k, v in linestrings.items() if k not in excluded}
        terminals = [
            Point(p)
            for p in {
                coord
                for ls in linestrings.values()
                for coord in (ls.coords[0], ls.coords[-1])
            }
        ]

    if args.full_run or not os.path.exists(args.cache_file):
        G, shapePaths = getTopologyAndRoutes(
            linestrings,
            terminals,
            roundabouts,
            args.debug_dir,
            thickness=args.thickness,
            minInnerPerimeter=args.min_inner_perimeter,
            turnThreshold=args.turn_threshold,
            scope=args.scope,
            mergeGap=args.merge_gap,
        )
        with open(args.cache_file, "wb") as fp:
            pickle.dump((G, shapePaths), fp)
    else:
        with open(args.cache_file, "rb") as fp:
            G, shapePaths = pickle.load(fp)

    TG = TransitGraph(G, shapePaths, schedule)
    M = SimpleMap(TG)
    M.renderAsJson(args.output)


if __name__ == "__main__":
    main()
