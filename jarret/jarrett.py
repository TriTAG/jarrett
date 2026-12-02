"""CLI entrypoint and pipeline for generating simplified frequent transit maps."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import network_topology as nt
import pyproj
from shapely.geometry import LineString, Point

from .graph import TransitGraph
from .gtfs import DEFAULT_CACHE_DIR, DEFAULT_FEED_URLS, get_shape_points, load_feeds
from .transitmap import SimpleMap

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


def getTopologyAndRoutes(
    routeLines,
    terminals,
    supplementaryLines,
    debugFolder=None,
    thickness=8.0,
    minInnerPerimeter=150,
    turnThreshold=10.0,
    scope=35,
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
