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
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .graph import TransitGraph
from .gtfs import DEFAULT_CACHE_DIR, DEFAULT_FEED_URLS, get_shape_points, load_feeds
from .transitmap import SimpleMap
from .topology import (
    collapseMultiPortalTerminals,
    collapseParallelTransitBypasses,
    collapseRoundabouts,
    collapseTerminalStations,
    mergeColinearPassthroughs,
    normalize_topology,
    prunePathEndDefects,
    pruneShapeEndDefects,
    pruneSpuriousReversals,
    unpinchParallelCorridorBridges,
)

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
            props = road.get("properties") or {}
            if props.get("LifeStatus") == "Retired":
                continue
            if props.get("Roundabout") == "Yes" or props.get("CartoClass") == "Roundabout":
                geom = road.get("geometry")
                if not geom or not geom.get("coordinates"):
                    continue
                coord_lists = (
                    geom["coordinates"]
                    if geom["type"] == "MultiLineString"
                    else [geom["coordinates"]]
                )
                for coords in coord_lists:
                    lngs, lats = zip(*coords)
                    xs, ys = _WGS84_TO_UTM17.transform(lngs, lats)
                    roundabouts.append(LineString(list(zip(xs, ys))))

    return schedule, linestrings, terminals, roundabouts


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
    parser.add_argument(
        "--station-routes",
        nargs="*",
        default=["301", "302"],
        help="GTFS route_id values whose stops are rendered as station markers "
        "(default: 301 302; pass --station-routes with no values to disable).",
    )
    parser.add_argument(
        "--extra-stations",
        nargs="*",
        default=[
            "The Boardwalk Station",
            "Conestoga College Doon",
            "Sunrise Centre",
            "Stanley Park",
            "King/University",
        ],
        help="Additional GTFS parent station names or IDs rendered as station markers "
        "(default: The Boardwalk Station, Conestoga College Doon, Sunrise Centre, "
        "Stanley Park, King/University; pass --extra-stations with no values to disable).",
    )
    parser.add_argument(
        "--circular-stations",
        nargs="*",
        default=["Central Station", "King/University"],
        help="Station names rendered as circular interchange hubs encompassing "
        "their intersection (default: 'Central Station', 'King/University').",
    )
    parser.add_argument(
        "--along-route-stations",
        nargs="*",
        default=["University Of Waterloo Station"],
        help="Station names rendered as pills along the station route across "
        "perpendicular connecting bus routes (default: 'University Of Waterloo Station').",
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

    raw_linestrings = linestrings
    linestrings = pruneShapeEndDefects(raw_linestrings)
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

    G, shapePaths = normalize_topology(
        G,
        shapePaths,
        schedule,
        raw_linestrings=raw_linestrings,
        clean_linestrings=linestrings,
        roundabouts=roundabouts,
    )
    TG = TransitGraph(G, shapePaths, schedule)
    M = SimpleMap(
        TG,
        stationRoutes=args.station_routes,
        circularStations=args.circular_stations,
        alongRouteStations=args.along_route_stations,
        extraStations=args.extra_stations,
    )
    M.renderAsJson(args.output)


if __name__ == "__main__":
    main()
