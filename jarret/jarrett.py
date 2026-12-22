"""CLI entrypoint and pipeline for generating simplified frequent transit maps."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import network_topology as nt
from shapely.geometry import LineString, Point

from .config import (
    DEFAULT_CONFIG_FILENAME,
    ConfigError,
    JarrettConfig,
    RoundaboutFilter,
    load_config,
)
from .corridors import pixel_size_for_zoom
from .graph import TransitGraph
from .gtfs import (
    DEFAULT_CACHE_DIR,
    get_route_metadata,
    get_shape_points,
    get_stop_bounding_box,
    load_feeds,
)
from .route_groups import ResolvedRouteGroups
from .topology import normalize_topology, pruneShapeEndDefects
from .transitmap import SimpleMap
from .util import utm_projector_for_schedule


def getScheduleAndShapes(
    feeds,
    roadsPath=None,
    roundaboutFilter: RoundaboutFilter | None = None,
    cacheDir=DEFAULT_CACHE_DIR,
    refresh=False,
    downloadTimeout=60,
):
    """Load GTFS feeds, project shapes to UTM, and extract terminals and roundabouts."""
    print("Loading GTFS...")
    schedule = load_feeds(
        feeds,
        dist_units="m",
        cache_dir=cacheDir,
        refresh=refresh,
        timeout=downloadTimeout,
    )
    utm = utm_projector_for_schedule(schedule)

    linestrings = {}
    terminals = []

    raw_shapes = get_shape_points(schedule)
    print("Calculating {} shapes...".format(len(raw_shapes)))
    for shape_id, shape_pts in raw_shapes.items():
        if len(shape_pts) < 2:
            continue
        points = [list(utm(lng, lat)) for lat, lng in shape_pts]
        linestring = LineString(points)
        linestrings[shape_id] = linestring
        for i in (0, -1):
            terminals.append(linestring.coords[i])

    terminals = [Point(p) for p in set(terminals)]

    roundabouts = []
    rb_filter = roundaboutFilter if roundaboutFilter is not None else RoundaboutFilter()
    if roadsPath and Path(roadsPath).exists():
        print("Processing roundabouts...")
        with open(roadsPath, encoding="utf-8") as fp:
            roads = json.load(fp)
        for road in roads["features"]:
            props = road.get("properties") or {}
            if rb_filter.matches(props):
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
                    xs, ys = utm(lngs, lats)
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
    increment=50.0,
    utm=None,
):
    """Compute simplified road topology and map-match transit shapes onto it."""
    if debugFolder and utm is None:
        raise ValueError("utm projector is required when debugFolder is set")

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
                list(utm(x, y, inverse=True))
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
    paths = nt.getMatchedRoutes(selectedRoutes, G, increment=increment, scope=scope)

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
                        list(utm(x, y, inverse=True))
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
                                list(utm(x, y, inverse=True))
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
        "--config",
        default=None,
        help=f"Path to a TOML config file (auto-loads ./{DEFAULT_CONFIG_FILENAME} if present).",
    )
    parser.add_argument(
        "--feeds",
        nargs="+",
        default=None,
        help="Override GTFS zip/directory paths or URLs from config.",
    )
    parser.add_argument(
        "--roads",
        default=None,
        help="Override optional roads GeoJSON path for roundabout extraction.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override output path (format inferred from .geojson or .pmtiles extension).",
    )
    parser.add_argument(
        "--band",
        default=None,
        help="Zoom Band name to render for single-band GeoJSON export (defaults to finest band).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override directory for caching topology and matched paths.",
    )
    parser.add_argument(
        "--gtfs-cache",
        default=None,
        help="Override directory for caching downloaded GTFS zip archives.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download GTFS feeds even if cached.",
    )
    parser.add_argument(
        "--full-run",
        action="store_true",
        help="Recompute topology and matched routes instead of reading the cache directory.",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Optional directory for writing intermediate debug GeoJSON/pickle files.",
    )
    return parser.parse_args(argv)


def resolve_runtime_config(
    args: argparse.Namespace,
    cwd: Path | None = None,
) -> JarrettConfig:
    """Load config (explicit --config or auto-discovered ./jarrett.toml) and apply CLI overrides."""
    work_dir = cwd if cwd is not None else Path.cwd()
    if args.config is not None:
        cfg = load_config(args.config)
    else:
        default_cfg = work_dir / DEFAULT_CONFIG_FILENAME
        if default_cfg.exists():
            cfg = load_config(default_cfg)
        else:
            cfg = JarrettConfig()

    inputs = cfg.inputs
    if args.feeds is not None:
        inputs = replace(inputs, feeds=tuple(args.feeds))
    if args.roads is not None:
        inputs = replace(inputs, roads=args.roads)

    output = cfg.output
    if args.output is not None:
        ext = Path(args.output).suffix.lower()
        if ext in (".geojson", ".json"):
            output = replace(output, geojson=args.output, pmtiles=None)
        elif ext == ".pmtiles":
            output = replace(output, pmtiles=args.output, geojson=None)
        else:
            raise ConfigError(
                f"Unsupported output extension for {args.output!r}; "
                "expected .geojson or .pmtiles."
            )

    cache = cfg.cache
    if args.cache_dir is not None:
        cache = replace(cache, topology_dir=args.cache_dir)
    if args.gtfs_cache is not None:
        cache = replace(cache, gtfs_dir=args.gtfs_cache)

    cfg = replace(cfg, inputs=inputs, output=output, cache=cache)
    if args.band is not None:
        cfg.resolve_band(args.band)
    if not cfg.inputs.feeds:
        raise ConfigError(
            f"No GTFS feeds configured. Pass --config <file>, create ./{DEFAULT_CONFIG_FILENAME}, "
            "or pass --feeds <url-or-path>."
        )
    return cfg


class _LegacyTopologyUnpickler(pickle.Unpickler):
    """Unpickler that aliases removed network_topology cache classes."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):
            if module == "network_topology.match" and name == "SequenceCache":
                return dict
            raise


def _load_topology_cache(path: str | os.PathLike[str]):
    """Load cached `(G, shapePaths)` and drop stale matcher caches if present."""
    with open(path, "rb") as fp:
        G, shape_paths = _LegacyTopologyUnpickler(fp).load()
    if hasattr(G, "graph") and isinstance(G.graph, dict):
        G.graph.pop("path_cache", None)
    return G, shape_paths


def main(argv=None):
    """Run the GTFS -> topology -> SimpleMap single-band GeoJSON generation pipeline."""
    args = parse_args(argv)
    try:
        cfg = resolve_runtime_config(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if cfg.output.pmtiles is not None and cfg.output.geojson is None:
        raise NotImplementedError(
            "PMTiles output is not yet implemented (see TriTAG/jarrett#35); "
            "pass --output <path>.geojson or set [output].geojson."
        )
    if cfg.output.geojson is None:
        print(
            "Configuration error: No output configured; pass --output <path>.geojson "
            "or set [output].geojson.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if cfg.output.pmtiles is not None:
        print(
            "Warning: skipping output.pmtiles (PMTiles packaging lands in TriTAG/jarrett#35); "
            f"writing GeoJSON to {cfg.output.geojson}.",
            file=sys.stderr,
        )

    band_name = args.band if args.band is not None else cfg.bands[-1].name
    resolved_band = cfg.resolve_band(band_name)
    band = resolved_band.band

    schedule, linestrings, terminals, roundabouts = getScheduleAndShapes(
        feeds=cfg.inputs.feeds,
        roadsPath=cfg.inputs.roads,
        roundaboutFilter=cfg.inputs.roundabouts,
        cacheDir=cfg.cache.gtfs_dir,
        refresh=args.refresh,
        downloadTimeout=cfg.inputs.download_timeout,
    )
    if cfg.inputs.exclude_shapes:
        excluded = set(cfg.inputs.exclude_shapes)
        linestrings = {k: v for k, v in linestrings.items() if k not in excluded}

    route_meta = get_route_metadata(schedule)
    route_groups = ResolvedRouteGroups.from_metadata(cfg.route_groups, route_meta)
    for nesting_warning in route_groups.check_nesting_warnings(cfg.bands):
        warnings.warn(nesting_warning, UserWarning, stacklevel=2)
        print(f"Warning: {nesting_warning}", file=sys.stderr)

    bb = get_stop_bounding_box(schedule)
    latitude = (bb[0] + bb[2]) / 2.0
    pixel_size = pixel_size_for_zoom(latitude, band.reference_zoom)
    topo_m = resolved_band.topology.resolve_metres(pixel_size)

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

    cache_dir = Path(cfg.cache.topology_dir)
    cache_path = cache_dir / f"topology_{band.name}.pickle"
    if args.full_run or not cache_path.exists():
        G, shapePaths = getTopologyAndRoutes(
            linestrings,
            terminals,
            roundabouts,
            args.debug_dir,
            thickness=topo_m.thickness,
            minInnerPerimeter=topo_m.min_inner_perimeter,
            turnThreshold=topo_m.turn_threshold,
            scope=topo_m.scope,
            mergeGap=topo_m.merge_gap,
            increment=topo_m.increment,
            utm=utm_projector_for_schedule(schedule),
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fp:
            pickle.dump((G, shapePaths), fp)
    else:
        G, shapePaths = _load_topology_cache(cache_path)

    G, shapePaths = normalize_topology(
        G,
        shapePaths,
        schedule,
        raw_linestrings=raw_linestrings,
        clean_linestrings=linestrings,
        roundabouts=roundabouts,
    )
    allowed_routes = route_groups.members(band.routes)
    TG = TransitGraph(
        G,
        shapePaths,
        schedule,
        manual_interlines=cfg.graph.manual_interlines,
        allowed_routes=allowed_routes,
    )
    M = SimpleMap(
        TG,
        style=resolved_band.style,
        stations=resolved_band.stations,
        reference_zoom=band.reference_zoom,
        route_groups=route_groups,
        band_name=band.name,
    )
    M.renderAsJson(cfg.output.geojson)


if __name__ == "__main__":
    main()
