"""CLI entrypoint and pipeline for generating simplified frequent transit maps."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import tempfile
import time
import warnings
from dataclasses import replace
from pathlib import Path

import network_topology as nt
from shapely.geometry import LineString, Point

from .audit import audit_geojson_data
from .classify import (
    carry_one_way_corridors_to_band,
    carry_service_levels_to_band,
    classify_service_levels,
    detect_stopping_patterns,
    format_service_level_report,
    format_stopping_pattern_report,
    resolve_classification_overrides,
    resolve_stopping_pattern_overrides,
)
from .config import (
    DEFAULT_CONFIG_FILENAME,
    ConfigError,
    JarrettConfig,
    RoundaboutFilter,
    load_config,
)
from .corridors import (
    DEFAULT_CONSISTENCY_PRIOR_WEIGHT,
    DEFAULT_GEO_TIEBREAK_WEIGHT,
    LayoutConfig,
    OrderingPriors,
    build_fine_edge_routes,
    resolve_route_styles,
)
from .graph import TransitGraph
from .gtfs import (
    DEFAULT_CACHE_DIR,
    ServiceDateError,
    WeekFilterResult,
    filter_schedule_for_week,
    get_route_metadata,
    get_shape_points,
    get_stop_bounding_box,
    load_feeds,
    load_feeds_for_week,
    next_weekday,
    parse_service_date,
    require_weekday_service_date,
)
from .log import (
    LOG_LEVEL_CHOICES,
    band_log_context,
    configure_logging,
    format_duration,
    log_stage,
    resolve_log_level,
)
from .multiscale import (
    TopologyCache,
    build_coarse_band_topologies,
    build_fine_topology,
)
from .overlay import (
    build_overlay_spec,
    build_route_catalog,
    default_overlay_path,
    write_overlay_spec,
)
from .packager import (
    ArchiveMetadata,
    BandArtifact,
    TilePackager,
    TippecanoePackager,
    build_band_metadata,
    compute_band_tile_zooms,
    dashed_service_level_names,
)
from .route_groups import ResolvedRouteGroups, unmatched_route_patterns
from .stations import StationCatalog
from .topology import pruneShapeEndDefects, removeReplayedSections
from .transitmap import SimpleMap, prepare_band_station_catalog
from .util import utm_projector_for_lon, utm_projector_for_schedule

logger = logging.getLogger("jarret.jarrett")


def getScheduleAndShapes(
    feeds,
    roadsPath=None,
    roundaboutFilter: RoundaboutFilter | None = None,
    cacheDir=DEFAULT_CACHE_DIR,
    refresh=False,
    downloadTimeout=60,
    serviceDate=None,
    fallbackToNearestWeekday=False,
    *,
    classificationConfig=None,
    routeGroups=None,
    classificationOverrides=(),
    filterResultOut: list[WeekFilterResult] | None = None,
):
    """Load GTFS feeds, project shapes to UTM, and extract terminals and roundabouts."""
    logger.debug("Loading %d GTFS feed(s)...", len(feeds))
    if (
        classificationConfig is not None
        and classificationConfig.enabled
        and serviceDate is not None
    ):
        week_schedule, week_info = load_feeds_for_week(
            feeds,
            service_date=serviceDate,
            dist_units="m",
            cache_dir=cacheDir,
            refresh=refresh,
            timeout=downloadTimeout,
            fallback_to_nearest_weekday=fallbackToNearestWeekday,
        )
        week_meta = get_route_metadata(week_schedule)
        pre_partial = ResolvedRouteGroups.partial_from_metadata(
            routeGroups if routeGroups is not None else {},
            week_meta,
        )
        manual_route_levels, _ = resolve_classification_overrides(
            classificationOverrides, pre_partial
        )
        filter_res = filter_schedule_for_week(
            week_schedule,
            week_info,
            classificationConfig,
            manual_route_levels=manual_route_levels,
        )
        if filterResultOut is not None:
            filterResultOut.append(replace(filter_res, all_route_metadata=week_meta))
        schedule = filter_res.schedule
    else:
        schedule = load_feeds(
            feeds,
            dist_units="m",
            cache_dir=cacheDir,
            refresh=refresh,
            timeout=downloadTimeout,
            service_date=serviceDate,
            fallback_to_nearest_weekday=fallbackToNearestWeekday,
        )
    utm = utm_projector_for_schedule(schedule)

    linestrings = {}
    terminals = []

    raw_shapes = get_shape_points(schedule)
    logger.debug("Projecting %d GTFS shapes to UTM...", len(raw_shapes))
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
        logger.debug("Extracting roundabouts from %s...", roadsPath)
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

    logger.info("Calculating topology...")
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
    logger.info("Calculating paths...")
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
        "--service-date",
        default=None,
        help="GTFS service date (YYYY-MM-DD) for filtering active trips/routes; defaults to the next typical weekday.",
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
        help="Recompute G_fine and derived band topologies instead of reading the cache directory.",
    )
    parser.add_argument(
        "--recompute-bands",
        action="store_true",
        help="Reuse cached G_fine while recomputing derived coarser band topologies.",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Remove cached fine_*.pickle and band_*.pickle files from the topology cache directory.",
    )
    parser.add_argument(
        "--audit-stations",
        action="store_true",
        help=(
            "Lay out every Zoom Band, list routes that overlap where they enter a station, "
            "and exit with status 1 if there are any. Needs no --output."
        ),
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Optional directory for writing intermediate debug GeoJSON/pickle files.",
    )
    log_group = parser.add_mutually_exclusive_group()
    log_group.add_argument(
        "--log-level",
        choices=LOG_LEVEL_CHOICES,
        default=None,
        help="Logging verbosity (overrides JARRETT_LOG_LEVEL; default: info).",
    )
    log_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging (equivalent to --log-level debug).",
    )
    log_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress logs and summary reports (equivalent to --log-level warning).",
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
    if args.service_date is not None:
        try:
            parsed_date = parse_service_date(args.service_date)
        except ValueError as exc:
            raise ConfigError(f"Invalid --service-date: {exc}") from exc
        inputs = replace(inputs, service_date=parsed_date.isoformat())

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
    clean_only = (
        args.clean_cache
        and args.output is None
        and not args.audit_stations
        and not args.full_run
        and not args.recompute_bands
    )
    if not clean_only and not cfg.inputs.feeds:
        raise ConfigError(
            f"No GTFS feeds configured. Pass --config <file>, create ./{DEFAULT_CONFIG_FILENAME}, "
            "or pass --feeds <url-or-path>."
        )
    return cfg


def _select_layout_bands(
    cfg: JarrettConfig,
    *,
    all_bands: bool,
    geojson_band_name: str,
    cascade_direction: str = "fine_to_coarse",
):
    """Return Zoom Bands in ordering-cascade order, including ancestors for ``--band`` exports."""
    if cascade_direction == "fine_to_coarse":
        reverse = True
    elif cascade_direction == "coarse_to_fine":
        reverse = False
    else:
        raise ValueError(
            f"Unsupported cascade_direction {cascade_direction!r}; "
            "expected 'fine_to_coarse' or 'coarse_to_fine'."
        )
    ordered = sorted(
        (cfg.resolve_band(b) for b in cfg.bands),
        key=lambda rb: (rb.band.reference_zoom, rb.band.min_zoom, rb.band.max_zoom),
        reverse=reverse,
    )
    if all_bands:
        return ordered
    for idx, rb in enumerate(ordered):
        if rb.band.name == geojson_band_name:
            return ordered[: idx + 1]
    return [cfg.resolve_band(geojson_band_name)]


def main(
    argv=None,
    *,
    packager: TilePackager | None = None,
    cascade_direction: str = "fine_to_coarse",
    w_consistency: float = DEFAULT_CONSISTENCY_PRIOR_WEIGHT,
    w_geo: float = DEFAULT_GEO_TIEBREAK_WEIGHT,
):
    """Run the GTFS -> multi-scale Road Topology -> SimpleMap PMTiles and/or GeoJSON pipeline."""
    t_run = time.perf_counter()
    args = parse_args(argv)
    try:
        log_level = resolve_log_level(
            args.log_level,
            verbose=args.verbose,
            quiet=args.quiet,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    configure_logging(log_level)
    quiet_mode = log_level > logging.INFO

    try:
        cfg = resolve_runtime_config(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    # Without an explicit --output, a station audit only reports and leaves the configured files.
    audit_only = args.audit_stations and args.output is None
    has_output = cfg.output.pmtiles is not None or cfg.output.geojson is not None
    clean_only = (
        args.clean_cache
        and args.output is None
        and not args.audit_stations
        and not args.full_run
        and not args.recompute_bands
    )
    if not clean_only and not has_output and not audit_only:
        print(
            "Configuration error: No output configured; pass --output <path>.pmtiles "
            "or <path>.geojson, or set [output].pmtiles / [output].geojson.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.clean_cache:
        removed = TopologyCache(cfg.cache.topology_dir).clean()
        logger.info(
            "Removed %d cached topology file(s) from %s.",
            removed,
            cfg.cache.topology_dir,
        )
        if clean_only:
            return

    want_pmtiles = cfg.output.pmtiles is not None and not audit_only
    want_geojson = cfg.output.geojson is not None and not audit_only
    all_bands = want_pmtiles or args.audit_stations
    if want_pmtiles and not want_geojson and args.band is not None:
        logger.warning(
            "--band only selects the single-band GeoJSON target; "
            "packaging all configured Zoom Bands into PMTiles."
        )

    if not cfg.bands:
        print("Configuration error: No Zoom Bands configured.", file=sys.stderr)
        raise SystemExit(2)

    geojson_band_name = args.band if args.band is not None else cfg.bands[-1].name
    resolved_bands = (
        [cfg.resolve_band(b) for b in cfg.bands]
        if all_bands
        else [cfg.resolve_band(geojson_band_name)]
    )
    layout_bands = _select_layout_bands(
        cfg,
        all_bands=all_bands,
        geojson_band_name=geojson_band_name,
        cascade_direction=cascade_direction,
    )
    output_band_names = {rb.band.name for rb in resolved_bands}
    total_steps = _PIPELINE_STEPS_AUDIT_ONLY if audit_only else _PIPELINE_STEPS_WITH_OUTPUT

    effective_service_date = (
        cfg.inputs.service_date
        if cfg.inputs.service_date is not None
        else next_weekday().isoformat()
    )
    using_default_date = cfg.inputs.service_date is None
    filter_results: list[WeekFilterResult] = []
    try:
        if cfg.classification.enabled and not using_default_date:
            require_weekday_service_date(effective_service_date)
        with log_stage(
            logger,
            f"[1/{total_steps}] Loading GTFS feeds ({len(cfg.inputs.feeds)} source(s))...",
        ) as gtfs_stage:
            schedule, linestrings, _, roundabouts = getScheduleAndShapes(
                feeds=cfg.inputs.feeds,
                roadsPath=cfg.inputs.roads,
                roundaboutFilter=cfg.inputs.roundabouts,
                cacheDir=cfg.cache.gtfs_dir,
                refresh=args.refresh,
                downloadTimeout=cfg.inputs.download_timeout,
                serviceDate=effective_service_date,
                fallbackToNearestWeekday=using_default_date,
                classificationConfig=cfg.classification,
                routeGroups=cfg.route_groups,
                classificationOverrides=cfg.classification_overrides,
                filterResultOut=filter_results,
            )
            gtfs_stage.detail = (
                f"Loaded {len(linestrings)} shapes, {len(roundabouts)} roundabouts"
            )
    except ServiceDateError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    filter_res = filter_results[0] if filter_results else None
    if cfg.inputs.exclude_shapes:
        excluded = set(cfg.inputs.exclude_shapes)
        linestrings = {k: v for k, v in linestrings.items() if k not in excluded}

    route_meta = get_route_metadata(schedule)
    if not isinstance(cfg.style.route_order, str):
        unmatched = unmatched_route_patterns(
            cfg.style.route_order,
            filter_res.all_route_metadata if filter_res is not None else route_meta,
        )
        if unmatched:
            warnings.warn(
                "style.route_order entries match no route in the loaded feeds: "
                + ", ".join(repr(entry) for entry in unmatched),
                UserWarning,
                stacklevel=2,
            )
    partial_groups = ResolvedRouteGroups.partial_from_metadata(
        cfg.route_groups, route_meta
    )
    possible_union_routes: frozenset[str] = frozenset().union(
        *(partial_groups.possible(b.routes) for b in cfg.bands)
    )

    bb = get_stop_bounding_box(schedule)
    latitude = (bb[0] + bb[2]) / 2.0
    bounds = (bb[1], bb[0], bb[3], bb[2])

    raw_linestrings = linestrings
    raw_linestrings = removeReplayedSections(raw_linestrings)
    linestrings = pruneShapeEndDefects(raw_linestrings)

    cascade_order = sorted(
        cfg.bands,
        key=lambda b: (b.reference_zoom, b.min_zoom, b.max_zoom),
        reverse=True,
    )

    topo_target_bands = (
        tuple(b.name for b in cascade_order)
        if cascade_direction == "coarse_to_fine"
        else tuple(rb.band.name for rb in layout_bands)
    )
    logger.info("[2/%d] Preparing fine topology...", total_steps)
    fine_bt, fine_hash, finest_band = build_fine_topology(
        cfg,
        union_routes=possible_union_routes,
        schedule=schedule,
        clean_linestrings=linestrings,
        raw_linestrings=raw_linestrings,
        roundabouts=roundabouts,
        latitude=latitude,
        cache_dir=cfg.cache.topology_dir,
        recompute_all=args.full_run,
    )
    utm = utm_projector_for_lon((bounds[0] + bounds[2]) / 2.0, latitude)
    classify_cache: dict[str, object] = {}
    service_level_result = None
    with log_stage(
        logger,
        f"[3/{total_steps}] Classifying service levels and stopping patterns...",
    ) as classify_stage:
        if cfg.classification.enabled:
            manual_route_levels, route_max_headways = resolve_classification_overrides(
                cfg.classification_overrides, partial_groups
            )
            if filter_res is not None and filter_res.propagated_manual_levels:
                manual_route_levels = {
                    **manual_route_levels,
                    **filter_res.propagated_manual_levels,
                }
            service_level_result = classify_service_levels(
                schedule,
                fine_bt.graph,
                fine_bt.paths,
                utm,
                cfg.classification,
                cfg.service_levels,
                manual_route_levels=manual_route_levels,
                route_max_headways=route_max_headways,
                default_route_levels=(
                    filter_res.default_route_levels if filter_res is not None else None
                ),
                discovery_exclude_routes=(
                    filter_res.discovery_exclude_routes if filter_res is not None else None
                ),
                shared_cache=classify_cache,
            )
            if not quiet_mode:
                print(
                    format_service_level_report(
                        service_level_result,
                        route_meta,
                        hidden_routes=(
                            filter_res.hidden_routes if filter_res is not None else None
                        ),
                    )
                )
        manual_stopping_patterns = resolve_stopping_pattern_overrides(
            cfg.classification_overrides, partial_groups
        )
        stopping_pattern_result = detect_stopping_patterns(
            schedule,
            fine_bt.graph,
            fine_bt.paths,
            utm,
            cfg.stopping_patterns,
            route_metadata=route_meta,
            manual_stopping_patterns=manual_stopping_patterns,
            shared_cache=classify_cache,
        )
        if not quiet_mode and (
            cfg.stopping_patterns.detect or stopping_pattern_result.manual_routes
        ):
            print(format_stopping_pattern_report(stopping_pattern_result, route_meta))
        classify_stage.detail = "Classification complete"
    route_groups = ResolvedRouteGroups.from_metadata(
        cfg.route_groups,
        route_meta,
        route_service_levels=(
            service_level_result.route_levels
            if service_level_result is not None
            else None
        ),
        route_stopping_patterns=stopping_pattern_result.route_patterns,
    )
    for nesting_warning in route_groups.check_nesting_warnings(cfg.bands):
        warnings.warn(nesting_warning, UserWarning, stacklevel=2)

    logger.info("[4/%d] Preparing band topologies...", total_steps)
    band_bts = build_coarse_band_topologies(
        cfg,
        fine_topology=fine_bt,
        fine_hash=fine_hash,
        finest_band=finest_band,
        route_groups=route_groups,
        schedule=schedule,
        clean_linestrings=linestrings,
        roundabouts=roundabouts,
        latitude=latitude,
        cache_dir=cfg.cache.topology_dir,
        target_bands=topo_target_bands,
        recompute_all=args.full_run,
        recompute_bands=args.recompute_bands,
    )
    if args.debug_dir:
        _write_debug_topology(
            args.debug_dir,
            fine_bt.graph,
            fine_bt.paths,
            linestrings,
            utm_projector_for_schedule(schedule) if hasattr(schedule, "stops") else utm,
        )

    fine_edge_routes = build_fine_edge_routes(fine_bt.paths, schedule)
    prior_fine_orders: dict[tuple[int, int, int], dict[tuple[str, str], int]] = {}
    base_catalog_cache: dict[tuple, StationCatalog] = {}

    def _get_base_catalog(resolved_band):
        if not (resolved_band.stations.routes or resolved_band.stations.extra):
            return StationCatalog(stations=(), _stops_by_key={})
        cat_key = (
            resolved_band.stations.routes,
            resolved_band.stations.extra,
            resolved_band.stations.directional_suffix_pattern,
            resolved_band.stations.connecting_bus_suffix_pattern,
        )
        if cat_key not in base_catalog_cache:
            base_catalog_cache[cat_key] = StationCatalog.from_config(
                schedule,
                utm,
                resolved_band.stations,
                route_groups=route_groups,
            )
        return base_catalog_cache[cat_key]

    # Stations are ranked by the routes of the whole map, so that a bus terminal keeps
    # its importance in bands that only draw rail.
    map_routes = frozenset().union(*(route_groups.members(b.routes) for b in cfg.bands))

    # Station Thinning always nests outward (finest -> coarsest) even under
    # the experimental coarse_to_fine ordering cascade.
    survivors_by_band: dict[str, tuple[str, ...] | None] = {}
    if cascade_direction == "coarse_to_fine":
        outward_prev: tuple[str, ...] | None = None
        for b in cascade_order:
            rb_b = cfg.resolve_band(b)
            bt_b = band_bts.get(b.name, fine_bt)
            allowed_b = route_groups.members(b.routes)
            band_corridor_b = None
            band_one_way_b = None
            if service_level_result is not None:
                bt_b, band_corridor_b = carry_service_levels_to_band(
                    fine_bt.graph, service_level_result, bt_b, allowed_b
                )
                band_one_way_b = carry_one_way_corridors_to_band(
                    service_level_result, bt_b, allowed_b
                )
            manual_b = b.stations.routes is not None or b.stations.extra is not None
            band_cfg = LayoutConfig.from_style(
                rb_b.style,
                route_meta,
                latitude,
                reference_zoom=b.reference_zoom,
                route_groups=route_groups,
                service_levels=(
                    service_level_result.resolved_levels
                    if service_level_result is not None
                    else None
                ),
                route_service_levels=(
                    service_level_result.route_levels
                    if service_level_result is not None
                    else None
                ),
                corridor_service_levels=band_corridor_b,
                corridor_one_way=band_one_way_b,
            )
            drawn_b = _routes_in_paths(schedule, bt_b.paths, allowed_b)
            survivors_by_band[b.name] = outward_prev
            prepared_b = prepare_band_station_catalog(
                _get_base_catalog(rb_b),
                band_cfg,
                rb_b.stations,
                drawn_b,
                resolved_groups=route_groups,
                provenance=bt_b.provenance,
                fine_graph=fine_bt.graph,
                coarse_graph=bt_b.graph,
                fine_paths=fine_bt.paths,
                prev_band_survivors=outward_prev,
                manual_station_override=manual_b,
                route_weights=rb_b.stations.route_weights,
                schedule=schedule,
                map_routes=map_routes,
            )
            outward_prev = tuple(st.name for st in prepared_b.stations)

    scenes_by_band = {}
    label_sides: dict[str, str] = {}
    all_allowed_routes: set[str] = set()
    prev_band_survivors: tuple[str, ...] | None = None
    logger.info("[5/%d] Laying out %d Zoom Band(s)...", total_steps, len(layout_bands))
    for band_idx, resolved_band in enumerate(layout_bands, start=1):
        band = resolved_band.band
        band_bt = band_bts.get(band.name, fine_bt)
        allowed_routes = route_groups.members(band.routes)
        band_corridor_levels = None
        band_corridor_one_way = None
        if service_level_result is not None:
            band_bt, band_corridor_levels = carry_service_levels_to_band(
                fine_bt.graph, service_level_result, band_bt, allowed_routes
            )
            band_corridor_one_way = carry_one_way_corridors_to_band(
                service_level_result, band_bt, allowed_routes
            )
        manual_override = (
            band.stations.routes is not None or band.stations.extra is not None
        )
        base_catalog = _get_base_catalog(resolved_band)
        band_prev = (
            survivors_by_band.get(band.name)
            if cascade_direction == "coarse_to_fine"
            else prev_band_survivors
        )
        if band.name in output_band_names:
            all_allowed_routes.update(allowed_routes)
        with band_log_context(band.name):
            t_band = time.perf_counter()
            logger.info(
                "(%d/%d) z%g, %d routes...",
                band_idx,
                len(layout_bands),
                band.reference_zoom,
                len(allowed_routes),
            )
            TG = TransitGraph(
                band_bt.graph,
                band_bt.paths,
                schedule,
                manual_interlines=cfg.graph.manual_interlines,
                allowed_routes=allowed_routes,
            )
            order_priors = OrderingPriors(
                fine_orders=prior_fine_orders,
                fine_graph=fine_bt.graph,
                provenance=band_bt.provenance,
                fine_edge_routes=fine_edge_routes,
                w_consistency=w_consistency,
                w_geo=w_geo,
            )
            M = SimpleMap(
                TG,
                style=resolved_band.style,
                stations=resolved_band.stations,
                reference_zoom=band.reference_zoom,
                route_groups=route_groups,
                band_name=band.name,
                labels=band.labels,
                shields=band.shields,
                order_priors=order_priors,
                station_catalog=base_catalog,
                provenance=band_bt.provenance,
                fine_graph=fine_bt.graph,
                coarse_graph=band_bt.graph,
                fine_paths=fine_bt.paths,
                prev_band_survivors=band_prev,
                manual_station_override=manual_override,
                route_weights=resolved_band.stations.route_weights,
                map_routes=map_routes,
                corridor_service_levels=band_corridor_levels,
                corridor_one_way=band_corridor_one_way,
                route_service_levels=(
                    service_level_result.route_levels
                    if service_level_result is not None
                    else None
                ),
                service_level_rank=(
                    service_level_result.level_rank
                    if service_level_result is not None
                    else None
                ),
                route_stopping_patterns=stopping_pattern_result.route_patterns,
                service_levels=(
                    service_level_result.resolved_levels
                    if service_level_result is not None
                    else None
                ),
                stop_dots=cfg.stop_dots_enabled(band),
            )
            M.record_fine_orders(prior_fine_orders)
            if cascade_direction != "coarse_to_fine":
                prev_band_survivors = M.surviving_station_names
            if band.name in output_band_names:
                scene = M.build_scene(preferred_label_sides=label_sides)
                label_sides.update((label.raw_name, label.side) for label in scene.labels)
                scenes_by_band[band.name] = scene
            m_graph = getattr(M, "graph", None)
            corridor_count = (
                sum(1 for e in m_graph.edges if not m_graph.edges[e].get("junction"))
                if m_graph is not None
                else 0
            )
            station_cat = getattr(M, "station_catalog", None)
            station_count = (
                len(station_cat.stations)
                if station_cat is not None
                else len(getattr(M, "surviving_station_names", None) or ())
            )
            logger.info(
                "(%d/%d) Done: %d corridors, %d stations (%s)",
                band_idx,
                len(layout_bands),
                corridor_count,
                station_count,
                format_duration(time.perf_counter() - t_band),
            )

    if want_pmtiles or want_geojson:
        with log_stage(
            logger,
            f"[6/{total_steps}] Writing output...",
        ) as out_stage:
            written: list[str] = []
            if want_pmtiles:
                dashed_levels = dashed_service_level_names(
                    service_level_result.resolved_levels
                    if service_level_result is not None
                    else None,
                    classification_enabled=cfg.classification.enabled,
                )
                tile_zooms = compute_band_tile_zooms(cfg.bands, cfg.output.max_tile_zoom)
                artifacts = [
                    BandArtifact(
                        band=rb.band,
                        scene=scenes_by_band[rb.band.name],
                        tile_min_zoom=tile_min,
                        tile_max_zoom=tile_max,
                        dashed_service_levels=dashed_levels,
                    )
                    for rb, (tile_min, tile_max) in zip(resolved_bands, tile_zooms)
                ]
                _, route_colors = resolve_route_styles(
                    route_meta,
                    cfg.style,
                    route_groups=route_groups,
                    service_levels=(
                        service_level_result.resolved_levels
                        if service_level_result is not None
                        else None
                    ),
                    route_service_levels=(
                        service_level_result.route_levels
                        if service_level_result is not None
                        else None
                    ),
                )
                route_catalog = build_route_catalog(
                    route_meta, route_colors, allowed_routes=all_allowed_routes
                )
                band_metadata = build_band_metadata(cfg.bands, cfg.output.max_tile_zoom)
                metadata = ArchiveMetadata(
                    bands=band_metadata,
                    routes=route_catalog,
                    bounds=bounds,
                )
                active_packager = (
                    packager
                    if packager is not None
                    else TippecanoePackager(detail=cfg.output.packager.detail)
                )
                active_packager.package(artifacts, Path(cfg.output.pmtiles), metadata)
                overlay_path = default_overlay_path(cfg.output.pmtiles, cfg.output.overlay)
                overlay_spec = build_overlay_spec(cfg, resolved_bands, route_catalog, bounds)
                write_overlay_spec(overlay_spec, overlay_path)
                written.extend([str(cfg.output.pmtiles), str(overlay_path)])

            if want_geojson:
                geojson_path = Path(cfg.output.geojson)
                geojson_path.parent.mkdir(parents=True, exist_ok=True)
                payload = scenes_by_band[geojson_band_name].to_geojson()
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=geojson_path.parent,
                        prefix=f".{geojson_path.stem}.",
                        suffix=".tmp.geojson",
                        delete=False,
                    ) as fp:
                        tmp_path = Path(fp.name)
                        json.dump(payload, fp)
                    os.replace(tmp_path, geojson_path)
                    tmp_path = None
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink()
                written.append(str(geojson_path))

            out_stage.detail = f"Wrote {', '.join(written)}"

    logger.info("Finished in %s", format_duration(time.perf_counter() - t_run))

    if args.audit_stations and not _report_station_approaches(scenes_by_band):
        raise SystemExit(1)


def _report_station_approaches(scenes_by_band) -> bool:
    """Print crammed station approaches for every band; return True when there are none."""
    clean = True
    for band_name, scene in scenes_by_band.items():
        report = audit_geojson_data(scene.to_geojson())
        found = sorted(
            reason
            for anomaly in report["anomalies"]
            for reason in anomaly["reasons"]
            if reason.startswith("crammed_station_approach")
        )
        clean = clean and not found
        print(
            f"Station audit, {band_name}: {len(scene.stations)} stations, "
            f"{len(found)} crammed approaches"
        )
        for reason in found:
            print(f"  {reason}")
    return clean


def _routes_in_paths(schedule, paths, allowed_routes) -> set[str]:
    """Return subset of *allowed_routes* whose shapes appear non-empty in *paths*."""
    trips = getattr(schedule, "trips", None)
    if trips is None or trips.empty or "shape_id" not in trips.columns:
        return set()
    active_shapes = {str(sid) for sid, p in paths.items() if p}
    allowed = set(allowed_routes)
    found: set[str] = set()
    for row in trips[["route_id", "shape_id"]].dropna().itertuples(index=False):
        r = str(row.route_id)
        if r in allowed and str(row.shape_id) in active_shapes:
            found.add(r)
    return found


_PIPELINE_STEPS_AUDIT_ONLY = 5
_PIPELINE_STEPS_WITH_OUTPUT = 6
_DEBUG_STROKE_OPACITY = 0.25


def _write_debug_topology(debug_dir, G, paths, route_lines, utm) -> None:
    """Write normalized base topology and matched paths to *debug_dir* as GeoJSON/pickles."""
    os.makedirs(debug_dir, exist_ok=True)
    with open(os.path.join(debug_dir, "topology.pickle"), "wb") as fp:
        pickle.dump({"G": G, "linestrings": route_lines}, fp)
    features = []
    for u, v, i, data in G.edges(data=True, keys=True):
        coord_list = [list(utm(x, y, inverse=True)) for x, y in data["geom"].coords]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "stroke-opacity": _DEBUG_STROKE_OPACITY,
                    "stroke": "#F00" if G[u][v][i].get("terminal") else "#00F",
                },
                "geometry": {"type": "LineString", "coordinates": coord_list},
            }
        )
    with open(os.path.join(debug_dir, "topology.geojson"), "w", encoding="utf-8") as fp:
        json.dump({"type": "FeatureCollection", "features": features}, fp)
    with open(os.path.join(debug_dir, "paths.pickle"), "wb") as fp:
        pickle.dump(paths, fp)


if __name__ == "__main__":
    main()
