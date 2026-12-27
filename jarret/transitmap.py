"""Schematic transit map orchestration: connects TransitGraph, layout stages, and MapScene."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point
from shapely.ops import substring

from .config import (
    DEFAULT_STATION_DIR_PATTERN,
    ServiceLevelConfig,
    StationsConfig,
    StyleConfig,
)
from .corridors import (
    LayoutConfig,
    OrderingPriors,
    _unsplit_corridor_chains,
    extract_corridor_orders,
    layout_corridors,
    record_fine_orders,
)
from .graph import align_along_route_station_terminals
from .gtfs import (
    get_route_metadata,
    get_stop_bounding_box,
    resolve_route_ids,
)
from .log import format_duration
from .route_groups import ResolvedRouteGroups
from .scene import (
    MapScene,
    build_scene,
)
from .stations import StationCatalog, merge_couplet_stations, thin_stations
from .topology import CanonicalEdge
from .trimming import trim_and_collapse_edges
from .util import utm_projector_for_schedule as make_utm_projector

if TYPE_CHECKING:
    from .multiscale import ProvenanceMap

logger = logging.getLogger(__name__)


# Fraction of the pre-classification Route Slot used as the Douglas-Peucker tolerance
# before sort_routes(), matching legacy SimpleMap.__init__ behaviour so Service Level
# widths do not shift tangent directions fed into the ILP.
_ORDERING_SIMPLIFY_SLOT_FACTOR = 0.5
# Minimum non-empty segment length (metres) when re-slicing a simplified unsplit chain.
_MIN_RESLICED_LEN_M = 1e-6


def _simplify_corridors_for_ordering(graph, simplify_tol: float) -> None:
    """Simplify Corridor polylines before ordering, keeping degree-2 level_split chains smooth."""
    non_junc = []
    seen = set()
    for edge in graph.edges:
        if graph.edges[edge]["junction"]:
            continue
        fe = edge if edge[0] <= edge[1] else (edge[1], edge[0])
        if fe not in seen:
            seen.add(fe)
            non_junc.append(fe)
    chains, _ = _unsplit_corridor_chains(graph, non_junc)
    for chain_edges, _, chain_dirs, _, _ in chains:
        if len(chain_edges) == 1:
            fe = chain_edges[0]
            graph.edges[fe]["geom"] = graph.edges[fe]["geom"].simplify(simplify_tol)
            continue
        full_coords: list[tuple[float, float]] = []
        split_pts: list[Point] = []
        for idx, (fe, fwd) in enumerate(zip(chain_edges, chain_dirs)):
            pts = list(graph.edges[fe]["geom"].coords)
            if not fwd:
                pts.reverse()
            if idx == 0:
                full_coords.extend(pts)
            else:
                full_coords.extend(pts[1:])
            if idx < len(chain_edges) - 1:
                split_pts.append(Point(pts[-1]))
        simp_ls = LineString(full_coords).simplify(simplify_tol)
        cuts = [0.0]
        total_len = float(simp_ls.length)
        for pt in split_pts:
            cuts.append(max(cuts[-1], min(total_len, float(simp_ls.project(pt)))))
        cuts.append(total_len)
        sliced: list[LineString] = []
        valid = True
        for i, fwd in enumerate(chain_dirs):
            s0, s1 = cuts[i], cuts[i + 1]
            if s1 - s0 <= _MIN_RESLICED_LEN_M:
                valid = False
                break
            piece = substring(simp_ls, s0, s1)
            if not isinstance(piece, LineString) or len(piece.coords) < 2:
                valid = False
                break
            if not fwd:
                piece = LineString(list(reversed(piece.coords)))
            sliced.append(piece)
        if valid:
            for fe, piece in zip(chain_edges, sliced):
                graph.edges[fe]["geom"] = piece
        else:
            for fe in chain_edges:
                graph.edges[fe]["geom"] = graph.edges[fe]["geom"].simplify(simplify_tol)


def prepare_band_station_catalog(
    station_catalog: StationCatalog,
    config: LayoutConfig,
    stations: StationsConfig,
    drawn_routes: Collection[str],
    *,
    resolved_groups: ResolvedRouteGroups | None = None,
    provenance=None,
    fine_graph=None,
    coarse_graph=None,
    fine_paths=None,
    prev_band_survivors: Collection[str] | None = None,
    manual_station_override: bool = False,
    route_weights: Mapping[str, float] | None = None,
    schedule=None,
    map_routes: Collection[str] | None = None,
) -> StationCatalog:
    """Apply band visibility, Couplet Station Merge, and Station Thinning in order.

    Stations are ranked by all of *map_routes* (the routes drawn in any Zoom Band;
    default: every route in *station_catalog*), not only by this band's *drawn_routes*.
    """
    catalog = station_catalog
    if catalog.stations:
        catalog = catalog.filter_for_band(drawn_routes)
    if provenance is not None and catalog.stations:
        max_thick = max(
            (config.whole_route_line_thickness(r) for r in drawn_routes),
            default=config.standard_line_thickness,
        )
        marker_len_m = (max_thick + 2.0 * config.spacing) * config.pixel_size
        catalog = merge_couplet_stations(
            catalog,
            fine_graph,
            coarse_graph,
            provenance,
            marker_len_m,
            fine_paths=fine_paths,
            schedule=schedule,
        )
    min_spacing_m = (
        float(stations.min_spacing) * config.pixel_size
        if stations.min_spacing is not None
        else None
    )
    eff_weights = route_weights if route_weights is not None else stations.route_weights
    return thin_stations(
        catalog,
        coarse_graph if coarse_graph is not None else fine_graph,
        min_spacing_m,
        priority_names=stations.priority,
        circular_names=stations.circular,
        route_weights=eff_weights,
        resolved_groups=resolved_groups,
        allowed_routes=drawn_routes,
        prev_band_survivors=prev_band_survivors,
        manual_override=manual_station_override,
        interchange_catalog=station_catalog,
        interchange_routes=map_routes,
    )


class SimpleMap():
    def __init__(self, transitGraph, thickness=3, spacing=1, minRadius=3.0,
                 reference_zoom=14.0, maxAngle=20., stationRoutes=None, circularStations=None,
                 alongRouteStations=None, extraStations=None, style=None,
                 directionalSuffixPattern=None, stations: StationsConfig | None = None,
                 route_groups: ResolvedRouteGroups | None = None,
                 band_name: str | None = None,
                 labels: str = "all",
                 shields: str | tuple[str, ...] = "all",
                 order_priors: OrderingPriors | None = None,
                 station_catalog: StationCatalog | None = None,
                 provenance=None,
                 fine_graph=None,
                 coarse_graph=None,
                 fine_paths=None,
                 prev_band_survivors: Collection[str] | None = None,
                 manual_station_override: bool = False,
                 route_weights: Mapping[str, float] | None = None,
                 map_routes: Collection[str] | None = None,
                 corridor_service_levels: Mapping[tuple[CanonicalEdge, str], str] | None = None,
                 corridor_one_way: Collection[tuple[CanonicalEdge, str]] | None = None,
                 route_service_levels: Mapping[str, str] | None = None,
                 service_level_rank: Mapping[str, int] | None = None,
                 route_stopping_patterns: Mapping[str, str] | None = None,
                 service_levels: Sequence[ServiceLevelConfig] | None = None,
                 stop_dots: bool = False):
        self.graph = transitGraph.clone_graph()
        self.corridor_service_levels = corridor_service_levels
        self.route_service_levels = route_service_levels
        self.service_level_rank = service_level_rank
        self.route_stopping_patterns = route_stopping_patterns
        self.service_levels = service_levels
        self.stop_dots = bool(stop_dots)
        self.schedule = transitGraph.schedule
        if style is None:
            style = StyleConfig(
                thickness=thickness,
                spacing=spacing,
                min_radius=minRadius,
                max_angle=maxAngle,
            )
        self.style = style
        self.reference_zoom = float(reference_zoom)
        self.band_name = band_name
        self.label_mode = labels
        route_meta = get_route_metadata(self.schedule)
        self.route_meta = route_meta
        resolved_groups = (
            ResolvedRouteGroups.from_metadata({}, route_meta)
            if route_groups is None
            else route_groups
        )
        if shields == "all":
            self.shield_routes = None
        elif shields == "none":
            self.shield_routes = frozenset()
        else:
            self.shield_routes = resolved_groups.members(tuple(shields))
        self.utm = make_utm_projector(self.schedule)
        bb = get_stop_bounding_box(self.schedule)
        latitude = (bb[0] + bb[2]) / 2.0
        self.config = LayoutConfig.from_style(
            style,
            route_meta,
            latitude,
            reference_zoom=self.reference_zoom,
            route_groups=route_groups,
            service_levels=service_levels,
            route_service_levels=route_service_levels,
            corridor_service_levels=corridor_service_levels,
            corridor_one_way=corridor_one_way,
        )
        if stations is None:
            stations = StationsConfig(
                routes=(),
                extra=(
                    tuple(str(s).strip() for s in extraStations if str(s).strip())
                    if extraStations
                    else ()
                ),
                circular=(
                    tuple(str(name).strip() for name in circularStations if str(name).strip())
                    if circularStations
                    else ()
                ),
                along_route=(
                    tuple(str(name).strip() for name in alongRouteStations if str(name).strip())
                    if alongRouteStations
                    else ()
                ),
                directional_suffix_pattern=(
                    directionalSuffixPattern
                    if directionalSuffixPattern is not None
                    else DEFAULT_STATION_DIR_PATTERN
                ),
            )
            self.stations = stations
            self.stationRoutes = (
                tuple(resolve_route_ids(self.schedule, [str(r) for r in stationRoutes]))
                if stationRoutes
                else ()
            )
            base_catalog = (
                station_catalog
                if station_catalog is not None
                else StationCatalog.from_schedule(
                    self.schedule,
                    self.utm,
                    station_routes=self.stationRoutes,
                    extra_stations=stations.extra,
                    directional_suffix_pattern=stations.directional_suffix_pattern,
                    connecting_bus_suffix_pattern=stations.connecting_bus_suffix_pattern,
                )
            )
        else:
            self.stations = stations
            self.stationRoutes = (
                tuple(sorted(resolved_groups.members(stations.routes)))
                if stations.routes
                else ()
            )
            base_catalog = (
                station_catalog
                if station_catalog is not None
                else StationCatalog.from_config(
                    self.schedule,
                    self.utm,
                    self.stations,
                    route_groups=resolved_groups,
                )
            )
        drawn_routes = {
            r
            for edge in self.graph.edges
            if not self.graph.edges[edge]["junction"]
            for r in self.graph.edges[edge]["routes"]
        }
        self.station_catalog = prepare_band_station_catalog(
            base_catalog,
            self.config,
            self.stations,
            drawn_routes,
            resolved_groups=resolved_groups,
            provenance=provenance,
            fine_graph=fine_graph,
            coarse_graph=coarse_graph,
            fine_paths=fine_paths,
            prev_band_survivors=prev_band_survivors,
            manual_station_override=manual_station_override,
            route_weights=route_weights,
            schedule=self.schedule,
            map_routes=map_routes,
        )
        self.surviving_station_names: tuple[str, ...] = tuple(
            st.name for st in self.station_catalog.stations
        )
        self.extraStations = self.stations.extra
        self.circularStations = {name.strip().lower() for name in self.stations.circular if name.strip()}
        self.alongRouteStations = {name.strip().lower() for name in self.stations.along_route if name.strip()}
        self.route_colors = self.config.route_colors
        self.pixelSize = self.config.pixel_size
        self.thickness = self.config.thickness
        self.spacing = self.config.spacing
        self.totalThickness = self.config.standard_slot
        self.minRadius = self.config.min_radius
        self.maxAngle = self.config.max_angle

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                self.graph.edges[edge]['sequence'] = []
                self.graph.edges[edge]['width'] = 0
        # Simplify using the pre-classification Route Slot so Service Level widths do not
        # alter tangent directions fed into sort_routes() (preserving route order parity
        # with classification off for the same set of routes).
        ordering_slot = (
            self.style.thickness + self.config.spacing
        ) * self.config.pixel_size
        _simplify_corridors_for_ordering(
            self.graph, ordering_slot * _ORDERING_SIMPLIFY_SLOT_FACTOR
        )
        if self.station_catalog.stations and self.alongRouteStations:
            effective_along = set(self.alongRouteStations)
            for st in self.station_catalog.stations:
                if any(part.strip().lower() in self.alongRouteStations for part in st.merged_names):
                    effective_along.add(st.name.strip().lower())
            align_along_route_station_terminals(
                self.graph, self.station_catalog, effective_along
            )
        self.order_priors = order_priors
        layout_corridors(
            self.graph,
            self.config,
            order_priors=order_priors,
            station_catalog=self.station_catalog,
        )
        self.corridor_orders = extract_corridor_orders(self.graph)
        t_trim = time.perf_counter()
        trim_and_collapse_edges(self.graph, self.config)
        logger.debug(
            "Trimmed and collapsed edges (%s)",
            format_duration(time.perf_counter() - t_trim),
        )

    def record_fine_orders(
        self,
        prior_fine_orders: dict[CanonicalEdge, dict[tuple[str, str], int]],
        *,
        provenance: ProvenanceMap | None = None,
        fine_edge_routes: Mapping[CanonicalEdge, Collection[str]] | None = None,
        fine_graph=None,
    ) -> None:
        """Record solved corridor pairwise orders onto *prior_fine_orders* keyed by ``G_fine`` edges."""
        eff_prov = (
            provenance
            if provenance is not None
            else (self.order_priors.provenance if self.order_priors is not None else None)
        )
        eff_routes = (
            fine_edge_routes
            if fine_edge_routes is not None
            else (
                self.order_priors.fine_edge_routes
                if self.order_priors is not None
                else None
            )
        )
        eff_graph = (
            fine_graph
            if fine_graph is not None
            else (self.order_priors.fine_graph if self.order_priors is not None else None)
        )
        record_fine_orders(
            prior_fine_orders,
            self.corridor_orders,
            eff_prov,
            fine_edge_routes=eff_routes,
            fine_graph=eff_graph,
        )

    def build_scene(self, preferred_label_sides: Mapping[str, str] | None = None) -> MapScene:
        """Build the planar (UTM) MapScene with strokes, junctions, stations, shields, and labels."""
        t_scene = time.perf_counter()
        stop_records = None
        if self.stop_dots and self.route_stopping_patterns:
            from .config import LIMITED_STOP_EXPRESS_PATTERN
            from .stop_dots import extract_stop_records

            express_routes = [
                r
                for r, pattern in self.route_stopping_patterns.items()
                if pattern == LIMITED_STOP_EXPRESS_PATTERN
            ]
            if express_routes:
                stop_records = extract_stop_records(
                    self.schedule, self.utm, express_routes
                )
        scene = build_scene(
            self.graph,
            self.config,
            self.utm,
            station_catalog=self.station_catalog,
            stations=self.stations,
            route_metadata=self.route_meta,
            shield_routes=self.shield_routes,
            shield_style=self.style.route_shield,
            label_style=self.style.station_label,
            label_mode=self.label_mode,
            preferred_label_sides=preferred_label_sides,
            band_name=self.band_name,
            corridor_service_levels=self.corridor_service_levels,
            route_service_levels=self.route_service_levels,
            service_level_rank=self.service_level_rank,
            route_stopping_patterns=self.route_stopping_patterns,
            service_levels=self.service_levels,
            route_order=self.style.route_order,
            stop_dots_enabled=self.stop_dots,
            stops=stop_records,
        )
        scene.band_name = self.band_name
        scene.reference_zoom = self.reference_zoom
        scene.pixel_size = self.config.pixel_size
        logger.debug(
            "Built scene: %d strokes, %d junctions, %d stations, %d labels, %d shields (%s)",
            len(scene.strokes),
            len(scene.junctions),
            len(scene.stations),
            len(scene.labels),
            len(scene.shields),
            format_duration(time.perf_counter() - t_scene),
        )
        return scene

    def renderAsJson(self, filename):
        data = self.build_scene().to_geojson()
        with open(filename, "w") as fp:
            json.dump(data, fp)
