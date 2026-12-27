"""Schematic transit map orchestration: connects TransitGraph, layout stages, and MapScene."""
from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

from .config import DEFAULT_STATION_DIR_PATTERN, StationsConfig, StyleConfig
from .corridors import (
    LayoutConfig,
    OrderingPriors,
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
                 route_service_levels: Mapping[str, str] | None = None,
                 service_level_rank: Mapping[str, int] | None = None,
                 route_stopping_patterns: Mapping[str, str] | None = None):
        self.graph = transitGraph.clone_graph()
        self.corridor_service_levels = corridor_service_levels
        self.route_service_levels = route_service_levels
        self.service_level_rank = service_level_rank
        self.route_stopping_patterns = route_stopping_patterns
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
                self.graph.edges[edge]['geom'] = self.graph.edges[edge]['geom'].simplify(self.config.standard_slot / 2.)
        if self.station_catalog.stations and self.alongRouteStations:
            effective_along = set(self.alongRouteStations)
            for st in self.station_catalog.stations:
                if any(part.strip().lower() in self.alongRouteStations for part in st.merged_names):
                    effective_along.add(st.name.strip().lower())
            align_along_route_station_terminals(
                self.graph, self.station_catalog, effective_along
            )
        self.order_priors = order_priors
        layout_corridors(self.graph, self.config, order_priors=order_priors)
        self.corridor_orders = extract_corridor_orders(self.graph)
        trim_and_collapse_edges(self.graph, self.config)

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
        )
        scene.band_name = self.band_name
        scene.reference_zoom = self.reference_zoom
        scene.pixel_size = self.config.pixel_size
        return scene

    def renderAsJson(self, filename):
        data = self.build_scene().to_geojson()
        with open(filename, "w") as fp:
            json.dump(data, fp)
