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
from .stations import StationCatalog
from .topology import CanonicalEdge
from .trimming import trim_and_collapse_edges
from .util import utm_projector_for_schedule as make_utm_projector

if TYPE_CHECKING:
    from .multiscale import ProvenanceMap


class SimpleMap():
    def __init__(self, transitGraph, thickness=3, spacing=1, minRadius=3.0,
                 reference_zoom=14.0, maxAngle=20., stationRoutes=None, circularStations=None,
                 alongRouteStations=None, extraStations=None, style=None,
                 directionalSuffixPattern=None, stations: StationsConfig | None = None,
                 route_groups: ResolvedRouteGroups | None = None,
                 band_name: str | None = None,
                 shields: str | tuple[str, ...] = "all",
                 order_priors: OrderingPriors | None = None):
        self.graph = transitGraph.clone_graph()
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
            self.station_catalog = StationCatalog.from_schedule(
                self.schedule,
                self.utm,
                station_routes=self.stationRoutes,
                extra_stations=stations.extra,
                directional_suffix_pattern=stations.directional_suffix_pattern,
                connecting_bus_suffix_pattern=stations.connecting_bus_suffix_pattern,
            )
        else:
            self.stations = stations
            self.stationRoutes = (
                tuple(sorted(resolved_groups.members(stations.routes)))
                if stations.routes
                else ()
            )
            self.station_catalog = StationCatalog.from_config(
                self.schedule,
                self.utm,
                self.stations,
                route_groups=resolved_groups,
            )
        self.extraStations = self.stations.extra
        self.circularStations = {name.strip().lower() for name in self.stations.circular if name.strip()}
        self.alongRouteStations = {name.strip().lower() for name in self.stations.along_route if name.strip()}
        bb = get_stop_bounding_box(self.schedule)
        latitude = (bb[0] + bb[2]) / 2.0
        self.config = LayoutConfig.from_style(
            style,
            route_meta,
            latitude,
            reference_zoom=self.reference_zoom,
            route_groups=route_groups,
        )
        self.route_colors = self.config.route_colors
        self.pixelSize = self.config.pixel_size
        self.thickness = self.config.thickness
        self.spacing = self.config.spacing
        self.totalThickness = self.config.total_thickness
        self.minRadius = self.config.min_radius
        self.maxAngle = self.config.max_angle

        for edge in self.graph.edges:
            if not self.graph.edges[edge]['junction']:
                self.graph.edges[edge]['sequence'] = []
                self.graph.edges[edge]['width'] = 0
                self.graph.edges[edge]['geom'] = self.graph.edges[edge]['geom'].simplify(self.config.total_thickness / 2.)
        if self.stationRoutes and self.alongRouteStations:
            align_along_route_station_terminals(
                self.graph, self.station_catalog, self.alongRouteStations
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

    def build_scene(self) -> MapScene:
        """Build the planar (UTM) MapScene containing Route Strokes, Junction Curves, Station Markers, and Route Shields."""
        scene = build_scene(
            self.graph,
            self.config,
            self.utm,
            station_catalog=self.station_catalog,
            stations=self.stations,
            route_metadata=self.route_meta,
            shield_routes=self.shield_routes,
            shield_style=self.style.route_shield,
            band_name=self.band_name,
        )
        scene.band_name = self.band_name
        scene.reference_zoom = self.reference_zoom
        scene.pixel_size = self.config.pixel_size
        return scene

    def renderAsJson(self, filename):
        data = self.build_scene().to_geojson()
        with open(filename, "w") as fp:
            json.dump(data, fp)
