"""Declarative TOML configuration schema and strict loader for jarrett."""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from .route_groups import (
    ALL_ROUTES_GROUP,
    RouteGroupConfig,
    validate_route_groups,
)

DEFAULT_CONFIG_FILENAME = "jarrett.toml"
DEFAULT_STATION_DIR_PATTERN = (
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$"
)
DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN = (
    r"\s*(?:\(\s*bus\s*\)|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?"
    r"|Bus\s+Terminal|Terminal(?:\s+\d+)?|Bus|GO(?:/UP)?))\s*$"
)
_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_VALID_LABEL_MODES = frozenset({"all", "priority", "none"})
_TOPOLOGY_DIM_FIELDS = (
    "thickness",
    "min_inner_perimeter",
    "scope",
    "merge_gap",
    "increment",
)
_NONNEG_DIM_FIELDS = frozenset({"merge_gap"})


class ConfigError(ValueError):
    """Raised when a jarrett TOML configuration file is malformed or invalid."""


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _resolve_path(value: str, base_dir: Path | None) -> str:
    if base_dir is None or _is_url(value):
        return value
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return os.path.normpath(str(base_dir / path))


def _check_keys(table: Mapping[str, object], allowed: set[str], section: str) -> None:
    unknown = sorted(set(table.keys()) - allowed)
    if unknown:
        joined = ", ".join(repr(k) for k in unknown)
        raise ConfigError(f"Unknown key(s) {joined} in {section}")


def _expect_table(value: object, section: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"Expected a table for {section}, got {type(value).__name__}")
    return value


def _expect_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"Expected a string for {name}, got {type(value).__name__}")
    return value


def _expect_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Expected a boolean for {name}, got {type(value).__name__}")
    return value


def _expect_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Expected an integer for {name}, got {type(value).__name__}")
    return value


def _expect_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Expected a number for {name}, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"Expected a finite number for {name}, got {value!r}")
    return result


def _expect_positive_float(value: object, name: str) -> float:
    result = _expect_float(value, name)
    if result <= 0:
        raise ConfigError(f"{name} must be positive, got {result!r}")
    return result


def _expect_nonneg_float(value: object, name: str) -> float:
    result = _expect_float(value, name)
    if result < 0:
        raise ConfigError(f"{name} must be non-negative, got {result!r}")
    return result


def _expect_str_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"Expected a list of strings for {name}")
    return tuple(value)


def _expect_int_tuple(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(
        not isinstance(v, bool) and isinstance(v, int) for v in value
    ):
        raise ConfigError(f"Expected a list of integers for {name}")
    return tuple(value)


def _expect_str_dict(value: object, name: str) -> dict[str, str]:
    table = _expect_table(value, name)
    result: dict[str, str] = {}
    for k, v in table.items():
        if not isinstance(k, str):
            raise ConfigError(f"Expected string keys in {name}")
        result[k] = _expect_str(v, f"{name}.{k}")
    return result


def _expect_float_dict(value: object, name: str, *, allow_zero: bool = True) -> dict[str, float]:
    table = _expect_table(value, name)
    result: dict[str, float] = {}
    for k, v in table.items():
        if not isinstance(k, str):
            raise ConfigError(f"Expected string keys in {name}")
        result[k] = (
            _expect_nonneg_float(v, f"{name}.{k}")
            if allow_zero
            else _expect_positive_float(v, f"{name}.{k}")
        )
    return result


def _normalize_hex_bare(value: object, name: str) -> str:
    s = _expect_str(value, name).strip()
    if not _HEX_COLOR_RE.match(s):
        raise ConfigError(f"Expected a 6-digit hex color for {name}, got {value!r}")
    return s.lstrip("#")


def _normalize_hex_hash(value: object, name: str) -> str:
    return "#" + _normalize_hex_bare(value, name)


def _validate_regex(pattern: str, name: str) -> str:
    try:
        re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ConfigError(f"Invalid regex in {name}: {exc}") from exc
    return pattern


@dataclass(frozen=True)
class Dimension:
    """A spatial parameter expressed in either screen pixels (``"px"``) or ground metres (``"m"``)."""

    value: float
    unit: str = "px"

    def __post_init__(self) -> None:
        if self.unit not in ("px", "m"):
            raise ConfigError(f"Dimension unit must be 'px' or 'm', got {self.unit!r}")
        if not math.isfinite(self.value):
            raise ConfigError(f"Dimension value must be finite, got {self.value!r}")

    def to_metres(self, pixel_size: float) -> float:
        """Convert this dimension to ground metres at *pixel_size* (m/px)."""
        if self.unit == "m":
            return float(self.value)
        return float(self.value) * float(pixel_size)


@dataclass(frozen=True)
class RoundaboutFilter:
    """Property-matching rules for selecting roundabout features from a roads GeoJSON."""

    include: tuple[dict[str, object], ...] = ()
    exclude: tuple[dict[str, object], ...] = ()

    def matches(self, props: Mapping[str, object]) -> bool:
        """Return True if *props* is not excluded and satisfies at least one include matcher."""
        for rule in self.exclude:
            if rule and all(props.get(k) == v for k, v in rule.items()):
                return False
        if not self.include:
            return True
        return any(
            bool(rule) and all(props.get(k) == v for k, v in rule.items())
            for rule in self.include
        )


@dataclass(frozen=True)
class InputsConfig:
    """Input GTFS feeds, optional shape exclusions, and optional municipal roads GeoJSON."""

    feeds: tuple[str, ...] = ()
    exclude_shapes: tuple[str, ...] = ()
    roads: str | None = None
    roundabouts: RoundaboutFilter = field(default_factory=RoundaboutFilter)
    download_timeout: int = 60


@dataclass(frozen=True)
class PackagerConfig:
    """Options passed to the tile packager backend (e.g. ``tippecanoe``)."""

    detail: int = 12


@dataclass(frozen=True)
class OverlayConfig:
    """Options for the generated MapLibre overlay spec JSON."""

    path: str | None = None
    basemap: str = "positron"
    glyphs_fallback: str | None = None
    before_layer: str | None = None
    hide_basemap_transit: bool = True


@dataclass(frozen=True)
class OutputConfig:
    """Multi-zoom PMTiles and/or single-band GeoJSON output settings."""

    pmtiles: str | None = None
    geojson: str | None = None
    max_tile_zoom: int = 15
    packager: PackagerConfig = field(default_factory=PackagerConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)


@dataclass(frozen=True)
class CacheConfig:
    """Local cache directories for Road Topology artifacts and downloaded GTFS archives."""

    topology_dir: str = ".topology_cache"
    gtfs_dir: str = ".gtfs_cache"


@dataclass(frozen=True)
class ResolvedTopologyConfig:
    """Road Topology parameters resolved to ground metres (``turn_threshold`` in degrees)."""

    thickness: float
    min_inner_perimeter: float
    turn_threshold: float
    scope: float
    merge_gap: float
    increment: float


@dataclass(frozen=True)
class TopologyConfig:
    """Parameters for Road Topology construction and GTFS shape map-matching."""

    thickness: Dimension = field(default_factory=lambda: Dimension(2.3, "px"))
    min_inner_perimeter: Dimension = field(default_factory=lambda: Dimension(43.0, "px"))
    turn_threshold: float = 10.0
    scope: Dimension = field(default_factory=lambda: Dimension(10.0, "px"))
    merge_gap: Dimension = field(default_factory=lambda: Dimension(5.8, "px"))
    increment: Dimension = field(default_factory=lambda: Dimension(14.5, "px"))

    def resolve_metres(self, pixel_size: float) -> ResolvedTopologyConfig:
        """Convert all spatial parameters to ground metres at *pixel_size* (m/px)."""
        return ResolvedTopologyConfig(
            thickness=self.thickness.to_metres(pixel_size),
            min_inner_perimeter=self.min_inner_perimeter.to_metres(pixel_size),
            turn_threshold=float(self.turn_threshold),
            scope=self.scope.to_metres(pixel_size),
            merge_gap=self.merge_gap.to_metres(pixel_size),
            increment=self.increment.to_metres(pixel_size),
        )


@dataclass(frozen=True)
class GraphConfig:
    """TransitGraph construction options, including manual Interline pairs."""

    manual_interlines: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StationsConfig:
    """Station Catalog selection, placement, and Station Thinning options."""

    routes: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    circular: tuple[str, ...] = ()
    along_route: tuple[str, ...] = ()
    directional_suffix_pattern: str = DEFAULT_STATION_DIR_PATTERN
    connecting_bus_suffix_pattern: str = DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN
    min_spacing: float | None = None
    priority: tuple[str, ...] = ()
    route_weights: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StationMarkerStyle:
    """Visual styling for Station Marker polygons."""

    stroke_color: str = "#1e293b"
    stroke_width: float = 2.0
    stroke_opacity: float = 1.0
    fill_color: str = "#ffffff"
    fill_opacity: float = 1.0


@dataclass(frozen=True)
class BandStationMarkerOverride:
    """Partial per-band override for ``[style.station_marker]``."""

    stroke_color: str | None = None
    stroke_width: float | None = None
    stroke_opacity: float | None = None
    fill_color: str | None = None
    fill_opacity: float | None = None


@dataclass(frozen=True)
class StationLabelStyle:
    """Label formatting and provisional MapLibre typography settings."""

    strip_patterns: tuple[str, ...] = ()
    name_overrides: Mapping[str, str] = field(default_factory=dict)
    font_size: float = 11.0
    hub_font_size: float = 13.0
    text_color: str = "#1e293b"
    halo_color: str = "#ffffff"
    halo_width: float = 1.5
    max_width: float = 10.0


@dataclass(frozen=True)
class RouteShieldStyle:
    """Route Shield text overrides and provisional MapLibre styling settings."""

    label_overrides: Mapping[str, str] = field(default_factory=dict)
    font_size: float = 10.0
    spacing: float = 300.0
    casing_color: str = "#ffffff"
    casing_width: float = 1.0
    padding: float = 2.0


@dataclass(frozen=True)
class RouteStyleRule:
    """A declarative Route Style Rule applying styling to routes in one or more Route Groups."""

    groups: tuple[str, ...] = ()
    width: float | None = None
    width_multiplier: float | None = None
    color: str | None = None


@dataclass(frozen=True)
class StyleConfig:
    """Visual layout, stroke styling, Station Marker/Label/Shield styling, and Route Style Rules."""

    thickness: float = 3.0
    spacing: float = 1.0
    min_radius: float = 3.0
    max_angle: float = 20.0
    fallback_color: str = "666666"
    station_marker: StationMarkerStyle = field(default_factory=StationMarkerStyle)
    station_label: StationLabelStyle = field(default_factory=StationLabelStyle)
    route_shield: RouteShieldStyle = field(default_factory=RouteShieldStyle)
    route_rules: tuple[RouteStyleRule, ...] = ()


@dataclass(frozen=True)
class BandStyleOverride:
    """Partial per-band override for ``[style]`` scalar layout keys and ``station_marker``."""

    thickness: float | None = None
    spacing: float | None = None
    min_radius: float | None = None
    max_angle: float | None = None
    station_marker: BandStationMarkerOverride | None = None


@dataclass(frozen=True)
class BandStationsOverride:
    """Partial per-band override for ``[stations]``."""

    routes: tuple[str, ...] | None = None
    extra: tuple[str, ...] | None = None
    circular: tuple[str, ...] | None = None
    along_route: tuple[str, ...] | None = None
    min_spacing: float | None = None
    priority: tuple[str, ...] | None = None
    route_weights: Mapping[str, float] | None = None


@dataclass(frozen=True)
class BandTopologyOverride:
    """Partial per-band override for ``[topology]`` (accepts px defaults or ``_m`` overrides)."""

    thickness: Dimension | None = None
    min_inner_perimeter: Dimension | None = None
    turn_threshold: float | None = None
    scope: Dimension | None = None
    merge_gap: Dimension | None = None
    increment: Dimension | None = None


@dataclass(frozen=True)
class BandConfig:
    """Declarative definition of a contiguous MapLibre Zoom Band."""

    min_zoom: int
    max_zoom: int
    reference_zoom: float
    name: str = ""
    routes: tuple[str, ...] = (ALL_ROUTES_GROUP,)
    labels: str = "all"
    shields: str | tuple[str, ...] = "all"
    style: BandStyleOverride = field(default_factory=BandStyleOverride)
    stations: BandStationsOverride = field(default_factory=BandStationsOverride)
    topology: BandTopologyOverride = field(default_factory=BandTopologyOverride)

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", f"z{self.min_zoom}-{self.max_zoom}")


@dataclass(frozen=True)
class ResolvedBandConfig:
    """Effective style, station, and topology settings for a single Zoom Band."""

    band: BandConfig
    style: StyleConfig
    stations: StationsConfig
    topology: TopologyConfig


DEFAULT_BANDS: tuple[BandConfig, ...] = (
    BandConfig(name="z7-9", min_zoom=7, max_zoom=9, reference_zoom=8.0),
    BandConfig(name="z9-11", min_zoom=9, max_zoom=11, reference_zoom=10.0),
    BandConfig(name="z11-13", min_zoom=11, max_zoom=13, reference_zoom=12.0),
    BandConfig(name="z13-17", min_zoom=13, max_zoom=17, reference_zoom=14.0),
)


@dataclass(frozen=True)
class JarrettConfig:
    """Top-level configuration for a jarrett multi-zoom map generation run."""

    inputs: InputsConfig = field(default_factory=InputsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    route_groups: Mapping[str, RouteGroupConfig] = field(default_factory=dict)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    stations: StationsConfig = field(default_factory=StationsConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    bands: tuple[BandConfig, ...] = DEFAULT_BANDS

    def resolve_band(self, band: BandConfig | str) -> ResolvedBandConfig:
        """Resolve *band* (instance or band name) with top-level defaults inherited."""
        if isinstance(band, str):
            target = next((b for b in self.bands if b.name == band), None)
            if target is None:
                available = ", ".join(b.name for b in self.bands)
                raise ConfigError(
                    f"Unknown band {band!r}. Configured bands: {available}"
                )
        else:
            target = band

        marker = self.style.station_marker
        if target.style.station_marker is not None:
            m_ov = target.style.station_marker
            marker_updates: dict[str, object] = {}
            for key in (
                "stroke_color",
                "stroke_width",
                "stroke_opacity",
                "fill_color",
                "fill_opacity",
            ):
                val = getattr(m_ov, key)
                if val is not None:
                    marker_updates[key] = val
            if marker_updates:
                marker = replace(marker, **marker_updates)

        style_updates: dict[str, object] = {"station_marker": marker}
        for key in ("thickness", "spacing", "min_radius", "max_angle"):
            val = getattr(target.style, key)
            if val is not None:
                style_updates[key] = val
        resolved_style = replace(self.style, **style_updates)

        station_updates: dict[str, object] = {}
        for key in (
            "routes",
            "extra",
            "circular",
            "along_route",
            "min_spacing",
            "priority",
            "route_weights",
        ):
            val = getattr(target.stations, key)
            if val is not None:
                station_updates[key] = val
        resolved_stations = (
            replace(self.stations, **station_updates) if station_updates else self.stations
        )

        topo_updates: dict[str, object] = {}
        for key in (*_TOPOLOGY_DIM_FIELDS, "turn_threshold"):
            val = getattr(target.topology, key)
            if val is not None:
                topo_updates[key] = val
        resolved_topo = (
            replace(self.topology, **topo_updates) if topo_updates else self.topology
        )

        return ResolvedBandConfig(
            band=target,
            style=resolved_style,
            stations=resolved_stations,
            topology=resolved_topo,
        )


def _parse_matcher_list(value: object, name: str) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list) or not all(isinstance(v, Mapping) for v in value):
        raise ConfigError(f"Expected a list of tables for {name}")
    result: list[dict[str, object]] = []
    for idx, entry in enumerate(value):
        if not entry:
            raise ConfigError(f"Empty property matcher at {name}[{idx}]")
        result.append(dict(entry))
    return tuple(result)


def _parse_inputs(raw: Mapping[str, object], base_dir: Path | None) -> InputsConfig:
    _check_keys(
        raw,
        {"feeds", "exclude_shapes", "roads", "roundabouts", "download_timeout"},
        "[inputs]",
    )
    feeds = tuple(
        _resolve_path(f, base_dir)
        for f in _expect_str_tuple(raw.get("feeds", []), "inputs.feeds")
    )
    exclude_shapes = _expect_str_tuple(
        raw.get("exclude_shapes", []), "inputs.exclude_shapes"
    )
    roads_raw = raw.get("roads")
    roads = (
        _resolve_path(_expect_str(roads_raw, "inputs.roads"), base_dir)
        if roads_raw is not None
        else None
    )
    timeout = _expect_int(raw.get("download_timeout", 60), "inputs.download_timeout")
    if timeout <= 0:
        raise ConfigError("inputs.download_timeout must be positive")

    roundabouts = RoundaboutFilter()
    if "roundabouts" in raw:
        rb_raw = _expect_table(raw["roundabouts"], "[inputs.roundabouts]")
        _check_keys(rb_raw, {"include", "exclude"}, "[inputs.roundabouts]")
        roundabouts = RoundaboutFilter(
            include=_parse_matcher_list(
                rb_raw.get("include", []), "inputs.roundabouts.include"
            ),
            exclude=_parse_matcher_list(
                rb_raw.get("exclude", []), "inputs.roundabouts.exclude"
            ),
        )

    return InputsConfig(
        feeds=feeds,
        exclude_shapes=exclude_shapes,
        roads=roads,
        roundabouts=roundabouts,
        download_timeout=timeout,
    )


def _parse_output(raw: Mapping[str, object], base_dir: Path | None) -> OutputConfig:
    _check_keys(
        raw,
        {"pmtiles", "geojson", "max_tile_zoom", "packager", "overlay"},
        "[output]",
    )
    pmtiles_raw = raw.get("pmtiles")
    pmtiles = (
        _resolve_path(_expect_str(pmtiles_raw, "output.pmtiles"), base_dir)
        if pmtiles_raw is not None
        else None
    )
    geojson_raw = raw.get("geojson")
    geojson = (
        _resolve_path(_expect_str(geojson_raw, "output.geojson"), base_dir)
        if geojson_raw is not None
        else None
    )
    max_tile_zoom = _expect_int(raw.get("max_tile_zoom", 15), "output.max_tile_zoom")
    if max_tile_zoom < 0:
        raise ConfigError("output.max_tile_zoom must be non-negative")

    packager = PackagerConfig()
    if "packager" in raw:
        pk_raw = _expect_table(raw["packager"], "[output.packager]")
        _check_keys(pk_raw, {"detail"}, "[output.packager]")
        detail = _expect_int(pk_raw.get("detail", 12), "output.packager.detail")
        if detail < 1:
            raise ConfigError("output.packager.detail must be >= 1")
        packager = PackagerConfig(detail=detail)

    overlay = OverlayConfig()
    if "overlay" in raw:
        ov_raw = _expect_table(raw["overlay"], "[output.overlay]")
        _check_keys(
            ov_raw,
            {"path", "basemap", "glyphs_fallback", "before_layer", "hide_basemap_transit"},
            "[output.overlay]",
        )
        ov_path_raw = ov_raw.get("path")
        ov_path = (
            _resolve_path(_expect_str(ov_path_raw, "output.overlay.path"), base_dir)
            if ov_path_raw is not None
            else None
        )
        glyphs_raw = ov_raw.get("glyphs_fallback")
        glyphs_fallback = (
            _expect_str(glyphs_raw, "output.overlay.glyphs_fallback")
            if glyphs_raw is not None
            else None
        )
        before_raw = ov_raw.get("before_layer")
        before_layer = (
            _expect_str(before_raw, "output.overlay.before_layer")
            if before_raw is not None
            else None
        )
        overlay = OverlayConfig(
            path=ov_path,
            basemap=_expect_str(ov_raw.get("basemap", "positron"), "output.overlay.basemap"),
            glyphs_fallback=glyphs_fallback,
            before_layer=before_layer,
            hide_basemap_transit=_expect_bool(
                ov_raw.get("hide_basemap_transit", True),
                "output.overlay.hide_basemap_transit",
            ),
        )

    return OutputConfig(
        pmtiles=pmtiles,
        geojson=geojson,
        max_tile_zoom=max_tile_zoom,
        packager=packager,
        overlay=overlay,
    )


def _parse_cache(raw: Mapping[str, object], base_dir: Path | None) -> CacheConfig:
    if "topology_file" in raw:
        raise ConfigError(
            "Legacy key 'cache.topology_file' has been removed. "
            "Replace it with 'cache.topology_dir' (e.g. topology_dir = \".topology_cache\")."
        )
    _check_keys(raw, {"topology_dir", "gtfs_dir"}, "[cache]")
    topology_dir = _resolve_path(
        _expect_str(raw.get("topology_dir", ".topology_cache"), "cache.topology_dir"),
        base_dir,
    )
    gtfs_dir = _resolve_path(
        _expect_str(raw.get("gtfs_dir", ".gtfs_cache"), "cache.gtfs_dir"),
        base_dir,
    )
    return CacheConfig(topology_dir=topology_dir, gtfs_dir=gtfs_dir)


def _parse_route_groups(raw: Mapping[str, object]) -> dict[str, RouteGroupConfig]:
    groups: dict[str, RouteGroupConfig] = {}
    for name, value in raw.items():
        if not isinstance(name, str):
            raise ConfigError("Route Group names under [route_groups] must be strings")
        section = f"[route_groups.{name}]"
        table = _expect_table(value, section)
        _check_keys(
            table,
            {
                "routes",
                "route_types",
                "include",
                "exclude",
                "exclude_routes",
                "exclude_route_types",
            },
            section,
        )
        groups[name] = RouteGroupConfig(
            routes=_expect_str_tuple(table.get("routes", []), f"{section}.routes"),
            route_types=_expect_int_tuple(
                table.get("route_types", []), f"{section}.route_types"
            ),
            include=_expect_str_tuple(table.get("include", []), f"{section}.include"),
            exclude=_expect_str_tuple(table.get("exclude", []), f"{section}.exclude"),
            exclude_routes=_expect_str_tuple(
                table.get("exclude_routes", []), f"{section}.exclude_routes"
            ),
            exclude_route_types=_expect_int_tuple(
                table.get("exclude_route_types", []), f"{section}.exclude_route_types"
            ),
        )
    validate_route_groups(groups)
    return groups


def _parse_dimension_fields(
    raw: Mapping[str, object],
    section: str,
) -> dict[str, Dimension]:
    allowed = {"turn_threshold"}
    for key in _TOPOLOGY_DIM_FIELDS:
        allowed.add(key)
        allowed.add(f"{key}_m")
    _check_keys(raw, allowed, section)

    parsed: dict[str, Dimension] = {}
    for key in _TOPOLOGY_DIM_FIELDS:
        m_key = f"{key}_m"
        has_px = key in raw
        has_m = m_key in raw
        if has_px and has_m:
            raise ConfigError(
                f"Cannot specify both {key!r} and {m_key!r} in {section}"
            )
        if has_px:
            val = (
                _expect_nonneg_float(raw[key], f"{section}.{key}")
                if key in _NONNEG_DIM_FIELDS
                else _expect_positive_float(raw[key], f"{section}.{key}")
            )
            parsed[key] = Dimension(val, "px")
        elif has_m:
            val = (
                _expect_nonneg_float(raw[m_key], f"{section}.{m_key}")
                if key in _NONNEG_DIM_FIELDS
                else _expect_positive_float(raw[m_key], f"{section}.{m_key}")
            )
            parsed[key] = Dimension(val, "m")
    return parsed


def _parse_topology(raw: Mapping[str, object]) -> TopologyConfig:
    dims = _parse_dimension_fields(raw, "[topology]")
    defaults = TopologyConfig()
    kwargs: dict[str, object] = {
        key: dims.get(key, getattr(defaults, key)) for key in _TOPOLOGY_DIM_FIELDS
    }
    kwargs["turn_threshold"] = _expect_positive_float(
        raw.get("turn_threshold", defaults.turn_threshold),
        "topology.turn_threshold",
    )
    return TopologyConfig(**kwargs)


def _parse_band_topology(raw: Mapping[str, object], section: str) -> BandTopologyOverride:
    dims = _parse_dimension_fields(raw, section)
    turn_threshold = (
        _expect_positive_float(raw["turn_threshold"], f"{section}.turn_threshold")
        if "turn_threshold" in raw
        else None
    )
    return BandTopologyOverride(
        thickness=dims.get("thickness"),
        min_inner_perimeter=dims.get("min_inner_perimeter"),
        turn_threshold=turn_threshold,
        scope=dims.get("scope"),
        merge_gap=dims.get("merge_gap"),
        increment=dims.get("increment"),
    )


def _parse_graph(raw: Mapping[str, object]) -> GraphConfig:
    _check_keys(raw, {"manual_interlines"}, "[graph]")
    pairs_raw = raw.get("manual_interlines", [])
    if not isinstance(pairs_raw, list):
        raise ConfigError(
            "Expected a list of [route_a, route_b] pairs for graph.manual_interlines"
        )
    pairs: list[tuple[str, str]] = []
    for idx, pair in enumerate(pairs_raw):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(r, str) and r.strip() for r in pair)
        ):
            raise ConfigError(
                "Expected a 2-element list of non-empty route strings at "
                f"graph.manual_interlines[{idx}]"
            )
        pairs.append((pair[0].strip(), pair[1].strip()))
    return GraphConfig(manual_interlines=tuple(pairs))


def _parse_stations(raw: Mapping[str, object]) -> StationsConfig:
    _check_keys(
        raw,
        {
            "routes",
            "extra",
            "circular",
            "along_route",
            "directional_suffix_pattern",
            "connecting_bus_suffix_pattern",
            "min_spacing",
            "priority",
            "route_weights",
        },
        "[stations]",
    )
    dir_pattern = _validate_regex(
        _expect_str(
            raw.get("directional_suffix_pattern", DEFAULT_STATION_DIR_PATTERN),
            "stations.directional_suffix_pattern",
        ),
        "stations.directional_suffix_pattern",
    )
    bus_pattern = _validate_regex(
        _expect_str(
            raw.get("connecting_bus_suffix_pattern", DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN),
            "stations.connecting_bus_suffix_pattern",
        ),
        "stations.connecting_bus_suffix_pattern",
    )
    min_spacing = (
        _expect_positive_float(raw["min_spacing"], "stations.min_spacing")
        if "min_spacing" in raw
        else None
    )
    route_weights = (
        _expect_float_dict(raw["route_weights"], "stations.route_weights")
        if "route_weights" in raw
        else {}
    )
    return StationsConfig(
        routes=_expect_str_tuple(raw.get("routes", []), "stations.routes"),
        extra=_expect_str_tuple(raw.get("extra", []), "stations.extra"),
        circular=_expect_str_tuple(raw.get("circular", []), "stations.circular"),
        along_route=_expect_str_tuple(
            raw.get("along_route", []), "stations.along_route"
        ),
        directional_suffix_pattern=dir_pattern,
        connecting_bus_suffix_pattern=bus_pattern,
        min_spacing=min_spacing,
        priority=_expect_str_tuple(raw.get("priority", []), "stations.priority"),
        route_weights=route_weights,
    )


def _parse_band_stations(raw: Mapping[str, object], section: str) -> BandStationsOverride:
    _check_keys(
        raw,
        {
            "routes",
            "extra",
            "circular",
            "along_route",
            "min_spacing",
            "priority",
            "route_weights",
        },
        section,
    )
    return BandStationsOverride(
        routes=(
            _expect_str_tuple(raw["routes"], f"{section}.routes")
            if "routes" in raw
            else None
        ),
        extra=(
            _expect_str_tuple(raw["extra"], f"{section}.extra")
            if "extra" in raw
            else None
        ),
        circular=(
            _expect_str_tuple(raw["circular"], f"{section}.circular")
            if "circular" in raw
            else None
        ),
        along_route=(
            _expect_str_tuple(raw["along_route"], f"{section}.along_route")
            if "along_route" in raw
            else None
        ),
        min_spacing=(
            _expect_positive_float(raw["min_spacing"], f"{section}.min_spacing")
            if "min_spacing" in raw
            else None
        ),
        priority=(
            _expect_str_tuple(raw["priority"], f"{section}.priority")
            if "priority" in raw
            else None
        ),
        route_weights=(
            _expect_float_dict(raw["route_weights"], f"{section}.route_weights")
            if "route_weights" in raw
            else None
        ),
    )


def _parse_station_marker_style(raw: Mapping[str, object]) -> StationMarkerStyle:
    _check_keys(
        raw,
        {"stroke_color", "stroke_width", "stroke_opacity", "fill_color", "fill_opacity"},
        "[style.station_marker]",
    )
    return StationMarkerStyle(
        stroke_color=_normalize_hex_hash(
            raw.get("stroke_color", "#1e293b"), "style.station_marker.stroke_color"
        ),
        stroke_width=_expect_nonneg_float(
            raw.get("stroke_width", 2.0), "style.station_marker.stroke_width"
        ),
        stroke_opacity=_expect_nonneg_float(
            raw.get("stroke_opacity", 1.0), "style.station_marker.stroke_opacity"
        ),
        fill_color=_normalize_hex_hash(
            raw.get("fill_color", "#ffffff"), "style.station_marker.fill_color"
        ),
        fill_opacity=_expect_nonneg_float(
            raw.get("fill_opacity", 1.0), "style.station_marker.fill_opacity"
        ),
    )


def _parse_band_station_marker(
    raw: Mapping[str, object],
    section: str,
) -> BandStationMarkerOverride:
    _check_keys(
        raw,
        {"stroke_color", "stroke_width", "stroke_opacity", "fill_color", "fill_opacity"},
        section,
    )
    return BandStationMarkerOverride(
        stroke_color=(
            _normalize_hex_hash(raw["stroke_color"], f"{section}.stroke_color")
            if "stroke_color" in raw
            else None
        ),
        stroke_width=(
            _expect_nonneg_float(raw["stroke_width"], f"{section}.stroke_width")
            if "stroke_width" in raw
            else None
        ),
        stroke_opacity=(
            _expect_nonneg_float(raw["stroke_opacity"], f"{section}.stroke_opacity")
            if "stroke_opacity" in raw
            else None
        ),
        fill_color=(
            _normalize_hex_hash(raw["fill_color"], f"{section}.fill_color")
            if "fill_color" in raw
            else None
        ),
        fill_opacity=(
            _expect_nonneg_float(raw["fill_opacity"], f"{section}.fill_opacity")
            if "fill_opacity" in raw
            else None
        ),
    )


def _parse_station_label_style(raw: Mapping[str, object]) -> StationLabelStyle:
    _check_keys(
        raw,
        {
            "strip_patterns",
            "name_overrides",
            "font_size",
            "hub_font_size",
            "text_color",
            "halo_color",
            "halo_width",
            "max_width",
        },
        "[style.station_label]",
    )
    patterns = tuple(
        _validate_regex(pat, f"style.station_label.strip_patterns[{idx}]")
        for idx, pat in enumerate(
            _expect_str_tuple(
                raw.get("strip_patterns", []), "style.station_label.strip_patterns"
            )
        )
    )
    name_overrides = (
        _expect_str_dict(raw["name_overrides"], "style.station_label.name_overrides")
        if "name_overrides" in raw
        else {}
    )
    return StationLabelStyle(
        strip_patterns=patterns,
        name_overrides=name_overrides,
        font_size=_expect_positive_float(
            raw.get("font_size", 11.0), "style.station_label.font_size"
        ),
        hub_font_size=_expect_positive_float(
            raw.get("hub_font_size", 13.0), "style.station_label.hub_font_size"
        ),
        text_color=_normalize_hex_hash(
            raw.get("text_color", "#1e293b"), "style.station_label.text_color"
        ),
        halo_color=_normalize_hex_hash(
            raw.get("halo_color", "#ffffff"), "style.station_label.halo_color"
        ),
        halo_width=_expect_nonneg_float(
            raw.get("halo_width", 1.5), "style.station_label.halo_width"
        ),
        max_width=_expect_positive_float(
            raw.get("max_width", 10.0), "style.station_label.max_width"
        ),
    )


def _parse_route_shield_style(raw: Mapping[str, object]) -> RouteShieldStyle:
    _check_keys(
        raw,
        {
            "label_overrides",
            "font_size",
            "spacing",
            "casing_color",
            "casing_width",
            "padding",
        },
        "[style.route_shield]",
    )
    label_overrides = (
        _expect_str_dict(raw["label_overrides"], "style.route_shield.label_overrides")
        if "label_overrides" in raw
        else {}
    )
    return RouteShieldStyle(
        label_overrides=label_overrides,
        font_size=_expect_positive_float(
            raw.get("font_size", 10.0), "style.route_shield.font_size"
        ),
        spacing=_expect_positive_float(
            raw.get("spacing", 300.0), "style.route_shield.spacing"
        ),
        casing_color=_normalize_hex_hash(
            raw.get("casing_color", "#ffffff"), "style.route_shield.casing_color"
        ),
        casing_width=_expect_nonneg_float(
            raw.get("casing_width", 1.0), "style.route_shield.casing_width"
        ),
        padding=_expect_nonneg_float(
            raw.get("padding", 2.0), "style.route_shield.padding"
        ),
    )


def _parse_route_rule(raw: object, idx: int) -> RouteStyleRule:
    section = f"style.route_rules[{idx}]"
    table = _expect_table(raw, section)
    if "routes" in table or "route_types" in table:
        legacy = [k for k in ("routes", "route_types") if k in table]
        joined = ", ".join(repr(k) for k in legacy)
        raise ConfigError(
            f"Inline predicate key(s) {joined} in {section} have been removed. "
            "Define a named group under [route_groups.<name>] and reference it with "
            "groups = [\"<name>\"] instead."
        )
    _check_keys(
        table,
        {"groups", "width", "width_multiplier", "color"},
        section,
    )
    if "groups" not in table:
        raise ConfigError(f"{section} must specify 'groups'")
    groups = _expect_str_tuple(table["groups"], f"{section}.groups")
    if not groups:
        raise ConfigError(f"{section}.groups must be a non-empty list of Route Group names")
    width = (
        _expect_positive_float(table["width"], f"{section}.width")
        if "width" in table
        else None
    )
    width_multiplier = (
        _expect_positive_float(table["width_multiplier"], f"{section}.width_multiplier")
        if "width_multiplier" in table
        else None
    )
    if width is not None and width_multiplier is not None:
        raise ConfigError(
            f"{section} cannot specify both 'width' and 'width_multiplier'"
        )
    color = (
        _normalize_hex_bare(table["color"], f"{section}.color")
        if "color" in table
        else None
    )
    if width is None and width_multiplier is None and color is None:
        raise ConfigError(
            f"{section} must set at least one of 'width', 'width_multiplier', or 'color'"
        )
    return RouteStyleRule(
        groups=groups,
        width=width,
        width_multiplier=width_multiplier,
        color=color,
    )


def _parse_style(raw: Mapping[str, object]) -> StyleConfig:
    if "zoom" in raw:
        raw_zoom = raw["zoom"]
        hint = ""
        if not isinstance(raw_zoom, bool) and isinstance(raw_zoom, int):
            hint = f" (legacy style.zoom = {raw_zoom} maps to reference_zoom = {raw_zoom - 1} in 512 px MapLibre numbering)"
        raise ConfigError(
            "Legacy key 'style.zoom' has been removed. "
            f"Configure zoom levels via [[bands]]{hint}."
        )
    _check_keys(
        raw,
        {
            "thickness",
            "spacing",
            "min_radius",
            "max_angle",
            "fallback_color",
            "station_marker",
            "station_label",
            "route_shield",
            "route_rules",
        },
        "[style]",
    )
    station_marker = (
        _parse_station_marker_style(
            _expect_table(raw["station_marker"], "[style.station_marker]")
        )
        if "station_marker" in raw
        else StationMarkerStyle()
    )
    station_label = (
        _parse_station_label_style(
            _expect_table(raw["station_label"], "[style.station_label]")
        )
        if "station_label" in raw
        else StationLabelStyle()
    )
    route_shield = (
        _parse_route_shield_style(
            _expect_table(raw["route_shield"], "[style.route_shield]")
        )
        if "route_shield" in raw
        else RouteShieldStyle()
    )
    rules_raw = raw.get("route_rules", [])
    if not isinstance(rules_raw, list):
        raise ConfigError("Expected a list of tables for [[style.route_rules]]")
    route_rules = tuple(_parse_route_rule(r, i) for i, r in enumerate(rules_raw))
    return StyleConfig(
        thickness=_expect_positive_float(raw.get("thickness", 3.0), "style.thickness"),
        spacing=_expect_nonneg_float(raw.get("spacing", 1.0), "style.spacing"),
        min_radius=_expect_nonneg_float(raw.get("min_radius", 3.0), "style.min_radius"),
        max_angle=_expect_positive_float(raw.get("max_angle", 20.0), "style.max_angle"),
        fallback_color=_normalize_hex_bare(
            raw.get("fallback_color", "666666"), "style.fallback_color"
        ),
        station_marker=station_marker,
        station_label=station_label,
        route_shield=route_shield,
        route_rules=route_rules,
    )


def _parse_band_style(raw: Mapping[str, object], section: str) -> BandStyleOverride:
    _check_keys(
        raw,
        {"thickness", "spacing", "min_radius", "max_angle", "station_marker"},
        section,
    )
    marker = (
        _parse_band_station_marker(
            _expect_table(raw["station_marker"], f"{section}.station_marker"),
            f"{section}.station_marker",
        )
        if "station_marker" in raw
        else None
    )
    return BandStyleOverride(
        thickness=(
            _expect_positive_float(raw["thickness"], f"{section}.thickness")
            if "thickness" in raw
            else None
        ),
        spacing=(
            _expect_nonneg_float(raw["spacing"], f"{section}.spacing")
            if "spacing" in raw
            else None
        ),
        min_radius=(
            _expect_nonneg_float(raw["min_radius"], f"{section}.min_radius")
            if "min_radius" in raw
            else None
        ),
        max_angle=(
            _expect_positive_float(raw["max_angle"], f"{section}.max_angle")
            if "max_angle" in raw
            else None
        ),
        station_marker=marker,
    )


def _parse_shields_selector(value: object, name: str) -> str | tuple[str, ...]:
    if isinstance(value, str):
        if value not in ("all", "none"):
            raise ConfigError(
                f"Expected 'all', 'none', or a list of Route Group names for {name}, got {value!r}"
            )
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise ConfigError(
        f"Expected 'all', 'none', or a list of Route Group names for {name}"
    )


def _parse_bands(raw: object) -> tuple[BandConfig, ...]:
    if not isinstance(raw, list):
        raise ConfigError("Expected a list of tables for [[bands]]")
    if not raw:
        raise ConfigError("[[bands]] must contain at least one band when specified")

    bands: list[BandConfig] = []
    for idx, entry in enumerate(raw):
        section = f"bands[{idx}]"
        table = _expect_table(entry, section)
        _check_keys(
            table,
            {
                "name",
                "min_zoom",
                "max_zoom",
                "reference_zoom",
                "routes",
                "labels",
                "shields",
                "style",
                "stations",
                "topology",
            },
            section,
        )
        for required in ("min_zoom", "max_zoom", "reference_zoom"):
            if required not in table:
                raise ConfigError(f"{section} is missing required key {required!r}")

        min_zoom = _expect_int(table["min_zoom"], f"{section}.min_zoom")
        max_zoom = _expect_int(table["max_zoom"], f"{section}.max_zoom")
        reference_zoom = _expect_float(
            table["reference_zoom"], f"{section}.reference_zoom"
        )
        if not (min_zoom < max_zoom):
            raise ConfigError(
                f"{section} must satisfy min_zoom < max_zoom, got min_zoom={min_zoom}, max_zoom={max_zoom}"
            )
        if not (min_zoom <= reference_zoom <= max_zoom):
            raise ConfigError(
                f"{section} must satisfy min_zoom <= reference_zoom <= max_zoom, "
                f"got min_zoom={min_zoom}, reference_zoom={reference_zoom}, max_zoom={max_zoom}"
            )

        name = (
            _expect_str(table["name"], f"{section}.name").strip()
            if "name" in table
            else f"z{min_zoom}-{max_zoom}"
        )
        if not name:
            raise ConfigError(f"{section}.name must be non-empty")

        routes = _expect_str_tuple(
            table.get("routes", [ALL_ROUTES_GROUP]), f"{section}.routes"
        )
        labels = _expect_str(table.get("labels", "all"), f"{section}.labels")
        if labels not in _VALID_LABEL_MODES:
            raise ConfigError(
                f"{section}.labels must be one of 'all', 'priority', or 'none', got {labels!r}"
            )
        shields = _parse_shields_selector(
            table.get("shields", "all"), f"{section}.shields"
        )

        style_override = (
            _parse_band_style(
                _expect_table(table["style"], f"{section}.style"),
                f"{section}.style",
            )
            if "style" in table
            else BandStyleOverride()
        )
        stations_override = (
            _parse_band_stations(
                _expect_table(table["stations"], f"{section}.stations"),
                f"{section}.stations",
            )
            if "stations" in table
            else BandStationsOverride()
        )
        topology_override = (
            _parse_band_topology(
                _expect_table(table["topology"], f"{section}.topology"),
                f"{section}.topology",
            )
            if "topology" in table
            else BandTopologyOverride()
        )
        bands.append(
            BandConfig(
                min_zoom=min_zoom,
                max_zoom=max_zoom,
                reference_zoom=reference_zoom,
                name=name,
                routes=routes,
                labels=labels,
                shields=shields,
                style=style_override,
                stations=stations_override,
                topology=topology_override,
            )
        )

    bands.sort(key=lambda b: b.min_zoom)
    seen_names: set[str] = set()
    for band in bands:
        if band.name in seen_names:
            raise ConfigError(f"Duplicate band name {band.name!r} in [[bands]]")
        seen_names.add(band.name)

    for prev, curr in zip(bands[:-1], bands[1:]):
        if prev.max_zoom != curr.min_zoom:
            raise ConfigError(
                "[[bands]] must be contiguous with no gaps or overlaps: "
                f"band {prev.name!r} ends at max_zoom={prev.max_zoom}, "
                f"but band {curr.name!r} starts at min_zoom={curr.min_zoom}"
            )
    return tuple(bands)


def _check_group_refs(
    refs: tuple[str, ...] | Mapping[str, float],
    known_groups: set[str],
    context: str,
) -> None:
    for ref in refs:
        if ref not in known_groups:
            raise ConfigError(f"Unknown Route Group {ref!r} in {context}")


def _validate_consumer_group_refs(
    route_groups: Mapping[str, RouteGroupConfig],
    style: StyleConfig,
    stations: StationsConfig,
    bands: tuple[BandConfig, ...],
) -> None:
    known = {ALL_ROUTES_GROUP, *route_groups.keys()}
    for idx, rule in enumerate(style.route_rules):
        _check_group_refs(rule.groups, known, f"style.route_rules[{idx}].groups")
    _check_group_refs(stations.routes, known, "stations.routes")
    _check_group_refs(stations.route_weights, known, "stations.route_weights")
    for band in bands:
        _check_group_refs(band.routes, known, f"bands[{band.name!r}].routes")
        if isinstance(band.shields, tuple):
            _check_group_refs(band.shields, known, f"bands[{band.name!r}].shields")
        if band.stations.routes is not None:
            _check_group_refs(
                band.stations.routes, known, f"bands[{band.name!r}].stations.routes"
            )
        if band.stations.route_weights is not None:
            _check_group_refs(
                band.stations.route_weights,
                known,
                f"bands[{band.name!r}].stations.route_weights",
            )


def parse_config(
    data: Mapping[str, object],
    base_dir: Path | None = None,
) -> JarrettConfig:
    """Validate a parsed TOML mapping and return a :class:`JarrettConfig`."""
    _check_keys(
        data,
        {
            "inputs",
            "output",
            "cache",
            "route_groups",
            "topology",
            "graph",
            "stations",
            "style",
            "bands",
        },
        "top-level config",
    )
    inputs = _parse_inputs(_expect_table(data.get("inputs", {}), "[inputs]"), base_dir)
    output = _parse_output(_expect_table(data.get("output", {}), "[output]"), base_dir)
    cache = _parse_cache(_expect_table(data.get("cache", {}), "[cache]"), base_dir)
    route_groups = _parse_route_groups(
        _expect_table(data.get("route_groups", {}), "[route_groups]")
    )
    topology = _parse_topology(_expect_table(data.get("topology", {}), "[topology]"))
    graph = _parse_graph(_expect_table(data.get("graph", {}), "[graph]"))
    stations = _parse_stations(_expect_table(data.get("stations", {}), "[stations]"))
    style = _parse_style(_expect_table(data.get("style", {}), "[style]"))
    bands = _parse_bands(data["bands"]) if "bands" in data else DEFAULT_BANDS

    if output.max_tile_zoom < bands[-1].min_zoom:
        raise ConfigError(
            f"output.max_tile_zoom ({output.max_tile_zoom}) must be >= highest band "
            f"min_zoom ({bands[-1].min_zoom})"
        )
    _validate_consumer_group_refs(route_groups, style, stations, bands)

    return JarrettConfig(
        inputs=inputs,
        output=output,
        cache=cache,
        route_groups=route_groups,
        topology=topology,
        graph=graph,
        stations=stations,
        style=style,
        bands=bands,
    )


def load_config(path: str | Path) -> JarrettConfig:
    """Load and validate a TOML configuration file from *path*."""
    cfg_path = Path(path)
    try:
        with open(cfg_path, "rb") as fp:
            data = tomllib.load(fp)
    except OSError as exc:
        raise ConfigError(f"Could not read config file '{cfg_path}': {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in '{cfg_path}': {exc}") from exc
    return parse_config(data, base_dir=cfg_path.parent)
