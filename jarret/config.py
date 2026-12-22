"""Declarative TOML configuration schema and strict loader for jarrett."""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .route_groups import match_route_pattern, validate_route_pattern

DEFAULT_CONFIG_FILENAME = "jarrett.toml"
DEFAULT_STATION_DIR_PATTERN = (
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$"
)
DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN = (
    r"\s*(?:\(\s*bus\s*\)|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?"
    r"|Bus\s+Terminal|Terminal(?:\s+\d+)?|Bus|GO(?:/UP)?))\s*$"
)
_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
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


def _normalize_hex_bare(value: object, name: str) -> str:
    s = _expect_str(value, name).strip()
    if not _HEX_COLOR_RE.match(s):
        raise ConfigError(f"Expected a 6-digit hex color for {name}, got {value!r}")
    return s.lstrip("#")


def _normalize_hex_hash(value: object, name: str) -> str:
    return "#" + _normalize_hex_bare(value, name)


def _dim_to_metres(value: float | Dimension, pixel_size: float) -> float:
    return value.to_metres(pixel_size) if isinstance(value, Dimension) else float(value)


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
    geojson: str | None = "test.geojson"
    max_tile_zoom: int = 15
    packager: PackagerConfig = field(default_factory=PackagerConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)


@dataclass(frozen=True)
class CacheConfig:
    """Local cache directories for Road Topology artifacts and downloaded GTFS archives."""

    topology_dir: str = ".topology_cache"
    gtfs_dir: str = ".gtfs_cache"
    topology_file: str = "jarret.pickle"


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

    thickness: float | Dimension = 8.0
    min_inner_perimeter: float | Dimension = 150.0
    turn_threshold: float = 10.0
    scope: float | Dimension = 35.0
    merge_gap: float | Dimension = 20.0
    increment: float | Dimension = 50.0

    def resolve_metres(self, pixel_size: float) -> ResolvedTopologyConfig:
        """Convert all spatial parameters to ground metres at *pixel_size* (m/px)."""
        return ResolvedTopologyConfig(
            thickness=_dim_to_metres(self.thickness, pixel_size),
            min_inner_perimeter=_dim_to_metres(self.min_inner_perimeter, pixel_size),
            turn_threshold=float(self.turn_threshold),
            scope=_dim_to_metres(self.scope, pixel_size),
            merge_gap=_dim_to_metres(self.merge_gap, pixel_size),
            increment=_dim_to_metres(self.increment, pixel_size),
        )


@dataclass(frozen=True)
class GraphConfig:
    """TransitGraph construction options, including manual Interline pairs."""

    manual_interlines: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StationsConfig:
    """Station Catalog selection and placement options."""

    routes: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    circular: tuple[str, ...] = ()
    along_route: tuple[str, ...] = ()
    directional_suffix_pattern: str = DEFAULT_STATION_DIR_PATTERN
    connecting_bus_suffix_pattern: str = DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN


@dataclass(frozen=True)
class StationMarkerStyle:
    """Visual styling for Station Marker polygons."""

    stroke_color: str = "#1e293b"
    stroke_width: float = 2.0
    stroke_opacity: float = 1.0
    fill_color: str = "#ffffff"
    fill_opacity: float = 1.0


@dataclass(frozen=True)
class RouteStyleRule:
    """A declarative Route Style Rule matching routes by ID/range and/or GTFS route_type.

    See https://gtfs.org/documentation/schedule/reference/#routestxt for standard
    GTFS ``route_type`` values (e.g. 0=Tram/Light rail, 1=Subway, 2=Rail, 3=Bus).
    """

    routes: tuple[str, ...] = ()
    route_types: tuple[int, ...] = ()
    width: float | None = None
    width_multiplier: float | None = None
    color: str | None = None

    def matches(
        self,
        route_identifiers: Sequence[str],
        route_type: int | None = None,
    ) -> bool:
        """Return True if all configured predicates on this rule match the route."""
        if self.routes:
            if not any(
                match_route_pattern(ident, pat)
                for ident in route_identifiers
                for pat in self.routes
            ):
                return False
        if self.route_types:
            if route_type is None or route_type not in self.route_types:
                return False
        return True


@dataclass(frozen=True)
class StyleConfig:
    """Visual layout, stroke styling, Station Marker styling, and Route Style Rules."""

    thickness: float = 3.0
    spacing: float = 1.0
    min_radius: float = 10.0
    max_angle: float = 20.0
    zoom: int = 15
    fallback_color: str = "666666"
    station_marker: StationMarkerStyle = field(default_factory=StationMarkerStyle)
    route_rules: tuple[RouteStyleRule, ...] = ()


@dataclass(frozen=True)
class JarrettConfig:
    """Top-level configuration for a jarrett map generation run."""

    inputs: InputsConfig = field(default_factory=InputsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    stations: StationsConfig = field(default_factory=StationsConfig)
    style: StyleConfig = field(default_factory=StyleConfig)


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
    pmtiles = (
        _resolve_path(_expect_str(raw["pmtiles"], "output.pmtiles"), base_dir)
        if "pmtiles" in raw
        else None
    )
    if "geojson" in raw:
        geojson: str | None = _resolve_path(
            _expect_str(raw["geojson"], "output.geojson"), base_dir
        )
    elif pmtiles is None:
        geojson = _resolve_path("test.geojson", base_dir)
    else:
        geojson = None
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
        overlay = OverlayConfig(
            path=(
                _resolve_path(_expect_str(ov_raw["path"], "output.overlay.path"), base_dir)
                if "path" in ov_raw
                else None
            ),
            basemap=_expect_str(ov_raw.get("basemap", "positron"), "output.overlay.basemap"),
            glyphs_fallback=(
                _expect_str(ov_raw["glyphs_fallback"], "output.overlay.glyphs_fallback")
                if "glyphs_fallback" in ov_raw
                else None
            ),
            before_layer=(
                _expect_str(ov_raw["before_layer"], "output.overlay.before_layer")
                if "before_layer" in ov_raw
                else None
            ),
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
    _check_keys(raw, {"topology_dir", "topology_file", "gtfs_dir"}, "[cache]")
    return CacheConfig(
        topology_dir=_resolve_path(
            _expect_str(raw.get("topology_dir", ".topology_cache"), "cache.topology_dir"),
            base_dir,
        ),
        gtfs_dir=_resolve_path(
            _expect_str(raw.get("gtfs_dir", ".gtfs_cache"), "cache.gtfs_dir"),
            base_dir,
        ),
        topology_file=_resolve_path(
            _expect_str(raw.get("topology_file", "jarret.pickle"), "cache.topology_file"),
            base_dir,
        ),
    )


def _parse_dim_value(value: object, name: str, key: str) -> float:
    return (
        _expect_nonneg_float(value, name)
        if key in _NONNEG_DIM_FIELDS
        else _expect_positive_float(value, name)
    )


def _parse_dimension_fields(raw: Mapping[str, object], section: str) -> dict[str, Dimension]:
    allowed = {"turn_threshold"}
    for key in _TOPOLOGY_DIM_FIELDS:
        allowed.update((key, f"{key}_m"))
    _check_keys(raw, allowed, section)
    parsed: dict[str, Dimension] = {}
    for key in _TOPOLOGY_DIM_FIELDS:
        m_key = f"{key}_m"
        if key in raw and m_key in raw:
            raise ConfigError(f"Cannot specify both {key!r} and {m_key!r} in {section}")
        if key in raw:
            parsed[key] = Dimension(_parse_dim_value(raw[key], f"{section}.{key}", key), "px")
        elif m_key in raw:
            parsed[key] = Dimension(_parse_dim_value(raw[m_key], f"{section}.{m_key}", key), "m")
    return parsed


def _parse_topology(
    raw: Mapping[str, object], *, legacy_floats: bool = False
) -> TopologyConfig:
    dims = _parse_dimension_fields(raw, "[topology]")
    defaults = TopologyConfig()
    kwargs: dict[str, object] = {}
    for key in _TOPOLOGY_DIM_FIELDS:
        dim = dims.get(key)
        if dim is None:
            kwargs[key] = getattr(defaults, key)
        elif legacy_floats:
            kwargs[key] = dim.value
        else:
            kwargs[key] = dim
    kwargs["turn_threshold"] = _expect_positive_float(
        raw.get("turn_threshold", defaults.turn_threshold),
        "topology.turn_threshold",
    )
    return TopologyConfig(**kwargs)


def _parse_graph(raw: Mapping[str, object]) -> GraphConfig:
    _check_keys(raw, {"manual_interlines"}, "[graph]")
    pairs_raw = raw.get("manual_interlines", [])
    if not isinstance(pairs_raw, list):
        raise ConfigError("Expected a list of [route_a, route_b] pairs for graph.manual_interlines")
    pairs: list[tuple[str, str]] = []
    for idx, pair in enumerate(pairs_raw):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(r, str) and r.strip() for r in pair)
        ):
            raise ConfigError(
                f"Expected a 2-element list of non-empty route strings at graph.manual_interlines[{idx}]"
            )
        pairs.append((pair[0].strip(), pair[1].strip()))
    return GraphConfig(manual_interlines=tuple(pairs))


def _expect_station_regex(raw: Mapping[str, object], key: str, default: str) -> str:
    pattern = _expect_str(raw.get(key, default), f"stations.{key}")
    try:
        re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ConfigError(f"Invalid regex in stations.{key}: {exc}") from exc
    return pattern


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
        },
        "[stations]",
    )
    dir_pattern = _expect_station_regex(
        raw, "directional_suffix_pattern", DEFAULT_STATION_DIR_PATTERN
    )
    bus_pattern = _expect_station_regex(
        raw, "connecting_bus_suffix_pattern", DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN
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
        stroke_width=_expect_float(
            raw.get("stroke_width", 2.0), "style.station_marker.stroke_width"
        ),
        stroke_opacity=_expect_float(
            raw.get("stroke_opacity", 1.0), "style.station_marker.stroke_opacity"
        ),
        fill_color=_normalize_hex_hash(
            raw.get("fill_color", "#ffffff"), "style.station_marker.fill_color"
        ),
        fill_opacity=_expect_float(
            raw.get("fill_opacity", 1.0), "style.station_marker.fill_opacity"
        ),
    )


def _parse_route_rule(raw: object, idx: int) -> RouteStyleRule:
    section = f"style.route_rules[{idx}]"
    table = _expect_table(raw, section)
    _check_keys(
        table,
        {"routes", "route_types", "width", "width_multiplier", "color"},
        section,
    )
    routes = _expect_str_tuple(table.get("routes", []), f"{section}.routes")
    for pat in routes:
        validate_route_pattern(pat, f"{section}.routes")
    route_types = _expect_int_tuple(
        table.get("route_types", []), f"{section}.route_types"
    )
    width = (
        _expect_float(table["width"], f"{section}.width")
        if "width" in table
        else None
    )
    width_multiplier = (
        _expect_float(table["width_multiplier"], f"{section}.width_multiplier")
        if "width_multiplier" in table
        else None
    )
    if width is not None and width_multiplier is not None:
        raise ConfigError(
            f"{section} cannot specify both 'width' and 'width_multiplier'"
        )
    if width is not None and width <= 0:
        raise ConfigError(f"{section}.width must be positive")
    if width_multiplier is not None and width_multiplier <= 0:
        raise ConfigError(f"{section}.width_multiplier must be positive")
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
        routes=routes,
        route_types=route_types,
        width=width,
        width_multiplier=width_multiplier,
        color=color,
    )


def _parse_style(raw: Mapping[str, object]) -> StyleConfig:
    _check_keys(
        raw,
        {
            "thickness",
            "spacing",
            "min_radius",
            "max_angle",
            "zoom",
            "fallback_color",
            "station_marker",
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
    rules_raw = raw.get("route_rules", [])
    if not isinstance(rules_raw, list):
        raise ConfigError("Expected a list of tables for [[style.route_rules]]")
    route_rules = tuple(_parse_route_rule(r, i) for i, r in enumerate(rules_raw))
    return StyleConfig(
        thickness=_expect_float(raw.get("thickness", 3.0), "style.thickness"),
        spacing=_expect_float(raw.get("spacing", 1.0), "style.spacing"),
        min_radius=_expect_float(raw.get("min_radius", 10.0), "style.min_radius"),
        max_angle=_expect_float(raw.get("max_angle", 20.0), "style.max_angle"),
        zoom=_expect_int(raw.get("zoom", 15), "style.zoom"),
        fallback_color=_normalize_hex_bare(
            raw.get("fallback_color", "666666"), "style.fallback_color"
        ),
        station_marker=station_marker,
        route_rules=route_rules,
    )


def _has_legacy_config_markers(data: Mapping[str, object]) -> bool:
    """Return True when *data* uses pre-multi-zoom keys without bands/route_groups."""
    if "route_groups" in data or "bands" in data:
        return False
    cache = data.get("cache")
    if isinstance(cache, Mapping) and "topology_file" in cache:
        return True
    style = data.get("style")
    if isinstance(style, Mapping):
        if "zoom" in style:
            return True
        rules = style.get("route_rules")
        if isinstance(rules, list) and any(
            isinstance(r, Mapping)
            and ("routes" in r or "route_types" in r)
            and "groups" not in r
            for r in rules
        ):
            return True
    return False


def parse_config(
    data: Mapping[str, object],
    base_dir: Path | None = None,
) -> JarrettConfig:
    """Validate a parsed TOML mapping and return a :class:`JarrettConfig`."""
    _check_keys(
        data,
        {"inputs", "output", "cache", "topology", "graph", "stations", "style"},
        "top-level config",
    )
    raw_topology = _expect_table(data.get("topology", {}), "[topology]")
    legacy_topology = _has_legacy_config_markers(data) and not any(
        isinstance(k, str) and k.endswith("_m") for k in raw_topology
    )
    return JarrettConfig(
        inputs=_parse_inputs(_expect_table(data.get("inputs", {}), "[inputs]"), base_dir),
        output=_parse_output(_expect_table(data.get("output", {}), "[output]"), base_dir),
        cache=_parse_cache(_expect_table(data.get("cache", {}), "[cache]"), base_dir),
        topology=_parse_topology(raw_topology, legacy_floats=legacy_topology),
        graph=_parse_graph(_expect_table(data.get("graph", {}), "[graph]")),
        stations=_parse_stations(_expect_table(data.get("stations", {}), "[stations]")),
        style=_parse_style(_expect_table(data.get("style", {}), "[style]")),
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
