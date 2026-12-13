"""Declarative TOML configuration schema and strict loader for jarrett."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG_FILENAME = "jarrett.toml"
DEFAULT_STATION_DIR_PATTERN = (
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$"
)
DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN = (
    r"\s*(?:\(\s*bus\s*\)|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?"
    r"|Bus\s+Terminal|Terminal(?:\s+\d+)?|Bus|GO(?:/UP)?))\s*$"
)
_NUMERIC_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")
_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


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


def _expect_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Expected an integer for {name}, got {type(value).__name__}")
    return value


def _expect_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Expected a number for {name}, got {type(value).__name__}")
    return float(value)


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
class OutputConfig:
    """Map output paths."""

    geojson: str = "test.geojson"


@dataclass(frozen=True)
class CacheConfig:
    """Local cache paths for Road Topology pickles and downloaded GTFS archives."""

    topology_file: str = "jarret.pickle"
    gtfs_dir: str = ".gtfs_cache"


@dataclass(frozen=True)
class TopologyConfig:
    """Parameters for Road Topology construction and GTFS shape map-matching."""

    thickness: float = 8.0
    min_inner_perimeter: float = 150.0
    turn_threshold: float = 10.0
    scope: float = 35.0
    merge_gap: float = 20.0
    increment: float = 50.0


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
                _match_route_pattern(ident, pat)
                for ident in route_identifiers
                for pat in self.routes
            ):
                return False
        if self.route_types:
            if route_type is None or route_type not in self.route_types:
                return False
        return True


def _match_route_pattern(identifier: str, pattern: str) -> bool:
    ident = str(identifier)
    if ident == pattern:
        return True
    m = _NUMERIC_RANGE_RE.match(pattern)
    if m and ident.isdigit():
        lo, hi = int(m.group(1)), int(m.group(2))
        val = int(ident)
        return lo <= val <= hi
    return False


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
    _check_keys(raw, {"geojson"}, "[output]")
    geojson = _resolve_path(
        _expect_str(raw.get("geojson", "test.geojson"), "output.geojson"),
        base_dir,
    )
    return OutputConfig(geojson=geojson)


def _parse_cache(raw: Mapping[str, object], base_dir: Path | None) -> CacheConfig:
    _check_keys(raw, {"topology_file", "gtfs_dir"}, "[cache]")
    topology_file = _resolve_path(
        _expect_str(raw.get("topology_file", "jarret.pickle"), "cache.topology_file"),
        base_dir,
    )
    gtfs_dir = _resolve_path(
        _expect_str(raw.get("gtfs_dir", ".gtfs_cache"), "cache.gtfs_dir"),
        base_dir,
    )
    return CacheConfig(topology_file=topology_file, gtfs_dir=gtfs_dir)


def _parse_topology(raw: Mapping[str, object]) -> TopologyConfig:
    _check_keys(
        raw,
        {
            "thickness",
            "min_inner_perimeter",
            "turn_threshold",
            "scope",
            "merge_gap",
            "increment",
        },
        "[topology]",
    )
    return TopologyConfig(
        thickness=_expect_float(raw.get("thickness", 8.0), "topology.thickness"),
        min_inner_perimeter=_expect_float(
            raw.get("min_inner_perimeter", 150.0), "topology.min_inner_perimeter"
        ),
        turn_threshold=_expect_float(
            raw.get("turn_threshold", 10.0), "topology.turn_threshold"
        ),
        scope=_expect_float(raw.get("scope", 35.0), "topology.scope"),
        merge_gap=_expect_float(raw.get("merge_gap", 20.0), "topology.merge_gap"),
        increment=_expect_float(raw.get("increment", 50.0), "topology.increment"),
    )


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
        m = _NUMERIC_RANGE_RE.match(pat)
        if m and int(m.group(1)) > int(m.group(2)):
            raise ConfigError(f"Invalid numeric range {pat!r} in {section}.routes")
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
    return JarrettConfig(
        inputs=_parse_inputs(_expect_table(data.get("inputs", {}), "[inputs]"), base_dir),
        output=_parse_output(_expect_table(data.get("output", {}), "[output]"), base_dir),
        cache=_parse_cache(_expect_table(data.get("cache", {}), "[cache]"), base_dir),
        topology=_parse_topology(_expect_table(data.get("topology", {}), "[topology]")),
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
