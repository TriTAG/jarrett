"""Declarative TOML configuration schema and strict loader for jarrett."""

from __future__ import annotations

import datetime
import math
import os
import re
import tomllib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .route_groups import (
    ALL_ROUTES_GROUP,
    SELECTOR_KEYS,
    RouteGroupConfig,
    group_classification_dependencies,
    validate_route_groups,
    validate_route_pattern,
)

DEFAULT_CONFIG_FILENAME = "jarrett.toml"
DEFAULT_STATION_DIR_PATTERN = (
    r"\s*[-–]\s*(?:northbound|southbound|eastbound|westbound|inbound|outbound)\s*$"
)
DEFAULT_CONNECTING_BUS_SUFFIX_PATTERN = (
    r"\s*(?:\(\s*bus\s*\)|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?"
    r"|Bus\s+Terminal|Terminal(?:\s+\d+)?|Bus|GO(?:/UP)?))\s*$"
)
# Default MapLibre symbol-spacing (px) between repeated Route Shields along a line.
DEFAULT_SHIELD_SPACING_PX = 800.0
# Valid named presets for [style].route_order (custom ordering uses a list of route IDs/short names).
ROUTE_ORDER_FREQUENT_FIRST = "frequent_first"
ROUTE_ORDER_LEAST_FREQUENT_FIRST = "least_frequent_first"
_VALID_ROUTE_ORDER_MODES = frozenset(
    {ROUTE_ORDER_FREQUENT_FIRST, ROUTE_ORDER_LEAST_FREQUENT_FIRST}
)
_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_LABEL_MODES = frozenset({"all", "priority", "none"})
_TOPOLOGY_DIM_FIELDS = (
    "thickness",
    "min_inner_perimeter",
    "scope",
    "merge_gap",
    "increment",
)
# Only used when building the finest Road Topology, so not overridable per band.
_BASE_TOPOLOGY_DIM_FIELDS = ("carriageway_gap",)
_NONNEG_DIM_FIELDS = frozenset({"merge_gap", "carriageway_gap"})
# Ground distance between the carriageways of a divided highway: wide enough for
# most Ontario freeway medians, narrower than a block between one-way streets.
DEFAULT_CARRIAGEWAY_GAP_M = 50.0

# Time-parsing constants (seconds per hour/minute and clock bounds).
_SECONDS_PER_HOUR = 3600
_SECONDS_PER_MINUTE = 60
_MAX_CLOCK_MINUTES_OR_SECONDS = 59
_TIME_STR_RE = re.compile(r"^(\d+):(\d{2})(?::(\d{2}))?$")
_VALID_WINDOW_KEYS = frozenset({"am_peak", "midday", "pm_peak"})
_DEFAULT_AM_PEAK_WINDOW = "07:00-09:00"
_DEFAULT_MIDDAY_WINDOW = "09:00-15:00"
_DEFAULT_PM_PEAK_WINDOW = "15:00-18:30"

# Default Service Level classification parameters (from issue #100/#104 spec).
_DEFAULT_HEADWAY_ALLOWANCE = 0.10
_DEFAULT_MAX_GAP_FACTOR = 2.25
_DEFAULT_DISCOVERY_HEADWAYS: tuple[float, ...] = (10.0, 15.0, 20.0, 30.0, 60.0)
_DEFAULT_DISCOVERY_SHARE = 0.10
_DEFAULT_LEVEL_CHANGE_SHARE = 0.10
_DEFAULT_MIN_STRETCH_M = 300.0
_MIN_DASH_ELEMENTS = 2

# Valid Stopping Pattern names (from issue #100 / GLOSSARY.md).
LIMITED_STOP_EXPRESS_PATTERN = "limited-stop-express"
STOPPING_PATTERNS: tuple[str, ...] = (
    "conventional",
    LIMITED_STOP_EXPRESS_PATTERN,
    "inter-city",
)
_STOPPING_PATTERN_SET = frozenset(STOPPING_PATTERNS)

# Default Stopping Pattern detection parameters (from issue #100 / Decision #24).
_DEFAULT_STOPPING_MIN_SPACING_M = 550.0
_DEFAULT_STOPPING_MIN_PASSED_STOPS = 5
_DEFAULT_STOPPING_MIN_PASSED_SHARE = 0.35
_DEFAULT_STOPPING_INTERCITY_GAP_M = 3000.0
_DEFAULT_STOPPING_INTERCITY_SHARE = 0.5

# Default Service Level definitions and visual styling (widths in px, fade in [0, 1]).
AUTO_HEADWAY = "auto"
BUILTIN_TIME_LEVELS: tuple[str, ...] = ("all-day", "peak-only", "infrequent")
_BUILTIN_TIME_LEVEL_SET = frozenset(BUILTIN_TIME_LEVELS)
_DEFAULT_FREQUENT_NAME = "frequent"
_DEFAULT_FREQUENT_WIDTH = 6.0
_DEFAULT_FREQUENT_COLOR = "c8102e"
_DEFAULT_ALL_DAY_MAX_GAP_MIN = 180.0
_DEFAULT_ALL_DAY_WIDTH = 3.5
_DEFAULT_ALL_DAY_COLOR = "00857c"
_DEFAULT_PEAK_ONLY_WIDTH = 2.5
_DEFAULT_PEAK_ONLY_COLOR = "7a5195"
_DEFAULT_PEAK_ONLY_DASH: tuple[float, ...] = (2.6, 1.4)
_DEFAULT_INFREQUENT_WIDTH = 1.5
_DEFAULT_INFREQUENT_COLOR = "6b7280"
_DEFAULT_INFREQUENT_FADE = 0.4
# Default multiplier and floor (px) applied to single-direction route stretches.
_DEFAULT_ONE_WAY_WIDTH_SCALE = 0.5
_DEFAULT_ONE_WAY_MIN_WIDTH = 1.0


class ConfigError(ValueError):
    """Raised when a jarrett TOML configuration file is malformed or invalid."""


def parse_service_date(value: object) -> datetime.date:
    """Parse an ISO ``YYYY-MM-DD`` string or :class:`datetime.date` (rejecting datetimes and bools)."""
    if not isinstance(value, (bool, datetime.datetime)):
        if isinstance(value, datetime.date):
            return value
        if isinstance(value, str):
            cleaned = value.strip()
            if not _ISO_DATE_RE.fullmatch(cleaned):
                raise ValueError(
                    f"Invalid service_date {value!r}; expected ISO format YYYY-MM-DD."
                )
            try:
                return datetime.date.fromisoformat(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid service_date {value!r}; expected ISO format YYYY-MM-DD."
                ) from exc
    raise ValueError(
        f"Expected a YYYY-MM-DD date string or date object, got {type(value).__name__}"
    )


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
    if not all(isinstance(k, str) for k in table):
        raise ConfigError(f"Expected string keys in {name}")
    return {k: _expect_str(v, f"{name}.{k}") for k, v in table.items()}


def _expect_float_dict(value: object, name: str) -> dict[str, float]:
    table = _expect_table(value, name)
    if not all(isinstance(k, str) for k in table):
        raise ConfigError(f"Expected string keys in {name}")
    return {k: _expect_nonneg_float(v, f"{name}.{k}") for k, v in table.items()}


def _expect_positive_float_dict(value: object, name: str) -> dict[str, float]:
    table = _expect_table(value, name)
    if not all(isinstance(k, str) for k in table):
        raise ConfigError(f"Expected string keys in {name}")
    return {k: _expect_positive_float(v, f"{name}.{k}") for k, v in table.items()}


def _parse_clock_seconds(value: str, name: str) -> float:
    """Parse ``HH:MM`` or ``HH:MM:SS`` (hours >= 0, minutes/seconds 0..59) to seconds."""
    match = _TIME_STR_RE.fullmatch(value.strip())
    if not match:
        raise ConfigError(
            f"Invalid time {value!r} in {name}; expected 'HH:MM' or 'HH:MM:SS'"
        )
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3)) if match.group(3) is not None else 0
    if minutes > _MAX_CLOCK_MINUTES_OR_SECONDS or seconds > _MAX_CLOCK_MINUTES_OR_SECONDS:
        raise ConfigError(
            f"Invalid time {value!r} in {name}; minutes and seconds must be in 0..{_MAX_CLOCK_MINUTES_OR_SECONDS}"
        )
    return float(hours * _SECONDS_PER_HOUR + minutes * _SECONDS_PER_MINUTE + seconds)


def _parse_time_window(value: object, name: str) -> TimeWindow:
    """Parse a ``'HH:MM-HH:MM'`` (optional ``:SS``) string into a :class:`TimeWindow`."""
    raw = _expect_str(value, name).strip()
    parts = raw.split("-")
    if len(parts) != 2:
        raise ConfigError(
            f"Invalid time window {value!r} in {name}; expected 'HH:MM-HH:MM'"
        )
    start_s = _parse_clock_seconds(parts[0], name)
    end_s = _parse_clock_seconds(parts[1], name)
    if start_s >= end_s:
        raise ConfigError(
            f"Time window {name} ({raw!r}) must have start < end"
        )
    return TimeWindow(start_s=start_s, end_s=end_s)


def _validate_regex(pattern: str, name: str) -> str:
    try:
        re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ConfigError(f"Invalid regex in {name}: {exc}") from exc
    return pattern


def _normalize_hex_bare(value: object, name: str) -> str:
    s = _expect_str(value, name).strip()
    if not _HEX_COLOR_RE.match(s):
        raise ConfigError(f"Expected a 6-digit hex color for {name}, got {value!r}")
    return s.lstrip("#")


def _normalize_hex_hash(value: object, name: str) -> str:
    return "#" + _normalize_hex_bare(value, name)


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
    service_date: str | None = None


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
    hide_basemap_road_shields: bool = True
    street_names_below_overlay: bool = True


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
    carriageway_gap: float = 0.0

    @property
    def base_scope(self) -> float:
        """Matching radius that still reaches a joined highway from its outer edge.

        The median may widen to twice ``carriageway_gap``, which leaves each
        carriageway up to ``carriageway_gap`` from the joined centreline.
        """
        if self.carriageway_gap <= 0:
            return self.scope
        return max(self.scope, self.carriageway_gap + self.thickness / 2)


@dataclass(frozen=True)
class TopologyConfig:
    """Parameters for Road Topology construction and GTFS shape map-matching."""

    thickness: Dimension = field(default_factory=lambda: Dimension(2.3, "px"))
    min_inner_perimeter: Dimension = field(default_factory=lambda: Dimension(43.0, "px"))
    turn_threshold: float = 10.0
    scope: Dimension = field(default_factory=lambda: Dimension(10.0, "px"))
    merge_gap: Dimension = field(default_factory=lambda: Dimension(5.8, "px"))
    increment: Dimension = field(default_factory=lambda: Dimension(14.5, "px"))
    carriageway_gap: Dimension = field(
        default_factory=lambda: Dimension(DEFAULT_CARRIAGEWAY_GAP_M, "m")
    )

    def resolve_metres(self, pixel_size: float) -> ResolvedTopologyConfig:
        """Convert all spatial parameters to ground metres at *pixel_size* (m/px)."""
        return ResolvedTopologyConfig(
            thickness=self.thickness.to_metres(pixel_size),
            min_inner_perimeter=self.min_inner_perimeter.to_metres(pixel_size),
            turn_threshold=float(self.turn_threshold),
            scope=self.scope.to_metres(pixel_size),
            merge_gap=self.merge_gap.to_metres(pixel_size),
            increment=self.increment.to_metres(pixel_size),
            carriageway_gap=self.carriageway_gap.to_metres(pixel_size),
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
    max_circle_radius: float | None = None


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
    spacing: float = DEFAULT_SHIELD_SPACING_PX
    casing_color: str = "#ffffff"
    casing_width: float = 1.0
    padding: float = 2.0
    station_clearance_px: float = 4.0
    rotate: bool = True


@dataclass(frozen=True)
class RouteStyleRule:
    """A declarative Route Style Rule applying styling to routes in one or more Route Groups."""

    groups: tuple[str, ...] = ()
    width: float | None = None
    width_multiplier: float | None = None
    color: str | None = None


@dataclass(frozen=True)
class TimeWindow:
    """A half-open weekday time-of-day window ``[start_s, end_s)`` in seconds since midnight."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if self.start_s >= self.end_s:
            raise ConfigError(
                f"TimeWindow start_s ({self.start_s}) must be < end_s ({self.end_s})"
            )


@dataclass(frozen=True)
class ClassificationWindowsConfig:
    """Ordered non-overlapping weekday windows used for Service Level classification."""

    am_peak: TimeWindow = field(
        default_factory=lambda: _parse_time_window(
            _DEFAULT_AM_PEAK_WINDOW, "classification.windows.am_peak"
        )
    )
    midday: TimeWindow = field(
        default_factory=lambda: _parse_time_window(
            _DEFAULT_MIDDAY_WINDOW, "classification.windows.midday"
        )
    )
    pm_peak: TimeWindow = field(
        default_factory=lambda: _parse_time_window(
            _DEFAULT_PM_PEAK_WINDOW, "classification.windows.pm_peak"
        )
    )

    def __post_init__(self) -> None:
        if self.am_peak.end_s > self.midday.start_s:
            raise ConfigError(
                "classification.windows must be non-overlapping in order: "
                "am_peak must end at or before midday starts"
            )
        if self.midday.end_s > self.pm_peak.start_s:
            raise ConfigError(
                "classification.windows must be non-overlapping in order: "
                "midday must end at or before pm_peak starts"
            )


@dataclass(frozen=True)
class ClassificationConfig:
    """Settings controlling schedule-based Service Level classification."""

    enabled: bool = True
    show_late_night: bool = False
    show_weekend_only: bool = False
    headway_allowance: float = _DEFAULT_HEADWAY_ALLOWANCE
    max_gap_factor: float = _DEFAULT_MAX_GAP_FACTOR
    discovery_headways: tuple[float, ...] = _DEFAULT_DISCOVERY_HEADWAYS
    discovery_share: float = _DEFAULT_DISCOVERY_SHARE
    level_change_share: float = _DEFAULT_LEVEL_CHANGE_SHARE
    min_stretch_m: float = _DEFAULT_MIN_STRETCH_M
    windows: ClassificationWindowsConfig = field(
        default_factory=ClassificationWindowsConfig
    )


@dataclass(frozen=True)
class StoppingPatternsConfig:
    """Settings controlling schedule- and topology-based Stopping Pattern detection."""

    detect: bool = True
    min_spacing_m: float = _DEFAULT_STOPPING_MIN_SPACING_M
    min_passed_stops: int = _DEFAULT_STOPPING_MIN_PASSED_STOPS
    min_passed_share: float = _DEFAULT_STOPPING_MIN_PASSED_SHARE
    intercity_gap_m: float = _DEFAULT_STOPPING_INTERCITY_GAP_M
    intercity_share: float = _DEFAULT_STOPPING_INTERCITY_SHARE


@dataclass(frozen=True)
class ClassificationOverrideConfig:
    """Manual Service Level, Stopping Pattern, or per-group headway override for static Route Groups."""

    groups: tuple[str, ...]
    service_level: str | None = None
    max_headway: Mapping[str, float] = field(default_factory=dict)
    stopping_pattern: str | None = None


@dataclass(frozen=True)
class ServiceLevelConfig:
    """Definition and visual parameters for a single Service Level."""

    name: str
    kind: str
    width: float
    color: str
    max_headway: float | str | None = None
    max_gap: float | None = None
    dash: tuple[float, ...] | None = None
    fade: float = 0.0


DEFAULT_SERVICE_LEVELS: tuple[ServiceLevelConfig, ...] = (
    ServiceLevelConfig(
        name=_DEFAULT_FREQUENT_NAME,
        kind="headway",
        max_headway=AUTO_HEADWAY,
        width=_DEFAULT_FREQUENT_WIDTH,
        color=_DEFAULT_FREQUENT_COLOR,
        dash=None,
        fade=0.0,
    ),
    ServiceLevelConfig(
        name="all-day",
        kind="all-day",
        max_gap=_DEFAULT_ALL_DAY_MAX_GAP_MIN,
        width=_DEFAULT_ALL_DAY_WIDTH,
        color=_DEFAULT_ALL_DAY_COLOR,
        dash=None,
        fade=0.0,
    ),
    ServiceLevelConfig(
        name="peak-only",
        kind="peak-only",
        width=_DEFAULT_PEAK_ONLY_WIDTH,
        color=_DEFAULT_PEAK_ONLY_COLOR,
        dash=_DEFAULT_PEAK_ONLY_DASH,
        fade=0.0,
    ),
    ServiceLevelConfig(
        name="infrequent",
        kind="infrequent",
        width=_DEFAULT_INFREQUENT_WIDTH,
        color=_DEFAULT_INFREQUENT_COLOR,
        dash=None,
        fade=_DEFAULT_INFREQUENT_FADE,
    ),
)

_DEFAULT_SERVICE_LEVELS_BY_NAME: Mapping[str, ServiceLevelConfig] = {
    lvl.name: lvl for lvl in DEFAULT_SERVICE_LEVELS
}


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
    level_widths: Mapping[str, float] = field(default_factory=dict)
    route_order: str | tuple[str, ...] = ROUTE_ORDER_FREQUENT_FIRST
    one_way_width_scale: float = _DEFAULT_ONE_WAY_WIDTH_SCALE
    one_way_min_width: float = _DEFAULT_ONE_WAY_MIN_WIDTH


@dataclass(frozen=True)
class BandStationMarkerOverride:
    """Partial per-band override for ``[style.station_marker]``."""

    stroke_color: str | None = None
    stroke_width: float | None = None
    stroke_opacity: float | None = None
    fill_color: str | None = None
    fill_opacity: float | None = None
    max_circle_radius: float | None = None


@dataclass(frozen=True)
class BandStyleOverride:
    """Partial per-band override for ``[style]`` scalar layout keys, ``station_marker``, ``route_rules``, and ``level_widths``."""

    thickness: float | None = None
    spacing: float | None = None
    min_radius: float | None = None
    max_angle: float | None = None
    station_marker: BandStationMarkerOverride | None = None
    route_rules: tuple[RouteStyleRule, ...] = ()
    level_widths: Mapping[str, float] = field(default_factory=dict)
    one_way_width_scale: float | None = None
    one_way_min_width: float | None = None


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
    topology_from: str | None = None
    stop_dots: bool | None = None
    style: BandStyleOverride = field(default_factory=BandStyleOverride)
    stations: BandStationsOverride = field(default_factory=BandStationsOverride)
    topology: BandTopologyOverride = field(default_factory=BandTopologyOverride)

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", f"z{self.min_zoom}-{self.max_zoom}")


def band_stop_dots_enabled(band: BandConfig, *, is_top: bool) -> bool:
    """Return whether Stop Dots are drawn for *band* (defaulting on only for the most zoomed-in band)."""
    if band.stop_dots is not None:
        return bool(band.stop_dots)
    return bool(is_top)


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


def _apply_overrides(base: object, override: object, keys: Sequence[str]):
    updates = {k: v for k in keys if (v := getattr(override, k)) is not None}
    return replace(base, **updates) if updates else base


@dataclass(frozen=True)
class JarrettConfig:
    """Top-level configuration for a jarrett map generation run."""

    inputs: InputsConfig = field(default_factory=InputsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    route_groups: Mapping[str, RouteGroupConfig] = field(default_factory=dict)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    stopping_patterns: StoppingPatternsConfig = field(
        default_factory=StoppingPatternsConfig
    )
    classification_overrides: tuple[ClassificationOverrideConfig, ...] = ()
    service_levels: tuple[ServiceLevelConfig, ...] = DEFAULT_SERVICE_LEVELS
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
                raise ConfigError(f"Unknown band {band!r}. Configured bands: {available}")
        else:
            target = band

        marker = self.style.station_marker
        if target.style.station_marker is not None:
            marker = _apply_overrides(
                marker,
                target.style.station_marker,
                (
                    "stroke_color",
                    "stroke_width",
                    "stroke_opacity",
                    "fill_color",
                    "fill_opacity",
                    "max_circle_radius",
                ),
            )
        merged_level_widths = dict(self.style.level_widths)
        if target.style.level_widths:
            merged_level_widths.update(target.style.level_widths)
        resolved_style = replace(
            _apply_overrides(
                self.style,
                target.style,
                (
                    "thickness",
                    "spacing",
                    "min_radius",
                    "max_angle",
                    "one_way_width_scale",
                    "one_way_min_width",
                ),
            ),
            station_marker=marker,
            route_rules=(*self.style.route_rules, *target.style.route_rules),
            level_widths=merged_level_widths,
        )
        resolved_stations = _apply_overrides(
            self.stations,
            target.stations,
            ("routes", "extra", "circular", "along_route", "min_spacing", "priority", "route_weights"),
        )
        resolved_topo = _apply_overrides(
            self.topology, target.topology, (*_TOPOLOGY_DIM_FIELDS, "turn_threshold")
        )
        return ResolvedBandConfig(
            band=target,
            style=resolved_style,
            stations=resolved_stations,
            topology=resolved_topo,
        )

    def stop_dots_enabled(self, band: BandConfig | str) -> bool:
        """Return whether Stop Dots are enabled for *band* (defaulting on only for ``bands[-1]``)."""
        if isinstance(band, str):
            target = next((b for b in self.bands if b.name == band), None)
            if target is None:
                available = ", ".join(b.name for b in self.bands)
                raise ConfigError(f"Unknown band {band!r}. Configured bands: {available}")
        else:
            target = band
        is_top = bool(self.bands) and target.name == self.bands[-1].name
        return band_stop_dots_enabled(target, is_top=is_top)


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
        {"feeds", "exclude_shapes", "roads", "roundabouts", "download_timeout", "service_date"},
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
    service_date: str | None = None
    if "service_date" in raw:
        try:
            service_date = parse_service_date(raw["service_date"]).isoformat()
        except ValueError as exc:
            raise ConfigError(f"Invalid inputs.service_date: {exc}") from exc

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
        service_date=service_date,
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
    geojson = (
        _resolve_path(_expect_str(raw["geojson"], "output.geojson"), base_dir)
        if "geojson" in raw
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
            {
                "path",
                "basemap",
                "glyphs_fallback",
                "before_layer",
                "hide_basemap_transit",
                "hide_basemap_road_shields",
                "street_names_below_overlay",
            },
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
            hide_basemap_road_shields=_expect_bool(
                ov_raw.get("hide_basemap_road_shields", True),
                "output.overlay.hide_basemap_road_shields",
            ),
            street_names_below_overlay=_expect_bool(
                ov_raw.get("street_names_below_overlay", True),
                "output.overlay.street_names_below_overlay",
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
            'Replace it with \'cache.topology_dir\' (e.g. topology_dir = ".topology_cache").'
        )
    _check_keys(raw, {"topology_dir", "gtfs_dir"}, "[cache]")
    return CacheConfig(
        topology_dir=_resolve_path(
            _expect_str(raw.get("topology_dir", ".topology_cache"), "cache.topology_dir"),
            base_dir,
        ),
        gtfs_dir=_resolve_path(
            _expect_str(raw.get("gtfs_dir", ".gtfs_cache"), "cache.gtfs_dir"),
            base_dir,
        ),
    )


_REMOVED_ROUTE_GROUP_KEYS: dict[str, str] = {
    "include": "use 'any_of' (or 'all_of')",
    "exclude": "use 'none_of' (combined with 'all_of')",
    "exclude_routes": "define a 'routes' group and combine with 'none_of' / 'all_of'",
    "exclude_route_types": "define a 'route_types' group and combine with 'none_of' / 'all_of'",
}


def _parse_route_groups(raw: Mapping[str, object]) -> dict[str, RouteGroupConfig]:
    allowed = set(SELECTOR_KEYS)
    selector_list = ", ".join(repr(k) for k in SELECTOR_KEYS)
    groups: dict[str, RouteGroupConfig] = {}
    for name, value in raw.items():
        if not isinstance(name, str):
            raise ConfigError("Route Group names under [route_groups] must be strings")
        section = f"[route_groups.{name}]"
        table = _expect_table(value, section)
        removed = [k for k in _REMOVED_ROUTE_GROUP_KEYS if k in table]
        if removed:
            hints = "; ".join(f"{k!r} -> {_REMOVED_ROUTE_GROUP_KEYS[k]}" for k in removed)
            raise ConfigError(f"Removed key(s) in {section}: {hints}")
        _check_keys(table, allowed, section)
        if not table:
            raise ConfigError(
                f"{section} must specify exactly one selector key ({selector_list})"
            )
        if len(table) > 1:
            got = ", ".join(repr(k) for k in sorted(table))
            raise ConfigError(
                f"{section} may specify only one selector key, got {got}; "
                "combine groups using 'any_of', 'all_of', or 'none_of'"
            )
        key = next(iter(table))
        if key == "route_types":
            parsed: tuple[int, ...] | tuple[str, ...] = _expect_int_tuple(
                table[key], f"{section}.{key}"
            )
        else:
            parsed = _expect_str_tuple(table[key], f"{section}.{key}")
        if not parsed:
            raise ConfigError(f"{section}.{key} must be a non-empty list")
        groups[name] = RouteGroupConfig(**{key: parsed})
    validate_route_groups(groups)
    return groups


def _parse_dim_value(value: object, name: str, key: str) -> float:
    return (
        _expect_nonneg_float(value, name)
        if key in _NONNEG_DIM_FIELDS
        else _expect_positive_float(value, name)
    )


def _parse_dimension_fields(
    raw: Mapping[str, object],
    section: str,
    fields: Sequence[str] = _TOPOLOGY_DIM_FIELDS,
) -> dict[str, Dimension]:
    allowed = {"turn_threshold"}
    for key in fields:
        allowed.update((key, f"{key}_m"))
    _check_keys(raw, allowed, section)
    parsed: dict[str, Dimension] = {}
    for key in fields:
        m_key = f"{key}_m"
        if key in raw and m_key in raw:
            raise ConfigError(f"Cannot specify both {key!r} and {m_key!r} in {section}")
        if key in raw:
            parsed[key] = Dimension(_parse_dim_value(raw[key], f"{section}.{key}", key), "px")
        elif m_key in raw:
            parsed[key] = Dimension(_parse_dim_value(raw[m_key], f"{section}.{m_key}", key), "m")
    return parsed


def _parse_topology(raw: Mapping[str, object]) -> TopologyConfig:
    fields = (*_TOPOLOGY_DIM_FIELDS, *_BASE_TOPOLOGY_DIM_FIELDS)
    dims = _parse_dimension_fields(raw, "[topology]", fields)
    defaults = TopologyConfig()
    kwargs: dict[str, object] = {
        key: dims.get(key, getattr(defaults, key)) for key in fields
    }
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
    return StationsConfig(
        routes=_expect_str_tuple(raw.get("routes", []), "stations.routes"),
        extra=_expect_str_tuple(raw.get("extra", []), "stations.extra"),
        circular=_expect_str_tuple(raw.get("circular", []), "stations.circular"),
        along_route=_expect_str_tuple(raw.get("along_route", []), "stations.along_route"),
        directional_suffix_pattern=dir_pattern,
        connecting_bus_suffix_pattern=bus_pattern,
        min_spacing=(
            _expect_positive_float(raw["min_spacing"], "stations.min_spacing")
            if "min_spacing" in raw
            else None
        ),
        priority=_expect_str_tuple(raw.get("priority", []), "stations.priority"),
        route_weights=(
            _expect_float_dict(raw["route_weights"], "stations.route_weights")
            if "route_weights" in raw
            else {}
        ),
    )


def _parse_station_marker_style(raw: Mapping[str, object]) -> StationMarkerStyle:
    _check_keys(
        raw,
        {
            "stroke_color",
            "stroke_width",
            "stroke_opacity",
            "fill_color",
            "fill_opacity",
            "max_circle_radius",
        },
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
        max_circle_radius=(
            _expect_positive_float(
                raw["max_circle_radius"], "style.station_marker.max_circle_radius"
            )
            if "max_circle_radius" in raw
            else None
        ),
    )


def _parse_station_label_style(raw: Mapping[str, object]) -> StationLabelStyle:
    sec = "style.station_label"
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
        f"[{sec}]",
    )
    patterns = tuple(
        _validate_regex(pat, f"{sec}.strip_patterns[{idx}]")
        for idx, pat in enumerate(
            _expect_str_tuple(raw.get("strip_patterns", []), f"{sec}.strip_patterns")
        )
    )
    return StationLabelStyle(
        strip_patterns=patterns,
        name_overrides=_expect_str_dict(raw["name_overrides"], f"{sec}.name_overrides")
        if "name_overrides" in raw
        else {},
        font_size=_expect_positive_float(raw.get("font_size", 11.0), f"{sec}.font_size"),
        hub_font_size=_expect_positive_float(raw.get("hub_font_size", 13.0), f"{sec}.hub_font_size"),
        text_color=_normalize_hex_hash(raw.get("text_color", "#1e293b"), f"{sec}.text_color"),
        halo_color=_normalize_hex_hash(raw.get("halo_color", "#ffffff"), f"{sec}.halo_color"),
        halo_width=_expect_nonneg_float(raw.get("halo_width", 1.5), f"{sec}.halo_width"),
        max_width=_expect_positive_float(raw.get("max_width", 10.0), f"{sec}.max_width"),
    )


def _parse_route_shield_style(raw: Mapping[str, object]) -> RouteShieldStyle:
    sec = "style.route_shield"
    _check_keys(
        raw,
        {
            "label_overrides",
            "font_size",
            "spacing",
            "casing_color",
            "casing_width",
            "padding",
            "station_clearance_px",
            "rotate",
        },
        f"[{sec}]",
    )
    return RouteShieldStyle(
        label_overrides=_expect_str_dict(raw["label_overrides"], f"{sec}.label_overrides")
        if "label_overrides" in raw
        else {},
        font_size=_expect_positive_float(raw.get("font_size", 10.0), f"{sec}.font_size"),
        spacing=_expect_positive_float(
            raw.get("spacing", DEFAULT_SHIELD_SPACING_PX), f"{sec}.spacing"
        ),
        casing_color=_normalize_hex_hash(raw.get("casing_color", "#ffffff"), f"{sec}.casing_color"),
        casing_width=_expect_nonneg_float(raw.get("casing_width", 1.0), f"{sec}.casing_width"),
        padding=_expect_nonneg_float(raw.get("padding", 2.0), f"{sec}.padding"),
        station_clearance_px=_expect_nonneg_float(
            raw.get("station_clearance_px", 4.0), f"{sec}.station_clearance_px"
        ),
        rotate=_expect_bool(raw.get("rotate", True), f"{sec}.rotate"),
    )


def _parse_route_rule(
    raw: object, idx: int, *, section_prefix: str = "style.route_rules"
) -> RouteStyleRule:
    section = f"{section_prefix}[{idx}]"
    table = _expect_table(raw, section)
    if "routes" in table or "route_types" in table:
        legacy = [k for k in ("routes", "route_types") if k in table]
        joined = ", ".join(repr(k) for k in legacy)
        raise ConfigError(
            f"Inline predicate key(s) {joined} in {section} have been removed. "
            "Define a named group under [route_groups.<name>] and reference it with "
            'groups = ["<name>"] instead.'
        )
    _check_keys(table, {"groups", "width", "width_multiplier", "color"}, section)
    if "groups" not in table:
        raise ConfigError(f"{section} must specify 'groups'")
    groups = _expect_str_tuple(table["groups"], f"{section}.groups")
    if not groups:
        raise ConfigError(f"{section}.groups must be a non-empty list of Route Group names")
    width = _expect_positive_float(table["width"], f"{section}.width") if "width" in table else None
    width_multiplier = (
        _expect_positive_float(table["width_multiplier"], f"{section}.width_multiplier")
        if "width_multiplier" in table
        else None
    )
    if width is not None and width_multiplier is not None:
        raise ConfigError(
            f"{section} cannot specify both 'width' and 'width_multiplier'"
        )
    color = _normalize_hex_bare(table["color"], f"{section}.color") if "color" in table else None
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


def _parse_route_order(value: object, name: str) -> str | tuple[str, ...]:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned not in _VALID_ROUTE_ORDER_MODES:
            valid = ", ".join(repr(v) for v in sorted(_VALID_ROUTE_ORDER_MODES))
            raise ConfigError(
                f"Invalid {name} {value!r}; expected {valid}, or a list of route IDs/short names"
            )
        return cleaned
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        entries = tuple(v.strip() for v in value)
        for entry in entries:
            validate_route_pattern(entry, name)
        return entries
    valid = ", ".join(repr(v) for v in sorted(_VALID_ROUTE_ORDER_MODES))
    raise ConfigError(
        f"Expected {valid}, or a list of route IDs/short names for {name}"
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
            "route_order",
            "one_way_width_scale",
            "one_way_min_width",
            "station_marker",
            "station_label",
            "route_shield",
            "route_rules",
        },
        "[style]",
    )
    station_marker = (
        _parse_station_marker_style(_expect_table(raw["station_marker"], "[style.station_marker]"))
        if "station_marker" in raw
        else StationMarkerStyle()
    )
    station_label = (
        _parse_station_label_style(_expect_table(raw["station_label"], "[style.station_label]"))
        if "station_label" in raw
        else StationLabelStyle()
    )
    route_shield = (
        _parse_route_shield_style(_expect_table(raw["route_shield"], "[style.route_shield]"))
        if "route_shield" in raw
        else RouteShieldStyle()
    )
    rules_raw = raw.get("route_rules", [])
    if not isinstance(rules_raw, list):
        raise ConfigError("Expected a list of tables for [[style.route_rules]]")
    route_rules = tuple(_parse_route_rule(r, i) for i, r in enumerate(rules_raw))
    route_order = (
        _parse_route_order(raw["route_order"], "style.route_order")
        if "route_order" in raw
        else ROUTE_ORDER_FREQUENT_FIRST
    )
    return StyleConfig(
        thickness=_expect_positive_float(raw.get("thickness", 3.0), "style.thickness"),
        spacing=_expect_nonneg_float(raw.get("spacing", 1.0), "style.spacing"),
        min_radius=_expect_nonneg_float(raw.get("min_radius", 3.0), "style.min_radius"),
        max_angle=_expect_positive_float(raw.get("max_angle", 20.0), "style.max_angle"),
        fallback_color=_normalize_hex_bare(raw.get("fallback_color", "666666"), "style.fallback_color"),
        station_marker=station_marker,
        station_label=station_label,
        route_shield=route_shield,
        route_rules=route_rules,
        route_order=route_order,
        one_way_width_scale=_expect_positive_float(
            raw.get("one_way_width_scale", _DEFAULT_ONE_WAY_WIDTH_SCALE),
            "style.one_way_width_scale",
        ),
        one_way_min_width=_expect_nonneg_float(
            raw.get("one_way_min_width", _DEFAULT_ONE_WAY_MIN_WIDTH),
            "style.one_way_min_width",
        ),
    )


def _parse_optional_fields(
    raw: Mapping[str, object], section: str, parsers: Mapping[str, object]
) -> dict[str, object]:
    _check_keys(raw, set(parsers), section)
    return {k: fn(raw[k], f"{section}.{k}") for k, fn in parsers.items() if k in raw}


def _parse_shields_selector(value: object, name: str) -> str | tuple[str, ...]:
    if isinstance(value, str):
        if value not in ("all", "none"):
            raise ConfigError(
                f"Expected 'all', 'none', or a list of Route Group names for {name}, got {value!r}"
            )
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise ConfigError(f"Expected 'all', 'none', or a list of Route Group names for {name}")


def _parse_band_topology(raw: Mapping[str, object], section: str) -> BandTopologyOverride:
    dims = _parse_dimension_fields(raw, section)
    turn = (
        _expect_positive_float(raw["turn_threshold"], f"{section}.turn_threshold")
        if "turn_threshold" in raw
        else None
    )
    return BandTopologyOverride(**dims, turn_threshold=turn)


def _parse_band_stations(raw: Mapping[str, object], section: str) -> BandStationsOverride:
    return BandStationsOverride(
        **_parse_optional_fields(
            raw,
            section,
            {
                "routes": _expect_str_tuple,
                "extra": _expect_str_tuple,
                "circular": _expect_str_tuple,
                "along_route": _expect_str_tuple,
                "min_spacing": _expect_positive_float,
                "priority": _expect_str_tuple,
                "route_weights": _expect_float_dict,
            },
        )
    )


def _parse_classification(raw: Mapping[str, object]) -> ClassificationConfig:
    _check_keys(
        raw,
        {
            "enabled",
            "show_late_night",
            "show_weekend_only",
            "headway_allowance",
            "max_gap_factor",
            "discovery_headways",
            "discovery_share",
            "level_change_share",
            "min_stretch_m",
            "windows",
        },
        "[classification]",
    )
    headway_allowance = _expect_nonneg_float(
        raw.get("headway_allowance", _DEFAULT_HEADWAY_ALLOWANCE),
        "classification.headway_allowance",
    )
    max_gap_factor = _expect_positive_float(
        raw.get("max_gap_factor", _DEFAULT_MAX_GAP_FACTOR),
        "classification.max_gap_factor",
    )
    if "discovery_headways" in raw:
        dh_raw = raw["discovery_headways"]
        if not isinstance(dh_raw, list) or not dh_raw:
            raise ConfigError(
                "classification.discovery_headways must be a non-empty list of positive numbers"
            )
        discovery_headways = tuple(
            _expect_positive_float(v, f"classification.discovery_headways[{i}]")
            for i, v in enumerate(dh_raw)
        )
        for prev, curr in zip(discovery_headways[:-1], discovery_headways[1:]):
            if prev >= curr:
                raise ConfigError(
                    "classification.discovery_headways must be strictly ascending, "
                    f"got {prev} before {curr}"
                )
    else:
        discovery_headways = _DEFAULT_DISCOVERY_HEADWAYS

    discovery_share = _expect_positive_float(
        raw.get("discovery_share", _DEFAULT_DISCOVERY_SHARE),
        "classification.discovery_share",
    )
    if discovery_share > 1:
        raise ConfigError(
            f"classification.discovery_share must be in (0, 1], got {discovery_share!r}"
        )
    level_change_share = _expect_nonneg_float(
        raw.get("level_change_share", _DEFAULT_LEVEL_CHANGE_SHARE),
        "classification.level_change_share",
    )
    if level_change_share > 1:
        raise ConfigError(
            f"classification.level_change_share must be in [0, 1], got {level_change_share!r}"
        )
    min_stretch_m = _expect_nonneg_float(
        raw.get("min_stretch_m", _DEFAULT_MIN_STRETCH_M),
        "classification.min_stretch_m",
    )

    windows = ClassificationWindowsConfig()
    if "windows" in raw:
        w_raw = _expect_table(raw["windows"], "[classification.windows]")
        _check_keys(w_raw, set(_VALID_WINDOW_KEYS), "[classification.windows]")
        am_peak = (
            _parse_time_window(w_raw["am_peak"], "classification.windows.am_peak")
            if "am_peak" in w_raw
            else _parse_time_window(_DEFAULT_AM_PEAK_WINDOW, "classification.windows.am_peak")
        )
        midday = (
            _parse_time_window(w_raw["midday"], "classification.windows.midday")
            if "midday" in w_raw
            else _parse_time_window(_DEFAULT_MIDDAY_WINDOW, "classification.windows.midday")
        )
        pm_peak = (
            _parse_time_window(w_raw["pm_peak"], "classification.windows.pm_peak")
            if "pm_peak" in w_raw
            else _parse_time_window(_DEFAULT_PM_PEAK_WINDOW, "classification.windows.pm_peak")
        )
        windows = ClassificationWindowsConfig(
            am_peak=am_peak,
            midday=midday,
            pm_peak=pm_peak,
        )

    return ClassificationConfig(
        enabled=_expect_bool(raw.get("enabled", True), "classification.enabled"),
        show_late_night=_expect_bool(
            raw.get("show_late_night", False), "classification.show_late_night"
        ),
        show_weekend_only=_expect_bool(
            raw.get("show_weekend_only", False), "classification.show_weekend_only"
        ),
        headway_allowance=headway_allowance,
        max_gap_factor=max_gap_factor,
        discovery_headways=discovery_headways,
        discovery_share=discovery_share,
        level_change_share=level_change_share,
        min_stretch_m=min_stretch_m,
        windows=windows,
    )


def _parse_dash(value: object, name: str) -> tuple[float, ...] | None:
    if not isinstance(value, list):
        raise ConfigError(f"Expected a list of numbers for {name}")
    if not value:
        return None
    if len(value) < _MIN_DASH_ELEMENTS:
        raise ConfigError(
            f"{name} must be empty or contain at least {_MIN_DASH_ELEMENTS} positive numbers"
        )
    return tuple(_expect_positive_float(v, f"{name}[{i}]") for i, v in enumerate(value))


def _parse_max_headway(value: object, name: str) -> float | str:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned == AUTO_HEADWAY:
            return AUTO_HEADWAY
        raise ConfigError(
            f"Expected a positive number or {AUTO_HEADWAY!r} for {name}, got {value!r}"
        )
    return _expect_positive_float(value, name)


def _parse_fade(value: object, name: str) -> float:
    fade = _expect_nonneg_float(value, name)
    if fade > 1:
        raise ConfigError(f"{name} must be in [0, 1], got {fade!r}")
    return fade


def _parse_service_levels(
    raw: object,
    classification: ClassificationConfig,
) -> tuple[ServiceLevelConfig, ...]:
    if not isinstance(raw, list):
        raise ConfigError("Expected a list of tables for [[service_levels]]")

    allowed = {"name", "max_headway", "max_gap", "width", "color", "dash", "fade"}
    seen: set[str] = set()
    headway_levels: list[ServiceLevelConfig] = []
    builtin_overrides: dict[str, ServiceLevelConfig] = {}

    for idx, entry in enumerate(raw):
        sec = f"service_levels[{idx}]"
        table = _expect_table(entry, sec)
        _check_keys(table, allowed, sec)
        if "name" not in table:
            raise ConfigError(f"{sec} is missing required key 'name'")
        name = _expect_str(table["name"], f"{sec}.name").strip()
        if not name:
            raise ConfigError(f"{sec}.name must be non-empty")
        if name in seen:
            raise ConfigError(f"Duplicate Service Level name {name!r} in [[service_levels]]")
        seen.add(name)

        if name in _BUILTIN_TIME_LEVEL_SET:
            base = _DEFAULT_SERVICE_LEVELS_BY_NAME[name]
            if "max_headway" in table:
                raise ConfigError(
                    f"{sec}.max_headway is not allowed on built-in Service Level {name!r}"
                )
            if "max_gap" in table and name != "all-day":
                raise ConfigError(
                    f"{sec}.max_gap is only allowed on 'all-day', not {name!r}"
                )
            max_gap = (
                _expect_positive_float(table["max_gap"], f"{sec}.max_gap")
                if "max_gap" in table
                else base.max_gap
            )
            width = (
                _expect_positive_float(table["width"], f"{sec}.width")
                if "width" in table
                else base.width
            )
            color = (
                _normalize_hex_bare(table["color"], f"{sec}.color")
                if "color" in table
                else base.color
            )
            dash = _parse_dash(table["dash"], f"{sec}.dash") if "dash" in table else base.dash
            fade = _parse_fade(table["fade"], f"{sec}.fade") if "fade" in table else base.fade
            builtin_overrides[name] = ServiceLevelConfig(
                name=name,
                kind=base.kind,
                max_headway=None,
                max_gap=max_gap,
                width=width,
                color=color,
                dash=dash,
                fade=fade,
            )
        else:
            if "max_gap" in table:
                raise ConfigError(
                    f"{sec}.max_gap is not allowed on headway Service Level {name!r}"
                )
            is_default_freq = name == _DEFAULT_FREQUENT_NAME
            if "max_headway" in table:
                max_headway: float | str = _parse_max_headway(
                    table["max_headway"], f"{sec}.max_headway"
                )
            elif is_default_freq:
                max_headway = AUTO_HEADWAY
            else:
                raise ConfigError(
                    f"{sec} (headway Service Level {name!r}) is missing required key 'max_headway'"
                )
            if "width" in table:
                width = _expect_positive_float(table["width"], f"{sec}.width")
            elif is_default_freq:
                width = _DEFAULT_FREQUENT_WIDTH
            else:
                raise ConfigError(
                    f"{sec} (headway Service Level {name!r}) is missing required key 'width'"
                )
            color = (
                _normalize_hex_bare(table["color"], f"{sec}.color")
                if "color" in table
                else _DEFAULT_FREQUENT_COLOR
            )
            dash = _parse_dash(table["dash"], f"{sec}.dash") if "dash" in table else None
            fade = _parse_fade(table["fade"], f"{sec}.fade") if "fade" in table else 0.0
            headway_levels.append(
                ServiceLevelConfig(
                    name=name,
                    kind="headway",
                    max_headway=max_headway,
                    max_gap=None,
                    width=width,
                    color=color,
                    dash=dash,
                    fade=fade,
                )
            )

    if not headway_levels:
        headway_levels = [_DEFAULT_SERVICE_LEVELS_BY_NAME[_DEFAULT_FREQUENT_NAME]]

    _validate_headway_levels(headway_levels, classification.discovery_headways)

    builtins_resolved = [
        builtin_overrides.get(name, _DEFAULT_SERVICE_LEVELS_BY_NAME[name])
        for name in BUILTIN_TIME_LEVELS
    ]
    return tuple([*headway_levels, *builtins_resolved])


def _validate_headway_levels(
    headway_levels: Sequence[ServiceLevelConfig],
    discovery_headways: tuple[float, ...],
) -> None:
    auto_indices = [
        i for i, lvl in enumerate(headway_levels) if lvl.max_headway == AUTO_HEADWAY
    ]
    if len(auto_indices) > 1:
        names = ", ".join(repr(headway_levels[i].name) for i in auto_indices)
        raise ConfigError(
            f"At most one headway Service Level may use max_headway = {AUTO_HEADWAY!r}, got {names}"
        )

    prev_numeric: tuple[str, float] | None = None
    for lvl in headway_levels:
        if isinstance(lvl.max_headway, (int, float)):
            cur = float(lvl.max_headway)
            if prev_numeric is not None and prev_numeric[1] >= cur:
                raise ConfigError(
                    "Headway Service Levels must have strictly ascending max_headway "
                    f"(tightest headway first): {prev_numeric[0]!r} ({prev_numeric[1]}) "
                    f"before {lvl.name!r} ({cur})"
                )
            prev_numeric = (lvl.name, cur)

    if auto_indices:
        auto_idx = auto_indices[0]
        auto_name = headway_levels[auto_idx].name
        prev_h = next(
            (
                float(headway_levels[i].max_headway)
                for i in range(auto_idx - 1, -1, -1)
                if isinstance(headway_levels[i].max_headway, (int, float))
            ),
            None,
        )
        next_h = next(
            (
                float(headway_levels[i].max_headway)
                for i in range(auto_idx + 1, len(headway_levels))
                if isinstance(headway_levels[i].max_headway, (int, float))
            ),
            None,
        )
        if prev_h is not None and next_h is not None and prev_h >= next_h:
            raise ConfigError(
                f"Auto headway Service Level {auto_name!r} sits between out-of-order "
                f"headways ({prev_h} and {next_h})"
            )
        candidates = [
            h
            for h in discovery_headways
            if (prev_h is None or h > prev_h) and (next_h is None or h < next_h)
        ]
        if not candidates:
            raise ConfigError(
                f"No candidate in classification.discovery_headways {list(discovery_headways)} "
                f"fits for auto Service Level {auto_name!r} between bounds "
                f"({prev_h}, {next_h})"
            )


def _parse_band_style(
    raw: Mapping[str, object],
    section: str,
    *,
    ignore_level_widths: bool = False,
) -> BandStyleOverride:
    marker_parsers = {
        "stroke_color": _normalize_hex_hash,
        "stroke_width": _expect_nonneg_float,
        "stroke_opacity": _expect_nonneg_float,
        "fill_color": _normalize_hex_hash,
        "fill_opacity": _expect_nonneg_float,
        "max_circle_radius": _expect_positive_float,
    }
    parsers: dict[str, object] = {
        "thickness": _expect_positive_float,
        "spacing": _expect_nonneg_float,
        "min_radius": _expect_nonneg_float,
        "max_angle": _expect_positive_float,
        "one_way_width_scale": _expect_positive_float,
        "one_way_min_width": _expect_nonneg_float,
        "station_marker": lambda v, n: BandStationMarkerOverride(
            **_parse_optional_fields(_expect_table(v, n), n, marker_parsers)
        ),
        "route_rules": lambda v, n: tuple(
            _parse_route_rule(r, i, section_prefix=n) for i, r in enumerate(v)
        )
        if isinstance(v, list)
        else (_ for _ in ()).throw(ConfigError(f"Expected a list of tables for {n}")),
        "level_widths": (
            (lambda _v, _n: {})
            if ignore_level_widths
            else _expect_positive_float_dict
        ),
    }
    parsed = _parse_optional_fields(raw, section, parsers)
    return BandStyleOverride(**parsed)


def _parse_bands(
    raw: object,
    *,
    ignore_level_widths: bool = False,
) -> tuple[BandConfig, ...]:
    if not isinstance(raw, list):
        raise ConfigError("Expected a list of tables for [[bands]]")
    if not raw:
        raise ConfigError("[[bands]] must contain at least one band when specified")

    allowed = {
        "name", "min_zoom", "max_zoom", "reference_zoom",
        "routes", "labels", "shields", "topology_from", "stop_dots",
        "style", "stations", "topology",
    }
    bands: list[BandConfig] = []
    for idx, entry in enumerate(raw):
        sec = f"bands[{idx}]"
        table = _expect_table(entry, sec)
        _check_keys(table, allowed, sec)
        for required in ("min_zoom", "max_zoom", "reference_zoom"):
            if required not in table:
                raise ConfigError(f"{sec} is missing required key {required!r}")
        min_z = _expect_int(table["min_zoom"], f"{sec}.min_zoom")
        max_z = _expect_int(table["max_zoom"], f"{sec}.max_zoom")
        ref_z = _expect_float(table["reference_zoom"], f"{sec}.reference_zoom")
        if not (min_z < max_z):
            raise ConfigError(f"{sec} must satisfy min_zoom < max_zoom, got min_zoom={min_z}, max_zoom={max_z}")
        if not (min_z <= ref_z <= max_z):
            raise ConfigError(
                f"{sec} must satisfy min_zoom <= reference_zoom <= max_zoom, "
                f"got min_zoom={min_z}, reference_zoom={ref_z}, max_zoom={max_z}"
            )
        name = _expect_str(table["name"], f"{sec}.name").strip() if "name" in table else f"z{min_z}-{max_z}"
        if not name:
            raise ConfigError(f"{sec}.name must be non-empty")
        labels = _expect_str(table.get("labels", "all"), f"{sec}.labels")
        if labels not in _VALID_LABEL_MODES:
            raise ConfigError(f"{sec}.labels must be one of 'all', 'priority', or 'none', got {labels!r}")
        topology_from: str | None = None
        if "topology_from" in table:
            topology_from = _expect_str(table["topology_from"], f"{sec}.topology_from").strip()
            if not topology_from:
                raise ConfigError(f"{sec}.topology_from must be non-empty")
            if "topology" in table:
                raise ConfigError(
                    f"{sec} cannot specify both 'topology_from' and [bands.topology] overrides; "
                    "shared-topology bands reuse the target band's Road Topology as-is"
                )
        bands.append(
            BandConfig(
                min_zoom=min_z,
                max_zoom=max_z,
                reference_zoom=ref_z,
                name=name,
                routes=_expect_str_tuple(table.get("routes", [ALL_ROUTES_GROUP]), f"{sec}.routes"),
                labels=labels,
                shields=_parse_shields_selector(table.get("shields", "all"), f"{sec}.shields"),
                topology_from=topology_from,
                stop_dots=(
                    _expect_bool(table["stop_dots"], f"{sec}.stop_dots")
                    if "stop_dots" in table
                    else None
                ),
                style=_parse_band_style(
                    _expect_table(table["style"], f"{sec}.style"),
                    f"{sec}.style",
                    ignore_level_widths=ignore_level_widths,
                )
                if "style" in table else BandStyleOverride(),
                stations=_parse_band_stations(_expect_table(table["stations"], f"{sec}.stations"), f"{sec}.stations")
                if "stations" in table else BandStationsOverride(),
                topology=_parse_band_topology(_expect_table(table["topology"], f"{sec}.topology"), f"{sec}.topology")
                if "topology" in table else BandTopologyOverride(),
            )
        )

    bands.sort(key=lambda b: b.min_zoom)
    seen: set[str] = set()
    for band in bands:
        if band.name in seen:
            raise ConfigError(f"Duplicate band name {band.name!r} in [[bands]]")
        seen.add(band.name)
    for prev, curr in zip(bands[:-1], bands[1:]):
        if prev.max_zoom != curr.min_zoom:
            raise ConfigError(
                "[[bands]] must be contiguous with no gaps or overlaps: "
                f"band {prev.name!r} ends at max_zoom={prev.max_zoom}, "
                f"but band {curr.name!r} starts at min_zoom={curr.min_zoom}"
            )
    by_name = {band.name: band for band in bands}
    configured_names = ", ".join(b.name for b in bands)
    for band in bands:
        if band.topology_from is None:
            continue
        if band.topology_from == band.name:
            raise ConfigError(
                f"Band {band.name!r} cannot reference itself in topology_from"
            )
        target = by_name.get(band.topology_from)
        if target is None:
            raise ConfigError(
                f"Band {band.name!r} references unknown band {band.topology_from!r} "
                f"in topology_from. Configured bands: {configured_names}"
            )
        if target.topology_from is not None:
            raise ConfigError(
                f"Band {band.name!r} cannot chain topology_from={band.topology_from!r}: "
                f"target band {target.name!r} also uses topology_from={target.topology_from!r}. "
                "topology_from must reference a band that owns its own Road Topology."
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
        for idx, rule in enumerate(band.style.route_rules):
            _check_group_refs(
                rule.groups, known, f"bands[{band.name!r}].style.route_rules[{idx}].groups"
            )
        if isinstance(band.shields, tuple):
            _check_group_refs(band.shields, known, f"bands[{band.name!r}].shields")
        if band.stations.routes is not None:
            _check_group_refs(band.stations.routes, known, f"bands[{band.name!r}].stations.routes")
        if band.stations.route_weights is not None:
            _check_group_refs(band.stations.route_weights, known, f"bands[{band.name!r}].stations.route_weights")


def _parse_stopping_patterns(raw: Mapping[str, object]) -> StoppingPatternsConfig:
    _check_keys(
        raw,
        {
            "detect",
            "min_spacing_m",
            "min_passed_stops",
            "min_passed_share",
            "intercity_gap_m",
            "intercity_share",
        },
        "[stopping_patterns]",
    )
    min_spacing_m = _expect_nonneg_float(
        raw.get("min_spacing_m", _DEFAULT_STOPPING_MIN_SPACING_M),
        "stopping_patterns.min_spacing_m",
    )
    min_passed_stops = _expect_int(
        raw.get("min_passed_stops", _DEFAULT_STOPPING_MIN_PASSED_STOPS),
        "stopping_patterns.min_passed_stops",
    )
    if min_passed_stops < 0:
        raise ConfigError(
            f"stopping_patterns.min_passed_stops must be non-negative, got {min_passed_stops!r}"
        )
    min_passed_share = _expect_nonneg_float(
        raw.get("min_passed_share", _DEFAULT_STOPPING_MIN_PASSED_SHARE),
        "stopping_patterns.min_passed_share",
    )
    if min_passed_share > 1:
        raise ConfigError(
            f"stopping_patterns.min_passed_share must be in [0, 1], got {min_passed_share!r}"
        )
    intercity_gap_m = _expect_nonneg_float(
        raw.get("intercity_gap_m", _DEFAULT_STOPPING_INTERCITY_GAP_M),
        "stopping_patterns.intercity_gap_m",
    )
    intercity_share = _expect_nonneg_float(
        raw.get("intercity_share", _DEFAULT_STOPPING_INTERCITY_SHARE),
        "stopping_patterns.intercity_share",
    )
    if intercity_share > 1:
        raise ConfigError(
            f"stopping_patterns.intercity_share must be in [0, 1], got {intercity_share!r}"
        )
    return StoppingPatternsConfig(
        detect=_expect_bool(raw.get("detect", True), "stopping_patterns.detect"),
        min_spacing_m=min_spacing_m,
        min_passed_stops=min_passed_stops,
        min_passed_share=min_passed_share,
        intercity_gap_m=intercity_gap_m,
        intercity_share=intercity_share,
    )


def _parse_classification_overrides(
    raw: object,
    *,
    keep_only_stopping_pattern: bool = False,
) -> tuple[ClassificationOverrideConfig, ...]:
    if not isinstance(raw, list):
        raise ConfigError("Expected a list of tables for [[classification_overrides]]")

    allowed = {"groups", "service_level", "max_headway", "stopping_pattern"}
    overrides: list[ClassificationOverrideConfig] = []
    for idx, entry in enumerate(raw):
        sec = f"classification_overrides[{idx}]"
        table = _expect_table(entry, sec)
        if keep_only_stopping_pattern and "stopping_pattern" not in table:
            if "service_level" in table or "max_headway" in table:
                continue
        _check_keys(table, allowed, sec)
        if "groups" not in table:
            raise ConfigError(f"{sec} must specify 'groups'")
        groups = _expect_str_tuple(table["groups"], f"{sec}.groups")
        if not groups:
            raise ConfigError(f"{sec}.groups must be a non-empty list of Route Group names")

        service_level: str | None = None
        if not keep_only_stopping_pattern and "service_level" in table:
            service_level = _expect_str(
                table["service_level"], f"{sec}.service_level"
            ).strip()
            if not service_level:
                raise ConfigError(f"{sec}.service_level must be non-empty")

        max_headway: dict[str, float] = {}
        if not keep_only_stopping_pattern and "max_headway" in table:
            max_headway = _expect_positive_float_dict(
                table["max_headway"], f"{sec}.max_headway"
            )
            if not max_headway:
                raise ConfigError(f"{sec}.max_headway must be a non-empty table")

        stopping_pattern: str | None = None
        if "stopping_pattern" in table:
            stopping_pattern = _expect_str(
                table["stopping_pattern"], f"{sec}.stopping_pattern"
            ).strip()
            if not stopping_pattern:
                raise ConfigError(f"{sec}.stopping_pattern must be non-empty")

        if service_level is None and not max_headway and stopping_pattern is None:
            raise ConfigError(
                f"{sec} must set at least one of 'service_level', 'max_headway', "
                "or 'stopping_pattern'"
            )

        overrides.append(
            ClassificationOverrideConfig(
                groups=groups,
                service_level=service_level,
                max_headway=max_headway,
                stopping_pattern=stopping_pattern,
            )
        )
    return tuple(overrides)


def _raw_overrides_have_level_settings(raw_overrides: object) -> bool:
    if not isinstance(raw_overrides, list):
        return False
    return any(
        isinstance(entry, Mapping)
        and ("service_level" in entry or "max_headway" in entry)
        for entry in raw_overrides
    )


def _validate_classification_overrides(
    overrides: Sequence[ClassificationOverrideConfig],
    route_groups: Mapping[str, RouteGroupConfig],
    service_levels: Sequence[ServiceLevelConfig],
    *,
    check_service_levels: bool = True,
) -> None:
    known_groups = {ALL_ROUTES_GROUP, *route_groups.keys()}
    known_levels = {lvl.name for lvl in service_levels}
    headway_levels = {lvl.name for lvl in service_levels if lvl.kind == "headway"}

    for idx, override in enumerate(overrides):
        sec = f"classification_overrides[{idx}]"
        _check_group_refs(override.groups, known_groups, f"{sec}.groups")
        deps = group_classification_dependencies(route_groups, override.groups)
        if deps:
            dep_list = ", ".join(repr(d) for d in sorted(deps))
            raise ConfigError(
                f"{sec}.groups cannot depend on Service Level or Stopping Pattern "
                f"(directly or through other Route Groups); found dependency on {dep_list}"
            )
        if (
            override.stopping_pattern is not None
            and override.stopping_pattern not in _STOPPING_PATTERN_SET
        ):
            valid = ", ".join(repr(p) for p in STOPPING_PATTERNS)
            raise ConfigError(
                f"Unknown Stopping Pattern {override.stopping_pattern!r} in "
                f"{sec}.stopping_pattern; expected one of {valid}"
            )
        if check_service_levels:
            if (
                override.service_level is not None
                and override.service_level not in known_levels
            ):
                raise ConfigError(
                    f"Unknown Service Level {override.service_level!r} in {sec}.service_level"
                )
            for lvl_name in override.max_headway:
                if lvl_name not in known_levels:
                    raise ConfigError(
                        f"Unknown Service Level {lvl_name!r} in {sec}.max_headway"
                    )
                if lvl_name not in headway_levels:
                    raise ConfigError(
                        f"{sec}.max_headway.{lvl_name} is not allowed because "
                        f"{lvl_name!r} is not a headway Service Level"
                    )


def _raw_bands_have_level_widths(raw_bands: object) -> bool:
    if not isinstance(raw_bands, list):
        return False
    return any(
        isinstance(entry, Mapping)
        and isinstance(entry.get("style"), Mapping)
        and "level_widths" in entry["style"]
        for entry in raw_bands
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
            "classification",
            "stopping_patterns",
            "classification_overrides",
            "service_levels",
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
    for group_name, group in route_groups.items():
        for pattern_name in group.stopping_patterns:
            if pattern_name not in _STOPPING_PATTERN_SET:
                valid = ", ".join(repr(p) for p in STOPPING_PATTERNS)
                raise ConfigError(
                    f"Unknown Stopping Pattern {pattern_name!r} in "
                    f"route_groups.{group_name}.stopping_patterns; expected one of {valid}"
                )
    classification = _parse_classification(
        _expect_table(data.get("classification", {}), "[classification]")
    )
    stopping_patterns = _parse_stopping_patterns(
        _expect_table(data.get("stopping_patterns", {}), "[stopping_patterns]")
    )
    has_service_levels = "service_levels" in data
    has_band_level_widths = "bands" in data and _raw_bands_have_level_widths(data["bands"])
    has_override_level_settings = "classification_overrides" in data and _raw_overrides_have_level_settings(
        data["classification_overrides"]
    )
    if not classification.enabled:
        for group_name, group in route_groups.items():
            if group.service_levels:
                raise ConfigError(
                    f"Route Group {group_name!r} selects by 'service_levels', which is "
                    "not allowed when classification.enabled = false"
                )
        if has_service_levels or has_band_level_widths or has_override_level_settings:
            warnings.warn(
                "Service Level settings ([[service_levels]] / bands[].style.level_widths / "
                "[[classification_overrides]]) are ignored while classification.enabled = false.",
                UserWarning,
                stacklevel=2,
            )
        service_levels = DEFAULT_SERVICE_LEVELS
        classification_overrides = (
            _parse_classification_overrides(
                data["classification_overrides"],
                keep_only_stopping_pattern=True,
            )
            if "classification_overrides" in data
            else ()
        )
        _validate_classification_overrides(
            classification_overrides,
            route_groups,
            service_levels,
            check_service_levels=False,
        )
        bands = (
            _parse_bands(data["bands"], ignore_level_widths=True)
            if "bands" in data
            else DEFAULT_BANDS
        )
    else:
        service_levels = (
            _parse_service_levels(data["service_levels"], classification)
            if has_service_levels
            else DEFAULT_SERVICE_LEVELS
        )
        known_levels = {lvl.name for lvl in service_levels}
        for group_name, group in route_groups.items():
            for level_name in group.service_levels:
                if level_name not in known_levels:
                    raise ConfigError(
                        f"Unknown Service Level {level_name!r} in "
                        f"route_groups.{group_name}.service_levels"
                    )
        classification_overrides = (
            _parse_classification_overrides(data["classification_overrides"])
            if "classification_overrides" in data
            else ()
        )
        _validate_classification_overrides(
            classification_overrides, route_groups, service_levels
        )
        bands = _parse_bands(data["bands"]) if "bands" in data else DEFAULT_BANDS
        for band in bands:
            for level_name in band.style.level_widths:
                if level_name not in known_levels:
                    raise ConfigError(
                        f"Unknown Service Level {level_name!r} in "
                        f"bands[{band.name!r}].style.level_widths"
                    )
    topology = _parse_topology(_expect_table(data.get("topology", {}), "[topology]"))
    graph = _parse_graph(_expect_table(data.get("graph", {}), "[graph]"))
    stations = _parse_stations(_expect_table(data.get("stations", {}), "[stations]"))
    style = _parse_style(_expect_table(data.get("style", {}), "[style]"))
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
        classification=classification,
        stopping_patterns=stopping_patterns,
        classification_overrides=classification_overrides,
        service_levels=service_levels,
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
