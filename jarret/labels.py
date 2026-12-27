"""Station name label formatting and placement beside each Station Marker."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

if TYPE_CHECKING:
    from .config import StationLabelStyle
    from .scene import RouteStroke, StationMarker

_WHITESPACE_RE = re.compile(r"\s+")
# Screen gap between a Station Marker's edge and its label, the same at every zoom.
LABEL_GAP_PX = 3.0
# A label this close to another Station Marker could be read as naming that one.
_AMBIGUOUS_PX = 8.0
# Rough Noto Sans text metrics (ems), for estimating the box a label covers.
_CHAR_WIDTH_EM = 0.55
_LINE_HEIGHT_EM = 1.2
# Penalties for choosing a side. A preference step costs 1, so a few percent of route
# coverage does not move a label off its preferred side but a clear difference does.
_COVERS_MARKER_PENALTY = 100.0
_AMBIGUOUS_PENALTY = 50.0
_COVERS_LABEL_PENALTY = 30.0
_COVERS_ROUTE_PENALTY = 10.0
# Credit for the side a station used in another Zoom Band, so labels don't jump between bands.
_KEEP_SIDE_BONUS = 8.0
_VALID_LABEL_MODES = frozenset({"all", "priority", "none"})
# Sector boundaries (degrees mod 180) mapping corridor pill tangents to side preferences.
_HALF_CIRCLE_DEG = 180.0
_EW_MAX_DEG = 22.5
_NE_MAX_DEG = 67.5
_NS_MAX_DEG = 112.5
_NW_MAX_DEG = 157.5

_DIAG = math.sqrt(0.5)
# Unit (east, north) vector from a Station Marker towards each side its label can sit on.
LABEL_SIDES: dict[str, tuple[float, float]] = {
    "n": (0.0, 1.0),
    "s": (0.0, -1.0),
    "e": (1.0, 0.0),
    "w": (-1.0, 0.0),
    "ne": (_DIAG, _DIAG),
    "nw": (-_DIAG, _DIAG),
    "se": (_DIAG, -_DIAG),
    "sw": (-_DIAG, -_DIAG),
}
# Sides in order of preference, by the corridor direction through the marker. The first ones
# are off the ends of the pill, clear of the route lines.
_SIDE_PREFERENCES: dict[str, tuple[str, ...]] = {
    "ew": ("n", "s", "ne", "nw", "se", "sw", "e", "w"),
    "ns": ("e", "w", "se", "ne", "sw", "nw", "n", "s"),
    "ne": ("nw", "se", "n", "s", "w", "e", "sw", "ne"),
    "nw": ("ne", "sw", "n", "s", "e", "w", "nw", "se"),
    "circle": ("n", "s", "e", "w", "ne", "nw", "se", "sw"),
}


@dataclass(frozen=True)
class StationLabel:
    """A station name label paired 1-to-1 with a visible Station Marker.

    ``point`` is on the marker's outer edge, on the ``side`` the label sits, so it stays on the
    edge at every zoom as the marker grows.
    """

    name: str
    raw_name: str
    point: Point
    sort_key: float
    is_hub: bool
    side: str
    routes: tuple[str, ...]
    band: str


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _lookup_override(raw_name: str, name_overrides: Mapping[str, str] | None) -> str | None:
    if not name_overrides:
        return None
    if raw_name in name_overrides:
        return str(name_overrides[raw_name])
    stripped = raw_name.strip()
    if stripped in name_overrides:
        return str(name_overrides[stripped])
    folded = stripped.lower()
    for key, val in name_overrides.items():
        if str(key).strip().lower() == folded:
            return str(val)
    return None


def _apply_strip_patterns(text: str, patterns: Sequence[re.Pattern[str]]) -> str:
    current = _collapse_ws(text)
    if not current:
        return text.strip()
    for pattern in patterns:
        candidate = _collapse_ws(pattern.sub(" ", current))
        if candidate:
            current = candidate
    return current


def _dedupe_shared_trailing_suffix(parts: list[str]) -> list[str]:
    if len(parts) < 2:
        return parts
    result = list(parts)
    ref_tokens = result[-1].split()
    ref_folded = [tok.lower() for tok in ref_tokens]
    for idx in range(len(result) - 1):
        tokens = result[idx].split()
        folded = [tok.lower() for tok in tokens]
        common = 0
        max_common = min(len(folded), len(ref_folded))
        while common < max_common and folded[-1 - common] == ref_folded[-1 - common]:
            common += 1
        if 0 < common < len(tokens):
            result[idx] = " ".join(tokens[:-common])
    return result


def format_station_label(
    raw_name: str,
    *,
    merged_names: Sequence[str] = (),
    strip_patterns: Sequence[str] = (),
    name_overrides: Mapping[str, str] | None = None,
    _compiled_patterns: Sequence[re.Pattern[str]] | None = None,
) -> str:
    """Format a raw station name for display using overrides, regex stripping, and merge wrapping."""
    override = _lookup_override(raw_name, name_overrides)
    if override is not None:
        return override

    compiled = (
        _compiled_patterns
        if _compiled_patterns is not None
        else [re.compile(pat, re.IGNORECASE) for pat in strip_patterns]
    )
    if len(merged_names) >= 2:
        cleaned = [_apply_strip_patterns(str(part), compiled) for part in merged_names]
        deduped = _dedupe_shared_trailing_suffix(cleaned)
        return " /\n".join(deduped)

    return _apply_strip_patterns(raw_name, compiled)


def _side_preferences(marker: StationMarker) -> tuple[str, ...]:
    if marker.marker_kind == "circle":
        return _SIDE_PREFERENCES["circle"]
    angle = float(marker.corridor_angle_deg) % _HALF_CIRCLE_DEG
    if angle < _EW_MAX_DEG or angle >= _NW_MAX_DEG:
        return _SIDE_PREFERENCES["ew"]
    if angle < _NE_MAX_DEG:
        return _SIDE_PREFERENCES["ne"]
    if angle < _NS_MAX_DEG:
        return _SIDE_PREFERENCES["ns"]
    return _SIDE_PREFERENCES["nw"]


def _edge_point(marker: StationMarker, side: str, pixel_size: float) -> Point:
    """Return the outermost point of *marker*'s outline towards *side*.

    On a slanted pill this is its end, not the space beside its middle. Where a stretch of the
    outline is about equally far out, the point is the middle of that stretch.
    """
    centre = marker.polygon.centroid
    dx, dy = LABEL_SIDES[side]
    # (distance towards the side, distance across it) of each outline vertex from the centre.
    vertices = [
        ((x - centre.x) * dx + (y - centre.y) * dy, (y - centre.y) * dx - (x - centre.x) * dy)
        for x, y, *_ in marker.polygon.exterior.coords
    ]
    reach = max(along for along, _ in vertices)
    level = [across for along, across in vertices if along >= reach - LABEL_GAP_PX * pixel_size]
    across = 0.5 * (min(level) + max(level))
    # The outline is centred on the polygon edge and, like the polygon, scales with zoom.
    reach += 0.5 * float(marker.stroke_width) * pixel_size
    return Point(centre.x + dx * reach - dy * across, centre.y + dy * reach + dx * across)


def _label_size_px(text: str, font_size: float, max_width_em: float) -> tuple[float, float]:
    widest, lines = 0.0, 0
    for line in text.split("\n"):
        width_em = len(line) * _CHAR_WIDTH_EM
        widest = max(widest, min(width_em, max_width_em))
        lines += max(1, math.ceil(width_em / max_width_em))
    return widest * font_size, lines * _LINE_HEIGHT_EM * font_size


def _label_box(
    point: Point, side: str, size_px: tuple[float, float], pixel_size: float
) -> BaseGeometry:
    dx, dy = LABEL_SIDES[side]
    width, height = (v * pixel_size for v in size_px)
    x = point.x + dx * LABEL_GAP_PX * pixel_size
    y = point.y + dy * LABEL_GAP_PX * pixel_size
    min_x = x if dx > 0 else x - width if dx < 0 else x - width / 2
    min_y = y if dy > 0 else y - height if dy < 0 else y - height / 2
    return box(min_x, min_y, min_x + width, min_y + height)


class _RouteCover:
    """How much of a label box the Route Strokes run under."""

    def __init__(self, strokes: Sequence[RouteStroke], pixel_size: float):
        self._areas = [
            LineString(s.geometry.coords).buffer(0.5 * float(s.stroke_width) * pixel_size)
            for s in strokes
        ]
        self._tree = STRtree(self._areas)

    def fraction(self, label_box: BaseGeometry) -> float:
        hits = self._tree.query(label_box, predicate="intersects")
        if not len(hits):
            return 0.0
        covered = unary_union([self._areas[i] for i in hits])
        return label_box.intersection(covered).area / label_box.area


def _choose_side(
    marker: StationMarker,
    size_px: tuple[float, float],
    others: Sequence[BaseGeometry],
    placed: Sequence[BaseGeometry],
    routes: _RouteCover,
    pixel_size: float,
    preferred: str | None,
) -> tuple[str, Point, BaseGeometry]:
    best = None
    for rank, side in enumerate(_side_preferences(marker)):
        point = _edge_point(marker, side, pixel_size)
        area = _label_box(point, side, size_px, pixel_size)
        nearest = min((area.distance(other) for other in others), default=math.inf)
        score = -_KEEP_SIDE_BONUS if side == preferred else float(rank)
        if nearest <= 0.0:
            score += _COVERS_MARKER_PENALTY
        elif nearest < _AMBIGUOUS_PX * pixel_size:
            score += _AMBIGUOUS_PENALTY
        if any(area.intersects(label) for label in placed):
            score += _COVERS_LABEL_PENALTY
        score += _COVERS_ROUTE_PENALTY * routes.fraction(area)
        if best is None or score < best[0]:
            best = (score, side, point, area)
    return best[1], best[2], best[3]


def build_station_labels(
    markers: Sequence[StationMarker],
    label_style: StationLabelStyle,
    mode: str,
    pixel_size: float,
    band_name: str,
    strokes: Sequence[RouteStroke] = (),
    preferred_sides: Mapping[str, str] | None = None,
) -> list[StationLabel]:
    """Build StationLabels 1-to-1 with visible StationMarkers filtered by *mode*.

    Each label gets one side of its marker, chosen at the band's Reference Zoom
    (*pixel_size* metres per pixel) to stay clear of other markers, labels and *strokes*.
    *preferred_sides* (by station name) holds the sides other bands chose; each is kept unless
    it is clearly worse here.
    """
    if mode not in _VALID_LABEL_MODES:
        raise ValueError(
            f"Invalid label mode {mode!r}; expected one of 'all', 'priority', or 'none'"
        )
    if mode == "none":
        return []

    compiled_patterns = [re.compile(pat, re.IGNORECASE) for pat in label_style.strip_patterns]
    routes = _RouteCover(strokes, pixel_size)
    placed: list[BaseGeometry] = []
    chosen: dict[int, StationLabel] = {}
    # Hubs, then lower sort keys, choose first: the order MapLibre places them in.
    order = sorted(
        range(len(markers)), key=lambda i: (not markers[i].is_hub, float(markers[i].sort_key))
    )
    for i in order:
        marker = markers[i]
        if mode == "priority" and not marker.is_hub:
            continue
        display_name = format_station_label(
            marker.name,
            merged_names=marker.merged_names,
            strip_patterns=label_style.strip_patterns,
            name_overrides=label_style.name_overrides,
            _compiled_patterns=compiled_patterns,
        )
        font_size = label_style.hub_font_size if marker.is_hub else label_style.font_size
        side, point, area = _choose_side(
            marker,
            _label_size_px(display_name, float(font_size), float(label_style.max_width)),
            [other.polygon for j, other in enumerate(markers) if j != i],
            placed,
            routes,
            pixel_size,
            (preferred_sides or {}).get(marker.name),
        )
        placed.append(area)
        chosen[i] = StationLabel(
            name=display_name,
            raw_name=marker.name,
            point=point,
            sort_key=float(marker.sort_key),
            is_hub=bool(marker.is_hub),
            side=side,
            routes=tuple(str(r) for r in marker.routes),
            band=band_name,
        )
    return [chosen[i] for i in sorted(chosen)]
