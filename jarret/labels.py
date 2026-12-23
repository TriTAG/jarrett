"""Station name label formatting, corridor-aware anchor classes, and clearance sizing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shapely.geometry import Point

if TYPE_CHECKING:
    from .config import StationLabelStyle
    from .scene import StationMarker

_WHITESPACE_RE = re.compile(r"\s+")
# Keep clearance above a sensible floor and pad past the pill cap so growing markers stay clear.
MIN_CLEARANCE_PX = 8.0
CLEARANCE_PADDING_PX = 4.0
_VALID_LABEL_MODES = frozenset({"all", "priority", "none"})
# Sector boundaries (degrees mod 180) mapping corridor pill tangents to anchor classes.
_HALF_CIRCLE_DEG = 180.0
_EW_MAX_DEG = 22.5
_NE_MAX_DEG = 67.5
_NS_MAX_DEG = 112.5
_NW_MAX_DEG = 157.5
_CLEARANCE_DECIMALS = 2


@dataclass(frozen=True)
class StationLabel:
    """A point station name label paired 1-to-1 with a visible Station Marker."""

    name: str
    raw_name: str
    point: Point
    sort_key: float
    is_hub: bool
    anchor_class: str
    clearance_px: float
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


def _anchor_class_for_marker(marker: StationMarker) -> str:
    if marker.marker_kind == "circle":
        return "circle"
    angle = float(marker.corridor_angle_deg) % _HALF_CIRCLE_DEG
    if angle < _EW_MAX_DEG or angle >= _NW_MAX_DEG:
        return "ew"
    if angle < _NE_MAX_DEG:
        return "ne"
    if angle < _NS_MAX_DEG:
        return "ns"
    return "nw"


def _clearance_px_for_marker(marker: StationMarker, pixel_size: float) -> float:
    base_px = (
        max(0.0, float(marker.pill_half_len_m)) / float(pixel_size)
        if pixel_size > 0.0
        else 0.0
    )
    return round(max(MIN_CLEARANCE_PX, base_px + CLEARANCE_PADDING_PX), _CLEARANCE_DECIMALS)


def build_station_labels(
    markers: Sequence[StationMarker],
    label_style: StationLabelStyle,
    mode: str,
    pixel_size: float,
    band_name: str,
) -> list[StationLabel]:
    """Build StationLabel points 1-to-1 with visible StationMarkers filtered by *mode*."""
    if mode not in _VALID_LABEL_MODES:
        raise ValueError(
            f"Invalid label mode {mode!r}; expected one of 'all', 'priority', or 'none'"
        )
    if mode == "none":
        return []

    compiled_patterns = [re.compile(pat, re.IGNORECASE) for pat in label_style.strip_patterns]
    labels: list[StationLabel] = []
    for marker in markers:
        if mode == "priority" and not marker.is_hub:
            continue
        display_name = format_station_label(
            marker.name,
            merged_names=marker.merged_names,
            strip_patterns=label_style.strip_patterns,
            name_overrides=label_style.name_overrides,
            _compiled_patterns=compiled_patterns,
        )
        labels.append(
            StationLabel(
                name=display_name,
                raw_name=marker.name,
                point=marker.polygon.centroid,
                sort_key=float(marker.sort_key),
                is_hub=bool(marker.is_hub),
                anchor_class=_anchor_class_for_marker(marker),
                clearance_px=_clearance_px_for_marker(marker, pixel_size),
                routes=tuple(str(r) for r in marker.routes),
                band=band_name,
            )
        )
    return labels
