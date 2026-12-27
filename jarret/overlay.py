"""Basemap-agnostic MapLibre overlay specification generation."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .config import (
    JarrettConfig,
    OverlayConfig,
    ResolvedBandConfig,
    ServiceLevelConfig,
    band_stop_dots_enabled,
)
from .labels import LABEL_GAP_PX
from .packager import build_band_metadata, dashed_service_levels
from .scene import DARK_THEME_BG_COLOR

# Anchors MapLibre may try for a label on each side of its Station Marker. The label's point is
# already on that edge of the marker, so every one of these keeps the text off the marker.
_SIDE_ANCHORS: dict[str, tuple[str, ...]] = {
    "n": ("bottom", "bottom-left", "bottom-right"),
    "s": ("top", "top-left", "top-right"),
    "e": ("left", "bottom-left", "top-left"),
    "w": ("right", "bottom-right", "top-right"),
    "ne": ("bottom-left", "bottom", "left"),
    "nw": ("bottom-right", "bottom", "right"),
    "se": ("top-left", "top", "left"),
    "sw": ("top-right", "top", "right"),
}
_DEFAULT_LABEL_SIDE = "n"
# Unit (x, y) direction, in MapLibre's +y-down ems, that moves each anchor off its point.
# Diagonal anchors use 1/sqrt(2) components so every anchor sits at the same radial distance.
_DIAG = math.sqrt(0.5)
_ANCHOR_DIRECTIONS: dict[str, tuple[float, float]] = {
    "bottom": (0.0, -1.0),
    "top": (0.0, 1.0),
    "left": (1.0, 0.0),
    "right": (-1.0, 0.0),
    "bottom-left": (_DIAG, -_DIAG),
    "bottom-right": (-_DIAG, -_DIAG),
    "top-left": (_DIAG, _DIAG),
    "top-right": (-_DIAG, _DIAG),
}
# Decimal rounding precision for emitted anchor offsets (ems).
_OFFSET_DECIMALS = 4
# Web Mercator tile scale doubles per zoom level (2^(z - reference_zoom)).
_ZOOM_SCALE_BASE = 2
# Top-band widths stop growing here (mirrors viewer/static/app.js WIDTH_GROWTH_MAX_ZOOM).
_WIDTH_GROWTH_MAX_ZOOM = 17
# Stop Dot sizing at Reference Zoom (px) from issue #112 / #74: outer diameter = line_width + 4.0 px
# with a 1.4 px ring. MapLibre centers circle-stroke-width on circle-radius, so
# outer_diameter = 2 * circle-radius + circle-stroke-width, yielding
# circle-radius = (line_width + 4.0 - 1.4) / 2 = line_width / 2 + 1.3.
STOP_DOT_OUTER_PADDING_PX = 4.0
STOP_DOT_RING_WIDTH_PX = 1.4
_DIAMETER_TO_RADIUS = 2.0
# Ring runs on both sides of a mini-pill line stroke, so inner width = outer - 2 * ring width.
_PILL_RING_SIDES = 2.0
STOP_DOT_RADIUS_OFFSET_PX = (
    STOP_DOT_OUTER_PADDING_PX - STOP_DOT_RING_WIDTH_PX
) / _DIAMETER_TO_RADIUS
_SIZE_DECIMALS = 2
STOP_DOT_PILL_INNER_PADDING_PX = round(
    STOP_DOT_OUTER_PADDING_PX - _PILL_RING_SIDES * STOP_DOT_RING_WIDTH_PX,
    _SIZE_DECIMALS,
)
STOP_DOT_LIGHT_FILL_COLOR = "#ffffff"
# Provisional min-zoom text-size ramp factors and label typography spacing defaults.
_SHIELD_MIN_ZOOM_FONT_SCALE = 0.85
_LABEL_MIN_ZOOM_FONT_SCALE = 0.9
_LABEL_PADDING_PX = 2.0
_LABEL_HALO_BLUR_PX = 0.5

BASEMAP_URLS: dict[str, str] = {
    "positron": "https://tiles.openfreemap.org/styles/positron",
    "dark": "https://tiles.openfreemap.org/styles/dark",
    "liberty": "https://tiles.openfreemap.org/styles/liberty",
}
DEFAULT_BASEMAP_URL = BASEMAP_URLS["positron"]
DEFAULT_GLYPHS_FALLBACK = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf"
SOURCE_ID = "jarrett"


def resolve_basemap_url(basemap: str) -> str:
    """Resolve known OpenFreeMap preset names to style URLs; pass other values through."""
    return BASEMAP_URLS.get(basemap, basemap)


def default_overlay_path(pmtiles_path: str | Path, overlay_cfg: OverlayConfig) -> Path:
    """Return the configured overlay JSON path or ``<stem>.overlay.json`` beside *pmtiles_path*."""
    if overlay_cfg.path is not None:
        return Path(overlay_cfg.path)
    return Path(pmtiles_path).with_suffix(".overlay.json")


def build_route_catalog(
    route_metadata: Mapping[str, Mapping[str, object]],
    route_colors: Mapping[str, str],
    allowed_routes: Collection[str] | None = None,
) -> list[dict[str, str]]:
    """Build the compact deterministic route catalog stored in PMTiles and overlay metadata."""
    allowed = None if allowed_routes is None else {str(r) for r in allowed_routes}
    catalog: list[dict[str, str]] = []
    for route_id in sorted(route_metadata.keys(), key=str):
        rid = str(route_id)
        if allowed is not None and rid not in allowed:
            continue
        info = route_metadata[route_id]
        raw_short = info.get("route_short_name")
        short_name = str(raw_short) if raw_short else rid
        color = str(route_colors.get(route_id, "666666")).lstrip("#")
        catalog.append(
            {
                "route_id": rid,
                "route_short_name": short_name,
                "color": f"#{color}",
            }
        )
    return catalog


def _scaled_value_or_expr(
    base_value: float | list[object],
    zoom_level: float,
    reference_zoom: float,
) -> float | list[object]:
    """Scale *base_value* (literal px or expression) by base-2 Web Mercator zoom factor."""
    z = float(zoom_level)
    ref_z = float(reference_zoom)
    if z == ref_z:
        return base_value
    factor = float(_ZOOM_SCALE_BASE) ** (z - ref_z)
    if isinstance(base_value, (int, float)):
        return float(base_value) * factor
    return ["*", base_value, factor]


def _build_zoom_scaled_expression(
    base_value: float | list[object],
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> float | list[object]:
    """Build a MapLibre zoom-scaled expression matching line-width scaling and top-band clamp."""
    if is_top or max_zoom is None:
        growth_cap = (
            _WIDTH_GROWTH_MAX_ZOOM
            if max_zoom is None
            else min(max_zoom, _WIDTH_GROWTH_MAX_ZOOM)
        )
        hold_zoom = max(float(reference_zoom), float(growth_cap))
        if min_zoom < hold_zoom:
            return [
                "interpolate",
                ["exponential", _ZOOM_SCALE_BASE],
                ["zoom"],
                int(min_zoom),
                _scaled_value_or_expr(base_value, min_zoom, reference_zoom),
                hold_zoom,
                _scaled_value_or_expr(base_value, hold_zoom, reference_zoom),
            ]
        return _scaled_value_or_expr(base_value, hold_zoom, reference_zoom)

    if min_zoom < max_zoom:
        return [
            "interpolate",
            ["exponential", _ZOOM_SCALE_BASE],
            ["zoom"],
            int(min_zoom),
            _scaled_value_or_expr(base_value, min_zoom, reference_zoom),
            int(max_zoom),
            _scaled_value_or_expr(base_value, max_zoom, reference_zoom),
        ]
    return _scaled_value_or_expr(base_value, min_zoom, reference_zoom)


def build_line_width_expression(
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> list[object]:
    """Return the MapLibre ``line-width`` expression for one Zoom Band.

    Widths double with each zoom level so strokes keep their real-world size, and stay in step with
    the spacing of parallel routes. Every band except the most zoomed-in one (``is_top=False`` with
    ``max_zoom`` set) does this across ``[min_zoom, max_zoom]``. The most zoomed-in band (or one
    without ``max_zoom``) stops growing at zoom 17, or at its ``max_zoom`` if that is lower, but
    never below *reference_zoom*, and holds that width above it.
    """
    return _build_zoom_scaled_expression(
        ["get", "stroke-width"],
        min_zoom,
        reference_zoom,
        max_zoom,
        is_top=is_top,
    )


def build_stop_dot_radius_expression(
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> float | list[object]:
    """Return the MapLibre ``circle-radius`` expression for Stop Dots in one Zoom Band."""
    base_radius: list[object] = [
        "+",
        ["/", ["get", "line_width"], _DIAMETER_TO_RADIUS],
        STOP_DOT_RADIUS_OFFSET_PX,
    ]
    return _build_zoom_scaled_expression(
        base_radius,
        min_zoom,
        reference_zoom,
        max_zoom,
        is_top=is_top,
    )


def build_stop_dot_stroke_width_expression(
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> float | list[object]:
    """Return the MapLibre ``circle-stroke-width`` expression for Stop Dots in one Zoom Band."""
    return _build_zoom_scaled_expression(
        STOP_DOT_RING_WIDTH_PX,
        min_zoom,
        reference_zoom,
        max_zoom,
        is_top=is_top,
    )


def build_stop_dot_pill_outer_width_expression(
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> float | list[object]:
    """Return the MapLibre outer ``line-width`` expression for Stop Dot mini-pills in one Zoom Band."""
    base_width: list[object] = ["+", ["get", "line_width"], STOP_DOT_OUTER_PADDING_PX]
    return _build_zoom_scaled_expression(
        base_width,
        min_zoom,
        reference_zoom,
        max_zoom,
        is_top=is_top,
    )


def build_stop_dot_pill_inner_width_expression(
    min_zoom: int,
    reference_zoom: float,
    max_zoom: int | None = None,
    *,
    is_top: bool = True,
) -> float | list[object]:
    """Return the MapLibre inner fill ``line-width`` expression for Stop Dot mini-pills in one Zoom Band."""
    base_width: list[object] = ["+", ["get", "line_width"], STOP_DOT_PILL_INNER_PADDING_PX]
    return _build_zoom_scaled_expression(
        base_width,
        min_zoom,
        reference_zoom,
        max_zoom,
        is_top=is_top,
    )


def _apply_zoom_bounds(layer: dict[str, object], min_zoom: int, max_zoom: int, is_top: bool) -> dict[str, object]:
    layer["minzoom"] = int(min_zoom)
    if not is_top:
        layer["maxzoom"] = int(max_zoom)
    return layer


def _anchor_offset_collection(side: str, radius_em: float) -> list[object]:
    """Return a literal ``[anchor, [x, y], ...]`` collection placing *side*'s anchors *radius_em* away."""
    pairs: list[object] = []
    for anchor in _SIDE_ANCHORS[side]:
        dx, dy = _ANCHOR_DIRECTIONS[anchor]
        pairs += [
            anchor,
            [round(dx * radius_em, _OFFSET_DECIMALS), round(dy * radius_em, _OFFSET_DECIMALS)],
        ]
    return ["literal", pairs]


def build_label_anchor_offset_expression(font_size: float) -> list[object]:
    """Return a ``text-variable-anchor-offset`` expression (in ems) picked by ``label_side``.

    The gap is a fixed number of pixels. A label's point is on its Station Marker's edge, so the
    map itself keeps the label clear as the marker grows. Nothing here depends on zoom, which
    matters because MapLibre only re-evaluates this property at whole zoom levels.
    """
    radius_em = LABEL_GAP_PX / float(font_size)
    expr: list[object] = ["match", ["get", "label_side"]]
    for side in _SIDE_ANCHORS:
        if side != _DEFAULT_LABEL_SIDE:
            expr += [side, _anchor_offset_collection(side, radius_em)]
    expr.append(_anchor_offset_collection(_DEFAULT_LABEL_SIDE, radius_em))
    return expr


def _build_band_layers(
    resolved_bands: Sequence[ResolvedBandConfig],
    *,
    dashed_levels: Sequence[ServiceLevelConfig] = (),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    route_layers: list[dict[str, object]] = []
    stop_dot_layers: list[dict[str, object]] = []
    station_layers: list[dict[str, object]] = []
    shield_layers: list[dict[str, object]] = []
    label_layers: list[dict[str, object]] = []
    last_idx = len(resolved_bands) - 1
    dashed_names = [lvl.name for lvl in dashed_levels]

    for idx, rb in enumerate(resolved_bands):
        band = rb.band
        is_top = idx == last_idx
        band_filter = ["==", ["get", "band"], band.name]
        solid_route_filter: list[object] = (
            [
                "all",
                band_filter,
                [
                    "any",
                    ["==", ["get", "taper"], True],
                    [
                        "!",
                        [
                            "in",
                            ["coalesce", ["get", "service_level"], ""],
                            ["literal", list(dashed_names)],
                        ],
                    ],
                ],
            ]
            if dashed_names
            else band_filter
        )
        line_width = build_line_width_expression(
            band.min_zoom,
            band.reference_zoom,
            band.max_zoom,
            is_top=is_top,
        )

        # Emit dashed layers before the solid route layer so solid lines stay unbroken at crossings.
        # Taper pieces remain solid so dashes begin where the taper ends.
        for lvl in dashed_levels:
            assert lvl.dash is not None
            route_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-routes-{band.name}-{lvl.name}",
                        "type": "line",
                        "source": SOURCE_ID,
                        "source-layer": "routes",
                        "filter": [
                            "all",
                            list(band_filter),
                            ["==", ["get", "service_level"], lvl.name],
                            ["!=", ["get", "taper"], True],
                        ],
                        "layout": {
                            "line-cap": "butt",
                            "line-join": "round",
                            "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
                        },
                        "paint": {
                            "line-color": ["get", "stroke"],
                            "line-width": line_width,
                            "line-opacity": ["get", "stroke-opacity"],
                            "line-dasharray": [float(v) for v in lvl.dash],
                        },
                        "metadata": {"jarrett:kind": "routes", "jarrett:band": band.name},
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )
        route_layers.append(
            _apply_zoom_bounds(
                {
                    "id": f"jarrett-routes-{band.name}",
                    "type": "line",
                    "source": SOURCE_ID,
                    "source-layer": "routes",
                    "filter": solid_route_filter,
                    "layout": {
                        "line-cap": "round",
                        "line-join": "round",
                        "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
                    },
                    "paint": {
                        "line-color": ["get", "stroke"],
                        "line-width": line_width,
                        "line-opacity": ["get", "stroke-opacity"],
                    },
                    "metadata": {"jarrett:kind": "routes", "jarrett:band": band.name},
                },
                band.min_zoom,
                band.max_zoom,
                is_top,
            )
        )

        if band_stop_dots_enabled(band, is_top=is_top):
            stop_dot_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-stop-dots-{band.name}",
                        "type": "circle",
                        "source": SOURCE_ID,
                        "source-layer": "stop_dots",
                        "filter": [
                            "all",
                            list(band_filter),
                            ["==", ["geometry-type"], "Point"],
                        ],
                        "paint": {
                            "circle-radius": build_stop_dot_radius_expression(
                                band.min_zoom,
                                band.reference_zoom,
                                band.max_zoom,
                                is_top=is_top,
                            ),
                            "circle-color": STOP_DOT_LIGHT_FILL_COLOR,
                            "circle-opacity": 1.0,
                            "circle-stroke-width": build_stop_dot_stroke_width_expression(
                                band.min_zoom,
                                band.reference_zoom,
                                band.max_zoom,
                                is_top=is_top,
                            ),
                            "circle-stroke-color": ["get", "stroke"],
                            "circle-stroke-opacity": 1.0,
                        },
                        "metadata": {"jarrett:kind": "stop_dots", "jarrett:band": band.name},
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )
            pill_filter: list[object] = [
                "all",
                list(band_filter),
                ["==", ["geometry-type"], "LineString"],
            ]
            stop_dot_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-stop-dots-pills-outline-{band.name}",
                        "type": "line",
                        "source": SOURCE_ID,
                        "source-layer": "stop_dots",
                        "filter": list(pill_filter),
                        "layout": {
                            "line-cap": "round",
                            "line-join": "round",
                        },
                        "paint": {
                            "line-color": ["get", "stroke"],
                            "line-width": build_stop_dot_pill_outer_width_expression(
                                band.min_zoom,
                                band.reference_zoom,
                                band.max_zoom,
                                is_top=is_top,
                            ),
                            "line-opacity": 1.0,
                        },
                        "metadata": {
                            "jarrett:kind": "stop_dots-outline",
                            "jarrett:band": band.name,
                        },
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )
            stop_dot_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-stop-dots-pills-fill-{band.name}",
                        "type": "line",
                        "source": SOURCE_ID,
                        "source-layer": "stop_dots",
                        "filter": list(pill_filter),
                        "layout": {
                            "line-cap": "round",
                            "line-join": "round",
                        },
                        "paint": {
                            "line-color": STOP_DOT_LIGHT_FILL_COLOR,
                            "line-width": build_stop_dot_pill_inner_width_expression(
                                band.min_zoom,
                                band.reference_zoom,
                                band.max_zoom,
                                is_top=is_top,
                            ),
                            "line-opacity": 1.0,
                        },
                        "metadata": {
                            "jarrett:kind": "stop_dots-fill",
                            "jarrett:band": band.name,
                        },
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )

        station_layers.append(
            _apply_zoom_bounds(
                {
                    "id": f"jarrett-stations-fill-{band.name}",
                    "type": "fill",
                    "source": SOURCE_ID,
                    "source-layer": "stations",
                    "filter": band_filter,
                    "paint": {
                        "fill-color": ["get", "fill"],
                        "fill-opacity": ["get", "fill-opacity"],
                    },
                    "metadata": {"jarrett:kind": "stations-fill", "jarrett:band": band.name},
                },
                band.min_zoom,
                band.max_zoom,
                is_top,
            )
        )
        station_layers.append(
            _apply_zoom_bounds(
                {
                    "id": f"jarrett-stations-outline-{band.name}",
                    "type": "line",
                    "source": SOURCE_ID,
                    "source-layer": "stations",
                    "filter": band_filter,
                    "layout": {
                        "line-join": "round",
                    },
                    "paint": {
                        "line-color": ["get", "stroke"],
                        "line-width": line_width,
                        "line-opacity": ["get", "stroke-opacity"],
                    },
                    "metadata": {"jarrett:kind": "stations-outline", "jarrett:band": band.name},
                },
                band.min_zoom,
                band.max_zoom,
                is_top,
            )
        )

        if band.shields != "none" and band.shields != ():
            shield_style = rb.style.route_shield
            font_size = float(shield_style.font_size)
            padding = float(shield_style.padding)
            alignment = "map" if shield_style.rotate else "viewport"
            shield_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-shields-{band.name}",
                        "type": "symbol",
                        "source": SOURCE_ID,
                        "source-layer": "shields",
                        "filter": band_filter,
                        "layout": {
                            "symbol-placement": "line",
                            "symbol-spacing": float(shield_style.spacing),
                            "symbol-sort-key": ["get", "sort_key"],
                            "icon-image": "jarrett-shield-pill",
                            "icon-text-fit": "both",
                            "icon-text-fit-padding": [
                                padding,
                                padding * 2.0,
                                padding,
                                padding * 2.0,
                            ],
                            "icon-rotation-alignment": alignment,
                            "icon-keep-upright": shield_style.rotate,
                            "icon-pitch-alignment": "viewport",
                            "icon-allow-overlap": False,
                            "icon-ignore-placement": False,
                            "icon-padding": padding,
                            "text-field": ["get", "label"],
                            "text-font": ["Noto Sans Bold"],
                            "text-size": (
                                [
                                    "interpolate",
                                    ["linear"],
                                    ["zoom"],
                                    int(band.min_zoom),
                                    round(font_size * _SHIELD_MIN_ZOOM_FONT_SCALE, _SIZE_DECIMALS),
                                    int(band.max_zoom),
                                    font_size,
                                ]
                                if int(band.min_zoom) < int(band.max_zoom)
                                else font_size
                            ),
                            "text-rotation-alignment": alignment,
                            "text-pitch-alignment": "viewport",
                            "text-allow-overlap": False,
                            "text-ignore-placement": False,
                            "text-keep-upright": True,
                        },
                        "paint": {
                            "icon-color": ["get", "color"],
                            "icon-halo-color": shield_style.casing_color,
                            "icon-halo-width": float(shield_style.casing_width),
                            "text-color": ["get", "text_color"],
                        },
                        "metadata": {"jarrett:kind": "shields", "jarrett:band": band.name},
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )

        if band.labels != "none":
            label_style = rb.style.station_label
            # MapLibre places symbol layers in reverse draw order and only applies symbol-sort-key
            # within a layer, so keep one layer per tier and emit the non-hub tier before the hubs.
            label_tiers: list[tuple[str, list[object], list[str], float]] = []
            if band.labels == "all":
                label_tiers.append(
                    (
                        f"jarrett-labels-{band.name}",
                        ["!=", ["get", "is_hub"], True],
                        ["Noto Sans Regular"],
                        float(label_style.font_size),
                    )
                )
            label_tiers.append(
                (
                    f"jarrett-labels-{band.name}-hub",
                    ["==", ["get", "is_hub"], True],
                    ["Noto Sans Bold"],
                    float(label_style.hub_font_size),
                )
            )
            min_z = int(band.min_zoom)
            max_z = int(band.max_zoom)
            for layer_id, hub_filter, font_stack, tier_font_size in label_tiers:
                full_font = round(tier_font_size, _SIZE_DECIMALS)
                min_font = round(tier_font_size * _LABEL_MIN_ZOOM_FONT_SCALE, _SIZE_DECIMALS)
                anchor_offset = build_label_anchor_offset_expression(tier_font_size)
                text_size_expr: float | list[object] = (
                    [
                        "interpolate",
                        ["linear"],
                        ["zoom"],
                        min_z,
                        min_font,
                        max_z,
                        full_font,
                    ]
                    if min_z < max_z
                    else full_font
                )
                label_layers.append(
                    _apply_zoom_bounds(
                        {
                            "id": layer_id,
                            "type": "symbol",
                            "source": SOURCE_ID,
                            "source-layer": "labels",
                            "filter": [
                                "all",
                                ["==", ["get", "band"], band.name],
                                list(hub_filter),
                            ],
                            "layout": {
                                "symbol-placement": "point",
                                "symbol-sort-key": ["get", "sort_key"],
                                "text-field": ["get", "name"],
                                "text-font": list(font_stack),
                                "text-size": text_size_expr,
                                "text-max-width": float(label_style.max_width),
                                "text-justify": "auto",
                                "text-variable-anchor-offset": anchor_offset,
                                "text-allow-overlap": False,
                                "text-ignore-placement": False,
                                "text-padding": _LABEL_PADDING_PX,
                            },
                            "paint": {
                                "text-color": label_style.text_color,
                                "text-halo-color": label_style.halo_color,
                                "text-halo-width": float(label_style.halo_width),
                                "text-halo-blur": _LABEL_HALO_BLUR_PX,
                            },
                            "metadata": {"jarrett:kind": "labels", "jarrett:band": band.name},
                        },
                        band.min_zoom,
                        band.max_zoom,
                        is_top,
                    )
                )

    under_labels = [*route_layers, *stop_dot_layers, *station_layers]
    # Station labels render after shields so station names always win collision checks.
    over_labels = [*shield_layers, *label_layers]
    return under_labels, over_labels


def build_overlay_spec(
    cfg: JarrettConfig,
    resolved_bands: Sequence[ResolvedBandConfig],
    route_catalog: Sequence[Mapping[str, str]],
    bounds: tuple[float, float, float, float] | None,
    *,
    pmtiles_ref: str | None = None,
) -> dict[str, object]:
    """Build a basemap-agnostic MapLibre overlay spec dict for the given Zoom Bands."""
    if not resolved_bands:
        raise ValueError("At least one resolved Zoom Band is required")

    if pmtiles_ref is None:
        if cfg.output.pmtiles is not None:
            overlay_path = default_overlay_path(cfg.output.pmtiles, cfg.output.overlay)
            pmtiles_ref = os.path.relpath(cfg.output.pmtiles, overlay_path.parent)
        else:
            pmtiles_ref = "map.pmtiles"

    bands = [rb.band for rb in resolved_bands]
    band_entries = build_band_metadata(bands, cfg.output.max_tile_zoom)
    active_dashed = dashed_service_levels(
        cfg.service_levels,
        classification_enabled=cfg.classification.enabled,
    )
    under_labels, over_labels = _build_band_layers(
        resolved_bands,
        dashed_levels=active_dashed,
    )

    theme_overrides: dict[str, dict[str, dict[str, object]]] = {
        "light": {
            "routes": {"line-color": ["get", "stroke"]},
            "stop_dots": {
                "circle-color": STOP_DOT_LIGHT_FILL_COLOR,
                "circle-stroke-color": ["get", "stroke"],
            },
            "stop_dots-outline": {"line-color": ["get", "stroke"]},
            "stop_dots-fill": {"line-color": STOP_DOT_LIGHT_FILL_COLOR},
            "stations-fill": {"fill-color": cfg.style.station_marker.fill_color},
            "stations-outline": {"line-color": cfg.style.station_marker.stroke_color},
            "labels": {
                "text-color": cfg.style.station_label.text_color,
                "text-halo-color": cfg.style.station_label.halo_color,
            },
        },
        "dark": {
            "routes": {
                "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]]
            },
            "stop_dots": {
                "circle-color": DARK_THEME_BG_COLOR,
                "circle-stroke-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
            },
            "stop_dots-outline": {
                "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]]
            },
            "stop_dots-fill": {"line-color": DARK_THEME_BG_COLOR},
            "stations-fill": {"fill-color": DARK_THEME_BG_COLOR},
            "stations-outline": {"line-color": "#e2e8f0"},
            "labels": {
                "text-color": "#f1f5f9",
                "text-halo-color": DARK_THEME_BG_COLOR,
            },
        },
    }

    return {
        "version": 1,
        "pmtiles": pmtiles_ref,
        "bounds": [float(v) for v in bounds] if bounds is not None else None,
        "default_basemap": resolve_basemap_url(cfg.output.overlay.basemap),
        "glyphs_fallback": cfg.output.overlay.glyphs_fallback or DEFAULT_GLYPHS_FALLBACK,
        "interleave": {
            "before_layer": cfg.output.overlay.before_layer,
            "hide_basemap_transit": cfg.output.overlay.hide_basemap_transit,
            "hide_basemap_road_shields": cfg.output.overlay.hide_basemap_road_shields,
            "street_names_below_overlay": cfg.output.overlay.street_names_below_overlay,
        },
        "bands": band_entries,
        "routes": [dict(r) for r in route_catalog],
        "layers": {
            "under_labels": under_labels,
            "over_labels": over_labels,
        },
        "theme_overrides": theme_overrides,
    }


def write_overlay_spec(spec: Mapping[str, object], path: str | Path) -> Path:
    """Write *spec* as formatted JSON to *path*, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(spec, fp, indent=2)
        fp.write("\n")
    return out_path
