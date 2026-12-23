"""Basemap-agnostic MapLibre overlay specification generation."""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .config import BandConfig, JarrettConfig, OverlayConfig, ResolvedBandConfig
from .packager import build_band_metadata

# 1/sqrt(2) unit diagonal component so diagonal anchor offsets match cardinal distance.
_DIAG = 0.70710678
_ANCHOR_ORDERS: dict[str, tuple[str, ...]] = {
    # EW corridor routes run left-right; pill spans N-S so N/S ("bottom"/"top") clear Route Strokes first.
    "ew": ("bottom", "top", "bottom-left", "bottom-right", "top-left", "top-right", "left", "right"),
    # NS corridor routes run up-down; pill spans E-W so E/W ("left"/"right") clear Route Strokes first.
    "ns": ("left", "right", "top-left", "bottom-left", "top-right", "bottom-right", "bottom", "top"),
    # NE corridor routes run SW-NE; pill spans NW-SE so NW/SE ("bottom-right"/"top-left") come first.
    "ne": ("bottom-right", "top-left", "bottom", "top", "right", "left", "top-right", "bottom-left"),
    # NW corridor routes run NW-SE; pill spans NE-SW so NE/SW ("bottom-left"/"top-right") come first.
    "nw": ("bottom-left", "top-right", "bottom", "top", "left", "right", "bottom-right", "top-left"),
    "circle": ("bottom", "top", "left", "right", "bottom-left", "bottom-right", "top-left", "top-right"),
}
# Discrete clearance_px buckets (min, representative_px) feeding MapLibre step() anchor offsets.
_CLEARANCE_BUCKETS: tuple[tuple[float | None, float], ...] = (
    (None, 12.0),
    (12.0, 18.0),
    (18.0, 26.0),
    (26.0, 36.0),
    (36.0, 48.0),
    (48.0, 60.0),
)
# Clamp anchor offsets in ems so labels stay clear of markers without drifting too far away.
_MIN_OFFSET_EM = 0.8
_MAX_OFFSET_EM = 6.0
# Provisional min-zoom text-size ramp factors and label typography spacing defaults.
_SHIELD_MIN_ZOOM_FONT_SCALE = 0.85
_LABEL_MIN_ZOOM_FONT_SCALE = 0.9
_LABEL_PADDING_PX = 2.0
_LABEL_HALO_BLUR_PX = 0.5
_SIZE_DECIMALS = 2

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
    """Return the configured overlay JSON path or ``<pmtiles>.overlay.json`` beside *pmtiles_path*."""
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


def build_line_width_expression(min_zoom: int, reference_zoom: float) -> list[object]:
    """Return the provisional MapLibre ``line-width`` expression for one Zoom Band.

    Shrinks exponentially below *reference_zoom* and holds at ``stroke-width`` above it.
    Falls back to a flat ``["get", "stroke-width"]`` expression when ``min_zoom >= reference_zoom``
    so zoom stops are always strictly ascending.
    """
    if min_zoom < reference_zoom:
        scale = 2.0 ** (float(min_zoom) - float(reference_zoom))
        return [
            "interpolate",
            ["exponential", 2],
            ["zoom"],
            int(min_zoom),
            ["*", ["get", "stroke-width"], scale],
            float(reference_zoom),
            ["get", "stroke-width"],
        ]
    return ["get", "stroke-width"]


def _apply_zoom_bounds(layer: dict[str, object], min_zoom: int, max_zoom: int, is_top: bool) -> dict[str, object]:
    layer["minzoom"] = int(min_zoom)
    if not is_top:
        layer["maxzoom"] = int(max_zoom)
    return layer


def _anchor_offset_pairs(anchor_class: str, em: float) -> list[object]:
    diag = round(em * _DIAG, 2)
    vectors: dict[str, list[float]] = {
        "bottom": [0.0, -em],
        "top": [0.0, em],
        "left": [em, 0.0],
        "right": [-em, 0.0],
        "bottom-left": [diag, -diag],
        "bottom-right": [-diag, -diag],
        "top-left": [diag, diag],
        "top-right": [-diag, diag],
    }
    pairs: list[object] = []
    for anchor in _ANCHOR_ORDERS[anchor_class]:
        pairs.append(anchor)
        pairs.append(vectors[anchor])
    return pairs


def _build_anchor_match_for_scale(scale: float, font_size: float) -> list[object]:
    def _step_for_class(anchor_class: str) -> list[object]:
        expr: list[object] = ["step", ["get", "clearance_px"]]
        for stop_px, rep_px in _CLEARANCE_BUCKETS:
            em = round(
                min(_MAX_OFFSET_EM, max(_MIN_OFFSET_EM, rep_px * scale / font_size)),
                2,
            )
            if stop_px is not None:
                expr.append(stop_px)
            expr.append(["literal", _anchor_offset_pairs(anchor_class, em)])
        return expr

    expr: list[object] = ["match", ["get", "anchor_class"]]
    for anchor_class in ("ew", "ns", "ne", "nw", "circle"):
        expr.append(anchor_class)
        expr.append(_step_for_class(anchor_class))
    expr.append(_step_for_class("circle"))
    return expr


def build_label_anchor_offset_expression(
    band: BandConfig,
    font_size: float,
    *,
    max_tile_zoom: int,
    is_top: bool,
) -> list[object]:
    """Return a MapLibre ``text-variable-anchor-offset`` expression stepped across *band*.

    Zoom stepping is capped at *max_tile_zoom* on the top band so overzoomed labels
    do not drift arbitrarily far from their Station Markers.
    """
    ref_z = float(band.reference_zoom)
    stop_hi = (
        min(int(band.max_zoom) - 1, int(max_tile_zoom))
        if is_top
        else int(band.max_zoom) - 1
    )
    min_z = int(band.min_zoom)
    if stop_hi <= min_z:
        return _build_anchor_match_for_scale(2.0 ** (float(min_z) - ref_z), font_size)

    expr: list[object] = [
        "step",
        ["zoom"],
        _build_anchor_match_for_scale(2.0 ** (float(min_z) - ref_z), font_size),
    ]
    for z in range(min_z + 1, stop_hi + 1):
        expr.append(z)
        expr.append(_build_anchor_match_for_scale(2.0 ** (float(z) - ref_z), font_size))
    return expr


def _build_band_layers(
    resolved_bands: Sequence[ResolvedBandConfig],
    *,
    max_tile_zoom: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    route_layers: list[dict[str, object]] = []
    station_layers: list[dict[str, object]] = []
    shield_layers: list[dict[str, object]] = []
    label_layers: list[dict[str, object]] = []
    last_idx = len(resolved_bands) - 1

    for idx, rb in enumerate(resolved_bands):
        band = rb.band
        is_top = idx == last_idx
        band_filter = ["==", ["get", "band"], band.name]
        line_width = build_line_width_expression(band.min_zoom, band.reference_zoom)

        route_layers.append(
            _apply_zoom_bounds(
                {
                    "id": f"jarrett-routes-{band.name}",
                    "type": "line",
                    "source": SOURCE_ID,
                    "source-layer": "routes",
                    "filter": band_filter,
                    "layout": {
                        "line-cap": "round",
                        "line-join": "round",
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
                            "icon-rotation-alignment": "viewport",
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
                            "text-rotation-alignment": "viewport",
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
            font_size = float(label_style.font_size)
            hub_font_size = float(label_style.hub_font_size)
            label_layers.append(
                _apply_zoom_bounds(
                    {
                        "id": f"jarrett-labels-{band.name}",
                        "type": "symbol",
                        "source": SOURCE_ID,
                        "source-layer": "labels",
                        "filter": band_filter,
                        "layout": {
                            "symbol-placement": "point",
                            "symbol-sort-key": ["get", "sort_key"],
                            "text-field": ["get", "name"],
                            "text-font": [
                                "case",
                                ["==", ["get", "is_hub"], True],
                                ["literal", ["Noto Sans Bold"]],
                                ["literal", ["Noto Sans Regular"]],
                            ],
                            "text-size": (
                                [
                                    "interpolate",
                                    ["linear"],
                                    ["zoom"],
                                    int(band.min_zoom),
                                    [
                                        "case",
                                        ["==", ["get", "is_hub"], True],
                                        round(hub_font_size * _LABEL_MIN_ZOOM_FONT_SCALE, _SIZE_DECIMALS),
                                        round(font_size * _LABEL_MIN_ZOOM_FONT_SCALE, _SIZE_DECIMALS),
                                    ],
                                    int(band.max_zoom),
                                    [
                                        "case",
                                        ["==", ["get", "is_hub"], True],
                                        round(hub_font_size, _SIZE_DECIMALS),
                                        round(font_size, _SIZE_DECIMALS),
                                    ],
                                ]
                                if int(band.min_zoom) < int(band.max_zoom)
                                else [
                                    "case",
                                    ["==", ["get", "is_hub"], True],
                                    round(hub_font_size, _SIZE_DECIMALS),
                                    round(font_size, _SIZE_DECIMALS),
                                ]
                            ),
                            "text-max-width": float(label_style.max_width),
                            "text-justify": "auto",
                            "text-variable-anchor-offset": build_label_anchor_offset_expression(
                                band,
                                font_size,
                                max_tile_zoom=max_tile_zoom,
                                is_top=is_top,
                            ),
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

    under_labels = [*route_layers, *station_layers]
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
    under_labels, over_labels = _build_band_layers(
        resolved_bands, max_tile_zoom=cfg.output.max_tile_zoom
    )

    theme_overrides: dict[str, dict[str, dict[str, str]]] = {
        "light": {
            "stations-fill": {"fill-color": cfg.style.station_marker.fill_color},
            "stations-outline": {"line-color": cfg.style.station_marker.stroke_color},
            "labels": {
                "text-color": cfg.style.station_label.text_color,
                "text-halo-color": cfg.style.station_label.halo_color,
            },
        },
        "dark": {
            "stations-fill": {"fill-color": "#0f172a"},
            "stations-outline": {"line-color": "#e2e8f0"},
            "labels": {
                "text-color": "#f1f5f9",
                "text-halo-color": "#0f172a",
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
