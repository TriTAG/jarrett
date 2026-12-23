"""Basemap-agnostic MapLibre overlay specification generation."""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from .config import JarrettConfig, OverlayConfig, ResolvedBandConfig
from .packager import build_band_metadata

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


def _build_band_layers(resolved_bands: Sequence[ResolvedBandConfig]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    route_layers: list[dict[str, object]] = []
    station_layers: list[dict[str, object]] = []
    shield_layers: list[dict[str, object]] = []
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
                            "text-size": [
                                "interpolate",
                                ["linear"],
                                ["zoom"],
                                int(band.min_zoom),
                                round(font_size * 0.85, 2),
                                int(band.max_zoom),
                                font_size,
                            ],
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
                        "metadata": {"jarrett:kind": "shield", "jarrett:band": band.name},
                    },
                    band.min_zoom,
                    band.max_zoom,
                    is_top,
                )
            )

    under_labels = [*route_layers, *station_layers]
    # Station labels (#42) append after shield_layers so labels always outrank shields.
    over_labels = [*shield_layers]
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
    under_labels, over_labels = _build_band_layers(resolved_bands)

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
