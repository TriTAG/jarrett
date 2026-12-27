"""PMTiles v3 archive packaging behind a reversible TilePackager seam."""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import BandConfig, ServiceLevelConfig
from .log import format_duration
from .scene import JunctionCurve, MapScene, RouteStroke
from .shields import chain_route_segments

logger = logging.getLogger(__name__)

_PMTILES_MAGIC = b"PMTiles"
_PMTILES_HEADER_SIZE = 127
_PMTILES_VERSION = 3
_HEADER_STRUCT = struct.Struct("<BQQQQQQQQQQQBBBBBBiiiiBii")

_COMPRESSION_NONE = 1
_COMPRESSION_GZIP = 2

# Endpoint clustering tolerance when joining dashed Service Level stretches into continuous lines.
# Matches shields.py's 0.5 m floor and 0.04 * standard_slot scale at default all-day 3.5 px + 1.0 px spacing.
_MIN_DASH_ENDPOINT_TOL_M = 0.5
_DASH_ENDPOINT_TOL_PX = 0.18


def dashed_service_levels(
    service_levels: Sequence[ServiceLevelConfig] | None,
    *,
    classification_enabled: bool = True,
) -> tuple[ServiceLevelConfig, ...]:
    """Return active Service Levels configured with a dash pattern, in declaration order."""
    if not classification_enabled or not service_levels:
        return ()
    return tuple(lvl for lvl in service_levels if lvl.dash is not None)


def dashed_service_level_names(
    service_levels: Sequence[ServiceLevelConfig] | None,
    *,
    classification_enabled: bool = True,
) -> frozenset[str]:
    """Return the set of active Service Level names that render with a dash pattern."""
    return frozenset(
        lvl.name
        for lvl in dashed_service_levels(
            service_levels, classification_enabled=classification_enabled
        )
    )


@dataclass(frozen=True)
class BandArtifact:
    """One rendered Zoom Band's Map Scene paired with its disjoint integer tile zoom range."""

    band: BandConfig
    scene: MapScene
    tile_min_zoom: int
    tile_max_zoom: int
    dashed_service_levels: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ArchiveMetadata:
    """Metadata embedded under the ``"jarrett"`` key in a PMTiles v3 archive."""

    bands: Sequence[Mapping[str, object]]
    routes: Sequence[Mapping[str, object]]
    bounds: tuple[float, float, float, float] | None = None

    def to_metadata_dict(self) -> dict[str, object]:
        """Return the JSON-serializable ``"jarrett"`` archive metadata payload."""
        return {
            "version": 1,
            "bands": [dict(band) for band in self.bands],
            "routes": [dict(route) for route in self.routes],
        }


class TilePackager(Protocol):
    """Port separating Map Scene serialization from tile archive generation."""

    def package(
        self,
        artifacts: Sequence[BandArtifact],
        output_path: Path,
        metadata: ArchiveMetadata,
    ) -> Path:
        """Package *artifacts* into a PMTiles v3 archive at *output_path*."""
        ...


class FakePackager:
    """In-memory test adapter recording packaged artifacts and archive metadata."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[BandArtifact], Path, ArchiveMetadata]] = []
        self.artifacts: list[BandArtifact] | None = None
        self.output_path: Path | None = None
        self.metadata: ArchiveMetadata | None = None

    def package(
        self,
        artifacts: Sequence[BandArtifact],
        output_path: Path,
        metadata: ArchiveMetadata,
    ) -> Path:
        artifact_list = list(artifacts)
        out = Path(output_path)
        self.calls.append((artifact_list, out, metadata))
        self.artifacts = artifact_list
        self.output_path = out
        self.metadata = metadata
        return out


def compute_band_tile_zooms(
    bands: Sequence[BandConfig],
    max_tile_zoom: int,
) -> list[tuple[int, int]]:
    """Return disjoint inclusive integer ``(tile_min_zoom, tile_max_zoom)`` ranges per band.

    Non-top bands span ``[min_zoom, max_zoom - 1]``; the top band spans
    ``[min_zoom, min(max_zoom, max_tile_zoom)]`` so MapLibre overzooms above ``max_tile_zoom``.
    """
    if not bands:
        raise ValueError("At least one Zoom Band is required")
    max_tz = int(max_tile_zoom)
    if max_tz < int(bands[-1].min_zoom):
        raise ValueError(
            f"max_tile_zoom ({max_tz}) must be >= highest band min_zoom ({int(bands[-1].min_zoom)})"
        )
    ranges: list[tuple[int, int]] = []
    last_idx = len(bands) - 1
    for idx, band in enumerate(bands):
        tile_min = int(band.min_zoom)
        tile_max = (
            min(int(band.max_zoom), max_tz)
            if idx == last_idx
            else int(band.max_zoom) - 1
        )
        if idx != last_idx and tile_max > max_tz:
            raise ValueError(
                f"Band {band.name!r} tile_max_zoom ({tile_max}) exceeds max_tile_zoom ({max_tz})"
            )
        if tile_min > tile_max:
            raise ValueError(
                f"Band {band.name!r} has empty tile zoom range [{tile_min}, {tile_max}]"
            )
        ranges.append((tile_min, tile_max))
    return ranges


def build_band_metadata(
    bands: Sequence[BandConfig],
    max_tile_zoom: int,
) -> list[dict[str, object]]:
    """Return serialized Zoom Band descriptors shared by PMTiles metadata and overlay specs."""
    zooms = compute_band_tile_zooms(bands, max_tile_zoom)
    last_idx = len(bands) - 1
    entries: list[dict[str, object]] = []
    for idx, (band, (tile_min, tile_max)) in enumerate(zip(bands, zooms)):
        entries.append(
            {
                "name": band.name,
                "min_zoom": int(band.min_zoom),
                "max_zoom": int(band.max_zoom),
                "reference_zoom": float(band.reference_zoom),
                "tile_min_zoom": tile_min,
                "tile_max_zoom": tile_max,
                "overzoom": idx == last_idx and int(band.max_zoom) > tile_max,
            }
        )
    return entries


def _pipe_delimited(values: Sequence[str]) -> str:
    if not values:
        return ""
    return "|" + "|".join(str(v) for v in values) + "|"


def _route_line_feature(
    scene: MapScene,
    coords_utm: Sequence[tuple[float, ...]],
    props: dict[str, object],
) -> dict[str, object]:
    coords = [list(scene.utm(*c, inverse=True)) for c in coords_utm]
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {"type": "LineString", "coordinates": coords},
    }


def _common_route_props(
    *,
    band_name: str,
    route: str,
    stroke_color: str,
    stroke_color_dark: str | None,
    stroke_width: float,
    stroke_opacity: float,
    service_level: str | None,
    route_service_level: str | None,
    stopping_pattern: str | None,
    agency: str | None,
    sort_key: float = 0.0,
    taper: bool = False,
) -> dict[str, object]:
    props: dict[str, object] = {
        "band": band_name,
        "route": str(route),
        "stroke": stroke_color,
        "stroke-width": float(stroke_width),
        "stroke-opacity": float(stroke_opacity),
        "sort_key": float(sort_key),
    }
    if stroke_color_dark is not None:
        props["stroke_dark"] = stroke_color_dark
    if service_level is not None:
        props["service_level"] = service_level
    if route_service_level is not None:
        props["route_service_level"] = route_service_level
    if stopping_pattern is not None:
        props["stopping_pattern"] = stopping_pattern
    if agency is not None:
        props["agency"] = agency
    if taper:
        props["taper"] = True
    return props


def _serialize_single_route_item(
    scene: MapScene,
    band_name: str,
    item: RouteStroke | JunctionCurve,
) -> dict[str, object]:
    props = _common_route_props(
        band_name=band_name,
        route=item.route,
        stroke_color=item.stroke_color,
        stroke_color_dark=item.stroke_color_dark,
        stroke_width=item.stroke_width,
        stroke_opacity=item.stroke_opacity,
        service_level=item.service_level,
        route_service_level=item.route_service_level,
        stopping_pattern=item.stopping_pattern,
        agency=item.agency,
        sort_key=item.sort_key,
        taper=item.taper,
    )
    if isinstance(item, JunctionCurve):
        props["kind"] = "junction"
        props["junction"] = True
        props["angles"] = item.angles
        if item.interline is not None:
            props["interline"] = f"{item.interline[0]}<->{item.interline[1]}"
    else:
        props["kind"] = "stroke"
        props["junction"] = False
        props["angles"] = ""
    return _route_line_feature(scene, item.geometry.coords, props)


def _is_cross_route_interline(curve: JunctionCurve) -> bool:
    return curve.interline is not None and curve.interline[0] != curve.interline[1]


def _serialize_routes(
    scene: MapScene,
    band_name: str,
    *,
    dashed_levels: Collection[str] | None = None,
) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    active_dashed = frozenset(dashed_levels) if dashed_levels else frozenset()
    dashed_groups: dict[
        tuple[object, ...], list[RouteStroke | JunctionCurve]
    ] = {}

    def _group_key(item: RouteStroke | JunctionCurve) -> tuple[object, ...]:
        return (
            str(item.route),
            item.service_level,
            item.stroke_color,
            item.stroke_color_dark,
            float(item.stroke_width),
            float(item.stroke_opacity),
            item.route_service_level,
            item.stopping_pattern,
            item.agency,
        )

    for stroke in scene.strokes:
        if stroke.service_level in active_dashed and not stroke.taper:
            dashed_groups.setdefault(_group_key(stroke), []).append(stroke)
        else:
            features.append(_serialize_single_route_item(scene, band_name, stroke))

    for curve in scene.junctions:
        if (
            curve.service_level in active_dashed
            and not curve.taper
            and not _is_cross_route_interline(curve)
        ):
            dashed_groups.setdefault(_group_key(curve), []).append(curve)
        else:
            features.append(_serialize_single_route_item(scene, band_name, curve))

    if dashed_groups:
        endpoint_tol = (
            max(_MIN_DASH_ENDPOINT_TOL_M, _DASH_ENDPOINT_TOL_PX * float(scene.pixel_size))
            if scene.pixel_size is not None
            else _MIN_DASH_ENDPOINT_TOL_M
        )
        for items in dashed_groups.values():
            usable = [item for item in items if item.geometry.length > endpoint_tol]
            if not usable:
                continue
            if len(usable) == 1:
                features.append(_serialize_single_route_item(scene, band_name, usable[0]))
                continue
            sample = usable[0]
            for chain in chain_route_segments(
                [item.geometry for item in usable], endpoint_tol
            ):
                props = _common_route_props(
                    band_name=band_name,
                    route=sample.route,
                    stroke_color=sample.stroke_color,
                    stroke_color_dark=sample.stroke_color_dark,
                    stroke_width=sample.stroke_width,
                    stroke_opacity=sample.stroke_opacity,
                    service_level=sample.service_level,
                    route_service_level=sample.route_service_level,
                    stopping_pattern=sample.stopping_pattern,
                    agency=sample.agency,
                    sort_key=sample.sort_key,
                )
                props["kind"] = "stroke"
                props["junction"] = False
                props["angles"] = ""
                features.append(_route_line_feature(scene, chain.coords, props))

    features.sort(
        key=lambda feat: (
            float(feat["properties"].get("sort_key", 0.0)),
            1 if feat["properties"].get("kind") == "junction" else 0,
        )
    )
    return features


def _serialize_stations(scene: MapScene, band_name: str) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    for station in scene.stations:
        ring = [list(scene.utm(*c, inverse=True)) for c in station.polygon.exterior.coords]
        routes = [str(r) for r in station.routes]
        station_routes = [str(r) for r in station.station_routes]
        stop_ids = [str(s) for s in station.stop_ids]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "kind": "station",
                    "band": band_name,
                    "name": station.name,
                    "routes_pipe": _pipe_delimited(routes),
                    "routes_json": json.dumps(routes, separators=(",", ":")),
                    "station_routes_json": json.dumps(station_routes, separators=(",", ":")),
                    "stop_ids_json": json.dumps(stop_ids, separators=(",", ":")),
                    "stroke": station.stroke_color,
                    "stroke-width": float(station.stroke_width),
                    "stroke-opacity": float(station.stroke_opacity),
                    "fill": station.fill_color,
                    "fill-opacity": float(station.fill_opacity),
                },
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    return features


def _serialize_shields(scene: MapScene, band_name: str) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    for shield in scene.shields:
        coords = [list(scene.utm(*c, inverse=True)) for c in shield.geometry.coords]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "kind": "shield",
                    "band": shield.band or band_name,
                    "route": str(shield.route),
                    "label": str(shield.label),
                    "color": str(shield.color),
                    "text_color": str(shield.text_color),
                    "stroke-width": float(shield.stroke_width),
                    "sort_key": float(shield.sort_key),
                },
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )
    return features


def _serialize_labels(scene: MapScene, band_name: str) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    for label in scene.labels:
        lon, lat = scene.utm(label.point.x, label.point.y, inverse=True)
        routes = [str(r) for r in label.routes]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "kind": "station",
                    "band": label.band or band_name,
                    "name": str(label.name),
                    "raw_name": str(label.raw_name),
                    "is_hub": bool(label.is_hub),
                    "label_side": str(label.side),
                    "sort_key": float(label.sort_key),
                    "routes_pipe": _pipe_delimited(routes),
                    "routes_json": json.dumps(routes, separators=(",", ":")),
                },
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
            }
        )
    return features


def _serialize_stop_dots(scene: MapScene, band_name: str) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    for dot in scene.stop_dots:
        routes = [str(r) for r in (dot.routes or (dot.route,))]
        props: dict[str, object] = {
            "kind": "stop_dot",
            "band": dot.band or band_name,
            "route": str(dot.route),
            "routes_pipe": _pipe_delimited(routes),
            "routes_json": json.dumps(routes, separators=(",", ":")),
            "stop_name": str(dot.stop_name),
            "line_width": float(dot.line_width),
            "stroke": dot.stroke_color,
        }
        if dot.stroke_color_dark is not None:
            props["stroke_dark"] = dot.stroke_color_dark
        if dot.service_level is not None:
            props["service_level"] = dot.service_level
        if dot.stopping_pattern is not None:
            props["stopping_pattern"] = dot.stopping_pattern
        if dot.agency is not None:
            props["agency"] = dot.agency
        if dot.pill_line is not None:
            coords = [list(scene.utm(*c, inverse=True)) for c in dot.pill_line.coords]
            geometry: dict[str, object] = {"type": "LineString", "coordinates": coords}
        else:
            lon, lat = scene.utm(dot.point.x, dot.point.y, inverse=True)
            geometry = {"type": "Point", "coordinates": [lon, lat]}
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": geometry,
            }
        )
    return features


# Buffer groups drive separate tippecanoe invocations merged via tile-join.
BUFFER_GROUPS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (32, ("routes", "stations", "stop_dots")),
    (64, ("shields",)),
    # tippecanoe v2.x caps --buffer at 127.
    (127, ("labels",)),
)

LAYER_SERIALIZERS: dict[str, Callable[[MapScene, str], list[dict[str, object]]]] = {
    "routes": _serialize_routes,
    "stations": _serialize_stations,
    "stop_dots": _serialize_stop_dots,
    "shields": _serialize_shields,
    "labels": _serialize_labels,
}


def serialize_scene_layers(
    scene: MapScene,
    band_name: str,
    *,
    dashed_levels: Collection[str] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Serialize *scene* into kind-split MVT-safe GeoJSON feature lists with scalar properties."""
    result: dict[str, list[dict[str, object]]] = {}
    for layer_name, serializer in LAYER_SERIALIZERS.items():
        if layer_name == "routes":
            result[layer_name] = _serialize_routes(
                scene, band_name, dashed_levels=dashed_levels
            )
        else:
            result[layer_name] = serializer(scene, band_name)
    return result


def _default_run_command(cmd: Sequence[str]) -> None:
    result = subprocess.run(list(cmd), check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        msg = f"Command {cmd[0]!r} failed with exit code {result.returncode}"
        if detail:
            msg = f"{msg}: {detail}"
        raise RuntimeError(msg)


class TippecanoePackager:
    """Production TilePackager adapter backed by ``tippecanoe`` and ``tile-join``."""

    def __init__(
        self,
        detail: int = 12,
        *,
        runner: Callable[[list[str]], None] | None = None,
    ) -> None:
        if detail < 1:
            raise ValueError(f"detail must be >= 1, got {detail!r}")
        self.detail = int(detail)
        self._runner = runner if runner is not None else _default_run_command

    def _require_binary(self, name: str) -> str:
        resolved = shutil.which(name)
        if resolved is None:
            raise RuntimeError(
                f"Required binary '{name}' was not found on PATH. "
                "Install tippecanoe (which provides both tippecanoe and tile-join) to package "
                ".pmtiles archives, or export single-band GeoJSON instead (--output <path>.geojson)."
            )
        return resolved

    def _write_geojsonseq(self, path: Path, features: Sequence[Mapping[str, object]]) -> None:
        with open(path, "w", encoding="utf-8") as fp:
            for feat in features:
                fp.write(json.dumps(feat, separators=(",", ":")))
                fp.write("\n")

    def package(
        self,
        artifacts: Sequence[BandArtifact],
        output_path: Path,
        metadata: ArchiveMetadata,
    ) -> Path:
        if not artifacts:
            raise ValueError("Cannot package zero Zoom Band artifacts")
        tippecanoe_bin = self._require_binary("tippecanoe")
        tile_join_bin = self._require_binary("tile-join")

        t_pkg = time.perf_counter()
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        part_paths: list[Path] = []

        with tempfile.TemporaryDirectory(prefix="jarrett-pmtiles-") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, artifact in enumerate(artifacts):
                band_layers = serialize_scene_layers(
                    artifact.scene,
                    artifact.band.name,
                    dashed_levels=artifact.dashed_service_levels,
                )
                for buffer_px, layer_names in BUFFER_GROUPS:
                    layer_args: list[str] = []
                    for layer_name in layer_names:
                        feats = band_layers.get(layer_name, ())
                        if not feats:
                            continue
                        seq_path = tmp_dir / f"b{idx}_{artifact.band.name}_{layer_name}.geojsonseq"
                        self._write_geojsonseq(seq_path, feats)
                        layer_args.append(f"--named-layer={layer_name}:{seq_path}")
                    if not layer_args:
                        continue
                    part_path = tmp_dir / f"b{idx}_{artifact.band.name}_buf{buffer_px}.pmtiles"
                    cmd = [
                        tippecanoe_bin,
                        "--no-line-simplification",
                        "--no-tiny-polygon-reduction",
                        "--no-tile-size-limit",
                        "--no-feature-limit",
                        "--drop-rate=1",
                        f"--full-detail={self.detail}",
                        f"--low-detail={self.detail}",
                        f"--minimum-detail={self.detail}",
                        f"--buffer={buffer_px}",
                        f"--minimum-zoom={artifact.tile_min_zoom}",
                        f"--maximum-zoom={artifact.tile_max_zoom}",
                        "--force",
                        f"--output={part_path}",
                        *layer_args,
                    ]
                    logger.info(
                        "Running tippecanoe for band '%s' (z%d-%d, buffer=%d)",
                        artifact.band.name,
                        artifact.tile_min_zoom,
                        artifact.tile_max_zoom,
                        buffer_px,
                    )
                    self._runner(cmd)
                    part_paths.append(part_path)

            if not part_paths:
                raise ValueError("Cannot package empty scenes into PMTiles")

            with tempfile.NamedTemporaryFile(
                dir=out_path.parent,
                prefix=f".{out_path.stem}.",
                suffix=".tmp.pmtiles",
                delete=False,
            ) as tmp_fp:
                tmp_joined = Path(tmp_fp.name)
            try:
                join_cmd = [
                    tile_join_bin,
                    "--no-tile-size-limit",
                    "--force",
                    f"--output={tmp_joined}",
                    *(str(p) for p in part_paths),
                ]
                logger.info(
                    "Running tile-join for %d part archive(s) -> %s",
                    len(part_paths),
                    out_path,
                )
                self._runner(join_cmd)
                inject_pmtiles_metadata(tmp_joined, metadata.to_metadata_dict())
                os.replace(tmp_joined, out_path)
            except BaseException:
                if tmp_joined.exists():
                    tmp_joined.unlink()
                raise

        logger.debug(
            "Packaged %s (%s)",
            out_path,
            format_duration(time.perf_counter() - t_pkg),
        )
        return out_path


def inject_pmtiles_metadata(
    path: str | Path,
    jarrett_metadata: Mapping[str, object],
) -> None:
    """Merge *jarrett_metadata* under the ``"jarrett"`` key in a PMTiles v3 archive.

    Updates only the JSON metadata block and shifts any subsequent section offsets
    (e.g. ``leaf_dirs_offset``, ``tile_data_offset``) in the 127-byte header without
    re-encoding tiles.
    """
    archive_path = Path(path)
    raw = archive_path.read_bytes()
    if (
        len(raw) < _PMTILES_HEADER_SIZE
        or raw[:7] != _PMTILES_MAGIC
        or raw[7] != _PMTILES_VERSION
    ):
        raise ValueError(f"{archive_path} is not a valid PMTiles v3 archive")

    fields = list(_HEADER_STRUCT.unpack(raw[7:_PMTILES_HEADER_SIZE]))
    root_off, root_len = fields[1], fields[2]
    meta_off, meta_len = fields[3], fields[4]
    leaf_off = fields[5]
    tile_off = fields[7]
    internal_comp = fields[13]

    if meta_len > 0:
        old_meta_end = meta_off + meta_len
        if meta_off < _PMTILES_HEADER_SIZE or old_meta_end > len(raw):
            raise ValueError(f"{archive_path} has out-of-bounds metadata offsets")
        meta_payload = raw[meta_off:old_meta_end]
        if internal_comp == _COMPRESSION_GZIP:
            meta_bytes = gzip.decompress(meta_payload)
        elif internal_comp == _COMPRESSION_NONE:
            meta_bytes = meta_payload
        else:
            raise ValueError(
                f"Unsupported PMTiles internal compression code: {internal_comp}"
            )
        metadata = json.loads(meta_bytes.decode("utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"{archive_path} metadata JSON must be an object")
    else:
        if internal_comp not in (_COMPRESSION_GZIP, _COMPRESSION_NONE):
            raise ValueError(
                f"Unsupported PMTiles internal compression code: {internal_comp}"
            )
        meta_off = max(_PMTILES_HEADER_SIZE, root_off + root_len)
        old_meta_end = meta_off
        metadata = {}

    metadata["jarrett"] = dict(jarrett_metadata)
    encoded = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    new_meta_payload = (
        gzip.compress(encoded, mtime=0) if internal_comp == _COMPRESSION_GZIP else encoded
    )
    delta = len(new_meta_payload) - meta_len

    # Shift offsets for sections located at or after the replaced metadata block.
    if root_off >= old_meta_end:
        fields[1] = root_off + delta
    if leaf_off >= old_meta_end:
        fields[5] = leaf_off + delta
    if tile_off >= old_meta_end:
        fields[7] = tile_off + delta
    fields[3] = meta_off
    fields[4] = len(new_meta_payload)

    new_header = _PMTILES_MAGIC + _HEADER_STRUCT.pack(*fields)
    updated = new_header + raw[_PMTILES_HEADER_SIZE:meta_off] + new_meta_payload + raw[old_meta_end:]

    fd, tmp_name = tempfile.mkstemp(dir=archive_path.parent, suffix=".pmtiles.tmp")
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(updated)
        os.replace(tmp_name, archive_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
