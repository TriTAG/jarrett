"""Unit and integration tests for PMTiles v3 packaging and metadata injection."""

from __future__ import annotations

import gzip
import json
import shutil
import struct
import sys
from pathlib import Path

import pyproj
import pytest
from shapely.geometry import LineString, Polygon

from ..config import DEFAULT_BANDS, BandConfig
from ..labels import StationLabel
from ..packager import (
    ArchiveMetadata,
    BandArtifact,
    FakePackager,
    TippecanoePackager,
    _default_run_command,
    build_band_metadata,
    compute_band_tile_zooms,
    inject_pmtiles_metadata,
    serialize_scene_layers,
)
from ..scene import JunctionCurve, MapScene, RouteStroke, StationMarker
from ..shields import RouteShield

_HEADER_STRUCT = struct.Struct("<BQQQQQQQQQQQBBBBBBiiiiBii")


def _build_pmtiles_v3(
    *,
    root_dir: bytes = b"\x00\x01\x02",
    metadata: dict[str, object] | None = None,
    leaf_dirs: bytes = b"\x10\x11",
    tile_data: bytes = b"TILE_BYTES_EXACT",
    internal_compression: int = 2,
    min_zoom: int = 7,
    max_zoom: int = 15,
    bounds: tuple[float, float, float, float] = (-80.6, 43.4, -80.4, 43.55),
) -> bytes:
    """Build a minimal binary-valid PMTiles v3 archive for unit testing."""
    raw_meta = b""
    if metadata is not None:
        encoded = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        raw_meta = gzip.compress(encoded, mtime=0) if internal_compression == 2 else encoded

    root_off = 127
    meta_off = root_off + len(root_dir)
    leaf_off = meta_off + len(raw_meta)
    tile_off = leaf_off + len(leaf_dirs)

    header = b"PMTiles" + _HEADER_STRUCT.pack(
        3,  # spec version
        root_off,
        len(root_dir),
        meta_off,
        len(raw_meta),
        leaf_off,
        len(leaf_dirs),
        tile_off,
        len(tile_data),
        1,  # num_addressed_tiles
        1,  # num_tile_entries
        1,  # num_tile_contents
        1,  # clustered
        internal_compression,
        2,  # tile_compression (gzip)
        1,  # tile_type (mvt)
        min_zoom,
        max_zoom,
        int(round(bounds[0] * 1e7)),
        int(round(bounds[1] * 1e7)),
        int(round(bounds[2] * 1e7)),
        int(round(bounds[3] * 1e7)),
        12,  # center_zoom
        int(round((bounds[0] + bounds[2]) / 2 * 1e7)),
        int(round((bounds[1] + bounds[3]) / 2 * 1e7)),
    )
    assert len(header) == 127
    return header + root_dir + raw_meta + leaf_dirs + tile_data


def _read_pmtiles_v3(path: Path) -> tuple[dict[str, int], dict[str, object], bytes, bytes, bytes]:
    data = path.read_bytes()
    assert data[:7] == b"PMTiles"
    fields = _HEADER_STRUCT.unpack(data[7:127])
    hdr = {
        "version": fields[0],
        "root_off": fields[1],
        "root_len": fields[2],
        "meta_off": fields[3],
        "meta_len": fields[4],
        "leaf_off": fields[5],
        "leaf_len": fields[6],
        "tile_off": fields[7],
        "tile_len": fields[8],
        "internal_compression": fields[13],
        "tile_compression": fields[14],
        "tile_type": fields[15],
        "min_zoom": fields[16],
        "max_zoom": fields[17],
    }
    root = data[hdr["root_off"] : hdr["root_off"] + hdr["root_len"]]
    meta_bytes = data[hdr["meta_off"] : hdr["meta_off"] + hdr["meta_len"]]
    if hdr["internal_compression"] == 2:
        meta_bytes = gzip.decompress(meta_bytes)
    meta = json.loads(meta_bytes.decode("utf-8"))
    leaf = data[hdr["leaf_off"] : hdr["leaf_off"] + hdr["leaf_len"]]
    tiles = data[hdr["tile_off"] : hdr["tile_off"] + hdr["tile_len"]]
    return hdr, meta, root, leaf, tiles


def test_inject_pmtiles_metadata_preserves_offsets_and_tile_bytes(tmp_path):
    pmtiles_path = tmp_path / "sample.pmtiles"
    orig_root = b"\xaa\xbb\xcc\xdd"
    orig_leaf = b"\x11\x22\x33"
    orig_tiles = b"RAW_TILE_PAYLOAD_0123456789"
    pmtiles_path.write_bytes(
        _build_pmtiles_v3(
            root_dir=orig_root,
            metadata={"name": "GRT", "format": "pbf"},
            leaf_dirs=orig_leaf,
            tile_data=orig_tiles,
            internal_compression=2,
        )
    )
    orig_hdr, _, _, _, _ = _read_pmtiles_v3(pmtiles_path)

    jarrett_meta = {
        "version": 1,
        "bands": [{"name": "urban", "min_zoom": 13, "max_zoom": 17, "reference_zoom": 14.0}],
        "routes": [{"route_id": "7", "route_short_name": "7", "color": "#0055aa"}],
    }
    inject_pmtiles_metadata(pmtiles_path, jarrett_meta)

    hdr, meta, root, leaf, tiles = _read_pmtiles_v3(pmtiles_path)
    delta = hdr["meta_len"] - orig_hdr["meta_len"]
    assert hdr["version"] == 3
    assert hdr["root_off"] == orig_hdr["root_off"]
    assert hdr["leaf_off"] == orig_hdr["leaf_off"] + delta
    assert hdr["tile_off"] == orig_hdr["tile_off"] + delta
    assert meta["name"] == "GRT"
    assert meta["format"] == "pbf"
    assert meta["jarrett"] == jarrett_meta
    assert root == orig_root
    assert leaf == orig_leaf
    assert tiles == orig_tiles


def test_inject_pmtiles_metadata_handles_uncompressed_and_rejects_bad_magic(tmp_path):
    pmtiles_path = tmp_path / "raw.pmtiles"
    pmtiles_path.write_bytes(
        _build_pmtiles_v3(
            metadata={"vector_layers": [{"id": "routes"}]},
            internal_compression=1,
            tile_data=b"UNCOMP_TILES",
        )
    )
    inject_pmtiles_metadata(pmtiles_path, {"version": 1, "bands": [], "routes": []})
    hdr, meta, _, _, tiles = _read_pmtiles_v3(pmtiles_path)
    assert hdr["internal_compression"] == 1
    assert meta["vector_layers"] == [{"id": "routes"}]
    assert meta["jarrett"] == {"version": 1, "bands": [], "routes": []}
    assert tiles == b"UNCOMP_TILES"

    bad = tmp_path / "bad.pmtiles"
    bad.write_bytes(b"NOT_PMTILES" * 20)
    with pytest.raises(ValueError, match="PMTiles v3"):
        inject_pmtiles_metadata(bad, {"version": 1})


def _sample_scene(band_name: str = "urban") -> MapScene:
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    x0, y0 = utm(-80.50, 43.45)
    stroke = RouteStroke(
        route="7",
        geometry=LineString([(x0, y0), (x0 + 500, y0), (x0 + 1000, y0 + 200)]),
        stroke_color="#0055aa",
        stroke_width=3.0,
        stroke_opacity=1.0,
    )
    junction = JunctionCurve(
        route="7",
        geometry=LineString([(x0 + 1000, y0 + 200), (x0 + 1050, y0 + 250)]),
        stroke_color="#0055aa",
        stroke_width=3.0,
        stroke_opacity=0.9,
        angles="45",
        interline=("7", "301"),
    )
    station = StationMarker(
        name="Central Station",
        polygon=Polygon(
            [
                (x0 + 480, y0 - 20),
                (x0 + 520, y0 - 20),
                (x0 + 520, y0 + 20),
                (x0 + 480, y0 + 20),
                (x0 + 480, y0 - 20),
            ]
        ),
        stop_ids=["1001", "1002"],
        station_routes=["301"],
        routes=["7", "301"],
        stroke_color="#1e293b",
        stroke_width=2.0,
        stroke_opacity=1.0,
        fill_color="#ffffff",
        fill_opacity=1.0,
    )
    shield = RouteShield(
        route="7",
        label="7",
        geometry=LineString([(x0, y0), (x0 + 400, y0)]),
        color="#0055aa",
        text_color="#ffffff",
        stroke_width=3.0,
        sort_key=10000.0,
        band=band_name,
    )
    label = StationLabel(
        name="Central",
        raw_name="Central Station",
        point=station.polygon.centroid,
        sort_key=0.0,
        is_hub=True,
        side="n",
        routes=("7", "301"),
        band=band_name,
    )
    return MapScene(
        strokes=[stroke],
        junctions=[junction],
        stations=[station],
        utm=utm,
        band_name=band_name,
        reference_zoom=14.0,
        pixel_size=3.47,
        shields=[shield],
        labels=[label],
    )


def test_compute_band_tile_zooms_and_metadata_are_disjoint():
    zooms = compute_band_tile_zooms(DEFAULT_BANDS, max_tile_zoom=15)
    assert zooms == [(7, 8), (9, 10), (11, 12), (13, 15)]

    covered = [z for lo, hi in zooms for z in range(lo, hi + 1)]
    assert covered == list(range(7, 16))

    meta = build_band_metadata(DEFAULT_BANDS, max_tile_zoom=15)
    assert meta[0] == {
        "name": "z7-9",
        "min_zoom": 7,
        "max_zoom": 9,
        "reference_zoom": 8.0,
        "tile_min_zoom": 7,
        "tile_max_zoom": 8,
        "overzoom": False,
    }
    assert meta[-1] == {
        "name": "z13-17",
        "min_zoom": 13,
        "max_zoom": 17,
        "reference_zoom": 14.0,
        "tile_min_zoom": 13,
        "tile_max_zoom": 15,
        "overzoom": True,
    }


def test_serialize_scene_layers_emits_scalar_mvt_properties():
    scene = _sample_scene("urban")
    layers = serialize_scene_layers(scene, "urban")
    assert set(layers.keys()) == {"routes", "stations", "stop_dots", "shields", "labels"}

    routes = layers["routes"]
    assert len(routes) == 2
    stroke_props = routes[0]["properties"]
    assert stroke_props == {
        "kind": "stroke",
        "band": "urban",
        "route": "7",
        "stroke": "#0055aa",
        "stroke-width": 3.0,
        "stroke-opacity": 1.0,
        "sort_key": 0.0,
        "junction": False,
        "angles": "",
    }
    junc_props = routes[1]["properties"]
    assert junc_props["kind"] == "junction"
    assert junc_props["junction"] is True
    assert junc_props["interline"] == "7<->301"
    assert junc_props["angles"] == "45"

    stations = layers["stations"]
    assert len(stations) == 1
    st_props = stations[0]["properties"]
    assert st_props["kind"] == "station"
    assert st_props["band"] == "urban"
    assert st_props["name"] == "Central Station"
    assert st_props["routes_pipe"] == "|7|301|"
    assert json.loads(st_props["routes_json"]) == ["7", "301"]
    assert json.loads(st_props["station_routes_json"]) == ["301"]
    assert json.loads(st_props["stop_ids_json"]) == ["1001", "1002"]

    shields = layers["shields"]
    assert len(shields) == 1
    assert shields[0]["geometry"]["type"] == "LineString"
    assert shields[0]["properties"] == {
        "kind": "shield",
        "band": "urban",
        "route": "7",
        "label": "7",
        "color": "#0055aa",
        "text_color": "#ffffff",
        "stroke-width": 3.0,
        "sort_key": 10000.0,
    }

    labels = layers["labels"]
    assert len(labels) == 1
    assert labels[0]["geometry"]["type"] == "Point"
    lbl_props = labels[0]["properties"]
    assert lbl_props == {
        "kind": "station",
        "band": "urban",
        "name": "Central",
        "raw_name": "Central Station",
        "is_hub": True,
        "label_side": "n",
        "sort_key": 0.0,
        "routes_pipe": "|7|301|",
        "routes_json": '["7","301"]',
    }

    for feats in layers.values():
        for feat in feats:
            for val in feat["properties"].values():
                assert isinstance(val, (str, int, float, bool))


def test_fake_packager_records_artifacts_and_metadata(tmp_path):
    band = BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0)
    artifact = BandArtifact(
        band=band,
        scene=_sample_scene("urban"),
        tile_min_zoom=13,
        tile_max_zoom=15,
    )
    metadata = ArchiveMetadata(
        bands=build_band_metadata((band,), max_tile_zoom=15),
        routes=[{"route_id": "7", "route_short_name": "7", "color": "#0055aa"}],
        bounds=(-80.6, 43.4, -80.4, 43.55),
    )
    out = tmp_path / "map.pmtiles"
    packager = FakePackager()
    result = packager.package([artifact], out, metadata)

    assert result == out
    assert packager.artifacts == [artifact]
    assert packager.output_path == out
    assert packager.metadata == metadata
    assert metadata.to_metadata_dict() == {
        "version": 1,
        "bands": list(metadata.bands),
        "routes": [{"route_id": "7", "route_short_name": "7", "color": "#0055aa"}],
    }


def test_tippecanoe_packager_reports_missing_binary_with_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "tippecanoe" else "/usr/bin/tile-join")
    band = BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0)
    artifact = BandArtifact(band=band, scene=_sample_scene("urban"), tile_min_zoom=13, tile_max_zoom=15)
    meta = ArchiveMetadata(bands=build_band_metadata((band,), 15), routes=[])

    with pytest.raises(RuntimeError, match=r"tippecanoe.*--output"):
        TippecanoePackager(detail=12).package([artifact], tmp_path / "out.pmtiles", meta)

    monkeypatch.setattr(shutil, "which", lambda name: None if name == "tile-join" else "/usr/bin/tippecanoe")
    with pytest.raises(RuntimeError, match=r"tile-join.*--output"):
        TippecanoePackager(detail=12).package([artifact], tmp_path / "out.pmtiles", meta)


def test_tippecanoe_packager_uses_strict_preservation_flags_and_disjoint_zooms(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/local/bin/{name}")
    commands: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> None:
        commands.append(list(cmd))
        out_idx = next(i for i, tok in enumerate(cmd) if tok.startswith("--output="))
        out_path = Path(cmd[out_idx].split("=", 1)[1])
        out_path.write_bytes(_build_pmtiles_v3(metadata={"vector_layers": [{"id": "routes"}]}))

    bands = (
        BandConfig(name="city", min_zoom=11, max_zoom=13, reference_zoom=12.0),
        BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
    )
    zooms = compute_band_tile_zooms(bands, max_tile_zoom=15)
    artifacts = [
        BandArtifact(band=b, scene=_sample_scene(b.name), tile_min_zoom=lo, tile_max_zoom=hi)
        for b, (lo, hi) in zip(bands, zooms)
    ]
    meta = ArchiveMetadata(
        bands=build_band_metadata(bands, 15),
        routes=[{"route_id": "7", "route_short_name": "7", "color": "#0055aa"}],
    )
    out = tmp_path / "nested" / "map.pmtiles"
    TippecanoePackager(detail=13, runner=fake_runner).package(artifacts, out, meta)

    tip_cmds = [c for c in commands if Path(c[0]).name == "tippecanoe"]
    join_cmds = [c for c in commands if Path(c[0]).name == "tile-join"]
    assert len(tip_cmds) == 6
    assert len(join_cmds) == 1

    expected_runs = [
        (11, 12, "--buffer=32", "routes"),
        (11, 12, "--buffer=64", "shields"),
        (11, 12, "--buffer=127", "labels"),
        (13, 15, "--buffer=32", "routes"),
        (13, 15, "--buffer=64", "shields"),
        (13, 15, "--buffer=127", "labels"),
    ]
    for cmd, (expected_min, expected_max, expected_buf, expected_layer) in zip(tip_cmds, expected_runs):
        for flag in (
            "--no-line-simplification",
            "--no-tiny-polygon-reduction",
            "--no-tile-size-limit",
            "--no-feature-limit",
            "--drop-rate=1",
            "--full-detail=13",
            "--low-detail=13",
            "--minimum-detail=13",
            expected_buf,
            f"--minimum-zoom={expected_min}",
            f"--maximum-zoom={expected_max}",
            "--force",
        ):
            assert flag in cmd
        assert any(tok.startswith(f"--named-layer={expected_layer}:") for tok in cmd)

    assert "--no-tile-size-limit" in join_cmds[0]
    assert "--force" in join_cmds[0]
    _, parsed_meta, _, _, _ = _read_pmtiles_v3(out)
    assert parsed_meta["jarrett"] == meta.to_metadata_dict()


@pytest.mark.skipif(
    shutil.which("tippecanoe") is None or shutil.which("tile-join") is None,
    reason="tippecanoe and tile-join are required for real PMTiles integration test",
)
def test_tippecanoe_packager_integration_builds_valid_pmtiles_v3(tmp_path):
    bands = (
        BandConfig(name="city", min_zoom=11, max_zoom=13, reference_zoom=12.0),
        BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
    )
    zooms = compute_band_tile_zooms(bands, max_tile_zoom=14)
    artifacts = [
        BandArtifact(band=b, scene=_sample_scene(b.name), tile_min_zoom=lo, tile_max_zoom=hi)
        for b, (lo, hi) in zip(bands, zooms)
    ]
    meta = ArchiveMetadata(
        bands=build_band_metadata(bands, 14),
        routes=[{"route_id": "7", "route_short_name": "7", "color": "#0055aa"}],
        bounds=(-80.55, 43.42, -80.45, 43.48),
    )
    out = tmp_path / "real.pmtiles"
    result = TippecanoePackager(detail=12).package(artifacts, out, meta)

    assert result == out
    assert out.exists() and out.stat().st_size > 127
    hdr, parsed_meta, root, _, tiles = _read_pmtiles_v3(out)
    assert hdr["version"] == 3
    assert hdr["tile_type"] == 1  # MVT
    assert hdr["min_zoom"] == 11
    assert hdr["max_zoom"] == 14
    assert len(root) > 0
    assert len(tiles) > 0
    layer_ids = {layer["id"] for layer in parsed_meta["vector_layers"]}
    assert layer_ids == {"routes", "stations", "shields", "labels"}
    assert parsed_meta["jarrett"] == meta.to_metadata_dict()


def test_compute_band_tile_zooms_rejects_max_tile_zoom_below_bands():
    bands = (
        BandConfig(name="city", min_zoom=10, max_zoom=14, reference_zoom=12.0),
        BandConfig(name="urban", min_zoom=13, max_zoom=17, reference_zoom=14.0),
    )
    with pytest.raises(ValueError, match="highest band min_zoom"):
        compute_band_tile_zooms(bands, max_tile_zoom=12)

    non_contiguous = (
        BandConfig(name="wide", min_zoom=8, max_zoom=16, reference_zoom=10.0),
        BandConfig(name="top", min_zoom=13, max_zoom=17, reference_zoom=14.0),
    )
    with pytest.raises(ValueError, match="tile_max_zoom"):
        compute_band_tile_zooms(non_contiguous, max_tile_zoom=14)


def test_default_run_command_raises_runtime_error_with_stderr():
    with pytest.raises(RuntimeError, match=r"exit code 3.*boom"):
        _default_run_command(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(3)"]
        )


def test_serialize_routes_emits_service_level_and_agency_when_present():
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    x0, y0 = utm(-80.5, 43.45)
    x1, y1 = utm(-80.49, 43.46)
    line = LineString([(x0, y0), (x1, y1)])
    scene = MapScene(
        strokes=[
            RouteStroke(
                route="r1",
                geometry=line,
                stroke_color="#c8102e",
                stroke_width=3.0,
                service_level="all-day",
                route_service_level="frequent",
                stopping_pattern="limited-stop-express",
                agency="GRT",
            ),
            RouteStroke(
                route="r2",
                geometry=line,
                stroke_color="#666666",
                stroke_width=2.0,
            ),
        ],
        junctions=[
            JunctionCurve(
                route="r1",
                geometry=line,
                stroke_color="#c8102e",
                stroke_width=3.0,
                service_level="frequent",
                route_service_level="frequent",
                stopping_pattern="limited-stop-express",
                agency="GRT",
            ),
            JunctionCurve(
                route="r2",
                geometry=line,
                stroke_color="#666666",
                stroke_width=2.0,
            ),
        ],
        stations=[],
        utm=utm,
    )
    feats = serialize_scene_layers(scene, "urban")["routes"]
    assert len(feats) == 4
    s1, s2, j1, j2 = (f["properties"] for f in feats)
    assert s1["service_level"] == "all-day"
    assert s1["route_service_level"] == "frequent"
    assert s1["stopping_pattern"] == "limited-stop-express"
    assert s1["agency"] == "GRT"
    assert "service_level" not in s2
    assert "route_service_level" not in s2
    assert "stopping_pattern" not in s2
    assert "agency" not in s2
    assert j1["service_level"] == "frequent"
    assert j1["route_service_level"] == "frequent"
    assert j1["stopping_pattern"] == "limited-stop-express"
    assert j1["agency"] == "GRT"
    assert "service_level" not in j2
    assert "route_service_level" not in j2
    assert "stopping_pattern" not in j2
    assert "agency" not in j2


def test_dashed_service_level_helpers_respect_custom_levels_and_disabled_flag():
    from ..config import ServiceLevelConfig
    from ..packager import dashed_service_level_names, dashed_service_levels

    levels = (
        ServiceLevelConfig(name="frequent", kind="headway", max_headway=10.0, width=6.0, color="c8102e"),
        ServiceLevelConfig(name="express-rush", kind="headway", max_headway=20.0, width=4.0, color="123456", dash=(3.0, 1.5)),
        ServiceLevelConfig(name="peak-only", kind="peak-only", width=2.5, color="7a5195", dash=(2.6, 1.4)),
    )
    assert [lvl.name for lvl in dashed_service_levels(levels)] == ["express-rush", "peak-only"]
    assert dashed_service_level_names(levels) == frozenset({"express-rush", "peak-only"})
    assert dashed_service_levels(levels, classification_enabled=False) == ()
    assert dashed_service_level_names(levels, classification_enabled=False) == frozenset()


def test_serialize_routes_joins_dashed_stretches_and_emits_stroke_dark():
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm(-80.5, 43.45)

    def ls(*pts):
        return LineString([(ox + x, oy + y) for x, y in pts])

    scene = MapScene(
        strokes=[
            # r1 peak-only: continuous chain (s1 -> j1 -> s2) totaling 300 m.
            RouteStroke(
                route="r1",
                geometry=ls((0, 0), (100, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
                route_service_level="peak-only",
                agency="GRT",
            ),
            RouteStroke(
                route="r1",
                geometry=ls((150, 0), (250, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
                route_service_level="peak-only",
                agency="GRT",
            ),
            # r2 custom-dash+fade: Y-branch at (100, 0) -> MUST stay 3 separate pieces.
            RouteStroke(
                route="r2",
                geometry=ls((0, 200), (100, 200)),
                stroke_color="#aa0000",
                stroke_color_dark="#550000",
                stroke_width=2.0,
                service_level="custom-dash",
            ),
            RouteStroke(
                route="r2",
                geometry=ls((100, 200), (200, 250)),
                stroke_color="#aa0000",
                stroke_color_dark="#550000",
                stroke_width=2.0,
                service_level="custom-dash",
            ),
            RouteStroke(
                route="r2",
                geometry=ls((100, 200), (200, 150)),
                stroke_color="#aa0000",
                stroke_color_dark="#550000",
                stroke_width=2.0,
                service_level="custom-dash",
            ),
            # r3 solid non-dashed: MUST NOT join even though it touches j3.
            RouteStroke(
                route="r3",
                geometry=ls((0, 400), (100, 400)),
                stroke_color="#00857c",
                stroke_width=3.5,
                service_level="all-day",
            ),
            RouteStroke(
                route="r3",
                geometry=ls((150, 400), (250, 400)),
                stroke_color="#00857c",
                stroke_width=3.5,
                service_level="all-day",
            ),
            # r4 dashed stroke meeting a cross-route interline half -> MUST NOT join curve.
            RouteStroke(
                route="r4",
                geometry=ls((0, 600), (100, 600)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
        ],
        junctions=[
            JunctionCurve(
                route="r1",
                geometry=ls((100, 0), (150, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
                route_service_level="peak-only",
                agency="GRT",
            ),
            JunctionCurve(
                route="r3",
                geometry=ls((100, 400), (150, 400)),
                stroke_color="#00857c",
                stroke_width=3.5,
                service_level="all-day",
            ),
            JunctionCurve(
                route="r4",
                geometry=ls((100, 600), (140, 600)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                interline=("r4", "r5"),
                service_level="peak-only",
            ),
        ],
        stations=[],
        utm=utm,
    )

    # GeoJSON keeps every stroke & junction separate.
    gj_routes = [
        f for f in scene.to_geojson()["features"]
        if f["properties"].get("kind") in ("stroke", "junction")
    ]
    assert len(gj_routes) == 11

    feats = serialize_scene_layers(
        scene, "urban", dashed_levels={"peak-only", "custom-dash"}
    )["routes"]

    r1 = [f for f in feats if f["properties"]["route"] == "r1"]
    assert len(r1) == 1
    assert r1[0]["properties"]["kind"] == "stroke"
    assert r1[0]["properties"]["junction"] is False
    assert r1[0]["properties"]["service_level"] == "peak-only"
    assert r1[0]["properties"]["route_service_level"] == "peak-only"
    assert r1[0]["properties"]["agency"] == "GRT"
    assert "stroke_dark" not in r1[0]["properties"]
    assert len(r1[0]["geometry"]["coordinates"]) == 4

    r2 = [f for f in feats if f["properties"]["route"] == "r2"]
    assert len(r2) == 3
    for feat in r2:
        assert feat["properties"]["stroke"] == "#aa0000"
        assert feat["properties"]["stroke_dark"] == "#550000"

    r3 = [f for f in feats if f["properties"]["route"] == "r3"]
    assert len(r3) == 3
    assert sum(1 for f in r3 if f["properties"]["kind"] == "junction") == 1

    r4 = [f for f in feats if f["properties"]["route"] == "r4"]
    assert len(r4) == 2
    assert {f["properties"]["kind"] for f in r4} == {"stroke", "junction"}
    j4 = next(f for f in r4 if f["properties"]["kind"] == "junction")
    assert j4["properties"]["interline"] == "r4<->r5"


def test_serialize_routes_breaks_dashed_chain_on_style_change():
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm(-80.5, 43.45)

    def ls(*pts):
        return LineString([(ox + x, oy + y) for x, y in pts])

    scene = MapScene(
        strokes=[
            RouteStroke(
                route="r1",
                geometry=ls((0, 0), (100, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            RouteStroke(
                route="r1",
                geometry=ls((100, 0), (200, 0)),
                stroke_color="#7a5195",
                stroke_width=4.0,
                service_level="peak-only",
            ),
            RouteStroke(
                route="r1",
                geometry=ls((200, 0), (300, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="other-dash",
            ),
        ],
        junctions=[],
        stations=[],
        utm=utm,
    )
    feats = serialize_scene_layers(
        scene, "urban", dashed_levels={"peak-only", "other-dash"}
    )["routes"]
    assert len(feats) == 3


def test_serialize_routes_drops_sub_tol_slivers_before_chaining_dashed():
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm(-80.5, 43.45)

    def ls(*pts):
        return LineString([(ox + x, oy + y) for x, y in pts])

    scene = MapScene(
        strokes=[
            # r1: two long dashed strokes separated by a 0.3 m sliver (<= 0.5 m default endpoint_tol).
            # Keeping the sliver would create a self-loop raising node degree from 2 to 4 and splitting r1.
            RouteStroke(
                route="r1",
                geometry=ls((0, 0), (100, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            RouteStroke(
                route="r1",
                geometry=ls((100, 0), (100.3, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            RouteStroke(
                route="r1",
                geometry=ls((100.3, 0), (200, 0)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            # r2: a lone sliver <= endpoint_tol must also be dropped consistently.
            RouteStroke(
                route="r2",
                geometry=ls((0, 100), (0.4, 100)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            # r3: two slivers <= endpoint_tol leaving an empty usable list must not raise.
            RouteStroke(
                route="r3",
                geometry=ls((0, 200), (0.2, 200)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
            RouteStroke(
                route="r3",
                geometry=ls((0.2, 200), (0.4, 200)),
                stroke_color="#7a5195",
                stroke_width=2.5,
                service_level="peak-only",
            ),
        ],
        junctions=[],
        stations=[],
        utm=utm,
    )
    feats = serialize_scene_layers(scene, "urban", dashed_levels={"peak-only"})["routes"]
    r1 = [f for f in feats if f["properties"]["route"] == "r1"]
    assert len(r1) == 1
    assert len(r1[0]["geometry"]["coordinates"]) == 3
    assert [f for f in feats if f["properties"]["route"] in ("r2", "r3")] == []


def test_serialize_routes_keeps_taper_pieces_separate_from_dashed_chains():
    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    scene = MapScene(
        strokes=[
            RouteStroke(
                route="5",
                geometry=LineString([(0, 0), (10, 0)]),
                stroke_color="#00529b",
                stroke_width=3.0,
                service_level="peak-only",
                taper=True,
            ),
            RouteStroke(
                route="5",
                geometry=LineString([(10, 0), (50, 0)]),
                stroke_color="#00529b",
                stroke_width=3.0,
                service_level="peak-only",
            ),
            RouteStroke(
                route="5",
                geometry=LineString([(50, 0), (100, 0)]),
                stroke_color="#00529b",
                stroke_width=3.0,
                service_level="peak-only",
            ),
        ],
        junctions=[
            JunctionCurve(
                route="5",
                geometry=LineString([(-10, 0), (0, 0)]),
                stroke_color="#00529b",
                stroke_width=3.0,
                service_level="peak-only",
                taper=True,
            ),
        ],
        stations=[],
        utm=utm,
    )
    feats = serialize_scene_layers(scene, "urban", dashed_levels={"peak-only"})["routes"]
    taper_feats = [f for f in feats if f["properties"].get("taper") is True]
    dashed_feats = [f for f in feats if not f["properties"].get("taper")]
    assert len(taper_feats) == 2
    assert {f["properties"]["kind"] for f in taper_feats} == {"stroke", "junction"}
    assert all(f["properties"]["service_level"] == "peak-only" for f in taper_feats)
    assert len(dashed_feats) == 1
    assert "taper" not in dashed_feats[0]["properties"]
    assert len(dashed_feats[0]["geometry"]["coordinates"]) == 3


def test_stop_dots_layer_serialized_in_32px_buffer_group(tmp_path):
    from shapely.geometry import LineString, Point

    from ..config import BandConfig
    from ..packager import (
        BUFFER_GROUPS,
        ArchiveMetadata,
        BandArtifact,
        FakePackager,
        TippecanoePackager,
    )
    from ..stop_dots import StopDot

    assert BUFFER_GROUPS[0] == (32, ("routes", "stations", "stop_dots"))

    utm = pyproj.Proj(proj="utm", zone=17, ellps="WGS84")
    ox, oy = utm(-80.5, 43.45)
    scene = MapScene(
        strokes=[],
        junctions=[],
        stations=[],
        utm=utm,
        band_name="street",
        stop_dots=[
            StopDot(
                point=Point(ox, oy),
                route="201",
                stop_name="King / University",
                line_width=6.0,
                stroke_color="#c8102e",
                band="street",
                service_level="frequent",
                stopping_pattern="limited-stop-express",
                agency="GRT",
                routes=("201", "202"),
            ),
            StopDot(
                point=Point(ox + 50.0, oy),
                route="203",
                stop_name="Weber / Northfield",
                line_width=1.5,
                stroke_color="#b3b7bc",
                stroke_color_dark="#454c57",
                band="street",
                service_level="infrequent",
                stopping_pattern="limited-stop-express",
                agency="GRT",
                routes=("203", "206"),
                pill_line=LineString([(ox + 50.0, oy - 4.0), (ox + 50.0, oy + 4.0)]),
            ),
        ],
    )
    layers = serialize_scene_layers(scene, "street")
    dots = layers["stop_dots"]
    assert len(dots) == 2
    assert dots[0]["geometry"]["type"] == "Point"
    assert dots[0]["properties"] == {
        "kind": "stop_dot",
        "band": "street",
        "route": "201",
        "routes_pipe": "|201|202|",
        "routes_json": '["201","202"]',
        "stop_name": "King / University",
        "line_width": 6.0,
        "stroke": "#c8102e",
        "service_level": "frequent",
        "stopping_pattern": "limited-stop-express",
        "agency": "GRT",
    }
    assert "stroke_dark" not in dots[0]["properties"]
    assert dots[1]["geometry"]["type"] == "LineString"
    assert len(dots[1]["geometry"]["coordinates"]) == 2
    assert dots[1]["properties"]["routes_pipe"] == "|203|206|"
    assert dots[1]["properties"]["routes_json"] == '["203","206"]'
    assert dots[1]["properties"]["stroke_dark"] == "#454c57"

    band = BandConfig(name="street", min_zoom=15, max_zoom=18, reference_zoom=15.0)
    artifact = BandArtifact(band=band, scene=scene, tile_min_zoom=15, tile_max_zoom=16)
    fake = FakePackager()
    fake.package([artifact], tmp_path / "out.pmtiles", ArchiveMetadata(bands=[], routes=[]))
    assert len(fake.artifacts) == 1
    assert len(fake.artifacts[0].scene.stop_dots) == 2

    recorded_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> None:
        recorded_cmds.append(cmd)
        out_arg = next(arg for arg in cmd if arg.startswith("--output="))
        out_file = Path(out_arg.split("=", 1)[1])
        if out_file.name.endswith(".tmp.pmtiles"):
            out_file.write_bytes(_build_pmtiles_v3())

    from unittest.mock import patch

    packager = TippecanoePackager(runner=fake_runner)
    with patch("jarret.packager.shutil.which", return_value="/usr/bin/fake"):
        packager.package([artifact], tmp_path / "real.pmtiles", ArchiveMetadata(bands=[], routes=[]))

    tippe_cmds = [cmd for cmd in recorded_cmds if any(a.startswith("--named-layer=") for a in cmd)]
    assert len(tippe_cmds) == 1
    assert "--buffer=32" in tippe_cmds[0]
    assert any(a.startswith("--named-layer=stop_dots:") for a in tippe_cmds[0])
