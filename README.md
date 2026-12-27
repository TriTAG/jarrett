# jarrett

Frequent transit network map generator — turns GTFS schedules (and optional municipal road data) into multi-zoom schematic transit maps packaged as static-hostable PMTiles v3 archives plus MapLibre GL JS overlay specs (`.overlay.json`), with parallel non-overlapping Route Strokes, smooth rounded corners, interline handoffs, station markers, route shields, and station name labels. Single-band GeoJSON exports are retained for inspection and automated auditing.

## Current State of the Map

https://mikeboos.ca/grt_map

<img width="1006" height="921" alt="downtown" src="https://github.com/user-attachments/assets/6250a1a9-27f9-43a9-a58d-04852578864b" />

---

## Installation

Jarrett requires **Python 3.11+** and its companion geometry package [`network-topology`](https://github.com/TriTAG/network-topology). Packaging `.pmtiles` archives also requires [`tippecanoe`](https://github.com/felt/tippecanoe) (which provides both `tippecanoe` and `tile-join` on `PATH`); single-band `.geojson` exports do not require `tippecanoe`.

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install network-topology (from a local checkout or GitHub)
pip install -e ../network-topology

# Install jarrett (add [test,lint] for pytest and ruff)
pip install -e ".[test,lint]"
```

This installs two CLI commands into the virtual environment: `jarrett` and `jarrett-audit`. Running the JavaScript overlay composer tests also uses `node`.

---

## Quick Start

### 1. Generate a map

With a `jarrett.toml` file in the current directory (one is included for Grand River Transit), running `jarrett` builds the configured `[output]` targets (`grt.pmtiles`, `grt.overlay.json`, and `test.geojson`). These are generated files that git ignores, so build them before viewing or auditing:

```bash
jarrett
```

Build only the multi-zoom PMTiles archive and overlay spec (inferred from the `.pmtiles` extension):

```bash
jarrett --output grt.pmtiles
```

Export a single Zoom Band as GeoJSON (still running the multi-scale cascade so route ordering and Station Thinning match the archive):

```bash
jarrett --band city --output grt_city.geojson
```

Run with an explicit configuration file (for example, the regional Metrolinx GO Transit & UP Express config):

```bash
jarrett --config examples/metrolinx.toml
```

You can also run without a config file by passing one or more GTFS zip paths, directories, or URLs directly:

```bash
jarrett --feeds path/to/gtfs.zip --output my_map.geojson --full-run
```

> **Caching:** Road Topology and map-matching artifacts are cached per content hash under `cache.topology_dir` (default `.topology_cache/`): `fine_<hash>.pickle` (shared across `--band` and full multi-zoom builds) and `band_<name>_<hash>.pickle` for each coarser Zoom Band. Pass `--recompute-bands` to reuse the fine Road Topology (`G_fine`) while rebuilding coarser bands, `--full-run` to recompute everything, or `--clean-cache` to remove cached pickles.

### 2. Inspect the map in the local viewer

Jarrett includes a zero-dependency local HTTP server (with HTTP `Range` support for PMTiles) and interactive MapLibre GL JS viewer:

```bash
# Serve the configured multi-zoom PMTiles archive + overlay spec (jarrett.toml)
python3 viewer/server.py --config jarrett.toml --open

# Or serve the single-band test.geojson directly
python3 viewer/server.py --open
```

To inspect another config or archive:

```bash
python3 viewer/server.py --config examples/metrolinx.toml --open
python3 viewer/server.py grt.pmtiles --open
```

See [viewer/README.md](viewer/README.md) for OpenFreeMap basemaps, CARTO proxy setup, Zoom Band HUD controls, Route Group selection, live reload, and standalone static hosting.

### 3. Audit a generated GeoJSON band

Run the automated scale-aware geometry audit to check for self-intersections, sharp bends, tortuous curves, endpoint reversals, asymmetric Y-junction radii, or unshifted station interlines:

```bash
jarrett-audit test.geojson
```

`jarrett-audit` reads `jarrett.pixel_size` from the GeoJSON metadata automatically (override with `--reference-zoom Z`), ignores Route Shields and Point labels during line-geometry checks, and accepts `--top N` or `--json`.

A GeoJSON file holds a single Zoom Band. To check the station approaches in every band at once, without writing any files:

```bash
jarrett --audit-stations
```

It lists the routes that overlap where they enter a station and exits with status 1 if there are any.

---

## CLI Reference

You can invoke the generator as `jarrett` or `python -m jarret.jarrett`.

| Flag | Description |
| --- | --- |
| `--config PATH` | Path to a TOML config file. If omitted, `./jarrett.toml` is auto-loaded when present. |
| `--feeds SOURCE [SOURCE ...]` | Override `inputs.feeds` with one or more GTFS zip/directory paths or HTTP(S) URLs. |
| `--service-date YYYY-MM-DD` | Filter each GTFS feed to trips and routes active on this ISO date (defaults to the next typical weekday). |
| `--roads PATH` | Override `inputs.roads` (optional GeoJSON road network for roundabout extraction). |
| `--output PATH` | Override output path (format inferred from `.pmtiles`, `.geojson`, or `.json` extension). |
| `--band NAME` | Zoom Band name to render for single-band GeoJSON export (defaults to finest band). |
| `--cache-dir DIR` | Override `cache.topology_dir` directory for content-addressed topology pickles. |
| `--gtfs-cache DIR` | Override `cache.gtfs_dir` directory for cached remote GTFS downloads. |
| `--refresh` | Re-download remote GTFS feeds even if already cached. |
| `--full-run` | Recompute `G_fine` and all derived band topologies instead of reading `cache.topology_dir`. |
| `--recompute-bands` | Reuse cached `G_fine` while recomputing derived coarser band topologies. |
| `--clean-cache` | Remove cached `fine_*.pickle` and `band_*.pickle` files from `cache.topology_dir`. |
| `--debug-dir DIR` | Write intermediate base topology and matched-path GeoJSON/pickle files to `DIR`. |
| `--log-level LEVEL` | Progress log verbosity on stderr: `debug`, `info` (default), `warning` or `error`. Overrides the `JARRETT_LOG_LEVEL` environment variable. |
| `-v`, `--verbose` | Same as `--log-level debug`. |
| `-q`, `--quiet` | Same as `--log-level warning`; also suppresses the Service Level and Stopping Pattern reports. |

Only one of `--log-level`, `-v` and `-q` can be given.

---

## Using Jarrett with Another Transit Agency

1. Copy [jarrett.toml](jarrett.toml) (urban bus/LRT) or [examples/metrolinx.toml](examples/metrolinx.toml) (regional rail/bus) as a starting point.
2. Set `[inputs].feeds` to your agency's GTFS URL(s) or local zip path(s), and update `[output].pmtiles`, `[output].geojson`, and `[cache].topology_dir`.
3. Define named `[route_groups.<name>]` sets, contiguous `[[bands]]` (in 512 px MapLibre zoom numbering), `[stations]`, and `[[style.route_rules]]` for your agency's routes and Route Groups.
4. Run `jarrett --config my_agency.toml`, then open the result with `python3 viewer/server.py --config my_agency.toml --open`.
5. Iterate on `[stations]`, `[style]`, and band overrides while reusing cached `.topology_cache/` artifacts; changes to `[topology]`, feeds, or roads rebuild the affected artifacts automatically. Pass `--refresh` to re-download remote feeds.

---

## Running Tests

```bash
.venv/bin/pytest
.venv/bin/ruff check .
node viewer/test_overlay.js
```

---

## Documentation

- [Configuration Reference](docs/configuration.md) — full multi-zoom TOML schema, defaults, validation rules, and migration notes
- [Architecture & Flow of Operations](docs/architecture.md) — multi-zoom pipeline stages, module responsibilities, and MVT/PMTiles/overlay/GeoJSON schemas
- [Glossary](GLOSSARY.md) — domain terminology used across the codebase
- [Map Viewer](viewer/README.md) — local MapLibre GL JS viewer, PMTiles Range server, and static hosting guide
- [`network-topology`](https://github.com/TriTAG/network-topology) — companion library for polyline-to-graph simplification and HMM map-matching
