# jarrett

Frequent transit network map generator — turns GTFS schedules (and optional municipal road data) into schematic-style GeoJSON transit maps with parallel non-overlapping route lines, smooth rounded corners, interline handoffs, and station markers.

## Current State of the Map

https://mikeboos.ca/grt_map

<img width="1006" height="921" alt="downtown" src="https://github.com/user-attachments/assets/6250a1a9-27f9-43a9-a58d-04852578864b" />

---

## Installation

Jarrett requires **Python 3.11+** and its companion geometry package [`network-topology`](https://github.com/TriTAG/network-topology).

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install network-topology (from a local checkout or PyPI/GitHub)
pip install -e ../network-topology

# Install jarrett (add [test] for pytest)
pip install -e ".[test]"
```

This installs two CLI commands into the virtual environment: `jarrett` and `jarrett-audit`.

---

## Quick Start

### 1. Generate a map

With a `jarrett.toml` file in the current directory (one is included for Grand River Transit):

```bash
jarrett
```

Or run with an explicit configuration file (for example, the regional Metrolinx GO Transit & UP Express config):

```bash
jarrett --config examples/metrolinx.toml --full-run
```

You can also run without a config file by passing one or more GTFS zip paths, directories, or URLs directly:

```bash
jarrett --feeds path/to/gtfs.zip --output my_map.geojson --full-run
```

> **Caching:** The first run builds and map-matches the road topology via `network-topology` and saves it to `cache.topology_file` (default `jarret.pickle`). Subsequent runs reuse that pickle so layout, station, and styling changes render in seconds. Pass `--full-run` whenever you change feeds, `[topology]` settings, or `inputs.roads`.

### 2. Inspect the map in the local viewer

Jarrett includes a zero-dependency local web server and interactive Leaflet viewer:

```bash
python3 viewer/server.py --open
```

To view the GeoJSON configured in a specific TOML file:

```bash
python3 viewer/server.py --config examples/metrolinx.toml --open
```

See [viewer/README.md](viewer/README.md) for basemap options, CARTO API key setup, route filtering, and live reload.

### 3. Audit the generated GeoJSON

Run the automated geometry audit to check for self-intersections, sharp bends, tortuous curves, or endpoint reversals:

```bash
jarrett-audit test.geojson
```

Pass `--top N` to control how many hotspot clusters are shown, or `--json` for machine-readable output.

---

## CLI Reference

You can invoke the generator as `jarrett` or `python -m jarret.jarrett`.

| Flag | Description |
| --- | --- |
| `--config PATH` | Path to a TOML config file. If omitted, `./jarrett.toml` is auto-loaded when present. |
| `--feeds SOURCE [SOURCE ...]` | Override `inputs.feeds` with one or more GTFS zip/directory paths or HTTP(S) URLs. |
| `--roads PATH` | Override `inputs.roads` (optional GeoJSON road network for roundabout extraction). |
| `--output PATH` | Override `output.geojson` path. |
| `--cache-file PATH` | Override `cache.topology_file` pickle path. |
| `--gtfs-cache DIR` | Override `cache.gtfs_dir` directory for cached remote GTFS downloads. |
| `--refresh` | Re-download remote GTFS feeds even if already cached. |
| `--full-run` | Recompute road topology and map-matched routes instead of reading `cache.topology_file`. |
| `--debug-dir DIR` | Write intermediate topology and per-shape matched-path GeoJSON/pickle files to `DIR`. |

---

## Using Jarrett with Another Transit Agency

1. Copy [jarrett.toml](jarrett.toml) (urban bus/LRT) or [examples/metrolinx.toml](examples/metrolinx.toml) (regional rail/bus) as a starting point.
2. Set `[inputs].feeds` to your agency's GTFS URL(s) or local zip path(s), and update `[output].geojson` and `[cache].topology_file`.
3. Configure `[stations]` and `[[style.route_rules]]` for your agency's routes and service tiers.
4. Run `jarrett --config my_agency.toml --full-run`, then open the result with `python3 viewer/server.py --config my_agency.toml --open`.
5. Iterate on `[stations]` and `[style]` without `--full-run` (reusing the cached topology pickle), or adjust `[topology]` and re-run with `--full-run`.

---

## Running Tests

```bash
.venv/bin/pytest
```

---

## Documentation

- [Configuration Reference](docs/configuration.md) — full TOML schema, defaults, validation rules, and urban vs. regional tuning
- [Architecture & Flow of Operations](docs/architecture.md) — pipeline stages, module responsibilities, and GeoJSON output schema
- [Glossary](GLOSSARY.md) — domain terminology used across the codebase
- [Map Viewer](viewer/README.md) — local GeoJSON viewer usage and options
- [`network-topology`](https://github.com/TriTAG/network-topology) — companion library for polyline-to-graph simplification and HMM map-matching
