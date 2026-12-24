# Multi-Zoom Transit Map Architecture and Work Plan

This document captures the handoff-ready module architecture, data contracts, constant-scaling classification, and implementation ticket map for Milestone 1 (`Mapping different zoom levels`) in `TriTAG/jarrett`.

## 1. Context & Decision Inputs

All 12 decision tickets under the planning map [TriTAG/jarrett#13](https://github.com/TriTAG/jarrett/issues/13) are resolved and closed:

| Ticket | Decision Summary |
| --- | --- |
| [#14](https://github.com/TriTAG/jarrett/issues/14) | Format & renderer research (`docs/research/multi-zoom-map-formats.md` on branch `research/multi-zoom-map-formats`): PMTiles v3 (MVT 2.1) + MapLibre GL JS; 512 px vs. 256 px zoom offset; stdlib HTTP `Range` support in `viewer/server.py`. |
| [#5](https://github.com/TriTAG/jarrett/issues/5) | PMTiles v3 + MapLibre GL JS (GeoJSON retained for single-scale exports and audit); `tippecanoe` + `tile-join` behind a reversible packager seam; kind-split MVT `source-layer`s (`routes`, `stations`, `shields`, `labels`); canonical 512 px MapLibre zoom numbering. |
| [#15](https://github.com/TriTAG/jarrett/issues/15) | Discrete contiguous half-open Zoom Bands `[min_zoom, max_zoom)` (top band closed and overzoomable), default 4-band ladder at Reference Zooms `z_ML = 8, 10, 12, 14` across `z_ML = 7–17` (tiles to `z15` + overzoom), hard-swap transitions on single kind-split MVT `source-layer`s. |
| [#7](https://github.com/TriTAG/jarrett/issues/7) | Whole-route selection per Zoom Band via named, composable Route Groups (built-in `all` default; future frequency-tier predicate slot); non-nested route sets emit a warning only; Interlines with filtered partners drop per band. |
| [#9](https://github.com/TriTAG/jarrett/issues/9) | Widths, spacing, and `min_radius` authored in px and converted to ground metres at each band's Reference Zoom (512 px numbering); provisional `line-width` curve shrinking with the map below `z_0` and holding at `w_0` above it; layout constants split into px-scaled drawing distances vs. real-world metre distances. |
| [#17](https://github.com/TriTAG/jarrett/issues/17) | Route-derived Station Marker visibility (no empty markers, zero geometry trace when absent), automatic Couplet Station Merge (`A / B` in GTFS order), opt-in nested-outward Station Thinning by along-route `min_spacing`, ground-locked marker polygons, outlines on the Route Stroke width curve. |
| [#8](https://github.com/TriTAG/jarrett/issues/8) | Hybrid multi-scale Road Topology: build one fine base `G_fine` over the union of all bands' routes, derive coarser `G_b` by re-skeletonizing and re-matching filtered fine edges with `fine_edge -> coarse_edge` (`±1` orientation) provenance, automatic Couplet folding, `normalize_topology` visual-clutter vs. physical-infrastructure split, keyed per-artifact caching. |
| [#16](https://github.com/TriTAG/jarrett/issues/16) | Soft ILP consistency penalties (`w_consistency ≈ 1.0–1.5`) cascading fine-to-coarse by default (internal coarse-to-fine flag), longitudinal projected-length voting scaled by net agreement, and `~0.5` geographic-side tie-breaker for folded parallel streets / Couplets. |
| [#18](https://github.com/TriTAG/jarrett/issues/18) | Dedicated `labels` MVT `source-layer` (`--buffer=128`), 1-to-1 `Point` features (`kind = "station"`), corridor-aware `text-variable-anchor-offset`, `symbol-sort-key` from Station Thinning importance (`text-allow-overlap: false`, outranking Route Shields), per-band `labels` override, `strip_patterns` + Station Merge formatting + `name_overrides`, provisional two-tier Noto Sans typography. |
| [#19](https://github.com/TriTAG/jarrett/issues/19) | Dedicated `shields` MVT `source-layer` (`--buffer=64`, no simplification), maximal non-branching per-route `LineString`s (`kind = "shield"`) with Station Marker footprints clipped and capped phase stagger, 9-slice SDF rounded-pill sprite (`icon-text-fit: "both"`), WCAG AA auto-contrast text, per-band `shields` override, width-descending `symbol-sort-key` below station labels. |
| [#20](https://github.com/TriTAG/jarrett/issues/20) | Default OpenFreeMap `positron` vector basemap (+ `dark`/`liberty`, OSM raster, blank, optional `CARTO_API_KEY` proxy, fallback `glyphs`), interleaving `routes` → `stations` before the basemap's first symbol layer and placing `shields` → `labels` on top while hiding redundant basemap transit POIs (keeping rail lines), light/dark theme hook, basemap-agnostic overlay spec JSON + zero-dependency JS composer, MapLibre GL JS `viewer/` migration. |
| [#30](https://github.com/TriTAG/jarrett/issues/30) | Clean break removing `style.zoom`, `cache.topology_file`, and inline `style.route_rules.{routes,route_types}` (with migration `ConfigError`s); explicit contiguous `[[bands]]` (defaulting to 4-band ladder when omitted) with per-band override subtables (`_m` suffix for metre overrides in topology); flat `[route_groups.<name>]`; unified `[output]` + `--output` extension inference + `--band <name>`; keyed `cache.topology_dir` + `--cache-dir`/`--full-run`/`--recompute-bands`/`--clean-cache`. |

### Standing Constraints & Tooling

- **Static-hostable output**: Single `.pmtiles` archive + `.overlay.json` served over HTTP `Range` requests with no live tile server required.
- **Urban & regional coverage**: Must support both urban networks (`jarrett.toml` — GRT) and regional networks (`examples/metrolinx.toml` — GO Transit & UP Express).
- **Local viewer ergonomics**: `viewer/` stays zero-build, zero-Python-dependency, and easy to run locally for inspection and issue flagging.
- **Packager binary availability**: `tippecanoe v2.82.0` and `tile-join` are installed locally at `/usr/local/bin/`.

---

## 2. Codebase Cross-Check & Pitfalls to Resolve

Cross-checking the resolved decisions against `TriTAG/jarrett` and `TriTAG/network-topology` surfaced eight concrete issues to address directly in the implementation:

1. **512 px vs. 256 px scale bug in `pixel_size_for_zoom`**: [`jarret/corridors.py`](../../jarret/corridors.py) documents 512 px MapLibre zoom but still computes the 256 px constant `156543.03392`. Changing it to `78271.516964` (`40075016.686 / 512`) makes `reference_zoom = 14` match legacy `style.zoom = 15` (`3.47 m/px` at GRT) and `reference_zoom = 12` match legacy `style.zoom = 13` (`13.8 m/px` at Metrolinx).
2. **Unit mismatch in `_is_short_s_curve_bridge`**: [`jarret/trimming.py`](../../jarret/trimming.py) compares `max_lat` (metres) against `config.spacing` (pixels) instead of `config.spacing * config.pixel_size`.
3. **Coarse-band station-transfer radius blow-up**: [`jarret/scene.py`](../../jarret/scene.py) computes `gtfs_conn_dist = max(250.0, 6.5 * total_thickness)`. At `z_ML = 8` (`total_thickness ≈ 888 m`), that expands to ~5.7 km and pulls unrelated stops across the region. It must remain a fixed real-world distance (`250.0 m`).
4. **MVT 2.1 scalar-property constraint**: MVT features cannot carry array properties. Today's `StationMarker` emits `stop_ids`, `station_routes`, and `routes` as JSON lists, and `#18` requires per-feature corridor-aware `text-variable-anchor-offset`. The MVT schema encodes station route lists as scalar strings (`routes_pipe` such as `"|7|301|"` for WebGL substring filtering plus JSON-encoded strings for inspector parsing) and encodes station label anchor metadata as scalar `anchor_class` (`"ew" | "ns" | "ne" | "nw" | "circle"`) + `clearance_px` consumed by MapLibre `match`/`step` expressions.
5. **Per-band MapLibre style layers over shared kind-split `source-layer`s**: Because MapLibre forbids `["zoom"]` inside `match`/`case` branches and `interpolate` cannot express sawtooth discontinuities at Zoom Band edges, the overlay spec emits **one MapLibre style layer per `(kind, band)`** using MapLibre's half-open `[minzoom, maxzoom)` (omitting `maxzoom` on the top band so overzoom works seamlessly), all referencing the single kind-split MVT `source-layer`s (`routes`, `stations`, `shields`, `labels`).
   - When `min_zoom == reference_zoom`, emit a flat `["get", "stroke-width"]` expression instead of a degenerate 2-stop `interpolate` (MapLibre requires strictly ascending zoom stops).
   - Non-top bands tile `[min_zoom, max_zoom - 1]`; the top band tiles `[min_zoom, min(max_zoom, max_tile_zoom)]`, ensuring disjoint integer zooms for `tile-join`. Config validation enforces `output.max_tile_zoom >= bands[-1].min_zoom`.
6. **Per-layer `tippecanoe` buffers & PMTiles v3 metadata injection**: `#5`/`#18`/`#19` require distinct buffers (`routes` + `stations`: `--buffer=32`, `shields`: `--buffer=64`, `labels`: `--buffer=128`). Because `--buffer` is a per-invocation `tippecanoe` flag, each band packages three buffer groups into temporary `.pmtiles` archives and merges them in one `tile-join --no-tile-size-limit --force` call. To embed the `#20` route catalog and Zoom Band definitions directly inside the PMTiles archive without re-encoding tiles, a small pure-stdlib PMTiles v3 updater merges a `"jarrett"` key into the gzipped JSON metadata section and shifts `leaf_dirs_offset` / `tile_data_offset` in the 127-byte header.
7. **`audit.py` vs. Route Shields and station labels**: [`jarret/audit.py`](../../jarret/audit.py) classifies any `LineString` feature into Route Strokes or Junction Curves. Because single-scale GeoJSON mirrors `shields` (`LineString`, `kind = "shield"`) and `labels` (`Point`, `kind = "station"`), `audit.py` must ignore `kind == "shield"` (and `Point` features) in line-geometry checks and scale its drawing-distance checks by `pixel_size`.
8. **Cross-repo sequencing**: `network_topology` currently defines no `__version__` attribute, and `TriTAG/jarrett` CI installs it from `git+https://github.com/TriTAG/network-topology.git@main`. The `TriTAG/network-topology` change must merge to `main` before `jarrett`'s multi-scale Road Topology PR lands.

---

## 3. Target Module Architecture

Modules are structured as **deep modules**: a small **interface** hiding substantial **implementation**, yielding **leverage** for callers and tests and **locality** for maintainers. An external **seam** with explicit **adapters** is introduced only where multiple real adapters exist (`TilePackager`); in-process and local-filesystem modules are tested directly through their own interfaces.

### End-to-End Multi-Zoom Pipeline

```mermaid
flowchart TD
    A["TOML Config + CLI<br/>config.py, route_groups.py"] --> B["GTFS Load & End-Defect Cleanup<br/>gtfs.py, topology.py"]
    B --> C["Multi-Scale Road Topology & Keyed Cache<br/>multiscale.py, topology.py, network_topology"]
    C --> D["Band Loop (Ordering & Station Thinning Cascade)<br/>graph.py, stations.py, corridors.py, trimming.py"]
    D --> E["Map Scene + Labels + Shields<br/>junctions.py, scene.py, labels.py, shields.py"]
    E --> F{"Configured Outputs"}
    F --> G["PMTiles v3 via Packager Seam<br/>packager.py (TippecanoePackager)"]
    F --> H["Overlay Spec JSON<br/>overlay.py"]
    F --> I["Single-Band GeoJSON & Audit<br/>scene.py, audit.py"]
    G --> J["MapLibre Viewer & Static Embeds<br/>viewer/server.py, jarrett-overlay.js"]
    H --> J
    I --> J
```

### 3.1 Changes in `TriTAG/network-topology`

| Module | Interface & Implementation Changes |
| --- | --- |
| `network_topology/match.py` | Add frozen `SampleMatch(sample_distance, point, segment, offset, distance, path_index)` and `MatchedRoute(path, sample_matches)`. Add `match_routes_detailed(lineStrings, DG, increment=100., scope=30., seed=0) -> dict[Any, MatchedRoute]` by threading sample distance `d` through `_sample_polyline` and recording each winning `Candidate`'s final index into the post-terminal-strip, post-bounce-prune `Matched Path` (`None` if stripped or pruned). Keep `getMatchedRoutes` as a thin backwards-compatible wrapper returning `{k: mr.path for k, mr in ...}`. |
| `network_topology/__init__.py` | Export `match_routes_detailed`, `MatchedRoute`, `SampleMatch`, and `__version__` (loaded via `importlib.metadata.version("network-topology")`). |

### 3.2 New Modules in `TriTAG/jarrett`

#### 1. `jarret/route_groups.py` *(in-process deep module)*
- **Interface**:
  - `RouteGroupConfig` (frozen dataclass: `routes`, `route_types`, `include`, `exclude`, `exclude_routes`, `exclude_route_types`; Milestone 2 slot: `service_levels`, `exclude_service_levels`).
  - `validate_route_groups(groups: Mapping[str, RouteGroupConfig]) -> tuple[str, ...]` — returns topological evaluation order; raises `ConfigError` on redefining `"all"`, missing positive selector, unknown group names, or cycles.
  - `ResolvedRouteGroups.from_metadata(groups, route_metadata)` with `.members(group_names) -> frozenset[str]`, `.contains(group_name, route_id) -> bool`, and `.check_nesting_warnings(bands) -> list[str]`.
- **Locality**: Single union-minus-exclusion evaluation engine shared by Zoom Bands (`bands.routes`), Route Style Rules (`style.route_rules.groups`), Station Catalog (`stations.routes`, `stations.route_weights`), and Route Shields (`bands.shields`).

#### 2. `jarret/multiscale.py` *(deep module; cache directory local-substitutable via `tmp_path`)*
- **Interface**:
  - `CanonicalEdge = tuple[int, int, int]` (`(min(u, v), max(u, v), key)`).
  - `ProvenanceTarget(coarse_edge: CanonicalEdge, orientation: int, overlap_m: float)`.
  - `ProvenanceMap`: bidirectional lookup (`coarse_targets(fine_edge)`, `fine_sources(coarse_edge)`) and `.compose(lineage: EdgeLineage) -> ProvenanceMap`.
  - `BandTopology(band_name: str, graph: nx.MultiDiGraph, paths: dict, provenance: ProvenanceMap | None)`.
  - `TopologyCache(cache_dir: Path)`: content-addressed `fine_<hash>.pickle` and `band_<name>_<hash>.pickle` load/save plus `clean()`.
  - `build_multiscale_topologies(...) -> tuple[BandTopology, dict[str, BandTopology]]`.
- **Hidden implementation**: Builds `G_fine` once at the finest band's Reference Zoom over the union of all bands' routes and runs fine-scale `normalize_topology`. For each coarser band `b`, runs `nt.getNetworkTopology` on deduplicated `G_fine` edge geometries used by band `b`'s routes (plus roundabouts) at band `b`'s resolved metre parameters, constructs per-shape fine-matched polylines tracking each fine edge's `[s_start, s_end]` arc-length span, runs `nt.match_routes_detailed`, projects fine edges monotonically onto matched coarse edge slices with tangent-dot `±1` orientation and `overlap_m`, then runs `normalize_topology(..., pixel_size=band_px, track_lineage=True)` and composes `ProvenanceMap`.

#### 3. `jarret/labels.py` *(in-process deep module)*
- **Interface**:
  - `StationLabel(name, raw_name, point, sort_key, is_hub, anchor_class, clearance_px, routes, band)`.
  - `format_station_label(raw_name, *, merged_names=None, strip_patterns=(), name_overrides={}) -> str`.
  - `build_station_labels(markers, records, marker_meta, label_style, mode, pixel_size, band_name) -> list[StationLabel]`.
- **Hidden implementation**: Applies `name_overrides`, configurable `strip_patterns` regexes with non-empty guardrail, and Station Merge (`A / B`) shared-trailing-suffix deduplication plus `\n` line break around `/`. Maintains 1-to-1 correspondence with visible `StationMarker` polygons filtered by `bands.labels` (`"all" | "priority" | "none"`). Computes `anchor_class` (`"ew" | "ns" | "ne" | "nw" | "circle"`) from each pill's Corridor tangent angle and `clearance_px` from pill half-length plus cap radius at Reference Zoom.

#### 4. `jarret/shields.py` *(in-process deep module)*
- **Interface**:
  - `RouteShield(route, label, geometry, color, text_color, stroke_width, sort_key, band)`.
  - `wcag_text_color(hex_color: str) -> str`.
  - `build_route_shields(strokes, junctions, stations, config, route_metadata, allowed_routes, shield_style, band_name) -> list[RouteShield]`.
- **Hidden implementation**: Chains each route's `RouteStroke`s and same-route `JunctionCurve`s into maximal non-branching `LineString`s (stopping at Interline handoffs and route branches where degree != 2), clips out `StationMarker` footprints buffered by `station_clearance_px * pixel_size`, applies deterministic per-route phase staggering capped on short runs, and computes `sort_key` by resolved stroke width descending with deterministic `route_short_name` tie-break.

#### 5. `jarret/packager.py` *(external seam with two adapters)*
- **Interface**:
  - `BandArtifact(band, scene, tile_min_zoom, tile_max_zoom)`.
  - `ArchiveMetadata(bands, routes, bounds)`.
  - `TilePackager(Protocol)`: `package(artifacts, output_path, metadata) -> Path`.
  - `TippecanoePackager(detail=12, ...)` (production adapter) and `FakePackager` (in-memory/test adapter recording artifacts and metadata without requiring the binary).
  - `inject_pmtiles_metadata(path, jarrett_metadata) -> None`.
- **Hidden implementation**: Serializes per-band GeoJSONSeq streams split by buffer (`routes`+`stations`: `32`, `shields`: `64`, `labels`: `128`) with MVT-safe scalar properties; runs `tippecanoe` with `--no-line-simplification --no-tiny-polygon-reduction --no-tile-size-limit --no-feature-limit --drop-rate=1 --full-detail=D --low-detail=D --minimum-detail=D`; merges via `tile-join --no-tile-size-limit --force`; injects `"jarrett"` archive metadata into the PMTiles v3 header/metadata block; verifies `tippecanoe` and `tile-join` via `shutil.which` with an actionable error message if absent.

#### 6. `jarret/overlay.py` *(in-process deep module)*
- **Interface**:
  - `build_overlay_spec(cfg, resolved_bands, route_catalog, bounds) -> dict[str, object]`.
  - `write_overlay_spec(spec, path) -> Path`.
- **Hidden implementation**: Generates basemap-agnostic overlay spec JSON (`version`, `pmtiles`, `bounds`, `default_basemap`, `glyphs_fallback`, `interleave`, `bands`, `routes`, `layers: {under_labels, over_labels}`, `theme_overrides: {light, dark}`), with one MapLibre style layer per `(kind, band)` targeting shared kind-split `source-layer`s.

#### 7. `viewer/static/jarrett-overlay.js` *(zero-dependency browser composer)*
- **Interface** (`window.JarrettOverlay` / ES module compatible):
  - `registerPmtilesProtocol(maplibregl, pmtilesLib)`
  - `registerShieldSprite(map)` — procedurally draws a 9-slice SDF rounded pill (`64×32`, `sdf: true`, `stretchX`, `stretchY`, `content`) onto an offscreen `<canvas>` with no external image assets.
  - `composeStyle(basemapStyle, overlaySpec, { theme, hideBasemapTransit, beforeLayer, pmtilesUrl, geojsonData })` — splices `under_labels` (`routes` → `stations`) before the first symbol layer (or `beforeLayer`), appends `over_labels` (`shields` → `labels`) on top, hides redundant basemap transit POI/label layers while preserving basemap rail lines, applies light/dark theme overrides, and handles raster/blank flat stacks and single-scale GeoJSON sources (`tolerance: 0`).

### 3.3 Changes to Existing Modules in `TriTAG/jarrett`

| Existing Module | Changes |
| --- | --- |
| `jarret/config.py` | Add `Dimension(value, unit)`, `RouteGroupConfig`, `BandConfig`, partial override dataclasses (`BandStyleOverride`, `BandStationsOverride`, `BandTopologyOverride`), `StationLabelStyle`, `RouteShieldStyle`, `PackagerConfig`, `OverlayConfig`, and `JarrettConfig.resolve_band(band)`. Remove `style.zoom`, `cache.topology_file`, and inline `style.route_rules.{routes,route_types}` with descriptive migration `ConfigError`s. Default omitted `[[bands]]` to the 4-band ladder; validate contiguity, unique band names, `max_tile_zoom >= bands[-1].min_zoom`, `_m` mutual exclusion, and strict Route Group references across all consumers. |
| `jarret/topology.py` | Track `EdgeLineage` across every contracting/rerouting pass (`mergeColinearPassthroughs`, `_merge_stairstep_chains`, `collapseTerminalStations`, `collapseMultiPortalTerminals`, `collapseRoundabouts`, `unpinchParallelCorridorBridges`, `collapseParallelTransitBypasses`). Accept `pixel_size: float | None = None` in `normalize_topology` to scale visual-clutter steps in px (with upper caps) while keeping physical-infrastructure steps in metres. |
| `jarret/graph.py` | Accept `allowed_routes: Collection[str] | None = None` on `TransitGraph.__init__`: filter trips to `allowed_routes` and skip `manual_interlines` when either partner is absent, dropping cross-route Interlines per band. |
| `jarret/corridors.py` | Fix `pixel_size_for_zoom` to `78271.516964`. Match `RouteStyleRule.groups` through `ResolvedRouteGroups`. Convert `style.min_radius` from px to metres in `LayoutConfig.from_style`. Add `OrderingPriors` + `compute_ordering_priors(...)` and soft LOP consistency penalties in `sort_routes`, returning solved pairwise orderings for cross-band cascade (fine-to-coarse default + internal `coarse_to_fine` flag). Scale drawing constants in `separate_parallel_corridors`. |
| `jarret/trimming.py` & `jarret/junctions.py` | Replace hardcoded drawing-distance constants with multiples of `config.total_thickness` (`S`), `config.pixel_size`, or `config.min_radius` (Section 5). Fix `_is_short_s_curve_bridge` to multiply `config.spacing * config.pixel_size`. |
| `jarret/stations.py` | Resolve `stations.routes` and `stations.route_weights` through `ResolvedRouteGroups`. Preserve per-route GTFS `stop_sequence` order and terminus flags on `StationRecord`. Add `StationCatalog.filter_for_band(allowed_routes)`, `merge_couplet_stations(...)`, and `thin_stations(...)`. |
| `jarret/scene.py` & `jarret/transitmap.py` | Extend `MapScene` with `labels`, `shields`, `band_name`, `reference_zoom`, and `pixel_size`; emit all 4 feature kinds in `to_geojson()` plus top-level `"jarrett"` metadata. Record per-marker corridor tangent angle and half-length during station placement; call `build_station_labels` and `build_route_shields`. Fix `gtfs_conn_dist = 250.0 m`; scale remaining drawing constants. Update `SimpleMap` to accept resolved band config, prepared `StationCatalog`, and `OrderingPriors`, and expose solved corridor orderings. |
| `jarret/jarrett.py` | Replace `--cache-file` with `--cache-dir`; add `--band <name>`, `--recompute-bands`, `--clean-cache`; infer `.pmtiles` vs. `.geojson` from `--output`. Orchestrate multi-band Road Topology → fine-to-coarse ordering & outward Station Thinning cascade → `MapScene` per band → PMTiles + overlay spec JSON and/or single-band GeoJSON (running the cascade down to the target `--band` so single-band output matches the archive). |
| `jarret/audit.py` | Skip `kind == "shield"` and `Point` labels in route/junction geometry checks. Read `pixel_size` from GeoJSON metadata (or `--reference-zoom`, defaulting to `z_ML = 14`) to scale drawing-distance checks. Add sanity checks for label and shield metadata. |
| `viewer/server.py` & `viewer/static/{index.html,app.js,styles.css}` | Add stdlib HTTP `Range` (`206 Partial Content`) + `HEAD` + `ETag`/`Last-Modified` on `/api/pmtiles`, `/api/overlay`, `.pmtiles`/`.geojson` auto-detection (direct path or `--config`), optional `CARTO_API_KEY` proxy preserved, and optional `zoom`/`band` fields on `map_issues/`. Migrate frontend from Leaflet Canvas to pinned CDN MapLibre GL JS + `pmtiles` (SRI hashes) + `jarrett-overlay.js`, with OpenFreeMap presets, Zoom Band HUD, Original Styled Colors default, labels/shields/basemap-POI toggles, PMTiles metadata route catalog, tolerance-box feature inspection + overlap picker, `.pmtiles`/`.geojson` drag-and-drop, cache-busting auto-reload, and issue `zoom`/`band` capture & restore. |

---

## 4. Key Algorithms & Data Contracts

### 4.1 Hybrid Road Topology Coarsening, `EdgeLineage` & Cache Keys

- Every contracting or rerouting pass in `normalize_topology` appends to an `EdgeLineage` mapping recording old canonical edges `(min(u, v), max(u, v), key)` → replacement canonical edges (with `±1` orientation).
- `ProvenanceMap.compose(lineage)` updates `fine_edge -> coarse_edge` entries after `normalize_topology` runs on `G_b`, preserving Couplet detection and ordering aggregation even after colinear merges, stairsteps, roundabouts, unpinching, or bypass collapses.
- **Content-addressed cache filenames under `cache.topology_dir`**:
  - `fine_<hash>.pickle` — `(G_fine, paths_fine)` post-`normalize_topology`. SHA-256 covers: `TOPOLOGY_CACHE_VERSION`, `network_topology.__version__`, canonicalized UTM coordinates of `clean_linestrings` + `raw_linestrings` for the union of all bands' routes + `roundabouts`, resolved finest-band `[topology]` metres, and sorted union route IDs. Because the hash uses the full config's route union, `--band <name>` runs and full multi-zoom builds share the exact same `fine_<hash>.pickle`.
  - `band_<name>_<hash>.pickle` — `(G_b, paths_b, provenance_b)` post-`normalize_topology`. SHA-256 covers: `TOPOLOGY_CACHE_VERSION`, `network_topology.__version__`, `fine_<hash>`, band `b`'s resolved `[topology]` metres/degrees, and band `b`'s sorted route IDs.

### 4.2 Cross-Zoom ILP `OrderingPriors`

- For each `(coarse_chain, r1, r2)` where both routes appear on `coarse_chain`:
  - Aggregate every constituent fine edge carrying both `r1` and `r2` (adjusted for `±1` orientation flip relative to the coarse chain walk direction).
  - Weight each fine edge's vote by longitudinal projected length: `fine_length * |dot(dir_fine, dir_coarse)|`, preventing perpendicular jogs or disappearing loops from skewing votes.
  - Set `p_ref` to the winning side and scale penalty weight by net agreement: `w_eff = w_consistency * |vote_1 - vote_0| / total_proj`.
  - Default `w_consistency ≈ 1.25` (above branch-order/gap tie-breakers `0.25–0.625`, below real junction crossings `2.0–4.0`). Because `p[r1, r2]` is binary, the penalty `w_eff * (1 - p)` (when `p_ref = 1`) or `w_eff * p` (when `p_ref = 0`) is linear directly in `p` with no auxiliary variables.
  - **Concentric loop collapse**: opposing halves vote with roughly equal projected length (`net_agreement ≈ 0`), letting the coarse ILP pick the crossing-minimizing winner at the stem junction and propagate it outward.
  - **Geographic-side tie-breaker (`w_geo ≈ 0.5`)**: when `r1` and `r2` share no fine edge (folded parallel streets / Couplets), compute each route's signed lateral side relative to the coarse edge's directed centreline. Verified sign convention: in `corridors.py`, `offsets[0]` is negative (right side of directed Corridor, `cross2d < 0`), so `p_ref[r1, r2] = 1` when `r1` sits farther right than `r2`.
  - **Cascade direction**: fine-to-coarse by default; internal `coarse_to_fine` flag reverses band iteration over the same provenance machinery. Non-nested routes first encountered in a later band are ordered freely by that band's ILP and recorded onto `G_fine` for subsequent bands.

### 4.3 Station Merge & Nested-Outward Station Thinning

- **Band visibility**: derive stations from `stations.routes` (filtered to drawn routes), drop any station (including `extra`) covering zero drawn routes, compute connecting-route spans strictly against the band's drawn routes, and leave zero trace on route geometry (no tip snap/clip, Interline shift, or straightened approach) when absent.
- **Station Merge** (runs before thinning): when a band's Road Topology folds a Couplet into one Corridor (detected via `ProvenanceMap`), merge paired stations that serve opposite directions of the same route and map onto the same coarse Corridor within one Station Marker length. Name the merged station `A / B` (GTFS order) and retain `merged_names = (A, B)` for label formatting.
- **Station Thinning** (runs second, opt-in via `stations.min_spacing` in px at Reference Zoom): measure spacing along each shared route (stations sharing no route never compete). Survival priority:
  1. `circular` or `stations.priority` (never dropped)
  2. Higher interchange weight (`sum` over meeting routes, including those hidden in this band but drawn in another, of `stations.route_weights`, highest matching Route Group wins, default `1.0`)
  3. Route termini
  4. Stable GTFS `stop_sequence` order
- **Nested outward**: thinning runs from the finest band outward; each coarser band considers only stations surviving the finer band (for a merged station `A / B`, either constituent having survived qualifies). Manual per-band station list overrides may intentionally bypass nesting.

### 4.4 Route Shields & Station Labels

- **Route Shields**: join each route's `RouteStroke`s and same-route `JunctionCurve`s into maximal non-branching `LineString`s (stopping at Interlines and branches); clip out `StationMarker` polygons buffered by `station_clearance_px * pixel_size`; apply deterministic per-route phase stagger proportional to Corridor slot order, capped at `<= 0.35 * segment_length` so short runs still receive a shield.
- **Accessible badge contrast**: compute W3C relative luminance `L` of the resolved route color (post Route Style Rules and `fallback_color`); emit `#000000` when `L > 0.17912878`, else `#ffffff`, guaranteeing `>= 4.58:1` WCAG AA contrast.
- **Label-vs-shield collision hierarchy**: station labels (`text-allow-overlap: false`) always render above and outrank Route Shields; competing shields sort by resolved stroke width descending with deterministic `route_short_name` tie-break.

### 4.5 MVT 2.1, PMTiles, Overlay Spec & Issue Record Contracts

| MVT `source-layer` | Geometry | Buffer | Key Scalar Properties |
| --- | --- | --- | --- |
| `routes` | `LineString` | `32` | `kind` (`"stroke" \| "junction"`), `band`, `route`, `stroke`, `stroke-width`, `stroke-opacity`, `junction` (bool), `angles`, optional `interline` |
| `stations` | `Polygon` | `32` | `kind` (`"station"`), `band`, `name`, `routes_pipe` (`"\|7\|301\|"`), `routes_json`, `station_routes_json`, `stop_ids_json`, `stroke`, `stroke-width`, `stroke-opacity`, `fill`, `fill-opacity` |
| `shields` | `LineString` | `64` | `kind` (`"shield"`), `band`, `route`, `label`, `color`, `text_color`, `stroke-width`, `sort_key` |
| `labels` | `Point` | `128` | `kind` (`"station"`), `band`, `name`, `raw_name`, `is_hub` (bool), `anchor_class` (`"ew" \| "ns" \| "ne" \| "nw" \| "circle"`), `clearance_px`, `sort_key`, `routes_pipe`, `routes_json` |

- **Single-scale GeoJSON** mirrors all 4 feature kinds (`routes` + `stations` keep list properties alongside `kind` for backwards compatibility with inspection and audit) and includes a top-level `"jarrett"` metadata block (`version`, `band`, `reference_zoom`, `pixel_size`).
- **PMTiles v3 metadata** embeds `"jarrett": {"version": 1, "bands": [...], "routes": [{"route_id", "route_short_name", "color"}]}`.
- **Overlay spec JSON (`.overlay.json`)** contains `version`, `pmtiles`, `bounds`, `default_basemap`, `glyphs_fallback`, `interleave` (`before_layer`, `hide_basemap_transit`), `bands`, `routes`, `layers: {under_labels, over_labels}`, and `theme_overrides: {light, dark}`.
- **Provisional `line-width` curve per band**:
  - If `min_zoom < reference_zoom`: `["interpolate", ["exponential", 2], ["zoom"], min_zoom, ["*", ["get", "stroke-width"], 2^(min_zoom - reference_zoom)], reference_zoom, ["get", "stroke-width"]]` (shrinks with the map below `z_0`, holds at `w_0` above `z_0`).
  - If `min_zoom == reference_zoom`: `["get", "stroke-width"]`.
- **Map issue records (`map_issues/*.json`)**: preserve all existing fields and add optional `zoom` (`float | null`) and `band` (`str | null`).

---

## 5. Constant Classification Spec (#8 & #9)

Calibration baseline: GRT urban band (`z_ML = 14`, `pixel_size = 3.47 m`, 1 Route Slot `S = (3 + 1) * 3.47 = 13.87 m`, `min_radius = 3.0 px = 10.4 m`).

### A. Drawing Distances (Scale with `S`, `px`, or `min_radius`)

| Module | Current Constant(s) | Scaled Expression | Rationale |
| --- | --- | --- | --- |
| `topology.py` | `pruneSpuriousReversals`: `40 m`, `80 m` | `min(11.5 * px, 250 m)`, `min(23 * px, 500 m)` | Visual backtrack clutter scales with pixel size (#8). |
| `topology.py` | `mergeColinearPassthroughs` micro-stubs: `15 m`, `40 m`, `6 m` | `4.3 * px`, `11.5 * px`, `1.7 * px` (capped) | Sub-stroke visual stubs scale with pixel size (#8). |
| `topology.py` | `_merge_stairstep_chains`: `450 m`, `150 m`, `40 m` | `min(130 * px, 2500 m)`, `min(43 * px, 1000 m)`, `min(11.5 * px, 250 m)` | Voronoi stair-step deviation is visual clutter (#8). |
| `topology.py` | `unpinchParallelCorridorBridges`: `30 m` | `min(8.6 * px, 200 m)` | Short pinch bridges scale with Corridor width (#8). |
| `topology.py` | `collapseParallelTransitBypasses`: `50 m`, `300 m`, `45 m`, `60 m`, `20 m`, `15 m` | `14.5 * px`, `min(86 * px, 2000 m)`, `min(13 * px, 300 m)`, `17 * px`, `5.8 * px`, `4.3 * px` | Visual bypass separation scales with band width (#8). |
| `corridors.py` | `separate_parallel_corridors`: `20 m`, `1 m`, `60 m`, `25 m`, `35 m` | `1.5 * S`, `max(1.0, 0.1 * S)`, `4.3 * S`, `1.8 * S`, `2.5 * S` | Parallel Corridor push/taper distances are drawing clearances (#9). |
| `trimming.py` | `slice_edge_geom` `.simplify(1)` | `.simplify(max(0.5, 0.3 * px))` | Output polyline vertex simplification is a screen tolerance (#9). |
| `trimming.py` | `run_trim_collapses`: `min_keep=2 m`, remnant `5 m`; `_is_short_s_curve_bridge`: `config.spacing` | `0.15 * S`, `0.35 * S`; `config.spacing * px` | Tiny stub remnants and lateral shift compare against Route Slot width (#9). |
| `trimming.py` | `resolve_reversal_trims`, `resolve_mid_curve_pinches`, `resolve_branch_clearances`, `resolve_corner_overshoots`, `resolve_pinched_corners`, `balance_t_stub_radii`: `0.5/1/2/5/15/20/50/120 m` | `0.04/0.08/0.15/0.35/1.1/1.5/3.6/8.5 * S` (keeping `min_radius` floors) | Trim margins, pinch steps, and corner-widening caps are drawing geometry (#9). |
| `junctions.py` | `chord_len < 1 m`, fallback handle floor `5 m`, `endpoint_tol = 0.5 m`, fillet margins `0.5/1 m` | `0.08 * S`, `0.35 * S`, `max(0.5, 0.04 * S)`, `0.04/0.08 * S` | Arc/Bézier tolerances scale with drawn stroke size (#9). |
| `scene.py` | Pill/hub/along-route geometric tolerances: `1/2/5/10/20/30/40/120 m` (`search_radius`, `clip_back`, ray margin, slide gap, tip snap margins); along-route `scale_dist`/`conn_dist`/`curve_tip_dist` | `0.08/0.15/0.35/0.75/1.5/2.2/3.0/8.5 * S` (preserving existing `k * total_thickness` formulas); `scale_dist`/`conn_dist`/`curve_tip_dist` capped at `500 m` | Station Marker pill/approach geometry scales with Route Slot width (#9, #17), while `MAX_STATION_REACH_M = 500 m` keeps coarse bands from pulling/trimming distant termini across the region. |
| `audit.py` | `y_radius_min_large_m=25`, `cluster_radius_m=150`, `long_junction_m=150`, `unshifted_interline_dist_m=120`, `path_m > 0.5/5/20`, `chord_m < 2`, `handoff_match_tol_m=1.5`, `handoff_dedup_tol_m=5`, `min_step=0.2`, `max_r=500` | Scaled by two-sided `scale = px / pixel_size_for_zoom(43.45, 14.0)` with numerical floors `max(0.05, 0.2 * scale)` (`min_step`) and `max(0.5, 1.5 * scale)` (`handoff_match_tol_m`), and `unshifted_interline_dist_m` capped at `min(120 * scale, 500 m)` | Audit flags visual curve/hotspot anomalies proportionally at both finer and coarser screen scales (#9); capping `unshifted_interline_dist_m` matches `scene.py`'s `MAX_STATION_REACH_M` so coarse bands don't falsely flag distant handoffs. |

### B. Real-World Distances (Remain in Ground Metres)

| Module | Constant(s) | Rationale |
| --- | --- | --- |
| `topology.py` | `pruneShapeEndDefects` (`250 m`, `250 m`, `30 m`, `50 m`) | Raw GTFS exporter jump heuristic run before `G_fine`. |
| `topology.py` | `collapseTerminalStations` (`180 m`, `110 m`, `400 m`, `60 m`, `25 m`, `160 m`) | Physical bus-terminal building footprints (#8). |
| `topology.py` | `collapseClutterTerminalLoops` ground cap (`900 m`; its `60 px` limit scales) | Keeps coarse bands from absorbing whole city blocks. |
| `topology.py` | `collapseSingleEntranceTerminals` (`800 m`) | Larger bus-terminal loops with one entrance (e.g. Hwy 407 Bus Terminal), too tight for six or more routes. |
| `topology.py` | `collapseMultiPortalTerminals` (`180 m`, `80 m`, `250 m`, `900 m`, `400 m`, `60 m`, `100 m`, `55 m`, `200 m`) | Physical mall/interchange complex dimensions (#8). |
| `topology.py` | `collapseRoundabouts` (`15 m`, `15 m`) | Physical municipal roundabout radii (#8). |
| `graph.py` | `_linkInterlines` (`120 m`, `80 m`, `150 m`), `_linkHeadToTailEnds` (`80 m`), `align_along_route_station_terminals` (`250 m`, `100 m`) | Physical vehicle layover, bay transfer, and station hub walking distances. |
| `gtfs.py` & `stations.py` | `get_parent_stations` (`250 m`), `group_station_stops` (`250 m`), extra-station dedup (`150 m`), `connecting_routes_for` (`250 m`) | Physical platform grouping and passenger walking transfer radius (#9, #17). |
| `scene.py` | `gtfs_conn_dist = 250.0 m` (replacing `max(250.0, 6.5 * total_thickness)`) | Fixed transfer radius so coarse bands do not capture stops kilometres away (distinct from along-route `conn_dist`/`scale_dist`, which scale with `S` up to `MAX_STATION_REACH_M = 500 m`). |

---

## 6. Implementation Ticket Map

Vertical tracer-bullet tickets under Milestone 1 (`Mapping different zoom levels`), plus the prerequisite `TriTAG/network-topology` ticket and its cross-repo tracker in `TriTAG/jarrett`:

| # | Repo & Issue | Title | Label | Blocked By |
| --- | --- | --- | --- | --- |
| 1 | [TriTAG/network-topology#3](https://github.com/TriTAG/network-topology/issues/3) | Expose per-sample match provenance and package version | `ready-for-agent` | — |
| 1-ref | [TriTAG/jarrett#36](https://github.com/TriTAG/jarrett/issues/36) | Track network-topology per-sample match provenance and package version | `ready-for-agent` | [TriTAG/network-topology#3](https://github.com/TriTAG/network-topology/issues/3) |
| 2 | [TriTAG/jarrett#33](https://github.com/TriTAG/jarrett/issues/33) | Multi-zoom TOML schema, Route Groups, 512 px Reference Zoom, and single-band GeoJSON export | `ready-for-agent` | — |
| 3 | [TriTAG/jarrett#34](https://github.com/TriTAG/jarrett/issues/34) | Scale-invariant layout constants and scale-aware auditing across Zoom Bands | `ready-for-agent` | [#33](https://github.com/TriTAG/jarrett/issues/33) |
| 4 | [TriTAG/jarrett#35](https://github.com/TriTAG/jarrett/issues/35) | PMTiles v3 packaging, MapLibre overlay spec, and multi-band CLI output | `ready-for-agent` | [#33](https://github.com/TriTAG/jarrett/issues/33) |
| 5 | [TriTAG/jarrett#37](https://github.com/TriTAG/jarrett/issues/37) | MapLibre GL JS viewer migration and reusable static overlay composer | `ready-for-agent` | [#35](https://github.com/TriTAG/jarrett/issues/35) |
| 6 | [TriTAG/jarrett#38](https://github.com/TriTAG/jarrett/issues/38) | Hybrid multi-scale Road Topology, provenance lineage, and keyed topology cache | `ready-for-agent` | [#36](https://github.com/TriTAG/jarrett/issues/36), [#33](https://github.com/TriTAG/jarrett/issues/33) |
| 7 | [TriTAG/jarrett#40](https://github.com/TriTAG/jarrett/issues/40) | Cross-zoom Corridor route ordering consistency | `ready-for-agent` | [#38](https://github.com/TriTAG/jarrett/issues/38) |
| 8 | [TriTAG/jarrett#41](https://github.com/TriTAG/jarrett/issues/41) | Multi-scale Station Marker visibility, automatic Couplet Station Merge, and nested Station Thinning | `ready-for-agent` | [#34](https://github.com/TriTAG/jarrett/issues/34), [#38](https://github.com/TriTAG/jarrett/issues/38) |
| 9 | [TriTAG/jarrett#42](https://github.com/TriTAG/jarrett/issues/42) | Station name labels and collision avoidance in MapLibre | `ready-for-agent` | [#35](https://github.com/TriTAG/jarrett/issues/35), [#37](https://github.com/TriTAG/jarrett/issues/37), [#41](https://github.com/TriTAG/jarrett/issues/41) |
| 10 | [TriTAG/jarrett#39](https://github.com/TriTAG/jarrett/issues/39) | Route Shields along Corridors in MapLibre | `ready-for-agent` | [#34](https://github.com/TriTAG/jarrett/issues/34), [#35](https://github.com/TriTAG/jarrett/issues/35), [#37](https://github.com/TriTAG/jarrett/issues/37) |
| 11 | [TriTAG/jarrett#43](https://github.com/TriTAG/jarrett/issues/43) | End-to-end GRT & Metrolinx multi-zoom validation, tuning, and documentation | `ready-for-human` | [#40](https://github.com/TriTAG/jarrett/issues/40), [#41](https://github.com/TriTAG/jarrett/issues/41), [#42](https://github.com/TriTAG/jarrett/issues/42), [#39](https://github.com/TriTAG/jarrett/issues/39) |

```mermaid
flowchart LR
    T1["nt#3: match provenance"] --> T1R["#36: Track nt#3"]
    T1R --> T6["#38: Multi-scale topology & cache"]
    T2["#33: Schema, Route Groups, 512px"] --> T3["#34: Scaled constants & audit"]
    T2 --> T4["#35: PMTiles & overlay spec"]
    T2 --> T6
    T4 --> T5["#37: MapLibre viewer & composer"]
    T6 --> T7["#40: Cross-zoom ordering"]
    T3 --> T8["#41: Station Merge & Thinning"]
    T6 --> T8
    T4 --> T9["#42: Station labels"]
    T5 --> T9
    T8 --> T9
    T3 --> T10["#39: Route Shields"]
    T4 --> T10
    T5 --> T10
    T7 --> T11["#43: GRT/Metrolinx validation & docs"]
    T8 --> T11
    T9 --> T11
    T10 --> T11
```
