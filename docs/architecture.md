# Architecture & Flow of Operations

Jarrett turns raw GTFS transit schedules (and optional municipal road data) into multi-zoom, schematic-style transit maps where overlapping routes are drawn as parallel, non-overlapping lines with smooth rounded corners, **Interline** handoffs, **Station Markers**, **Route Shields**, and station name labels. Maps are packaged as static-hostable PMTiles v3 archives paired with basemap-agnostic MapLibre GL JS overlay specs (`.overlay.json`), while retaining single-band GeoJSON exports for inspection and automated auditing.

It is split into two Python packages plus a zero-build viewer/composer:

- **[`network-topology`](https://github.com/TriTAG/network-topology)** — general-purpose geometry library that collapses overlapping polylines into a simplified bidirectional **Road Topology** graph and map-matches the original polylines back onto graph edges with per-sample match provenance (`match_routes_detailed`).
- **`jarrett`** (package `jarret`) — transit-specific pipeline that loads GTFS feeds, resolves **Route Groups** and **Zoom Bands**, builds and caches multi-scale **Road Topologies**, cascades **Corridor** ordering and **Station Thinning** across bands, lays out each band's **Map Scene** (with **Route Shields** and station labels), packages PMTiles v3 archives, and emits `.overlay.json` specs and single-band GeoJSON exports.
- **`viewer/`** — stdlib HTTP `Range` server, MapLibre GL JS frontend, and zero-dependency `jarrett-overlay.js` composer for interactive inspection and standalone static embeds.

See [GLOSSARY.md](../GLOSSARY.md) for definitions of the domain terms used throughout this document.

---

## End-to-End Multi-Zoom Pipeline

```mermaid
flowchart TD
    A["TOML Config + CLI Flags<br/>(config.py, route_groups.py, jarrett.py)"] --> B["Load GTFS Feeds & Roads<br/>(gtfs.py, util.py)"]
    B --> C["Pre-match Shape Cleanup<br/>removeReplayedSections, pruneShapeEndDefects (topology.py)"]
    C --> D["Hybrid Multi-Scale Road Topology & Keyed Cache<br/>(multiscale.py, topology.py, network_topology)"]
    D --> E["Fine-to-Coarse Zoom Band Cascade<br/>OrderingPriors & outward Station Thinning"]
    E --> F["TransitGraph Construction<br/>pattern-deduplicated half-edge graph (graph.py)"]
    F --> G["Corridor Layout & Edge Trimming<br/>(corridors.py, trimming.py)"]
    G --> H["Map Scene Synthesis<br/>Route Strokes, Junction Curves, Station Markers (junctions.py, scene.py)"]
    H --> I["Route Shields & Station Labels<br/>(shields.py, labels.py)"]
    I --> J{"Configured Outputs"}
    J --> K["PMTiles v3 Archive<br/>TippecanoePackager (packager.py)"]
    J --> L["MapLibre Overlay Spec JSON<br/>(overlay.py)"]
    J --> M["Single-Band GeoJSON Export<br/>MapScene.to_geojson()"]
    K --> N["MapLibre Viewer & Static Hosts<br/>(viewer/server.py, jarrett-overlay.js)"]
    L --> N
    M --> O["Automated Audit<br/>(audit.py)"]
```

---

## Stage-by-Stage Flow of Operations

### 1. Configuration, Route Groups & Input Loading (`config.py`, `route_groups.py`, `gtfs.py`, `util.py`, `jarrett.py`)

1. `resolve_runtime_config()` loads the TOML config (explicit `--config`, auto-discovered `./jarrett.toml`, or defaults) and applies CLI flag overrides, inferring `.pmtiles` vs. `.geojson` output mode from `--output`'s extension. Relative paths resolve against the config file's directory.
2. `route_groups.ResolvedRouteGroups.partial_from_metadata()` validates `[route_groups.<name>]` definitions in topological order (single selector per group: `routes`, `route_types`, `agencies`, `service_levels`, `stopping_patterns`, `any_of`, `all_of`, or `none_of`, with built-in `all`) and computes pre-classification `(certain, possible)` route bounds so only routes that could enter a **Zoom Band** are included in `G_fine`. Combining a `service_levels` or `stopping_patterns` group with a static group via `all_of` (e.g., `all_of = ["regular", "express"]`) prevents excluded routes such as GRT shuttle `3011` from entering `G_fine`. After classification and **Stopping Pattern** detection run, `ResolvedRouteGroups.from_metadata(..., route_service_levels=..., route_stopping_patterns=...)` resolves every group and emits warnings for non-nested **Zoom Band** route sets.
3. When `classification.enabled` is `false`, `gtfs.load_feeds()` restricts each feed individually to `inputs.service_date` (allowing weekend dates and hiding no routes). When `classification.enabled` is `true`, `gtfs.load_feeds_for_week()` enforces a Monday–Friday `service_date` (failing on Saturday/Sunday with a message suggesting `classification.enabled = false`), loads the full Monday–Sunday week containing `service_date` (emitting a `UserWarning` and treating missing days as no service when a feed does not cover all 7 days), attaches pre-merge agency metadata columns (`_jarrett_agency_id`, `_jarrett_agency_name`, resolving blank `routes.agency_id` in single-agency feeds) to each feed's `routes` table, and merges multiple feeds via `gtfs_kit.combine_feeds` (when IDs collide) or `gtfs_kit.concatenate_feeds`. Before `PartialRouteGroups`, `build_fine_topology()`, **Interlines**, or **Station Markers** run, `gtfs.filter_schedule_for_week()` resolves manual `service_level` overrides from `[[classification_overrides]]` against static **Route Groups** and applies four visibility rules in exact order per `(agency_key, route_short_name | route_long_name | route_id)` match key (expanding `frequencies.txt` for daytime checks against `[windows.am_peak.start, windows.pm_peak.end)`): (1) daytime trips on `service_date` stay normally; (2) daytime trips on another weekday only are hidden unless restored by a manual `service_level` override; (3) weekday trips with none daytime are late-night-only (hidden unless `show_late_night` or manual `service_level`); (4) weekend-only trips are hidden unless `show_weekend_only` or manual `service_level`. Restored routes lacking trips on `service_date` load only their busiest day in the week (earliest tie-break) with `_jarrett_off_day = True`, are excluded from `"auto"` headway discovery, and default to `infrequent` unless manually overridden.
4. `util.utm_projector_for_schedule()` picks the WGS84 UTM zone from the stop bounding box; all geometric work runs in planar **metres**.
5. `getScheduleAndShapes()` projects every GTFS shape into a UTM `LineString`, drops `inputs.exclude_shapes`, and extracts roundabout geometries from `inputs.roads` using `inputs.roundabouts`.

### 2. Pre-Matching Shape Cleanup (`topology.py`)

`removeReplayedSections()` drops a street section that a GTFS shape traces twice in a row, along with the straight jump back to its start. `pruneShapeEndDefects()` then detects and trims defective straight-line exporter jumps near the start or end of GTFS shapes before building the base **Road Topology**.

### 3. Hybrid Multi-Scale Road Topology & Keyed Cache (`multiscale.py`, `topology.py`, `network-topology`)

`build_fine_topology()` builds one fine base graph `G_fine` at the finest owning **Zoom Band**'s **Reference Zoom** (ignoring bands that set `topology_from`) over the union of all bands' `possible` routes, then **Service Level** classification runs on `G_fine`, full **Route Groups** resolve, and `build_coarse_band_topologies()` derives each coarser owning band's **Road Topology** `G_b` hierarchically from `G_fine` edges (`build_multiscale_topologies()` wraps both phases for callers without classification):

1. **Base topology (`G_fine`)**: Calls `network_topology.getNetworkTopology()` (buffering, joining of divided-highway carriageways up to `carriageway_gap` apart, `merge_gap` closing, `min_inner_perimeter` hole filling, constrained Delaunay skeletonization, terminal insertion, `turn_threshold` simplification) and `network_topology.getMatchedRoutes()` (R-tree + HMM/Viterbi matching), followed by `normalize_topology(..., pixel_size=fine_px, track_lineage=False)`.
2. **Coarser band derivation (`G_b`)**: Runs `nt.getNetworkTopology()` over deduplicated `G_fine` edge geometries used by band `b`'s routes plus any bands referencing `b` via `topology_from` (and roundabouts) at band `b`'s resolved metre parameters, builds per-shape fine-matched polylines tracking each fine edge's arc-length span, and runs `nt.match_routes_detailed()` to obtain per-sample match provenance.
3. **Shared-topology bands (`topology_from`)**: A band setting `topology_from = "<owner>"` skips topology construction/derivation and reuses `<owner>`'s graph and provenance directly, filtering matched paths to its own `routes`. This lets a finer `street` band (`z15–18`, `reference_zoom = 15`) lay out narrower strokes on `urban`'s **Road Topology** without shifting `G_fine`'s **Reference Zoom** or invalidating existing `fine_*.pickle` caches.
4. **Signed provenance & `EdgeLineage`**: `_project_provenance()` maps fine edges monotonically onto matched coarse edges with `±1` relative orientation and `overlap_m`. Normalization runs with `track_lineage=True`, and `ProvenanceMap.compose(lineage)` updates every `fine_edge <-> coarse_edge` mapping through contracting and rerouting passes (`mergeColinearPassthroughs`, `_merge_stairstep_chains`, `collapseTerminalStations`, `collapseMultiPortalTerminals`, `collapseClutterTerminalLoops`, `trimThroughRouteSpurs`, `collapseRoundabouts`, `unpinchParallelCorridorBridges`, `collapseParallelTransitBypasses`).
5. **Visual-clutter vs. physical-infrastructure scaling**: Passing `pixel_size` to `normalize_topology()` scales visual-clutter passes (backtrack reversals, micro-stubs, stair-steps, pinch bridges, parallel bypasses) proportionally to pixel size (with caps), while keeping physical-infrastructure passes (terminal buildings, multi-portal complexes, roundabouts) in fixed ground metres. In coarse bands, `collapseClutterTerminalLoops` then collapses remaining terminal loops shared by two or more routes that are at most 60 px (and 900 m) around, so routes run straight into the station instead of forking around it. It also runs `trimThroughRouteSpurs`, which removes dead-end terminal driveways shorter than the backtrack-reversal limit when a route's trips end there but the route carries on along the street, so it runs straight past like the routes that do not end there.
6. **Content-addressed caching (`TopologyCache`)**: Stores artifacts under `cache.topology_dir`:
   - `fine_<hash>.pickle`: `(G_fine, paths_fine)` keyed by `TOPOLOGY_CACHE_VERSION`, `network_topology.__version__`, canonicalized UTM coordinates of cleaned and raw shapes for the full config's route union, roundabouts, finest-band resolved topology metres, and sorted union route IDs. Shared across full PMTiles builds and `--band` single-band exports.
   - `band_<name>_<hash>.pickle`: `(G_b, paths_b, provenance_b)` keyed by cache version, `network_topology.__version__`, `fine_<hash>`, band `b`'s resolved topology metres/degrees, band `pixel_size`, and sorted band route IDs.

### 4. Service Level Classification, Stopping Pattern Detection, Zoom Band Cascade & TransitGraph Construction (`classify.py`, `jarrett.py`, `graph.py`, `stations.py`)

When `classification.enabled` is `true`, `resolve_classification_overrides()` evaluates `[[classification_overrides]]` against the static `PartialRouteGroups`, then `classify_service_levels()` runs once on `fine_bt` (`G_fine`, `paths_fine`) between `build_fine_topology()` and `build_coarse_band_topologies()`: expanding `frequencies.txt`, monotonically projecting stops onto each shape's edges via DP, interpolating edge-midpoint passing times, ignoring stray direction groups, pairing anti-parallel single-direction **Corridors** within 1 km, treating a one-way dead end of up to 200 m on a two-way route (its terminus) as two-way, applying manual `service_level` and per-route `max_headway` overrides after `"auto"` discovery (so overrides do not shift the discovered threshold for other routes), evaluating headway/`all-day`/`peak-only`/`infrequent` thresholds, grouping stretches (`level_change_share`), applying 10%-length drift, absorbing short pieces (`min_stretch_m`), printing the summary report (marking manual routes `(manual)`), and resolving full **Route Groups** with `route_service_levels`. After `build_coarse_band_topologies()`, `carry_service_levels_to_band()` carries those classifications onto every **Zoom Band**'s **Road Topology** without mutating the cached `BandTopology`: coarser **Corridors** whose fine streets change level partway along are split at the projected change point (filtering boundary-spillover fine edges below 20% overlap share and 100 m overlap and iteratively pruning no-op splits where voted levels match on both sides, adding `level_split=True` nodes, updating `paths` and `ProvenanceMap` with apportioned overlaps), each piece picks the dominant overlapping level (tie-breaking to higher **Service Level**), and `TransitGraph`, `trimming.py`, and `corridors.py` compute normal bend trims and allow collapsing split pieces shorter than a junction's required trim (clearing `level_split` on reconnected non-split endpoints) while protecting surviving pieces from unnecessary remnant/S-curve/stub collapses and walking unsplit chains across degree-2 `level_split` nodes in parallel corridor and linked-block separation so route ordering and **Station Merge** stay intact.

Independently of `classification.enabled`, `resolve_stopping_pattern_overrides()` and `detect_stopping_patterns()` run on `fine_bt` using the loaded `schedule` (including restored off-day trips): grouping concrete trips by `(route_id, shape_id, stop_ids)`, monotonically projecting stops onto each shape's edges, measuring per-trip inter-stop gaps and stops passed between each trip's first and last stop on directed **Corridors** shared with other same-mode routes in `G_fine`, applying manual `stopping_pattern` overrides first, checking **Limited Stop Express** before **Inter-city** (defaulting the rest to `conventional`), printing the **Stopping Patterns** report (marking manual routes `(manual)` when detection is enabled or manual overrides exist), resolving full **Route Groups** with `route_service_levels` and `route_stopping_patterns`, and attaching `stopping_pattern` to every **Route Stroke** and **Junction Curve** (omitting it for non-manual routes when `stopping_patterns.detect = false`). Pre-merge `agency` is always attached from `route_metadata` when available.

Bands are processed in **fine-to-coarse** cascade order by default (`--band <name>` still runs ancestor bands so ordering and **Station Thinning** match the archive; an internal `coarse_to_fine` flag reverses only ordering over the same provenance):

1. **Station Catalog preparation (`prepare_band_station_catalog`)**:
   - Filters **Station Catalog** records and connecting-route lookups to routes actually drawn in the band (`filter_for_band`).
   - Runs automatic **Couplet** **Station Merge** (`merge_couplet_stations`) when `ProvenanceMap` folds opposite-direction edges of a shared route onto one coarse **Corridor** within one **Station Marker** length, guarding against distant shared junction stubs via `COUPLET_VERTEX_TOL_FACTOR` (`0.25 * marker_len_m` beyond each station's nearest mapped coarse edge).
   - Runs opt-in **Station Thinning** (`thin_stations`) outward from the finest band using `stations.min_spacing` (in px at **Reference Zoom**), measuring spacing along shared routes and ranking hubs (`circular` / `priority`), interchange weight (`stations.route_weights`, summed over every route drawn in any **Zoom Band**, so a bus terminal stays important in a rail-only band), termini, and GTFS `stop_sequence`.
2. **Half-edge `TransitGraph` (`graph.py`)**:
   - Filters trips to the band's `allowed_routes` (dropping inferred and manual **Interlines** when either partner is absent).
   - Deduplicates trips sharing `(route_id, shape_id)` to a single representative `trip_id` per edge while tracking exact per-edge trip counts (`_edge_trip_counts`) so `_linkInterlines()` preserves identical transition fractions (`c12 / n1`).
   - Uses `get_trip_start_times()` once per band, skips `_jarrett_off_day` trips in `_linkBlocks()` and `_linkInterlines()` (keeping `graph.manual_interlines` active), and runs Euclidean-prefiltered, cutoff-bounded `nx.single_source_dijkstra` caches in `_linkInterlines()` and `_linkHeadToTailEnds()`.

### 5. Corridor Layout & Edge Trimming (`transitmap.py`, `corridors.py`, `trimming.py`)

1. **512 px Reference Zoom scale**: `pixel_size_for_zoom(lat, reference_zoom)` uses MapLibre's 512 px equatorial constant `78271.516964` m/px (`40075016.686 / 512`), converting px-authored `thickness`, `spacing`, and `min_radius` into ground metres per band.
2. **Route Style Rules & Service Level styling (`resolve_route_styles`, `LayoutConfig.from_style`)**: Evaluates `[[style.route_rules]]` in order via `ResolvedRouteGroups` (last matching rule wins per property). When **Service Level** classification is active, populates per-**Corridor** stretch widths (`corridor_route_widths`), whole-route fallback widths (`route_widths`), and `standard_thickness` from the resolved `all-day` level (ignoring `style.thickness`), scaling by `width_multiplier` or replacing with `width`; each route receives a single colour along its whole length with precedence rule `color` > non-blank GTFS `route_color` > overall **Service Level** `color` > `style.fallback_color` (only when off or unclassified).
3. **Pre-ordering simplification & along-route station alignment (`_simplify_corridors_for_ordering`, `align_along_route_station_terminals`)**: Simplifies **Corridor** polylines using the pre-classification **Route Slot** across unsplit degree-2 `level_split` chains before `sort_routes()` so **Service Level** widths and split joints do not alter tangent directions fed into the ILP, keeping route order parity with classification off. Aligns nearby connecting bus termini and **Interlines** to the crossing hub of `[stations].along_route` stations (including merged names containing one).
4. **Corridor ordering with soft cross-zoom priors (`sort_routes`, `OrderingPriors`)**: Solves an ILP in-process with HiGHS (`scipy.optimize.milp`) per connected component minimizing junction/branch crossings plus soft consistency priors projected from already-solved finer (or coarser) edges weighted by longitudinal projected length (`w_consistency = 1.25`) and a lateral geographic-side tie-breaker for folded parallel streets / **Couplets** (`w_geo = 0.5`). Where two routes share both sides of a loop between two trunks, it prefers running them concentrically, one inside the other, over weaving them between the branches. Solved orders are recorded back onto `G_fine` via `SimpleMap.record_fine_orders()`.
5. **Offsets & parallel separation (`find_offsets`, `separate_linked_parallel_blocks`, `separate_parallel_corridors`)**: Computes signed transverse offsets (negative = right of directed **Corridor**), moves one-block parallel streets joined by a short cross street apart until their bundles fit side by side, and pushes non-touching parallel **Corridors** apart using **Route Slot**-scaled clearances.
6. **Edge Trimming & collapse (`trim_and_collapse_edges`)**: Computes **Edge Trim** setbacks, iteratively collapses short edges (including a branch stub that bends before it is clear of a sibling branch at a fork), and runs reversal, overshoot, branch-clearance, pinched-corner, and T-stub balancing passes using drawing distances scaled by **Route Slot** width (`S = (standard_line_thickness + spacing) * pixel_size`) and `pixel_size`. At straight degree-2 width-change joints (such as `level_split` boundaries), the thicker side runs up to the joint while the thinner side is set back by `max(STRAIGHT_WIDTH_STEP_SLOPE_SLOTS * S, STRAIGHT_WIDTH_STEP_SLOPE_RATIO * lat_shift)` during collapse passes; afterward, `expand_width_step_taper_trims()` expands the thinner-side setback up to `TAPER_LENGTH_PX * pixel_size` (`8.0` px) so neighbouring routes shift smoothly along the full taper length without collapsing surviving edges (shortening both setbacks symmetrically on short thin stretches).

### 6. Map Scene Synthesis, Route Shields & Station Labels (`junctions.py`, `scene.py`, `shields.py`, `labels.py`)

1. **Route Strokes & Junction Curves**: Offsets trimmed centerlines (`oriented_offset_curve`), constructs concentric circular arcs (or C1 cubic Béziers below `max_angle` / on tight S-curves), splits cross-route **Interlines** at their arc-length midpoint, and resolves branch crossings. After station adjustments, `apply_width_tapers()` splits the thinner side of every width change (straight **Corridor**, curve, split, or cross-route **Interline** midpoint) into `TAPER_PIECE_COUNT` (`7`) shrinking pieces marked `taper=True` spanning `TAPER_LENGTH_PX * pixel_size` (`8.0` px), continuing from **Junction Curves** onto **Route Strokes** when a curve is too short (including past thin-to-thin wye connectors, while stopping where two competing tapers meet the same stroke), shortening both tapers proportionally on short thin stretches, leaving the wider side full width right up to the change, and producing no taper for equal-width level changes. `apply_service_level_fades()` then linearly blends any non-taper **Route Stroke** or **Junction Curve** whose **Service Level** has `fade > 0` in sRGB toward `LIGHT_THEME_BG_COLOR` (`#f4f4f1`, stored in `stroke`) and `DARK_THEME_BG_COLOR` (`#0f172a`, stored in `stroke_dark`); unfaded lines and taper pieces omit `stroke_dark`.
2. **Station Markers (`scene.py`)**: Places pills, circular hubs, and along-route pills using fixed `GTFS_CONNECTING_STOP_RADIUS_M = 250.0` m for walking-transfer lookup and a **Route Slot**-scaled default `max_snap_dist` (`max(500.0, 6.5 * total_thickness)`) so coarse regional bands retain stations offset far from thick Corridors. Drops any station covering zero drawn routes (leaving zero trace on route geometry). Where a route's two directions split onto separate streets, a station serving both directions stays on the shared trunk before the split and does not bridge or slide onto either one-way branch; a stop sitting inside a trimmed junction anchors to its route's nearby **Junction Curve** instead of being promoted to a wider corridor farther away. If a connecting route's directions split at the same junction, the pill joins the two points where the lines part. When a connecting route passes just beyond a pill's cross-section, the pill turns to reach it, provided it stays a similar length and keeps its other routes. Bus stops named `<station> (<corner>)` count as that station's connections. A route that ends at a station stops at the middle of the pill if its round line cap would otherwise stick out of the far side. A through route that changes lanes in front of the pill, across routes that end there, runs straight in and changes lanes inside the pill instead.
3. **Route Shields (`shields.py`)**: Chains each allowed route's **Route Strokes** and same-route **Junction Curves** into maximal non-branching `LineString`s (via `chain_route_segments()`, breaking at **Interlines** and branches), clips out **Station Marker** footprints buffered by `station_clearance_px * pixel_size`, applies golden-ratio phase staggering capped on short segments, keeps each route's full unfaded colour (`config.route_hex_color()`), computes WCAG AA contrast text colors (`#000000` vs. `#ffffff`), and sets `sort_key` by descending stroke width.
4. **Stop Dots (`stop_dots.py`)**: When enabled for a **Zoom Band** (`bands[].stop_dots`, defaulting `true` only on the most zoomed-in band `bands[-1]`), places a **Stop Dot** on each drawn **Limited Stop Express** route's geometry for every stop not counted as part of a drawn **Station Marker** in that band (matching both `stop_ids` and `StationCatalog.connecting_stop_ids_for()` within `250.0 m`, so stops beyond the marker polygon stay excluded while stops of stations dropped by **Station Thinning** reappear). Opposite-direction stops on the same route with the same `normalize_station_name()` within `250.0 m` merge first; remaining unmatched single-direction stops with different names pair 1-to-1 by mutual nearest neighbor within `150.0 m` on the same drawn line when their GTFS `direction_id`s differ (formatting shared-street intersections as `"Shared / A - B"` and collapsing reversed `A / B` ↔ `B / A` names or parenthetical qualifiers). Across routes, shared stops or reversed-name intersections collapse to a single `Point` dot at their drawn intersection/handoff point within `100.0 m`, adjacent parallel express stops with zero intervening routes collapse to a transverse `LineString` mini-pill spanning the extreme strokes, and non-adjacent parallel stops with intervening routes stay separate, even where their lines cross further on. A crossing dot lists only the routes whose lines pass through it. Each dot carries its primary (highest-drawn) line's `route`, `line_width`, `stroke`, and (where faded) `stroke_dark`, plus `routes_pipe`/`routes_json` for all served routes. `Point` dots render as solid MapLibre circles with outer diameter `line_width + 4.0 px` and a `1.4 px` ring (`circle-radius = (line_width + 4.0 - 1.4) / 2`); mini-pill `LineString`s render as two-pass round-capped lines with outer width `line_width + 4.0 px` and inner fill width `line_width + 1.2 px`, both scaling with zoom exactly as lines do.
5. **Station Labels (`labels.py`)**: Emits 1-to-1 `Point` labels matching visible **Station Markers** filtered by `bands.labels` (`"all" | "priority" | "none"`). Applies `name_overrides`, `strip_patterns`, and **Station Merge** suffix deduplication + line wrapping (`" /\n"`). Each label gets a `label_side` of its marker (`n`, `s`, `e`, `w`, `ne`, `nw`, `se`, `sw`), and its point is placed on the marker's outline on that side, so the point stays on the edge at every zoom as the marker grows. The side is chosen at **Reference Zoom**: preferred sides come from the corridor direction (off the ends of the pill), and a side is penalised for covering another marker or label, sitting close enough to another marker to be read as naming it, or covering **Route Strokes**. A station keeps the side an earlier band chose unless that side is clearly worse.

### 7. Packaging, Overlay Spec & GeoJSON Export (`packager.py`, `overlay.py`, `scene.py`)

1. **PMTiles v3 packaging (`TilePackager` seam)**: `TippecanoePackager` (production adapter; `FakePackager` in tests) splits each band into three `tippecanoe` buffer groups (`32`: `routes`+`stations`+`stop_dots`, `64`: `shields`, `127`: `labels`, capped by `tippecanoe` v2.x) across disjoint integer tile zoom ranges (`[min_zoom, max_zoom - 1]` for non-top bands, `[min_zoom, min(max_zoom, max_tile_zoom)]` for the top band), runs `tippecanoe` with `--no-line-simplification --no-tiny-polygon-reduction --no-tile-size-limit --no-feature-limit --drop-rate=1`, merges via `tile-join --no-tile-size-limit --force`, and injects a `"jarrett"` key into the PMTiles v3 gzipped JSON metadata block via pure stdlib (`inject_pmtiles_metadata`). For active **Service Levels** with `dash` configured (`dashed_service_level_names()`), contiguous non-taper **Route Strokes** and same-route **Junction Curves** sharing `(route, service_level, stroke, stroke_dark, stroke-width, stroke-opacity, ...)` are joined via `chain_route_segments()` into maximal non-branching `LineString`s (breaking at branches and cross-route **Interlines**) so dashes run evenly through junctions while taper pieces stay solid and carry `taper: true`; small jumps in the dash pattern at tile edges are accepted.
2. **Overlay spec JSON (`.overlay.json`, `overlay.py`)**: Emits a basemap-agnostic MapLibre style fragment referencing the shared kind-split MVT `source-layer`s with one style layer per `(kind, band)` (and station labels split into a non-hub and a hub layer, emitting the hub layer last so hubs always win MapLibre collision checks; within each layer `symbol-sort-key` ranks stations by importance). When classification is enabled, each **Zoom Band** filters active non-taper dashed **Service Levels** (`dashed_service_levels()`, excluding `["!=", ["get", "taper"], true]`) out of the round-capped solid `jarrett-routes-<band>` layer (which retains `["==", ["get", "taper"], true]` pieces) and emits a flat-ended (`line-cap: "butt"`) `jarrett-routes-<band>-<level>` layer *before* the solid route layer (so solid lines and tapers draw unbroken over dashed crossings) with `line-dasharray` in line widths and `jarrett:kind: "routes"`:
   - Half-open `[minzoom, maxzoom)` bounds (omitting `maxzoom` on the top band for overzoom).
   - `line-width` curve doubling with each zoom level across `[min_zoom, max_zoom]` in every **Zoom Band** except the most zoomed-in one (keeping real-world size above and below `reference_zoom`), and, in the most zoomed-in band, doubling up to zoom 17 (or its `max_zoom` if lower, but never short of `reference_zoom`) then holding above it. **Station Marker** outlines share the same rule.
   - `text-variable-anchor-offset` expressions that pick the anchors from `label_side` with a fixed 3 px gap. They do not depend on zoom: MapLibre re-evaluates this layout property only at whole zoom levels, so the part of the spacing that grows with the marker is carried by the label's point instead.
   - `interleave` hints (`before_layer`, `hide_basemap_transit`, `hide_basemap_road_shields`, `street_names_below_overlay`) and `light`/`dark` `theme_overrides` (using `["get", "stroke"]` in light mode and `["coalesce", ["get", "stroke_dark"], ["get", "stroke"]]` in dark mode for `routes`).
3. **Single-band GeoJSON (`MapScene.to_geojson`)**: Projects all four feature kinds to WGS84 (keeping separate **Route Strokes** and **Junction Curves** even for dashed levels, emitting `stroke_dark` only on faded features, and retaining list properties on `StationMarker` polygons for compatibility) and attaches a top-level `"jarrett"` metadata block (`version`, `band`, `reference_zoom`, `pixel_size`).

### 8. Inspection, Static Embedding & Auditing (`viewer/`, `audit.py`)

- **Local Viewer (`viewer/server.py`, `viewer/static/`)**: Zero-dependency Python HTTP server with byte-range (`206 Partial Content`), `HEAD`, `ETag`/`Last-Modified`, and `If-None-Match`/`If-Range` support on `/api/pmtiles`, plus `/api/overlay`, `/api/geojson`, `/api/meta`, `/api/issues`, and optional `/api/tiles/carto/...` proxy. The frontend uses MapLibre GL JS + `pmtiles` + `jarrett-overlay.js`.
- **Static Composer (`viewer/static/jarrett-overlay.js`)**: Zero-dependency UMD script registering `pmtiles://`, procedurally generating the 9-slice SDF rounded-pill shield sprite (`64×32`) on `<canvas>`, splicing `under_labels` (`routes` → `stations`) beneath basemap labels and `over_labels` (`shields` → `labels`) on top, moving street-name labels below transit, hiding redundant basemap transit POIs and road shields (while preserving railway lines), and applying light/dark theme overrides.
- **Automated Audit (`jarret/audit.py`)**: Scans GeoJSON in UTM, skipping `kind == "shield"` and `Point` labels in line checks while validating their metadata, reporting `taper_pieces` and flagging any `taper=True` feature carrying `stroke_dark` (`faded_taper`) without skipping geometric defect checks on tapers, and scaling thresholds proportionally by `pixel_size / REFERENCE_PIXEL_SIZE_M` (GRT `z_ML = 14`, capped at `500 m` for `unshifted_station_interline`). Flags routes that overlap at a **Station Marker**'s edge or merge just outside it (`crammed_station_approach`); `jarrett --audit-stations` runs that check on every **Zoom Band**.

---

## Module Map

### `jarrett` (`jarret/`)

| Module | Responsibility |
| --- | --- |
| `jarret/jarrett.py` | CLI entrypoint (`jarrett`), runtime config resolution, multi-band cascade orchestration, PMTiles/overlay/GeoJSON output |
| `jarret/config.py` | Frozen dataclasses for the multi-zoom TOML schema, `Dimension`, band resolution, strict validation (`ConfigError`), migration errors |
| `jarret/route_groups.py` | Named **Route Group** validation, topological single-selector (`routes`, `route_types`, `agencies`, `any_of`, `all_of`, `none_of`) evaluation, and band nesting warnings |
| `jarret/classify.py` | Schedule-based **Service Level** classifier (`classify_service_levels()`), **Stopping Pattern** detector (`detect_stopping_patterns()`), `frequencies.txt` expansion, monotonic DP stop projection, couplet pairing, stretch/drift/absorption passes, `"auto"` discovery, cross-band carryover with **Corridor** splitting (`carry_service_levels_to_band()`), and report formatters |
| `jarret/gtfs.py` | Remote GTFS download/cache, `gtfs-kit` multi-feed loading (single-date and Mon–Sun week with route visibility filtering and off-day trip tagging), pre-merge agency resolution, metadata, stop ordering, and parent-station helpers |
| `jarret/multiscale.py` | Hybrid `G_fine -> G_b` builder, bidirectional signed `ProvenanceMap`, and content-addressed `TopologyCache` |
| `jarret/topology.py` | `removeReplayedSections()`, `pruneShapeEndDefects()`, `normalize_topology()`, `EdgeLineage` tracking, and px-scaled vs. metre-fixed cleanup passes |
| `jarret/graph.py` | Pattern-deduplicated half-edge `TransitGraph`, band `allowed_routes` filtering, block linking, bounded-Dijkstra **Interline** linking |
| `jarret/transitmap.py` | `SimpleMap` coordinator and `prepare_band_station_catalog()` (band filter → **Station Merge** → **Station Thinning**) |
| `jarret/corridors.py` | 512 px `pixel_size_for_zoom`, **Route Style Rule** resolution, ILP ordering with `OrderingPriors`, offsets, parallel separation |
| `jarret/trimming.py` | **Edge Trim** setbacks, short-edge collapse, reversal/overshoot/branch-clearance/pinched-corner passes, geometry slicing |
| `jarret/junctions.py` | Circular-arc and cubic Bézier **Junction Curve** construction, **Interline** midpoint splitting, branch-crossing resolution |
| `jarret/stations.py` | **Station Catalog**, band filtering, **Couplet** **Station Merge** (with vertex stub guard), nested-outward **Station Thinning** |
| `jarret/scene.py` | Planar `MapScene`, **Station Marker** synthesis, scaled default `max_snap_dist`, fixed 250 m GTFS transfer radius, GeoJSON export |
| `jarret/labels.py` | 1-to-1 `StationLabel` formatting, suffix deduplication, merge wrapping, and label placement beside each **Station Marker** |
| `jarret/stop_dots.py` | **Stop Dot** synthesis for **Limited Stop Express** routes, drawn-station exclusion, and same-route directional stop merging |
| `jarret/shields.py` | Maximal non-branching `RouteShield` chains, station-footprint clipping, phase stagger, WCAG AA contrast |
| `jarret/packager.py` | `TilePackager` protocol, `TippecanoePackager` & `FakePackager`, buffer-split GeoJSONSeq serialization, PMTiles v3 metadata injection |
| `jarret/overlay.py` | Basemap-agnostic `.overlay.json` generator with per-band layers, `line-width` curve, and label offsets |
| `jarret/util.py` | UTM projectors, canonical half-edge helpers, tangents, and ray intersection |
| `jarret/audit.py` | Scale-aware anomaly detector (`jarrett-audit`) with hotspot clustering and shield/label metadata checks |

### `viewer/`

| File | Responsibility |
| --- | --- |
| `viewer/server.py` | Zero-dependency HTTP server with `Range`/`HEAD`/`ETag` for `.pmtiles`, `/api/overlay`, `/api/geojson`, `/api/issues`, CARTO proxy |
| `viewer/static/jarrett-overlay.js` | Zero-dependency UMD composer: `pmtiles://` protocol, procedural SDF shield sprite, interleaving, themes |
| `viewer/static/app.js` | MapLibre GL JS viewer application: Zoom Band HUD, filters, inspector, drag-and-drop, issue flagging |
| `viewer/static/index.html` | Zero-build page loading pinned MapLibre GL JS `5.24.2` and `pmtiles` `4.3.0` (with SRI hashes) |
| `viewer/static/styles.css` | Sidebar, HUD, drawer, and inspector styles |
| `viewer/test_overlay.js` | Node unit tests for `jarrett-overlay.js` |
| `viewer/test_server.py` | Unit tests for `viewer/server.py` endpoints, HTTP `Range`, and issue CRUD |

### `network-topology` (`network_topology/`)

| Module | Responsibility |
| --- | --- |
| `network_topology/__init__.py` | Exports `getNetworkTopology`, `getMatchedRoutes`, `match_routes_detailed`, `MatchedRoute`, `SampleMatch`, `__version__` |
| `network_topology/topo.py` | `getNetworkTopology()`: buffering, gap closing, Delaunay skeletonization, terminal insertion, turn-angle simplification |
| `network_topology/match.py` | `match_routes_detailed()` / `getMatchedRoutes()`: R-tree indexing, corner-avoiding sampling, HMM/Viterbi matching with per-sample provenance |

---

## Output Schemas

### MVT 2.1 `source-layer`s inside `.pmtiles`

All properties are MVT-safe scalars (arrays are encoded as pipe-delimited strings for WebGL filtering plus compact JSON strings for inspection):

| `source-layer` | Geometry | Buffer | Key Properties |
| --- | --- | --- | --- |
| `routes` | `LineString` | `32` | `kind` (`"stroke" \| "junction"`), `band`, `route`, `stroke`, `stroke-width`, `stroke-opacity`, `junction` (bool), `angles`, optional `interline`, `service_level`, `route_service_level`, `stopping_pattern`, `agency`, `taper` (bool, omitted when `false`) |
| `stations` | `Polygon` | `32` | `kind` (`"station"`), `band`, `name`, `routes_pipe` (`"\|7\|301\|"`), `routes_json`, `station_routes_json`, `stop_ids_json`, `stroke`, `stroke-width`, `stroke-opacity`, `fill`, `fill-opacity` |
| `stop_dots` | `Point` / `LineString` | `32` | `kind` (`"stop_dot"`), `band`, `route`, `routes_pipe`, `routes_json`, `stop_name`, `line_width`, `stroke`, optional `stroke_dark`, `service_level`, `stopping_pattern`, `agency` |
| `shields` | `LineString` | `64` | `kind` (`"shield"`), `band`, `route`, `label`, `color`, `text_color`, `stroke-width`, `sort_key` |
| `labels` | `Point` | `127` | `kind` (`"station"`), `band`, `name`, `raw_name`, `is_hub` (bool), `label_side` (`"n" \| "s" \| "e" \| "w" \| "ne" \| "nw" \| "se" \| "sw"`), `sort_key`, `routes_pipe`, `routes_json` |

### PMTiles v3 `"jarrett"` Metadata

Injected alongside `tippecanoe`'s `vector_layers` block:

```json
{
  "jarrett": {
    "version": 1,
    "bands": [
      {
        "name": "urban",
        "min_zoom": 13,
        "max_zoom": 17,
        "reference_zoom": 14.0,
        "tile_min_zoom": 13,
        "tile_max_zoom": 15,
        "overzoom": true
      }
    ],
    "routes": [
      { "route_id": "301", "route_short_name": "301", "color": "#006bb7" }
    ]
  }
}
```

### Overlay Spec JSON (`.overlay.json`)

Top-level keys: `version`, `pmtiles` (relative path to `.pmtiles`), `bounds` (`[west, south, east, north]`), `default_basemap`, `glyphs_fallback`, `interleave` (`before_layer`, `hide_basemap_transit`, `hide_basemap_road_shields`, `street_names_below_overlay`), `bands`, `routes`, `layers` (`under_labels`, `over_labels`), and `theme_overrides` (`light`, `dark`).

### Single-Band GeoJSON (`MapScene.to_geojson()`)

Mirrors all four feature kinds (`stroke` / `junction` `LineString`s, `station` `Polygon`s retaining list properties `stop_ids`, `station_routes`, `routes`, `shield` `LineString`s, and `station` `Point` labels with both list and scalar route properties) plus a top-level `"jarrett"` metadata block:

```json
{
  "type": "FeatureCollection",
  "jarrett": {
    "version": 1,
    "band": "urban",
    "reference_zoom": 14.0,
    "pixel_size": 3.46715726622074
  },
  "features": [...]
}
```
