# Architecture & Flow of Operations

Jarrett turns raw GTFS transit schedules (and optional municipal road data) into a clean, schematic-style GeoJSON transit map where overlapping routes are drawn as parallel, non-overlapping lines with smooth rounded corners and station markers.

It is split into two Python packages:

- **[`network-topology`](https://github.com/TriTAG/network-topology)** — general-purpose geometry library that collapses overlapping polylines into a simplified bidirectional road graph (**Road Topology**) and map-matches the original polylines back onto graph edges.
- **`jarrett`** (package `jarret`) — transit-specific pipeline that loads GTFS feeds, normalizes the Road Topology, builds a half-edge **TransitGraph**, solves corridor route ordering and offsets, trims corners, synthesizes **Junction Curves** and **Station Markers**, and exports WGS84 GeoJSON.

See [GLOSSARY.md](../GLOSSARY.md) for definitions of the domain terms used throughout this document.

---

## End-to-End Pipeline

```mermaid
flowchart TD
    A["TOML Config + CLI Flags<br/>(config.py, jarrett.py)"] --> B["Load GTFS Feeds & Roads<br/>(gtfs.py, util.py)"]
    B --> C["Pre-match Shape Cleanup<br/>pruneShapeEndDefects (topology.py)"]
    C --> D{"Topology cache exists<br/>and not --full-run?"}
    D -- "No (full run)" --> E["Road Topology & Map-Matching<br/>network_topology: topo.py & match.py"]
    E --> F["Save (G, shapePaths) pickle"]
    D -- "Yes (cached)" --> G["Load (G, shapePaths) pickle"]
    F --> H["Road Topology Normalization<br/>normalize_topology (topology.py)"]
    G --> H
    H --> I["TransitGraph Construction<br/>half-edge graph, trips, blocks, interlines (graph.py)"]
    I --> J["Corridor Layout<br/>Route Style Rules, ILP ordering, offsets, separation (corridors.py)"]
    J --> K["Edge Trimming & Collapse<br/>setbacks, clearances, corner widening (trimming.py)"]
    K --> L["Map Scene Synthesis<br/>Route Strokes, Junction Curves, Station Markers (junctions.py, stations.py, scene.py)"]
    L --> M["WGS84 Projection & GeoJSON Export<br/>MapScene.to_geojson()"]
    M --> N["Interactive Viewer (viewer/server.py)<br/>& Automated Audit (audit.py)"]
```

---

## Stage-by-Stage Flow of Operations

### 1. Configuration & Input Loading (`config.py`, `gtfs.py`, `util.py`, `jarrett.py`)

1. `resolve_runtime_config()` loads the TOML config (explicit `--config`, auto-discovered `./jarrett.toml`, or defaults) and applies CLI flag overrides. Relative paths are resolved against the config file's directory.
2. `gtfs.load_feeds()` loads one or more local GTFS archives/directories or remote URLs (downloading remote zips into `cache.gtfs_dir` unless already cached and `--refresh` is not set). Multiple feeds are merged via `gtfs_kit.combine_feeds` (when IDs collide) or `gtfs_kit.concatenate_feeds`.
3. `util.utm_projector_for_schedule()` computes the WGS84 UTM zone from the schedule's stop bounding box. All geometric work in `network-topology` and `jarrett` happens in planar **metres** in this UTM projection.
4. `getScheduleAndShapes()` projects every GTFS shape from `shapes.txt` into a UTM `shapely.geometry.LineString`, removes any `inputs.exclude_shapes`, extracts shape endpoints as terminals, and (if `inputs.roads` is provided) filters roundabout geometries using `inputs.roundabouts`.

### 2. Pre-Matching Shape Cleanup (`topology.py`)

Before building the Road Topology, `pruneShapeEndDefects()` detects and trims defective straight-line shortcut jumps near the start or end of GTFS shapes (a common GTFS exporter artifact where the first or last inter-stop segment cuts straight across empty space instead of following streets). Terminal points are recomputed from the cleaned shapes.

### 3. Road Topology & Map-Matching (`network-topology`)

When `--full-run` is passed or `cache.topology_file` does not exist, `getTopologyAndRoutes()` calls into `network-topology` and pickles the resulting `(G, shapePaths)` tuple:

1. **Graph Extraction (`network_topology.getNetworkTopology` in `topo.py`):**
   - Buffers every input polyline (transit shapes + supplementary roundabout lines) by `thickness / 2` and unions them into a single footprint polygon.
   - Optionally fills narrow slivers between parallel corridors via morphological closing (`merge_gap`), e.g. merging a rail right-of-way beside a road.
   - Fills interior holes whose perimeter is smaller than `min_inner_perimeter` (collapsing medians and tiny islands) and simplifies the polygon boundary.
   - Runs constrained Delaunay triangulation (`triangle`) over the polygon, removes interior Steiner nodes by merging adjacent triangles into polygons, tidies T-intersections, and extracts the medial-axis skeleton graph.
   - Inserts terminal nodes (`splitAtTeriminals`) at shape endpoints and simplifies degree-2 chains whose deflection angle is below `turn_threshold`, producing a bidirectional `networkx.MultiDiGraph` where every edge carries a planar `geom` (`LineString`) and `length`.
2. **Map-Matching (`network_topology.getMatchedRoutes` in `match.py`):**
   - Indexes all edges of `G` in an R-tree.
   - Samples points along each GTFS shape roughly every `increment` metres (avoiding sharp corners where heading is ambiguous) and finds directionally aligned candidate edges within `scope` metres.
   - Runs a Hidden Markov Model (HMM) Viterbi search (with Gaussian emission cost and A* shortest-path transition cost backed by a `SequenceCache`) to find the most likely edge sequence `[(u, v, key), ...]` for each `shape_id`, then strips terminal stubs and short backtracking bounces.

If `cache.topology_file` already exists and `--full-run` is not set, this entire stage is skipped and `(G, shapePaths)` is loaded directly from disk.

### 4. Post-Matching Road Topology Normalization (`topology.py`)

`normalize_topology()` runs a sequence of transit-aware cleanup passes on `(G, shapePaths)` before building the `TransitGraph`:

1. `pruneSpuriousReversals` — removes short `u -> v -> u` backtracking bounces from matched paths while preserving genuine out-and-back segments.
2. `mergeColinearPassthroughs` — strips unused terminal edges and merges gentle degree-2 pass-through nodes where no route starts, ends, or branches.
3. `prunePathEndDefects` — trims cached matched paths to match any shape end-defects removed in Stage 2.
4. `collapseTerminalStations` & `collapseMultiPortalTerminals` — collapses tangled multi-route bus terminal loops around buildings into clean central hub nodes or T-junction stubs.
5. `collapseRoundabouts` — collapses road-network roundabouts (when `inputs.roads` is configured) into single intersection hub nodes so routes turn cleanly without circular loops.
6. `unpinchParallelCorridorBridges` — removes short spurious bridge edges that pinch two parallel divided-highway carriageways together.
7. `collapseParallelTransitBypasses` — merges short single-route parallel bypasses onto their adjacent multi-route street corridor and straightens Voronoi zigzags.
8. Final `mergeColinearPassthroughs` pass to clean up any newly created degree-2 pass-throughs.

### 5. TransitGraph & Interline Construction (`graph.py`)

`TransitGraph` converts the normalized Road Topology and GTFS schedule into an undirected **half-edge graph**:

- Each undirected road segment `(a, b, key)` becomes two half-edge nodes `(a, (a, b, key))` and `(b, (a, b, key))` joined by a **corridor edge** (`junction=False`) carrying the street `geom`.
- At every road intersection `u`, all incident half-edges are connected pairwise by **junction edges** (`junction=True`), and each half-edge stores a counter-clockwise cyclic `order` of its sibling arms around `u`.
- `_mapTripsToGraph()` walks every GTFS trip's matched shape path, recording `(trip_id, direction)` entries on corridor and junction edges.
- Four post-mapping linking passes connect continuous services across trip boundaries:
  1. `_linkBlocks()` — connects consecutive same-route trips sharing a GTFS `block_id` across their meeting junction.
  2. `_linkInterlines()` — detects cross-route `block_id` handoffs with nearby dangling termini and handles three geometries: `MEET` (same node), `OVERLAP` (trims opposite-direction one-way overlap to a single handoff node), and `GAP` (bridges a short gap along the topology).
  3. `_linkManualInterlines()` — links pairs configured in `[graph].manual_interlines` where dangling termini meet at the same node.
  4. `_linkHeadToTailEnds()` — closes same-route arriving/departing dangling loops at a node or across a short terminal gap.

### 6. Corridor Layout & Edge Trimming (`transitmap.py`, `corridors.py`, `trimming.py`)

`SimpleMap.__init__()` clones the `TransitGraph`, resolves visual styles, builds the `StationCatalog`, and runs layout + trimming:

1. **Style Resolution (`corridors.resolve_route_styles`):** Evaluates `[[style.route_rules]]` in order against each route's `route_short_name`, `route_id`, and `route_type` to determine its final stroke width (px) and color. Converts pixel widths into ground metres using the Web Mercator scale at `style.zoom` and the schedule's mean latitude.
2. **Along-Route Station Alignment (`SimpleMap._align_along_route_station_terminals`):** Before route ordering, aligns nearby connecting bus terminals and interlines to the crossing hub of any `[stations].along_route` station so corridor widths stay constant without stair-step jogs.
3. **Corridor Layout (`corridors.layout_corridors`):**
   - `sort_routes()` — splits multi-route corridors into connected components and solves an **Integer Linear Program (ILP)** via `PuLP` (CBC solver) to assign each corridor's transverse route `sequence` so total junction crossings and branch crossings are minimized.
   - `find_offsets()` — computes signed transverse offsets (in metres) for every route in each corridor's `sequence`, centered on the corridor centerline.
   - `separate_parallel_corridors()` — gently pushes smaller non-touching parallel corridors away from wider route bundles to prevent visual overlap.
4. **Edge Trimming & Collapse (`trimming.trim_and_collapse_edges`):**
   - `run_trim_collapses()` — computes the **Edge Trim** setback needed at each corridor endpoint so turning arcs of radius `style.min_radius` clear each other. When an edge's combined trims exceed its length, the edge is collapsed and its incident junctions are merged across it.
   - `resolve_reversal_trims()` — synchronizes trims when a junction's endpoints would otherwise double back.
   - `resolve_corner_overshoots()` — increases trims when post-trim simplification sharpens a corner.
   - `resolve_branch_clearances()` — trims branch endpoints whose offset segment is crossed or pinched by a sibling junction.
   - `resolve_pinched_corners()` & `balance_t_stub_radii()` — widens turning radii (`extra_radius`) on smaller-bundle corners when opposite turns pinch a middle route or at asymmetric dead-end T-stubs.
   - Slices every surviving corridor geometry by its final start/end trims via `slice_edge_geom()`.

### 7. Map Scene Synthesis & GeoJSON Export (`junctions.py`, `stations.py`, `scene.py`)

`SimpleMap.build_scene()` produces a planar `MapScene` containing `RouteStroke`, `JunctionCurve`, and `StationMarker` objects:

1. **Route Strokes (`transitmap.py`):** Offsets each trimmed corridor centerline by every route's signed transverse offset (`oriented_offset_curve`) and records endpoint coordinates and unit tangents.
2. **Junction Curves (`junctions.py`):**
   - `build_junction_curves()` constructs a concentric circular arc for each turning route pair (with radius `min_radius + extra_radius + lane_offset`), falling back to a C1 cubic Bézier curve for gentle angles (`< max_angle`) or tight S-curves. Interlines between two different routes are split at their arc-length midpoint so each half takes its route's color and width.
   - `resolve_branch_crossings()` detects colliding sibling branches at a shared endpoint and refits them using circular fillets peeled off the sibling curve or obstacle-avoiding Bézier curves, then adjusts Bezier handle lengths to preserve spacing from adjacent routes.
3. **Station Markers (`stations.py`, `scene.py`):**
   - `StationCatalog.from_schedule()` groups directional GTFS stops for `stations.routes` (by `parent_station` or normalized stop name within 250 m) and resolves `stations.extra` parent stations (`location_type == 1`), while indexing all stops by canonical name for connecting-route lookups.
   - `assemble_scene()` builds each `StationMarker` polygon in UTM:
     - **Standard pill:** spans perpendicular across all served and nearby connecting routes on the corridor.
     - **Circular hub** (`stations.circular`): circular polygon centered on the hub.
     - **Along-route pill** (`stations.along_route`): elongated pill running along the station's primary route spine across perpendicular connecting bus routes, extending short-stopping tips cleanly into the station.
   - Post-placement cleanup shifts nearby interline handoffs into station pills (`_shift_nearby_interlines_to_stations`) and clips short dead-end route overshoots past station pills (`_clip_station_dangling_overshoots`).
4. **GeoJSON Export (`MapScene.to_geojson`):** Inverse-projects every UTM geometry to WGS84 (`[lon, lat]`) and writes a standard GeoJSON `FeatureCollection`.

### 8. Inspection & Quality Auditing (`viewer/server.py`, `audit.py`)

- **Interactive Viewer (`viewer/server.py`):** Zero-dependency local HTTP server + Leaflet HTML5 Canvas viewer for inspecting routes, color modes, properties, and live-reloading GeoJSON output. See [viewer/README.md](../viewer/README.md).
- **Automated Audit (`jarrett-audit` / `audit.py`):** Scans a rendered GeoJSON file in UTM for geometric anomalies (`self_intersect`, `tortuous`, `sharp_bend`, `endpoint_reversal`, `zero_chord_loop`, `long_junction`, `nan_coords`) and clusters severe issues spatially by hotspot coordinates.

---

## Module Map

### `jarrett` (`jarret/`)

| Module | Responsibility |
| --- | --- |
| `jarret/jarrett.py` | CLI entrypoint (`jarrett`), runtime config resolution, topology caching, and top-level pipeline orchestration |
| `jarret/config.py` | Frozen dataclasses for the TOML schema, strict validation (`ConfigError`), and relative path resolution |
| `jarret/gtfs.py` | Remote GTFS downloading/caching, multi-feed loading via `gtfs-kit`, and stop/route/trip/shape query helpers |
| `jarret/topology.py` | Pre-matching shape defect pruning (`pruneShapeEndDefects`) and post-matching Road Topology normalization (`normalize_topology`) |
| `jarret/graph.py` | `TransitGraph` half-edge graph, cyclic arm ordering, trip mapping, block linking, and automatic/manual Interlines |
| `jarret/transitmap.py` | `SimpleMap` coordinator: connects `TransitGraph`, `StationCatalog`, corridor layout, trimming, junctions, and scene assembly |
| `jarret/corridors.py` | Route Style Rule evaluation (`resolve_route_styles`), ILP route ordering (`sort_routes`), transverse offsets (`find_offsets`), and parallel corridor separation |
| `jarret/trimming.py` | Corridor Edge Trim calculation, iterative short-edge collapse, reversal/overshoot/branch-clearance/pinched-corner passes, and geometry slicing |
| `jarret/junctions.py` | Circular-arc and cubic Bézier Junction Curve construction, interline midpoint splitting, and branch-crossing resolution |
| `jarret/stations.py` | `StationCatalog`: GTFS stop grouping, directional suffix stripping, extra parent-station resolution, and connecting-route lookup |
| `jarret/scene.py` | Planar `MapScene` (`RouteStroke`, `JunctionCurve`, `StationMarker`), station pill/hub synthesis, overshoot clipping, and WGS84 GeoJSON export |
| `jarret/util.py` | UTM projector helpers, canonical half-edge key helpers (`edgeKey`, `firstNode`, `otherNode`, `fullEdge`), tangents, and ray intersection |
| `jarret/audit.py` | Automated geometric anomaly detector (`jarrett-audit`) with spatial hotspot clustering |
| `viewer/server.py` | Local HTTP server and Leaflet Canvas viewer for inspecting generated GeoJSON maps |

### `network-topology` (`network_topology/`)

| Module | Responsibility |
| --- | --- |
| `network_topology/topo.py` | `getNetworkTopology()`: polyline buffering, narrow-gap closing, constrained Delaunay triangulation, polygonization, skeleton extraction, terminal insertion, and turn-angle simplification |
| `network_topology/match.py` | `getMatchedRoutes()`: R-tree spatial indexing, corner-avoiding shape sampling, HMM/Viterbi map-matching with A* shortest-path caching, and backtrack pruning |

---

## Output GeoJSON Feature Schema

`MapScene.to_geojson()` emits a GeoJSON `FeatureCollection` using [simplestyle-spec](https://github.com/mapbox/simplestyle-spec) properties alongside transit metadata:

| Feature Kind | Geometry | Properties |
| --- | --- | --- |
| **Route Stroke** | `LineString` | `route`, `stroke`, `stroke-width`, `stroke-opacity` |
| **Junction Curve** | `LineString` | `route`, `stroke`, `stroke-width`, `stroke-opacity`, `junction: true`, `angles` (`""` for circular arc, `"bezier"` for Bézier fallback), and optional `interline` (`"<routeA><-><routeB>"`) |
| **Station Marker** | `Polygon` | `station: true`, `name`, `stop_ids`, `station_routes`, `routes`, `stroke`, `stroke-width`, `stroke-opacity`, `fill`, `fill-opacity` |
