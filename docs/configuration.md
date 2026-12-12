# Jarrett Configuration Reference

Jarrett is configured with a declarative TOML file (by default `jarrett.toml` in the working directory, or any file passed via `--config`).

- **Strict validation:** Unknown section names or keys raise a `ConfigError` at startup.
- **Relative paths:** Any relative file or directory path in `[inputs]`, `[output]`, or `[cache]` is resolved relative to the **directory containing the TOML file**, not the current working directory. `http://` and `https://` URLs are left unchanged.
- **Defaults:** Every section and key except `inputs.feeds` has a default value. At least one GTFS feed must be provided via `[inputs].feeds` or `--feeds`.

See [jarrett.toml](../jarrett.toml) (Region of Waterloo / Grand River Transit, urban scale) and [examples/metrolinx.toml](../examples/metrolinx.toml) (GO Transit & UP Express, regional scale) for complete working examples.

---

## Sections Overview

| Section | Purpose |
| --- | --- |
| [`[inputs]`](#inputs) | GTFS feed sources, shape exclusions, optional roads GeoJSON, and download timeout |
| [`[inputs.roundabouts]`](#inputsroundabouts) | Property matchers for selecting roundabout features from the roads GeoJSON |
| [`[output]`](#output) | Output GeoJSON path |
| [`[cache]`](#cache) | Local cache paths for the pickled Road Topology and downloaded GTFS archives |
| [`[topology]`](#topology) | Geometry simplification and map-matching parameters passed to `network-topology` |
| [`[graph]`](#graph) | Manual Interline pairs between routes |
| [`[stations]`](#stations) | Station Catalog selection, shape overrides, and stop-name normalization |
| [`[style]`](#style) | Stroke widths, spacing, curve geometry, target zoom level, and fallback color |
| [`[style.station_marker]`](#stylestation_marker) | Visual styling for Station Marker polygons |
| [`[[style.route_rules]]`](#styleroute_rules) | Cascading Route Style Rules for overriding route widths and colors |

---

## `[inputs]`

Configures the GTFS schedules and optional road-network data used to build the map.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `feeds` | `list[str]` | `[]` | One or more GTFS zip paths, unpacked GTFS directories, or `http://` / `https://` URLs. Multiple feeds are automatically merged (combined with ID disambiguation if IDs collide across feeds, or concatenated otherwise). **Required** unless overridden with `--feeds`. |
| `exclude_shapes` | `list[str]` | `[]` | GTFS `shape_id` strings to omit before topology construction and map-matching (useful for dropping broken or out-of-scope shapes). |
| `roads` | `str` (optional) | omitted (`None`) | Path to a GeoJSON file of road centerlines used to extract roundabout geometries (see `[inputs.roundabouts]`). If the file does not exist or is omitted, roundabout extraction is skipped. |
| `download_timeout` | `int` | `60` | HTTP timeout in seconds when downloading remote GTFS feeds. Must be positive. |

### `[inputs.roundabouts]`

Property-matching rules applied to each feature's `properties` object in `inputs.roads` to select roundabout geometries. Extracted roundabouts are fed into topology construction as supplementary lines and later collapsed into clean intersection hubs.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `include` | `list[table]` | `[]` | Non-empty key/value tables. A feature matches if it satisfies **at least one** table (all keys in that table must equal the feature's property values). If `include` is empty, all non-excluded features match. |
| `exclude` | `list[table]` | `[]` | Non-empty key/value tables. A feature is rejected if it satisfies **any** table, even if it also matches `include`. |

```toml
[inputs]
feeds = [
    "https://example.org/gtfs/bus.zip",
    "data/rail_gtfs.zip",
]
exclude_shapes = ["bad_shape_01"]
roads = "Roads.geojson.json"
download_timeout = 90

[inputs.roundabouts]
include = [
    { Roundabout = "Yes" },
    { CartoClass = "Roundabout" },
]
exclude = [
    { LifeStatus = "Retired" },
]
```

---

## `[output]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `geojson` | `str` | `"test.geojson"` | Output path for the rendered GeoJSON `FeatureCollection`. |

```toml
[output]
geojson = "map.geojson"
```

---

## `[cache]`

Topology generation and map-matching (`network-topology`) are the most compute-intensive steps in the pipeline. Jarrett caches both downloaded GTFS archives and the computed Road Topology + matched paths so layout, station, and styling iterations run in seconds.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `topology_file` | `str` | `"jarret.pickle"` | Path to the pickle file storing `(G, shapePaths)` produced by `network-topology`. Loaded automatically if present unless `--full-run` is passed. |
| `gtfs_dir` | `str` | `".gtfs_cache"` | Directory where downloaded remote GTFS zip archives are cached (keyed by URL hash). Re-downloaded only when missing or when `--refresh` is passed. |

```toml
[cache]
topology_file = "network.pickle"
gtfs_dir = ".gtfs_cache"
```

> **Note:** Changes to `[topology]`, `inputs.feeds`, `inputs.exclude_shapes`, or `inputs.roads` require re-running with `--full-run` (or deleting `cache.topology_file`) so the cached Road Topology is rebuilt.

---

## `[topology]`

Parameters controlling Road Topology construction (`network_topology.getNetworkTopology`) and HMM/Viterbi shape map-matching (`network_topology.getMatchedRoutes`). All distance parameters are in **metres** (in the schedule's projected UTM zone); `turn_threshold` is in **degrees**.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `thickness` | `float` | `8.0` | Buffer width (m) applied to input shapes when forming the unioned corridor polygon. Controls how close parallel shapes (e.g., opposite sides of a street) must be to fuse into a single centerline. |
| `min_inner_perimeter` | `float` | `150.0` | Minimum perimeter (m) of an interior hole in the buffered union to preserve. Smaller holes (traffic islands, tight loops, divided-road medians) are filled in so they collapse cleanly. |
| `turn_threshold` | `float` | `10.0` | Minimum deflection angle (degrees) at a degree-2 skeleton node to preserve it as a graph vertex during graph simplification. Smaller values keep more vertices along curves; larger values merge gentler bends into single edges. |
| `scope` | `float` | `35.0` | Search radius (m) around sampled shape points when finding candidate Road Topology edges during map-matching. |
| `merge_gap` | `float` | `20.0` | Maximum gap width (m) for morphological closing of narrow slivers between parallel corridors (e.g., a rail line running beside a road). Set to `0.0` to disable. |
| `increment` | `float` | `50.0` | Nominal sampling interval (m) along each GTFS shape during map-matching. Smaller values sample more densely (slower, better on dense urban grids); larger values speed up regional networks. |

### Scaling for Urban vs. Regional Networks

| Network Scale | `thickness` | `min_inner_perimeter` | `turn_threshold` | `scope` | `merge_gap` | `increment` |
| --- | --- | --- | --- | --- | --- | --- |
| Urban bus/LRT (`jarrett.toml`) | `8.0` | `150.0` | `10.0` | `35.0` | `20.0` | `50.0` |
| Regional rail/highway (`examples/metrolinx.toml`) | `50.0` | `1200.0` | `15.0` | `200.0` | `120.0` | `250.0` |

---

## `[graph]`

Controls `TransitGraph` construction after Road Topology normalization.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `manual_interlines` | `list[[str, str]]` | `[]` | List of 2-element `[route_a, route_b]` pairs (each matching GTFS `route_short_name` or `route_id`) to connect with an **Interline** Junction Curve wherever both routes have dangling termini meeting at the same topology node. Useful when two services hand off visually (e.g., light rail to BRT extension) without sharing a GTFS `block_id`. |

```toml
[graph]
manual_interlines = [["301", "302"]]
```

---

## `[stations]`

Controls which transit stations are discovered in the GTFS feed (the **Station Catalog**) and how their **Station Marker** polygons are shaped and placed.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `routes` | `list[str]` | `[]` | Route identifiers (`route_short_name` or `route_id`) whose stops automatically become stations. Nearby stops sharing a `parent_station` or normalized stop name (within 250 m) are grouped into a single station. |
| `extra` | `list[str]` | `[]` | Additional GTFS parent stations (`location_type == 1`) to include by `stop_name` or `stop_id` (case-insensitive), even if not served by `stations.routes`. Useful for major bus terminals and transfer hubs. |
| `circular` | `list[str]` | `[]` | Station names (case-insensitive) rendered as a **circular hub** polygon instead of an elongated pill. |
| `along_route` | `list[str]` | `[]` | Station names (case-insensitive) whose pill is oriented **along** the station's primary route spine across perpendicular connecting bus routes, rather than perpendicular to the corridor. |
| `directional_suffix_pattern` | `str` | `'\s*[-–]\s*(?:northbound\|southbound\|eastbound\|westbound\|inbound\|outbound)\s*$'` | Case-insensitive regex stripped from GTFS `stop_name` values when grouping directional platforms into a single station. Must be a valid Python regular expression. |
| `connecting_bus_suffix_pattern` | `str` | `'\s*(?:\(\s*bus\s*\)\|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?\|Bus\s+Terminal\|Terminal(?:\s+\d+)?\|Bus\|GO(?:/UP)?))\s*$'` | Case-insensitive regex stripped from GTFS `stop_name` values when matching nearby connecting bus/terminal/express stops to a station. Must be a valid Python regular expression. |

```toml
[stations]
routes = ["301", "302"]
extra = ["Central Terminal", "University Hub"]
circular = ["Central Station"]
along_route = ["University Of Waterloo Station"]
```

---

## `[style]`

Controls visual proportions, curve radii, target map zoom level, and default route color.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `thickness` | `float` | `3.0` | Base stroke width in **pixels** for a standard route at `style.zoom`. |
| `spacing` | `float` | `1.0` | Gap in **pixels** between adjacent parallel Route Strokes on a Corridor. Combined with `thickness` and the Web Mercator pixel size at `style.zoom` to compute ground-unit (metre) corridor offsets. |
| `min_radius` | `float` | `10.0` | Minimum circular-arc turning radius in **metres** at junctions. Increase for regional maps at lower zoom levels (e.g., `120.0` at `zoom = 13`) so rounded corners remain visible. |
| `max_angle` | `float` | `20.0` | Angle threshold in **degrees** below which a junction is treated as nearly straight (using a straight/S-curve setback and cubic Bézier transition instead of a circular arc). |
| `zoom` | `int` | `15` | Target Web Mercator zoom level used to convert pixel widths (`thickness`, `spacing`) into ground metres at the schedule's mean latitude: `pixel_size = 156543.03392 * cos(lat) / 2^zoom`. |
| `fallback_color` | `str` | `"666666"` | 6-digit hex color (with or without leading `#`) used when a GTFS route has no `route_color` and no Route Style Rule sets a `color`. |

### `[style.station_marker]`

Visual styling applied to all rendered Station Marker polygons in the GeoJSON output.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `stroke_color` | `str` | `"#1e293b"` | 6-digit hex outline color (normalized with leading `#`). |
| `stroke_width` | `float` | `2.0` | Outline stroke width in pixels. |
| `stroke_opacity` | `float` | `1.0` | Outline opacity (`0.0`–`1.0`). |
| `fill_color` | `str` | `"#ffffff"` | 6-digit hex fill color (normalized with leading `#`). |
| `fill_opacity` | `float` | `1.0` | Fill opacity (`0.0`–`1.0`). |

### `[[style.route_rules]]`

An ordered list of declarative **Route Style Rules** that override stroke width and/or color for matching routes.

Rules are evaluated **in order** on top of each route's base defaults (`width = style.thickness`, `color = GTFS route_color or style.fallback_color`). When multiple rules match a route, the **last matching rule wins per property**.

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `routes` | `list[str]` | No | Match if the route's `route_short_name` or `route_id` matches any entry. Supports exact strings (e.g., `"7"`, `"UP"`) and inclusive numeric ranges (e.g., `"200-299"`). |
| `route_types` | `list[int]` | No | Match if the route's GTFS `route_type` integer is in this list (e.g., `0` = Tram/Light rail, `1` = Subway, `2` = Rail, `3` = Bus; see the [GTFS `routes.txt` reference](https://gtfs.org/documentation/schedule/reference/#routestxt)). |
| `width` | `float` | One of `width`, `width_multiplier`, or `color` | Explicit stroke width in pixels (must be positive). Mutually exclusive with `width_multiplier`. |
| `width_multiplier` | `float` | One of `width`, `width_multiplier`, or `color` | Multiplier applied to `style.thickness` (must be positive). Mutually exclusive with `width`. |
| `color` | `str` | One of `width`, `width_multiplier`, or `color` | 6-digit hex color override (with or without `#`). |

If both `routes` and `route_types` are specified on the same rule, **both** predicates must match. If neither is specified, the rule matches all routes.

```toml
# Emphasize express buses (200-299), route 7, and light rail (301/302)
[[style.route_rules]]
routes = ["7", "200-299", "301", "302"]
width_multiplier = 2.0

# Give all commuter rail routes a fixed width and custom color
[[style.route_rules]]
route_types = [2]
width = 7.0
color = "#00853e"
```

---

## CLI Overrides & Precedence

When running `jarrett` (or `python -m jarret.jarrett`), configuration is resolved in this order:

1. If `--config PATH` is passed, load `PATH`.
2. Otherwise, if `./jarrett.toml` exists in the current working directory, load it automatically.
3. Otherwise, start from built-in defaults (`JarrettConfig()`).
4. Apply any explicit CLI overrides on top:

| CLI Flag | Overrides TOML Key |
| --- | --- |
| `--feeds ...` | `inputs.feeds` |
| `--roads PATH` | `inputs.roads` |
| `--output PATH` | `output.geojson` |
| `--cache-file PATH` | `cache.topology_file` |
| `--gtfs-cache DIR` | `cache.gtfs_dir` |

---

## Minimal Starter Config

```toml
[inputs]
feeds = ["path/to/gtfs.zip"]

[output]
geojson = "my_transit_map.geojson"

[cache]
topology_file = "my_transit_map.pickle"

[stations]
routes = ["1"]

[[style.route_rules]]
routes = ["1"]
width_multiplier = 2.0
```
