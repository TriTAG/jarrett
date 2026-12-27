# Jarrett Configuration Reference

Jarrett is configured with a declarative TOML file (by default `./jarrett.toml` in the working directory, or any file passed via `--config`).

- **Strict validation:** Unknown section names or keys raise a `ConfigError` at startup.
- **Relative paths:** Any relative file or directory path in `[inputs]`, `[output]`, `[output.overlay]`, or `[cache]` is resolved relative to the **directory containing the TOML file**, not the current working directory. `http://` and `https://` URLs are left unchanged.
- **Defaults:** Every section and key except `inputs.feeds` has a default value. At least one GTFS feed must be provided via `[inputs].feeds` or `--feeds`, and at least one output target must be set via `[output].pmtiles`, `[output].geojson`, or `--output` (except standalone `--clean-cache`, which requires neither feeds nor outputs).
- **512 px MapLibre zoom numbering:** All zoom levels (`min_zoom`, `max_zoom`, `reference_zoom`, `max_tile_zoom`) use MapLibre GL JS 512 px tile numbering (`z_ML = z_256 - 1`).

See [jarrett.toml](../jarrett.toml) (Region of Waterloo / Grand River Transit, urban scale) and [examples/metrolinx.toml](../examples/metrolinx.toml) (GO Transit & UP Express, regional scale) for complete working examples.

---

## Migration from Legacy Single-Zoom Configs

Legacy keys are rejected with descriptive `ConfigError` messages:

- `style.zoom` → remove and configure `[[bands]]` using 512 px MapLibre numbering (`reference_zoom = legacy_zoom - 1`).
- `cache.topology_file` → replace with `cache.topology_dir` (e.g., `topology_dir = ".topology_cache"`).
- `style.route_rules.{routes,route_types}` → define a named `[route_groups.<name>]` and reference it with `groups = ["<name>"]`.
- `route_groups.<name>.include` → replace with `any_of` (or `all_of`).
- `route_groups.<name>.exclude` → replace with `none_of` (combined with `all_of`).
- `route_groups.<name>.exclude_routes` → define a `routes` group and combine with `none_of` / `all_of`.
- `route_groups.<name>.exclude_route_types` → define a `route_types` group and combine with `none_of` / `all_of`.

---

## Sections Overview

| Section | Purpose |
| --- | --- |
| [`[inputs]`](#inputs) | GTFS feed sources, shape exclusions, optional roads GeoJSON, and download timeout |
| [`[inputs.roundabouts]`](#inputsroundabouts) | Property matchers for selecting roundabout features from the roads GeoJSON |
| [`[output]`](#output) | PMTiles archive, single-band GeoJSON, `max_tile_zoom`, packager, and overlay spec options |
| [`[cache]`](#cache) | Local cache directories for content-addressed **Road Topology** pickles and GTFS downloads |
| [`[route_groups.<name>]`](#route_groupsname) | Named, composable **Route Groups** shared by bands, rules, stations, and shields |
| [`[classification]`](#classification) | Schedule-based **Service Level** classification thresholds, discovery candidates, and weekday windows |
| [`[stopping_patterns]`](#stopping_patterns) | **Stopping Pattern** detection toggle and spacing/passed-stop cutoffs |
| [`[[classification_overrides]]`](#classification_overrides) | Manual **Service Level**, **Stopping Pattern**, and per-group `max_headway` overrides |
| [`[[service_levels]]`](#service_levels) | Ranked **Service Level** definitions (headway levels plus `all-day`, `peak-only`, and `infrequent`) |
| [`[topology]`](#topology) | **Road Topology** simplification and map-matching parameters (px at **Reference Zoom** or `_m` overrides) |
| [`[graph]`](#graph) | Manual **Interline** pairs between routes |
| [`[stations]`](#stations) | **Station Catalog** selection, shape overrides, stop-name regexes, and **Station Thinning** |
| [`[style]`](#style) | Stroke widths, spacing, curve radius, **Station Marker**, **Station Label**, **Route Shield**, and **Route Style Rules** |
| [`[[bands]]`](#bands) | Contiguous MapLibre **Zoom Bands** and partial per-band overrides |

---

## `[inputs]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `feeds` | `list[str]` | `[]` | One or more GTFS zip paths, unpacked directories, or `http://` / `https://` URLs. Multiple feeds are merged automatically. **Required** unless overridden with `--feeds`. |
| `exclude_shapes` | `list[str]` | `[]` | GTFS `shape_id` strings to omit before **Road Topology** construction and map-matching. |
| `roads` | `str` (optional) | omitted (`None`) | Path to a GeoJSON file of road centerlines used for roundabout extraction. Skipped if omitted or missing. |
| `download_timeout` | `int` | `60` | HTTP timeout in seconds when downloading remote GTFS feeds. Must be positive. |
| `service_date` | `str` or TOML date (optional) | next typical weekday | ISO `YYYY-MM-DD` date used to select active trips and routes. Defaults to the first Monday–Friday after today with at least the median weekday trip count over the next six weeks, which skips statutory holidays and reduced holiday schedules (falling back with a warning to the feed's nearest active weekday if out of range for a cached feed). When `classification.enabled = true`, `service_date` must be Monday–Friday (Saturday/Sunday raises an error suggesting `classification.enabled = false`) and each feed is inspected across its full Monday–Sunday week (emitting a `UserWarning` and treating missing days as no service if the feed does not cover all 7 days). With several feeds, a feed that falls back to another date supplies the week around that date. An explicit `service_date` with zero active trips raises an error showing the feed's valid date range. |

### `[inputs.roundabouts]`

Property-matching rules applied to each feature's `properties` object in `inputs.roads`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `include` | `list[table]` | `[]` | Non-empty key/value tables. A feature matches if it satisfies **at least one** table. If empty, all non-excluded features match. |
| `exclude` | `list[table]` | `[]` | Non-empty key/value tables. A feature is rejected if it satisfies **any** table, even if it matches `include`. |

---

## `[output]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `pmtiles` | `str` (optional) | omitted (`None`) | Output path for the multi-zoom PMTiles v3 archive. |
| `geojson` | `str` (optional) | omitted (`None`) | Output path for the single-band GeoJSON `FeatureCollection`. |
| `max_tile_zoom` | `int` | `15` | Maximum integer tile zoom packaged into `.pmtiles` (non-negative; must be `>= bands[-1].min_zoom`). Higher zooms in the top band use MapLibre overzoom. |

### `[output.packager]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `detail` | `int` | `12` | MVT coordinate detail passed to `tippecanoe` (`--full-detail`, `--low-detail`, `--minimum-detail`). Must be `>= 1`. |

### `[output.overlay]`

Controls the basemap-agnostic MapLibre overlay spec JSON written alongside `output.pmtiles`.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | `str` (optional) | `<stem>.overlay.json` | Custom output path for the overlay spec JSON (defaults to replacing the PMTiles suffix, e.g., `grt.pmtiles` → `grt.overlay.json`). |
| `basemap` | `str` | `"positron"` | OpenFreeMap preset name (`"positron"`, `"dark"`, `"liberty"`) or explicit style URL passed into `default_basemap`. |
| `glyphs_fallback` | `str` (optional) | OpenFreeMap fonts URL | Fallback glyphs URL template used when a basemap (e.g., raster or blank) defines no `glyphs`. |
| `before_layer` | `str` (optional) | omitted (`None`) | Explicit basemap layer ID before which `routes` and `stations` are interleaved (defaults to the first symbol layer). |
| `hide_basemap_transit` | `bool` | `true` | Hide redundant basemap transit stop/POI layers while preserving railway line geometry. |
| `hide_basemap_road_shields` | `bool` | `true` | Hide basemap highway/road number shield symbol layers so they do not draw over transit lines. |
| `street_names_below_overlay` | `bool` | `true` | Move basemap street-name symbol layers below transit `routes` and `stations`. |

---

## `[cache]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `topology_dir` | `str` | `".topology_cache"` | Directory storing content-addressed `fine_<hash>.pickle` and `band_<name>_<hash>.pickle` **Road Topology** caches. |
| `gtfs_dir` | `str` | `".gtfs_cache"` | Directory where downloaded remote GTFS zip archives are cached (keyed by URL hash). |

> **Note:** Cache keys include `TOPOLOGY_CACHE_VERSION`, `network_topology.__version__`, canonicalized shape/roundabout coordinates, resolved topology parameters, and sorted route IDs, so changes invalidate automatically. Pass `--recompute-bands`, `--full-run`, or `--clean-cache` to force rebuilds or remove old pickles.

---

## `[route_groups.<name>]`

Named, composable **Route Groups** evaluated in topological order. Each group must specify **exactly one** non-empty selector key (`routes`, `route_types`, `agencies`, `service_levels`, `stopping_patterns`, `any_of`, `all_of`, or `none_of`). The built-in group `all` contains every route in the GTFS schedule and cannot be redefined.

| Key | Type | Description |
| --- | --- | --- |
| `routes` | `list[str]` | Exact route identifiers (`route_short_name` or `route_id`) or inclusive numeric ranges (e.g., `"200-299"`). |
| `route_types` | `list[int]` | GTFS `route_type` integers (e.g., `0` tram/light rail, `1` subway, `2` rail, `3` bus). |
| `agencies` | `list[str]` | Exact pre-merge GTFS `agency_id` or `agency_name` strings (blank `routes.agency_id` in single-agency feeds is resolved before merging; ID prefixing from `combine_feeds` does not alter matched values). |
| `service_levels` | `list[str]` | Routes whose overall classified **Service Level** matches any listed level name (must exist in resolved **Service Levels**; raises `ConfigError` when `classification.enabled = false`). |
| `stopping_patterns` | `list[str]` | Routes whose **Stopping Pattern** matches any listed name (`"conventional"`, `"limited-stop-express"`, or `"inter-city"`). Continues to work when `classification.enabled = false`; when `stopping_patterns.detect = false`, only manually overridden routes can match. |
| `any_of` | `list[str]` | Union of the listed **Route Groups** (or `"all"`). |
| `all_of` | `list[str]` | Intersection of the listed **Route Groups** (or `"all"`). |
| `none_of` | `list[str]` | Complement of the union of the listed **Route Groups** (i.e., `all` minus those groups). |

**Tip — keeping excluded routes out of `G_fine`:** Before classification runs, Jarrett evaluates `(certain, possible)` bounds for every **Route Group** (`service_levels` and `stopping_patterns` alone each have bounds `(∅, all)`). If a **Zoom Band** selects a `service_levels` or `stopping_patterns` group directly, every route must enter `G_fine` so it can be classified. Combine the dynamic group with a static exclusion group via `all_of` (for example, `all_of = ["regular", "frequent"]` or `all_of = ["regular", "express"]` where `regular` excludes shuttle route `3011`) so unwanted routes never enter `G_fine`.

**Validation rules:** Every group must define exactly one non-empty selector key; removed keys (`include`, `exclude`, `exclude_routes`, `exclude_route_types`), empty lists, unknown group references, unknown **Service Level** or **Stopping Pattern** names, `service_levels` selectors while `classification.enabled = false`, inverted numeric ranges, and `any_of`/`all_of`/`none_of` cycles raise `ConfigError`. Non-nested **Zoom Band** route sets emit a `UserWarning`.

```toml
[route_groups.ion]
routes = ["301", "302"]

[route_groups.shuttle]
routes = ["3011"]

[route_groups.regular]
none_of = ["shuttle"]

[route_groups.frequent]
service_levels = ["frequent"]

[route_groups.regular_frequent]
all_of = ["regular", "frequent"]

[route_groups.rapid_buses]
routes = ["7", "200-299"]

[route_groups.rapid]
any_of = ["ion", "rapid_buses"]
```

---

## `[classification]`

Controls schedule-based **Service Level** classification (`jarret/classify.py`) on the finest **Road Topology**.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | Enable **Service Level** classification, Monday–Sunday route visibility filtering, and reporting. When `false`, nothing is hidden, weekend `service_date` values are allowed, and supplying `[[service_levels]]`, `bands[].style.level_widths`, or `[[classification_overrides]]` emits one `UserWarning` and those settings are ignored. |
| `show_late_night` | `bool` | `false` | Restore late-night-only routes (weekday trips, none overlapping `[windows.am_peak.start, windows.pm_peak.end)`) as `infrequent` without affecting `"auto"` headway discovery. If a restored route has no trips on `service_date`, its busiest single day in the week (earliest tie-break) is loaded with vehicle-block linking disabled. |
| `show_weekend_only` | `bool` | `false` | Restore weekend-only routes (Sat/Sun trips only, no weekday trips) as `infrequent` without affecting `"auto"` headway discovery, loading the busiest single day in the week (earliest tie-break) with vehicle-block linking disabled. |
| `headway_allowance` | `float` | `0.10` | Fractional tolerance above a level's `max_headway` allowed for each window's median internal gap (`>= 0`). |
| `max_gap_factor` | `float` | `2.25` | Maximum allowed gap (including window start/end waits) as a multiple of `max_headway` (`> 0`). |
| `discovery_headways` | `list[float]` | `[10, 15, 20, 30, 60]` | Strictly ascending positive candidate headways (minutes) tested for an `"auto"` headway level. |
| `discovery_share` | `float` | `0.10` | Share of all-day-or-better routes that must meet the `"auto"` threshold (`0 < x <= 1`). |
| `level_change_share` | `float` | `0.10` | Maximum per-direction symmetric trip-set difference across adjacent **Corridors** that stay in the same stretch (`0 <= x <= 1`). The two sides of a **Couplet** or one-way loop also count their trips together, so a one-way loop stays in its stretch. A direction with no more than this share of the busiest direction's trips on a **Corridor** is also ignored there, so a few variant trips don't set its level. |
| `min_stretch_m` | `float` | `300.0` | Minimum stretch piece length in ground metres before absorption by its longest neighbour (`>= 0`). |

### `[classification.windows]`

Defines the three ordered, non-overlapping half-open (`[start, end)`) weekday windows in `"HH:MM-HH:MM"` format (optional `:SS`). Unknown window names are rejected.

| Key | Default | Description |
| --- | --- | --- |
| `am_peak` | `"07:00-09:00"` | Morning peak window (`am_peak.end <= midday.start`). |
| `midday` | `"09:00-15:00"` | Midday window used by both headway levels and `all-day` (`midday.end <= pm_peak.start`). |
| `pm_peak` | `"15:00-18:30"` | Afternoon peak window; daytime span for `infrequent` vs `peak-only` is `[am_peak.start, pm_peak.end)`. |

---

## `[stopping_patterns]`

Controls automatic **Stopping Pattern** detection (`conventional`, `limited-stop-express`, or `inter-city`) on the finest **Road Topology**, independent of `classification.enabled`. Manual `stopping_pattern` overrides always win; when `detect = false`, only manually overridden routes carry the `stopping_pattern` property and it is omitted for all other routes.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `detect` | `bool` | `true` | Automatically detect each route's **Stopping Pattern** from its loaded schedule trips (including restored off-day trips) on the finest **Road Topology**. |
| `min_spacing_m` | `float` | `550.0` | Minimum average consecutive stop spacing in metres required for `limited-stop-express` (`>= 0`). |
| `min_passed_stops` | `int` | `5` | Minimum average number of passed stops per trip (served by parallel same-mode routes in the same direction between the trip's first and last stop) required for `limited-stop-express` (`>= 0`). |
| `min_passed_share` | `float` | `0.35` | Minimum share of parallel same-mode routes' stops on shared directed **Corridors** passed without stopping required for `limited-stop-express` (`0 <= x <= 1`). |
| `intercity_gap_m` | `float` | `3000.0` | Inter-stop gap threshold in metres counted toward `inter-city` distance (`>= 0`). Gaps strictly greater than this value qualify. |
| `intercity_share` | `float` | `0.5` | Minimum share of a route's inter-stop distance spent in gaps `> intercity_gap_m` required for `inter-city` (`0 <= x <= 1`). |

Detection evaluates **Limited Stop Express** before **Inter-city** (so express routes with a long highway stretch, such as GRT `302`, remain `limited-stop-express`), comparing passed stops only among routes of the same GTFS `route_type` traveling the same directed finest **Corridor** and present in `G_fine`. The `min_passed_share` denominator counts stops served by parallel same-mode routes on those shared directed **Corridors** (excluding stops exclusive to the route being tested), and any candidate stop within 60 m of a stop served by the trip counts as served rather than passed so adjacent terminal bays and platforms do not inflate passed-stop counts.

**When to set a Stopping Pattern by hand:** Use `[[classification_overrides]]` with `stopping_pattern` when automatic detection cannot observe the right comparison—for example, when a route runs on its own without parallel same-mode routes in `G_fine` (so passed stops cannot be counted), when an agency's entire network should share one pattern (as in `examples/metrolinx.toml`, flagging all of GO Transit as `"inter-city"` because routes like `38` and `68` sit near the automatic gap-share cutoff), or when a short local route's stop spacing is unusually wide without passing other routes.

---

## `[[classification_overrides]]`

Optional ordered list overriding **Service Level** classification and/or **Stopping Pattern** assignment for static **Route Groups**. Later entries win per route for `service_level` and `stopping_pattern`, and per `(route, level_name)` for `max_headway`.

| Key | Type | Description |
| --- | --- | --- |
| `groups` | `list[str]` | Required non-empty list of **Route Group** names (or `"all"`). Groups cannot depend on **Service Level** or **Stopping Pattern**, directly or through `any_of`/`all_of`/`none_of` (`ConfigError`), whichever override field is set. |
| `service_level` | `str` (optional) | Forces matching routes and all of their **Corridors** to this **Service Level** name (marked `(manual)` in the build report). Also restores routes hidden by the Monday–Sunday visibility rules (resolved against static **Route Groups** before dropping). |
| `max_headway` | `table[str, float]` (optional) | Non-empty table mapping **headway** level names (not `all-day`/`peak-only`/`infrequent`) to positive custom headway thresholds in minutes for matching routes only. Does **not** restore hidden routes. |
| `stopping_pattern` | `str` (optional) | Forces matching routes to `"conventional"`, `"limited-stop-express"`, or `"inter-city"` (marked `(manual)` in the **Stopping Patterns** report). Still applied when `classification.enabled = false` or `stopping_patterns.detect = false`. Does **not** restore hidden routes. |

At least one of `service_level`, `max_headway`, or `stopping_pattern` must be specified on each entry. When `classification.enabled = false`, `service_level` and `max_headway` settings are included in the single ignored-level-settings `UserWarning` and ignored, while `stopping_pattern` overrides continue to be validated and applied.

```toml
[[classification_overrides]]
groups = ["ion"]
service_level = "frequent"

[[classification_overrides]]
groups = ["rural_express"]
max_headway = { frequent = 20 }

[[classification_overrides]]
groups = ["go"]
stopping_pattern = "inter-city"
```

---

## `[[service_levels]]`

Optional ordered list defining **Service Levels** from highest to lowest. Built-in time-of-day levels (`all-day`, `peak-only`, `infrequent`) are always present and can be overridden in place; listing any headway level replaces the default `frequent` level.

| Key | Type | Description |
| --- | --- | --- |
| `name` | `str` | Required unique non-empty level name. |
| `max_headway` | `float \| "auto"` | Headway levels only (minutes, or `"auto"` for at most one level). Default `"auto"` for `frequent`; required for custom headway names. Numeric values must be strictly ascending. |
| `max_gap` | `float` | `all-day` only: maximum allowed midday gap (including window start/end waits) in minutes. Default `180.0`. |
| `width` | `float` | Positive nominal stroke width (px). Default `6.0` for `frequent`; required for custom headway names. |
| `color` | `str` | 6-digit hex color (leading `#` optional). Default `"c8102e"` for headway levels. |
| `dash` | `list[float]` | Dash pattern (`>= 2` positive floats, in line widths), or `[]` for solid. Rendered as a flat-ended (`line-cap: "butt"`) MapLibre layer per **Zoom Band** in PMTiles/overlay output; small jumps in the dash pattern at tile edges are accepted. GeoJSON exports keep separate **Route Strokes** and **Junction Curves** unmerged. |
| `fade` | `float` | Fade factor in `[0.0, 1.0]`. Values `> 0` linearly blend each **Route Stroke** and **Junction Curve** drawn at that level in sRGB toward `#f4f4f1` (`stroke`) and `#0f172a` (`stroke_dark`); unfaded lines omit `stroke_dark`. **Route Shields** always keep the route's full unfaded colour. |

Built-in defaults:

- `frequent`: `max_headway = "auto"`, `width = 6.0`, `color = "c8102e"`, solid, `fade = 0.0`
- `all-day`: `max_gap = 180.0`, `width = 3.5`, `color = "00857c"`, solid, `fade = 0.0`
- `peak-only`: `width = 2.5`, `color = "7a5195"`, `dash = [2.6, 1.4]`, `fade = 0.0`
- `infrequent`: `width = 1.5`, `color = "6b7280"`, solid, `fade = 0.4`

---

## `[topology]`

Parameters passed to `network_topology.getNetworkTopology()` and `network_topology.match_routes_detailed()`. Spatial keys default to **pixels at each band's Reference Zoom** (`px`), converted to ground metres via `pixel_size = 78271.516964 * cos(lat) / 2^reference_zoom`. Any spatial key can instead use an `_m` suffix to specify a fixed value in **ground metres** (mutually exclusive with its px counterpart). `turn_threshold` is always in **degrees**.

| Key (px) | Metre Override | Default | Description |
| --- | --- | --- | --- |
| `thickness` | `thickness_m` | `2.3` px | Buffer width applied to input shapes when forming the unioned corridor polygon (must be positive). |
| `min_inner_perimeter` | `min_inner_perimeter_m` | `43.0` px | Minimum perimeter of an interior hole to preserve; smaller holes collapse (must be positive). |
| `turn_threshold` | — | `10.0` deg | Minimum deflection angle at a degree-2 skeleton node to preserve it during simplification (must be positive). |
| `scope` | `scope_m` | `10.0` px | Candidate edge search radius during HMM/Viterbi map-matching (must be positive). |
| `merge_gap` | `merge_gap_m` | `5.8` px | Morphological closing gap for merging narrow parallel slivers; `0.0` disables (non-negative). |
| `increment` | `increment_m` | `14.5` px | Nominal sampling interval along each shape during map-matching (must be positive). |
| `carriageway_gap` | `carriageway_gap_m` | `50.0` m | Largest distance between the two directions of a divided highway that are drawn as one **Corridor**; `0.0` disables (non-negative). The median may widen to twice this between two joined stretches. Applies only when building the finest **Road Topology**, which every **Zoom Band** derives from, so it cannot be set per band. Map-matching there uses a `scope` of at least `carriageway_gap` plus half of `thickness`. |

---

## `[graph]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `manual_interlines` | `list[[str, str]]` | `[]` | Two-element `[route_a, route_b]` pairs (matching `route_short_name` or `route_id`) joined with an **Interline** **Junction Curve** where both have dangling termini meeting at the same node. Dropped automatically in any **Zoom Band** where either partner is filtered out. |

---

## `[stations]`

Controls **Station Catalog** discovery, marker shapes, stop-name normalization, and opt-in **Station Thinning**.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `routes` | `list[str]` | `[]` | **Route Group** names whose served stops automatically become stations. |
| `extra` | `list[str]` | `[]` | Additional GTFS parent stations (`location_type == 1`) matched by `stop_name` or `stop_id` (case-insensitive). |
| `circular` | `list[str]` | `[]` | Station names (case-insensitive) rendered as circular hubs instead of pills (never dropped by **Station Thinning**). |
| `along_route` | `list[str]` | `[]` | Station names (case-insensitive) oriented along their primary route spine across perpendicular connecting routes. |
| `directional_suffix_pattern` | `str` | `'\s*[-–]\s*(?:northbound\|southbound\|eastbound\|westbound\|inbound\|outbound)\s*$'` | Case-insensitive regex stripped from stop names when grouping directional platforms. |
| `connecting_bus_suffix_pattern` | `str` | `'\s*(?:\(\s*bus\s*\)\|[-–]?\s*(?:GO(?:/UP)?(?:\s+Bus(?:\s+Terminal)?)?\|Bus\s+Terminal\|Terminal(?:\s+\d+)?\|Bus\|GO(?:/UP)?))\s*$'` | Case-insensitive regex stripped when matching nearby connecting bus/terminal stops (within fixed 250 m). |
| `min_spacing` | `float` (optional) | omitted (`None`) | Along-route minimum spacing in **px at Reference Zoom** enabling nested-outward **Station Thinning** (must be positive). |
| `priority` | `list[str]` | `[]` | Station names treated as hubs (never dropped by **Station Thinning** and eligible for `labels = "priority"`). |
| `route_weights` | `dict[str, float]` | `{}` | Table `[stations.route_weights]` mapping **Route Group** names to non-negative interchange weights used when ranking competing stations (highest matching group wins; default weight `1.0`). Routes drawn in any **Zoom Band** count in every band. |

---

## `[style]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `thickness` | `float` | `3.0` | Base stroke width in **px at Reference Zoom** (must be positive). Applies **only** when `classification.enabled = false`; when classification is enabled, widths come from each **Service Level** (with `bands.style.level_widths` overrides) and the standard **Route Slot** uses the resolved `all-day` width. |
| `spacing` | `float` | `1.0` | Gap in **px at Reference Zoom** between adjacent **Route Strokes** in a **Corridor** (non-negative). |
| `min_radius` | `float` | `3.0` | Minimum circular-arc turning radius in **px at Reference Zoom** (non-negative). |
| `max_angle` | `float` | `20.0` | Angle threshold in degrees below which a junction uses a gentle Bézier transition (must be positive). |
| `fallback_color` | `str` | `"666666"` | 6-digit hex color (with or without `#`) used when GTFS omits `route_color` and no rule sets `color` (when `classification.enabled = false`, or for a route without a classified **Service Level**). |
| `route_order` | `str` or `list[str]` | `"frequent_first"` | Per-route draw order (top to bottom) so each route keeps one rank and routes do not interleave where they cross. Accepts `"frequent_first"` (most frequent **Service Levels** on top), `"least_frequent_first"` (least frequent on top), or a custom list of `route_id` / `route_short_name` values or inclusive numeric ranges such as `"200-299"` (listed routes on top in listed order, unlisted routes below in `"frequent_first"` order). Entries that match no route in the feeds emit a `UserWarning`. Dashed stretches always draw below solid ones, so this order applies among lines of the same kind. |

### `[style.station_marker]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `stroke_color` | `str` | `"#1e293b"` | 6-digit hex outline color. |
| `stroke_width` | `float` | `2.0` | Outline stroke width in px (non-negative). |
| `stroke_opacity` | `float` | `1.0` | Outline opacity (non-negative). |
| `fill_color` | `str` | `"#ffffff"` | 6-digit hex fill color. |
| `fill_opacity` | `float` | `1.0` | Fill opacity (non-negative). |

### `[style.station_label]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `strip_patterns` | `list[str]` | `[]` | Case-insensitive regexes stripped from station display names (guardrail prevents stripping to empty). |
| `name_overrides` | `dict[str, str]` | `{}` | Exact or case-insensitive raw-name to display-label overrides. |
| `font_size` | `float` | `11.0` | Standard station label font size in px (must be positive). |
| `hub_font_size` | `float` | `13.0` | Hub (`circular` / `priority`) label font size in px (must be positive). |
| `text_color` | `str` | `"#1e293b"` | 6-digit hex label text color (light theme). |
| `halo_color` | `str` | `"#ffffff"` | 6-digit hex text halo color (light theme). |
| `halo_width` | `float` | `1.5` | Text halo width in px (non-negative). |
| `max_width` | `float` | `10.0` | MapLibre `text-max-width` in ems (must be positive). |

### `[style.route_shield]`

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `label_overrides` | `dict[str, str]` | `{}` | Map from `route_id` or `route_short_name` to **Route Shield** text override. |
| `font_size` | `float` | `10.0` | **Route Shield** font size in px (must be positive). |
| `spacing` | `float` | `800.0` | MapLibre `symbol-spacing` between repeated shields along a line, in px (must be positive). |
| `casing_color` | `str` | `"#ffffff"` | 6-digit hex shield halo/casing color. |
| `casing_width` | `float` | `1.0` | Shield halo/casing width in px (non-negative). |
| `padding` | `float` | `2.0` | Shield padding in px (non-negative). |
| `station_clearance_px` | `float` | `4.0` | Buffer around **Station Marker** polygons where **Route Shield** lines are clipped (non-negative). |
| `rotate` | `bool` | `true` | Rotate each **Route Shield** to follow its line, kept upright. `false` keeps shields horizontal. |

### `[[style.route_rules]]`

Ordered list of declarative **Route Style Rules** evaluated on top of base defaults. Last matching rule wins per property. When `classification.enabled = true`, each route's base width on each **Corridor** comes from that **Corridor**'s **Service Level** (with any `style.level_widths` override) and its colour precedence is: matching rule `color` > non-blank GTFS `route_color` > overall **Service Level** `color` > `style.fallback_color` (so every route keeps one colour along its whole length). When `classification.enabled = false`, base defaults are `width = style.thickness` and `color = GTFS route_color or fallback_color`.

| Key | Type | Required | Description |
| --- | --- | --- | --- |
| `groups` | `list[str]` | Yes | Non-empty list of **Route Group** names (or `"all"`). |
| `width` | `float` | One of `width`, `width_multiplier`, `color` | Explicit stroke width in px at **Reference Zoom**, replacing the base width on every **Corridor** (positive; mutually exclusive with `width_multiplier`). |
| `width_multiplier` | `float` | One of `width`, `width_multiplier`, `color` | Multiplier applied to each **Corridor**'s **Service Level** width (or `style.thickness` when classification is off; positive; mutually exclusive with `width`). |
| `color` | `str` | One of `width`, `width_multiplier`, `color` | 6-digit hex color override (with or without `#`). |

---

## `[[bands]]`

Defines contiguous half-open **Zoom Bands** `[min_zoom, max_zoom)` in 512 px MapLibre numbering (sorted by `min_zoom`; the top band is open-ended in MapLibre for overzoom). When omitted, Jarrett defaults to the 4-band ladder:

| `name` | `min_zoom` | `max_zoom` | `reference_zoom` |
| --- | --- | --- | --- |
| `z7-9` | `7` | `9` | `8.0` |
| `z9-11` | `9` | `11` | `10.0` |
| `z11-13` | `11` | `13` | `12.0` |
| `z13-17` | `13` | `17` | `14.0` |

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `min_zoom` | `int` | required | Inclusive lower zoom bound (`< max_zoom`). |
| `max_zoom` | `int` | required | Exclusive upper zoom bound (must equal next band's `min_zoom`). |
| `reference_zoom` | `float` | required | Nominal 512 px **Reference Zoom** (`min_zoom <= reference_zoom <= max_zoom`). **Route Strokes** and **Station Marker** outlines double in width with each zoom level across the full band in every band except the most zoomed-in one (keeping real-world size above and below `reference_zoom`); in the most zoomed-in band, width keeps doubling up to zoom 17 (or the band's `max_zoom` if lower, but never short of `reference_zoom`) and holds above it. |
| `name` | `str` | `z<min>-<max>` | Unique non-empty band name. |
| `routes` | `list[str]` | `["all"]` | **Route Group** names drawn in this band. |
| `labels` | `str` | `"all"` | Station label visibility: `"all"`, `"priority"` (hubs only), or `"none"`. |
| `shields` | `"all" \| "none" \| list[str]` | `"all"` | **Route Shield** visibility (`"all"`, `"none"`, or a list of **Route Group** names). |
| `stop_dots` | `bool` (optional) | `true` on `bands[-1]`, `false` elsewhere | Draw **Stop Dots** on **Limited Stop Express** routes in this band (excluding stops counted as part of a drawn **Station Marker**). On by default only in the most zoomed-in band (`bands[-1]`); set `true` or `false` explicitly to override. |
| `topology_from` | `str` (optional) | omitted (`None`) | Name of another **Zoom Band** whose **Road Topology** (and provenance) this band reuses directly, filtering paths to its own `routes`. Must target a band that owns its own topology (no self-reference or chaining) and cannot be combined with `[bands.topology]` overrides. Referenced bands do not shift `G_fine`'s **Reference Zoom**, so a finer `street` band can share `urban`'s topology while laying out strokes at `reference_zoom = 15`. |

```toml
[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 15
reference_zoom = 14
routes = ["regular"]

[[bands]]
name = "street"
min_zoom = 15
max_zoom = 18
reference_zoom = 15
routes = ["regular"]
topology_from = "urban"
```

### Per-Band Override Subtables

Each `[[bands]]` entry accepts partial overrides inheriting unset keys from the top-level config:

- `[bands.style]`: `thickness`, `spacing`, `min_radius`, `max_angle`, `level_widths` (`{level_name: positive_float}`, validated against resolved **Service Levels** when `classification.enabled = true`; overriding `all-day` also updates that band's standard **Route Slot**), and `[bands.style.station_marker]` (`stroke_color`, `stroke_width`, `stroke_opacity`, `fill_color`, `fill_opacity`).
- `[bands.stations]`: `routes`, `extra`, `circular`, `along_route`, `min_spacing`, `priority`, `route_weights`. Specifying `routes` or `extra` marks a manual station override bypassing outward nesting for that band.
- `[bands.topology]`: `thickness`/`thickness_m`, `min_inner_perimeter`/`min_inner_perimeter_m`, `turn_threshold`, `scope`/`scope_m`, `merge_gap`/`merge_gap_m`, `increment`/`increment_m`. Mutually exclusive with `topology_from`.

---

## CLI Overrides & Precedence

1. `--config PATH` if supplied; else `./jarrett.toml` if present; else `JarrettConfig()` defaults.
2. Explicit CLI flags override TOML values:

| CLI Flag | Effect / Overrides |
| --- | --- |
| `--feeds ...` | Overrides `inputs.feeds`. |
| `--service-date YYYY-MM-DD` | Overrides `inputs.service_date` (strict error if out of range). |
| `--roads PATH` | Overrides `inputs.roads`. |
| `--output PATH` | Infers format from `.pmtiles`, `.geojson`, or `.json` extension and clears the other target. |
| `--band NAME` | Selects target **Zoom Band** for single-band GeoJSON export (defaults to finest band). |
| `--cache-dir DIR` | Overrides `cache.topology_dir`. |
| `--gtfs-cache DIR` | Overrides `cache.gtfs_dir`. |
| `--refresh` | Re-downloads remote GTFS feeds. |
| `--full-run` | Recomputes `G_fine` and all derived band topologies. |
| `--recompute-bands` | Reuses cached `G_fine` and recomputes coarser band topologies. |
| `--clean-cache` | Deletes `fine_*.pickle` and `band_*.pickle` from `cache.topology_dir`. |
| `--debug-dir DIR` | Writes intermediate base topology and matched-path GeoJSON/pickle files. |

---

## Minimal Starter Config

```toml
[inputs]
feeds = ["path/to/gtfs.zip"]

[output]
pmtiles = "my_transit_map.pmtiles"
geojson = "my_transit_map.geojson"
max_tile_zoom = 15

[cache]
topology_dir = ".topology_cache"

[route_groups.rail]
route_types = [2]

[stations]
routes = ["rail"]

[[style.route_rules]]
groups = ["rail"]
width_multiplier = 2.0

[[bands]]
name = "region"
min_zoom = 9
max_zoom = 13
reference_zoom = 11
routes = ["rail"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
```
