# Multi-Zoom Web Map Formats and Renderers for Offset Transit Geometry

> **Ticket:** [TriTAG/jarrett#14](https://github.com/TriTAG/jarrett/issues/14) (parent map: [#13](https://github.com/TriTAG/jarrett/issues/13))
> **Scope:** Evaluate static-hostable multi-zoom web map formats and client renderers specifically for `jarrett`'s pre-offset parallel **Route Strokes**, circular/Bézier **Junction Curves**, and **Station Markers** across urban (GRT) and regional (Metrolinx) scales.

## Executive Summary & Recommendation

1. **Client renderer: MapLibre GL JS** (replacing Leaflet Canvas for multi-zoom delivery, and eventually `viewer/`).
   - MapLibre GL JS provides WebGL GPU rendering, continuous fractional zoom without CSS-bitmap blur, composite zoom+data expressions (`interpolate` with `exponential` base `2`) that keep stroke widths locked to `jarrett`'s ground-metre offsets, and first-class support for later-scope station labels, route shields (`symbol-placement: "line"`, `icon-text-fit`), and vector basemap layer interleaving (placing transit lines beneath basemap labels).
   - Leaflet Canvas lacks native MVT/PMTiles rendering, smooth fractional-zoom vector redraw, collision-aware label/shield placement, and vector basemap interleaving; its default `smoothFactor` also runs Douglas-Peucker simplification on redraw.
2. **Multi-zoom static format: PMTiles (v3) containing MVT (v2.1) vector tiles**, with **single-scale GeoJSON retained** for single-band exports, automated auditing (`jarrett-audit`), and quick inspection.
   - A single `.pmtiles` archive is fully static-hostable (via HTTP `Range` requests on GitHub Pages, Cloudflare R2/Pages, S3, or `viewer/server.py`) with no live tile server, scales cleanly from urban GRT (~1.5 MB per band) to regional Metrolinx networks, and supports per-Zoom-Band geometry switching cleanly.
   - **Tile builder recommendation:** Prefer **`felt/tippecanoe`** (with strict geometry-preservation flags: `--no-line-simplification --no-tiny-polygon-reduction --no-tile-size-limit --no-feature-limit --buffer=32 --detail=12` or `13`) as the primary production packager—either via per-feature `tippecanoe` GeoJSON metadata or per-band builds merged with `tile-join`. Keep a **pure-Python fallback** (`shapely` + `mercantile` + `mapbox-vector-tile` + `pmtiles.writer`) as a viable option if zero non-Python binary dependencies becomes a hard requirement, since `jarrett` already computes exact UTM geometries and has small feature counts (~3k–30k features/band).
3. **Critical invariant to lock in early:** `jarret/transitmap.py` currently uses **256 px Web Mercator** zoom numbers (`pixelSize = 156543.03392 * cos(lat) / 2**zoom`), whereas MapLibre GL JS uses **512 px tiles** (`z_maplibre = z_256 - 1` for the same metres-per-pixel). The multi-zoom spec must pick one canonical zoom convention (recommended: MapLibre 512 px zoom) to avoid a permanent 1-zoom off-by-one mismatch.

---

## 1. Grounding in `jarrett`'s Geometry & Scale Constraints

From `GLOSSARY.md`, `docs/architecture.md`, `jarret/transitmap.py`, and current repo outputs:

- **All geometry is computed in planar UTM metres** for a target `style.zoom` and then inverse-projected to WGS84 (`MapScene.to_geojson()`):
  - **Route Strokes** (`LineString`): parallel polylines offset in ground metres from each **Corridor** centerline by signed transverse offsets.
  - **Junction Curves** (`LineString`): dense circular arcs (`min_radius + extra_radius + lane_offset`) and C1 cubic Bézier curves connecting trimmed corridor endpoints (and split at arc-length midpoint for **Interlines**).
  - **Station Markers** (`Polygon`): planar pills and circular hubs sized in UTM metres to span served and connecting routes.
- **Scale & payload measurements in this repo:**
  - **Urban (GRT, `jarrett.toml`, `test.geojson`):** `style.zoom = 15` (256 px convention → `3.47 m/px` at `43.45° N`; equivalent to MapLibre `z = 14`). Output is **1.5 MB** raw GeoJSON (`3,303` features: `1,693` Route Strokes, `1,580` Junction Curves, `30` Station Markers; `23,087` vertices). Typical dimensions: `thickness = 3 px` (`10.4 m`), `spacing = 1 px` (`3.47 m`), center-to-center lane pitch `4 px` (`13.9 m`), thick routes `6 px` (`20.8 m`), `min_radius = 10.0 m` (`~2.9 px`).
  - **Regional (Metrolinx, `examples/metrolinx.toml`):** `style.zoom = 13` (256 px convention → `13.8 m/px` at `43.7° N`; equivalent to MapLibre `z = 12`), spanning `~215 km × 160 km` with `min_radius = 120.0 m` (`~8.7 px`) and center-to-center lane pitch `~55.2 m`.
- **Standing constraints (`#13`):** Static-hostable (no live tile server), urban + regional scales, easy local `viewer/` for inspection and issue-flagging, and readiness for later-scope station labels, route shields, and basemap styling.

---

## 2. Multi-Zoom Data Formats: Trade-Offs

### 2.1 PMTiles (v3) + MVT (v2.1) Vector Tiles

[PMTiles v3](https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md) packs a pyramid of [Mapbox Vector Tiles (MVT 2.1)](https://github.com/mapbox/vector-tile-spec/tree/master/2.1) into a single static file indexed by a Hilbert-curve directory. Clients fetch only the header, directory entries, and visible `z/x/y` tile byte ranges using standard HTTP `Range` requests ([Protomaps PMTiles docs](https://docs.protomaps.com/pmtiles/)).

**Strengths for `jarrett`:**
- **Single-file static deployment:** Drop one `.pmtiles` file onto GitHub Pages, Cloudflare R2/Pages, S3, or any static host supporting `Accept-Ranges: bytes` ([Protomaps Cloud Storage docs](https://docs.protomaps.com/pmtiles/cloud-storage)).
- **Bandwidth & memory scaling:** Only tiles in the active viewport and zoom band are downloaded and decoded. Crucial when a multi-zoom regional+urban map (e.g., 4–5 Zoom Bands over the Greater Golden Horseshoe) grows to 15–50 MB of raw GeoJSON across all bands.
- **Native per-zoom-band geometry:** Each tile zoom `z` only contains the `MapScene` generated for its corresponding Zoom Band—no client-side swapping of multi-megabyte GeoJSON blobs on zoom crossings.
- **Compact encoding:** MVT protobuf + gzip compression typically shrinks GeoJSON by 5×–10× per zoom level.

**Weaknesses / risks:**
- **Integer grid quantization & tile clipping** can distort parallel spacing or curves if built with naive defaults (analyzed in §4).
- **Extra build step** after `MapScene` export (either calling `tippecanoe` or encoding MVT in Python).
- **Local dev server** must support HTTP `Range` (`206 Partial Content`); Python's stdlib `http.server.SimpleHTTPRequestHandler` does not ([Python `http.server` docs](https://docs.python.org/3/library/http.server.html); fix is ~30 lines in `viewer/server.py`, see §6).

#### Tile Builder Sub-Comparison: `tippecanoe` vs. Python Libraries vs. GDAL

| Criterion | `felt/tippecanoe` (+ `tile-join`) | Pure Python (`mapbox-vector-tile` + `pmtiles.writer`) | GDAL/OGR `PMTiles` driver (`ogr2ogr` / `pyogrio`) |
| --- | --- | --- | --- |
| **Primary source** | [felt/tippecanoe README](https://github.com/felt/tippecanoe) | [tilezen/mapbox-vector-tile](https://github.com/tilezen/mapbox-vector-tile), [protomaps/PMTiles Python](https://github.com/protomaps/PMTiles/tree/main/python) | [GDAL PMTiles driver](https://gdal.org/en/stable/drivers/vector/pmtiles.html), [GDAL MVT driver](https://gdal.org/en/stable/drivers/vector/mvt.html) |
| **Native `.pmtiles` output** | Yes (since v2.17.0, direct `-o out.pmtiles` and `tile-join`) | Yes (`pmtiles.writer.Writer` streams gzip-compressed MVT tiles) | Yes (`-f PMTiles` with `MINZOOM`, `MAXZOOM`, `EXTENT`, `SIMPLIFICATION`) |
| **Geometry fidelity control** | Explicit flags (`--no-line-simplification`, `--no-tiny-polygon-reduction`, `--no-tile-size-limit`, `--no-feature-limit`, `--buffer`, `--detail`) | **Total control**: clip directly from `MapScene` Shapely geometries with exact buffer & extent, zero unwanted simplification | Configurable (`SIMPLIFICATION=0`, `MAX_SIZE`, `CONF` JSON), though GEOS clipping/simplification defaults need tuning |
| **Per-Zoom-Band assembly** | Built-in via per-feature `tippecanoe: {minzoom, maxzoom, layer}` GeoJSON object OR separate per-band `.pmtiles` merged with `tile-join` | Native: iterate over each band's `(z_min..z_max)` tiles directly from `MapScene` in Python without writing intermediate GeoJSON | Supported via `CONF` JSON mapping per-band OGR layers to `minzoom`/`maxzoom` |
| **Build speed** | Very fast (C++, multi-threaded) | Fast enough for `jarrett` (3k–30k features/band; seconds in Python + Shapely C/GEOS) | Fast (C++) |
| **Install / dependency ergonomics** | External C++ binary (Homebrew/apt/source build; not a `pip` wheel) | Pure `pip install` (`pmtiles`, `mapbox-vector-tile`, `mercantile`); `jarrett` already depends on `shapely` | Heavy native GDAL dependency (often painful in Python venvs) |

**Assessment:**
- **`tippecanoe`** is the battle-tested industry standard for MVT/PMTiles generation, handles polygon winding/repair and tile-pyramid deduplication cleanly, and supports direct `.pmtiles` output plus `tile-join`. Its main downside is requiring a compiled binary outside `.venv`.
- **Pure Python (`shapely` + `mercantile` + `mapbox-vector-tile` + `pmtiles.writer`)** is surprisingly attractive for `jarrett` specifically because: (a) `jarrett` already holds exact planar/WGS84 `shapely` geometries in `MapScene`, (b) feature counts are small (thousands, not millions), and (c) we never want automatic feature-dropping or Douglas-Peucker simplification on pre-offset transit corridors. The trade-off is owning ~150 lines of tile-clipping, Web Mercator quantization, and polygon-winding glue code (and keeping tile deduplication/directory building in memory, which is trivial at `jarrett`'s scale).
- **Recommended path:** Design `jarrett`'s multi-zoom architecture around the **PMTiles/MVT artifact contract** (not a specific builder). Use `tippecanoe` in early prototypes/specs to validate visual quality immediately, and decide during implementation whether to shell out to `tippecanoe` or embed a pure-Python `pmtiles` writer (or support both behind a small packager seam).

### 2.2 Multi-Resolution GeoJSON (One File per Zoom Band)

Emit `map_z10.geojson`, `map_z12.geojson`, `map_z14.geojson` (plus a small `manifest.json`) and load each as a separate MapLibre `geojson` source with layer `minzoom`/`maxzoom` (or swap layers in Leaflet).

- **How MapLibre handles GeoJSON sources:** MapLibre GL JS internally slices each `type: "geojson"` source into vector tiles in a Web Worker using `geojson-vt`, with configurable `maxzoom` (default `18`), `buffer` (default `128` on a `512` extent), and `tolerance` (default `0.375` Douglas-Peucker) ([MapLibre Style Spec — GeoJSON Source](https://maplibre.org/maplibre-style-spec/sources/#geojson)). Setting `tolerance: 0` disables client-side simplification.
- **Strengths:** Zero extra build tools; works on any static host without HTTP `Range` support; trivial to inspect, diff, and drag-and-drop into `viewer/`.
- **Weaknesses:**
  - The browser must download and parse **entire** GeoJSON files upfront (or stall on zoom-band transitions while fetching the next band). Fine for GRT alone (~1.5 MB raw / ~300 KB gzip per band → ~1–1.5 MB gzip total for 4 bands), but degrades on large regional networks (Metrolinx + urban feeds across 5 bands could easily reach 10–30 MB raw JSON and high main-thread/worker parse latency on mobile).
  - Client-side `geojson-vt` tiling repeats CPU work on every page load.

### 2.3 Hybrid Approach

- **Production / multi-zoom web artifact:** Single `.pmtiles` archive (all Zoom Bands packed into one static file).
- **Single-scale export & dev/audit artifact:** Standard GeoJSON (`test.geojson`) for single-band runs, `jarrett-audit`, and drag-and-drop inspection in `viewer/`.
- **Why this fits `jarrett`:** `#13` explicitly calls for *"single-scale static exports as a natural slice"* and easy local `viewer/` inspection. Supporting GeoJSON for single-band output and PMTiles for multi-zoom output (and letting MapLibre-based `viewer/` open either a `.pmtiles` archive or a `.geojson` file!) gives the best of both worlds with one shared MapLibre style definition.

---

## 3. Client Renderers: MapLibre GL JS vs. Leaflet Canvas

| Capability | MapLibre GL JS | Leaflet Canvas (`L.canvas`) | Leaflet + `protomaps-leaflet` |
| --- | --- | --- | --- |
| **Primary source** | [MapLibre GL JS Docs](https://maplibre.org/maplibre-gl-js/docs/) & [Style Spec](https://maplibre.org/maplibre-style-spec/) | [Leaflet Reference](https://leafletjs.com/reference.html) | [protomaps-leaflet](https://github.com/protomaps/protomaps-leaflet) |
| **Rendering engine** | WebGL (GPU-accelerated) | 2D HTML5 `<canvas>` (CPU) | 2D HTML5 `<canvas>` tile renderer |
| **Pre-offset Route Strokes & Junction Curves** | Crisp GPU-tessellated lines (`line-cap: "round"`, `line-join: "round"`), smooth 60fps pan/zoom | Re-projects & redraws all visible paths in JS on zoom end; default `smoothFactor` (`0.5` polyline / `1.0` polygon) runs Douglas-Peucker and distorts tight curves unless set to `0` | Draws MVT tiles to Canvas per tile; no WebGL shaders |
| **Fractional zoom** | Native continuous float zoom; evaluates `line-width` expressions every frame | `zoomSnap < 1` scales the `<canvas>` via CSS 3D transforms during zoom (blurry until zoom end), then snaps/redraws | Tile-based Canvas scaling; integer zoom steps feel best |
| **Zoom-coupled stroke scaling** | Native `["interpolate", ["exponential", 2], ["zoom"], ...]` with `["get", "stroke-width"]` | Manual `zoomend` listener calling `setStyle()` on every layer (jerky during pinch/wheel zoom) | Custom JS paint rule callbacks per zoom |
| **PMTiles / MVT support** | First-class via `maplibregl.addProtocol("pmtiles", protocol.tile)` ([Protomaps MapLibre docs](https://docs.protomaps.com/pmtiles/maplibre)) | None natively (requires GeoJSON or third-party plugins) | First-class PMTiles reader, but custom JS styling API (not MapLibre Style Spec) |
| **Station labels & route shields (later scope)** | Built-in collision-aware `symbol` engine (`symbol-placement: "line"`, `icon-text-fit`, `text-allow-overlap` / `text-overlap`, `symbol-sort-key`) | No built-in collision engine; requires custom plugins or DOM markers | Basic Canvas label placement; much less expressive than MapLibre Style Spec |
| **Vector basemap interleaving** | Yes: insert transit layers below basemap road/place labels via `map.addLayer(layer, beforeId)` | No: raster basemaps are flat bitmaps (transit lines always cover basemap labels) | Limited to single Protomaps tile source styling |
| **Interactive inspection (`viewer/`)** | `queryRenderedFeatures()`, `setFilter()`, `setPaintProperty()`, feature-state hover/highlight | Per-feature `L.Path` click/tooltip bindings (simple for small GeoJSON, heavy at >10k features) | Minimal hit-testing / feature inspection |

### Why `jarrett`'s Pre-Offset Geometry Beats MapLibre Runtime `line-offset`

MapLibre Style Spec includes a `line-offset` paint property ([MapLibre Style Spec — `line-offset`](https://maplibre.org/maplibre-style-spec/layers/#line-offset)), which might tempt someone to skip pre-offsetting. **Do not replace `jarrett`'s pre-offset geometry with `line-offset`:**
- GPU `line-offset` shifts vertices along bisectors without global corridor topology; at acute bends or dense intersections it produces miter spikes, self-intersections, and pinched inner lanes ([MapLibre Style Spec — `line-join` / `line-miter-limit`](https://maplibre.org/maplibre-style-spec/layers/#line-miter-limit)).
- Large `line-offset` values push strokes outside tile buffers, causing hard clipping seams at tile boundaries.
- `jarrett`'s ILP corridor ordering, Edge Trimming, concentric circular arcs, C1 Bézier curves, and perpendicular Station Marker pills solve all of these geometrically in UTM. MapLibre then renders them as ordinary `line` (with `line-cap: "round"`, `line-join: "round"`) and `fill` + `line` (Station Markers) layers with zero `line-offset` needed.

---

## 4. MVT Quantization, Clipping, and Simplification Artifacts

### 4.1 Coordinate Quantization Math (`extent = 4096`)

In the [Mapbox Vector Tile 2.1 specification](https://github.com/mapbox/vector-tile-spec/tree/master/2.1), every geometry vertex is snapped to an integer grid `[0, extent]` (default `extent = 4096`, corresponding to Tippecanoe `--detail=12`).

At latitude $\phi$ and tile zoom $z_t$, a tile's ground width is:

$$W(z_t, \phi) = \frac{40{,}075{,}016.686 \cdot \cos\phi}{2^{z_t}}\text{ m}$$

When MapLibre GL JS renders tile $z_t$ at its native 512 px camera zoom ($z_{\text{cam}} = z_t$), 1 MVT unit equals:
- **Screen pixels:** $512 / 4096 = 0.125\text{ CSS px}$ (worst-case vertex quantization error $\pm 0.5\text{ unit} = \pm 0.0625\text{ CSS px}$).
- **Ground metres at $43.45^\circ\text{ N}$ (Waterloo / GTA):**

| Tile zoom $z_t$ (= MapLibre $z$) | Equivalent Leaflet/256 px zoom | Tile width (m) | 1 MVT unit at `extent=4096` (m) | 1 MVT unit at `extent=8192` (m) | Context in `jarrett` |
| --- | --- | --- | --- | --- | --- |
| `10` | `11` | `28,425 m` | `6.94 m` | `3.47 m` | Regional overview |
| `12` | `13` | `7,106 m` | `1.74 m` | `0.87 m` | Metrolinx (`examples/metrolinx.toml`): lane pitch `55.2 m` (`32` units), `min_radius = 120 m` (`69` units) |
| `14` | `15` | `1,777 m` | `0.43 m` | `0.22 m` | GRT (`jarrett.toml`): `1 px` gap = `3.47 m` (`8` units), lane pitch `13.9 m` (`32` units), `min_radius = 10 m` (`23` units) |
| `15` | `16` | `888 m` | `0.22 m` | `0.11 m` | High-zoom urban street detail |

**Key takeaway on quantization:**
- At native tile zoom ($z_{\text{cam}} \in [z_t, z_t + 1)$), `extent = 4096` has sub-pixel accuracy (`±0.0625 px` to `±0.125 px`) — **invisible** on parallel corridors and smooth curves.
- **Overzooming hazard:** If a user zooms past the source's `maxzoom` by $\Delta z$ levels, 1 MVT unit stretches to $0.125 \cdot 2^{\Delta z}\text{ CSS px}$:
  - $\Delta z = 1$: `0.25 px/unit` (imperceptible).
  - $\Delta z = 2$: `0.50 px/unit` (still clean).
  - $\Delta z = 3$: `1.00 px/unit` (stair-stepping and `±0.5 px` gap jitter become visible on tight `10 m` Junction Curves).
  - $\Delta z = 4$: `2.00 px/unit` (visibly jagged arcs and uneven parallel gaps).
- **Mitigation:**
  1. Generate tiles up to at least `max_display_zoom - 2` (for example, if urban zoom goes to MapLibre `z = 17`, emit tiles up to `z_t = 15`), **or**
  2. Use `--full-detail=13` (`extent = 8192`) for the highest zoom band, which halves quantization error (giving `0.50 px/unit` even at $\Delta z = 3$ overzoom) and maps 1:1 to MapLibre GL JS's internal `8192` tile coordinate space.

### 4.2 Tile Clipping & Buffer Width

Vector tiles clip geometries outside `[-buffer, extent + buffer]` ([MVT 2.1 Spec](https://github.com/mapbox/vector-tile-spec/tree/master/2.1)).
- Tippecanoe's default is `--buffer=5` (5 pixels on a 256 px tile = `80` MVT units at `extent = 4096`, or `10` CSS px on a 512 px MapLibre tile) ([felt/tippecanoe README](https://github.com/felt/tippecanoe)).
- **Risk for `jarrett`:** Thick routes (`6 px` at nominal zoom, up to `12 px` when scaled up within a Zoom Band) have a half-width of `6 px`, and **Station Markers** (especially elongated `along_route` pills) or future route shields can easily extend `15–30 px` across a tile edge. If a clipped line endpoint falls inside the visible margin or too close to the edge, `line-cap: "round"` can leave a visible seam or clipped stroke cap at the tile boundary.
- **Mitigation:** Set `--buffer=32` (in Tippecanoe 256-px units → `512` MVT units = `64` CSS px at 512 px tile size; or `--buffer=64` if large station pills/labels straddle tile edges). For `jarrett`'s modest feature count, the tile-size overhead of a 32-unit buffer is negligible.

### 4.3 Tile-Level Simplification & Feature Dropping

By default, Tippecanoe applies Douglas-Peucker line simplification, reduces tiny polygons (`< 4` square subpixels), and drops features when tiles exceed `500 KB` or `200,000` features ([felt/tippecanoe README](https://github.com/felt/tippecanoe)).
- **Why defaults break `jarrett`:** Independent Douglas-Peucker simplification on each parallel **Route Stroke** simplifies adjacent parallel lines at different vertices, causing uneven gaps and even self-crossings between adjacent routes. It also flattens smooth circular/Bézier **Junction Curves** into polygonal kinks and can delete or deform **Station Marker** pills.
- **Mitigation — exact safe Tippecanoe flags per Zoom Band:**
  ```bash
  tippecanoe \
    --output=band_z14.pmtiles \
    --layer=transit \
    --minimum-zoom=13 \
    --maximum-zoom=15 \
    --full-detail=12 \
    --low-detail=12 \
    --minimum-detail=12 \
    --buffer=32 \
    --no-line-simplification \
    --no-tiny-polygon-reduction \
    --no-tile-size-limit \
    --no-feature-limit \
    --drop-rate=1 \
    --force \
    band_z14.geojson
  ```
  *(Note: `--low-detail=12` ensures lower zooms within the band keep the full `4096` grid instead of Tippecanoe's default `--low-detail=12` dropping down if `--minimum-detail` triggers; bump to `13` on the highest band if heavy overzooming is expected.)*

### 4.4 Assembling Multiple Zoom Bands into One PMTiles Archive

Two clean patterns exist in Tippecanoe ([felt/tippecanoe README](https://github.com/felt/tippecanoe)):

1. **Per-band builds + `tile-join`:** Run `tippecanoe` once per Zoom Band with disjoint `[minzoom, maxzoom]` ranges (e.g., Band A `Z8–z10`, Band B `Z11–z12`, Band C `Z13–z15`), all writing to the same `--layer=transit` (or distinct layers `transit_z10`, `transit_z12`, `transit_z14`), then merge:
   ```bash
   tile-join --output=network.pmtiles --no-tile-size-limit --force \
     band_z10.pmtiles band_z12.pmtiles band_z14.pmtiles
   ```
2. **Single `tippecanoe` run via per-feature `tippecanoe` object:** Emit each band's features into newline-delimited GeoJSON (`GeoJSONSeq`) with top-level `"tippecanoe": {"minzoom": ..., "maxzoom": ..., "layer": "transit"}` on each Feature, and run `tippecanoe -P` once.

**Important styling subtlety when using a single `source-layer` (`transit`) vs. per-band `source-layer`s:**
- Because each Zoom Band has its own nominal layout zoom $z_0$ (which governs how `line-width` scales across fractional zooms, see §5), either:
  - **Option A (single `source-layer` + feature property `band_zoom`):** Store `band_zoom` (or `stroke_width_m` in ground metres!) on every feature, or use one style layer per Zoom Band filtered by `minzoom`/`maxzoom` on the MapLibre layer.
  - **Option B (per-band `source-layer`, e.g. `transit_b0`, `transit_b1`, `transit_b2`):** Each MapLibre style layer targets its band's `source-layer` with matching layer `minzoom`/`maxzoom` and its own exact `interpolate` base-2 width expression. This also allows cross-fading opacity across a 0.25-zoom overlap if desired (by overlapping tile zoom ranges by 1 zoom level at band boundaries).

---

## 5. Fractional Zoom & Client-Side Stroke-Width Expressions vs. Ground-Metre Offsets

### 5.1 The Zoom-Number Offset Trap (256 px vs. 512 px)

In `jarret/transitmap.py:83`:
```python
self.pixelSize = 156543.03392 * math.cos(latitude * math.pi / 180.) / (2. ** style.zoom)
```
Here `156543.03392 = 2π × 6,378,137 / 256` — the **256 px Web Mercator** formula (used by Leaflet and raster OSM tiles).

MapLibre GL JS uses **512 px tiles** ([MapLibre GL JS / OpenMapTiles zoom convention](https://maplibre.org/maplibre-style-spec/sources/#vector)). At camera zoom $z_{\text{ML}}$, a tile is 512 CSS px wide, so the ground resolution is:

$$\text{m/px}(z_{\text{ML}}, \phi) = \frac{156543.03392 \cdot \cos\phi}{2^{z_{\text{ML}} + 1}}$$

Therefore:
$$z_{\text{ML}} = z_{256} - 1$$

GRT's `style.zoom = 15` (`3.47 m/px`) renders at 1:1 pixel scale at **MapLibre `z = 14.0`**. Metrolinx's `style.zoom = 13` (`13.8 m/px`) renders at 1:1 pixel scale at **MapLibre `z = 12.0`**.

### 5.2 Geometry vs. Stroke-Width Scaling Across Fractional Zoom

Suppose a Zoom Band was laid out at nominal MapLibre zoom $z_0$ with nominal stroke width $w_0$ (CSS px) and gap $g_0$ (CSS px). Because `jarrett` bakes the centerline offset $d_{\text{m}} = (w_0 + g_0) \cdot \text{pixelSize}(z_0)$ into the ground geometry, the on-screen centerline separation at any continuous camera zoom $z$ is:

$$d_{\text{px}}(z) = (w_0 + g_0) \cdot 2^{z - z_0}$$

Comparing client-side `line-width` policies:

1. **Constant pixel width** ($w(z) = w_0$, as in current Leaflet `viewer/static/app.js`):
   - **Below $z_0$:** Lines collide as soon as $d_{\text{px}}(z) \le w_0$, i.e. $z \le z_0 - \log_2\!\left(1 + g_0/w_0\right)$. For `thickness = 3, spacing = 1`, strokes **touch and overlap at $z = z_0 - 0.415$** (less than half a zoom level!).
   - **Above $z_0$:** Gaps explode exponentially ($g(z) = (w_0 + g_0)2^{z-z_0} - w_0$; at $z_0 + 1$, a `1 px` gap becomes `5 px` beside `3 px` lines).

2. **Ground-locked exponential base-2 scaling** ($w(z) = w_0 \cdot 2^{z - z_0}$):
   - Uses a MapLibre composite zoom + data expression ([MapLibre Style Spec — `interpolate` & composite expressions](https://maplibre.org/maplibre-style-spec/expressions/#interpolate)):
     ```json
     "line-width": [
       "interpolate",
       ["exponential", 2],
       ["zoom"],
       13, ["*", ["get", "stroke-width"], 0.5],
       14, ["get", "stroke-width"],
       15, ["*", ["get", "stroke-width"], 2.0]
     ]
     ```
   - At **every** fractional zoom $z \in [13, 15]$, both stroke width and inter-route gap scale identically by $2^{z - z_0}$: **zero overlap below $z_0$, zero exploded gaps above $z_0$**, and **exact alignment with Station Marker polygon fills** (whose planar UTM polygon geometry also scales by $2^{z - z_0}$).
   - **Station Marker outlines** (`line` layer on the polygon boundary) should use the same `exponential` base-2 expression (optionally clamped at a minimum `1 px`) so outlines stay proportional to the pill fill.
   - **Practical Zoom Band span:** Because $2^{z - z_0}$ doubles screen thickness per zoom level, a single Zoom Band looks visually balanced across **1 to 2 zoom levels** (e.g., $[z_0 - 0.5, z_0 + 0.5]$ gives $0.71\times$ to $1.41\times$ nominal width; $[z_0 - 1, z_0 + 1]$ gives $0.5\times$ to $2.0\times$ nominal width). Beyond ~2 zoom levels, lines become either hairlines or bloated ribbons, which is exactly why `jarrett` switches to the next Zoom Band's re-laid-out `MapScene`.

3. **Collision-safe envelope (for gentle dampening above $z_0$):**
   - If slightly thinner lines are desired at the top of a band (e.g., overzooming the highest urban band from $z_0 = 14$ to $z = 17$), `line-width` may grow slower than $2^{z - z_0}$ (e.g., `["exponential", 1.5]` or clamping above $z_0 + 1$) without ever causing overlap—only widening the gap slightly at street-level zoom, where seeing the underlying street basemap between routes is actually desirable.
   - Below $z_0$, `line-width` must stay $\le w_0 \cdot 2^{z - z_0}$ (up to $(w_0 + g_0)2^{z - z_0}$ before touching) to guarantee zero overlap.

---

## 6. Static Hosting Ergonomics & Local `viewer/` Support

### 6.1 Static Hosting (Production)

PMTiles requires **only** static file serving with HTTP `Range` (`206 Partial Content` + `Accept-Ranges: bytes`) and, if hosted cross-origin, CORS exposing `Accept-Ranges`, `Content-Range`, and `Content-Length` ([Protomaps Cloud Storage docs](https://docs.protomaps.com/pmtiles/cloud-storage)):
- **Cloudflare R2 / Pages, AWS S3 + CloudFront, GCS, Netlify, Vercel:** Native `Range` support; straightforward CORS header config.
- **GitHub Pages:** Supports HTTP `Range` requests out of the box for same-origin static assets (subject to standard repo/file size limits; well within limits for urban/regional transit `.pmtiles` files of 1–20 MB).
- **Zero backend server required** in all cases.

### 6.2 Local `viewer/server.py` Ergonomics

- **Gotcha:** Python's standard library `http.server.SimpleHTTPRequestHandler` ignores the `Range` header and returns `200 OK` with the full file ([Python `http.server` docs](https://docs.python.org/3/library/http.server.html)), which causes the `pmtiles` JS client to fail or re-download the entire archive on every range request.
- **Zero-dependency fix:** `viewer/server.py` already subclasses `BaseHTTPRequestHandler` directly (no third-party dependencies). Adding a ~30-line `Range: bytes=start-end` parser on the `.pmtiles` endpoint (returning `206 Partial Content`, `Accept-Ranges: bytes`, `Content-Range`, `Content-Length`, and `ETag`/`Last-Modified` for auto-reload) keeps `viewer/` 100% stdlib Python and preserves all existing `/api/issues`, auto-reload, and drag-and-drop workflows.
- Alternatively, for standalone PMTiles testing without `viewer/`, Protomaps ships `pmtiles serve` ([Protomaps CLI](https://docs.protomaps.com/pmtiles/cli)).

---

## 7. Readiness for Later-Scope Cartographic Layers

Evaluating how **MapLibre GL JS + PMTiles/MVT** supports the deferred items in `#13`:

1. **Station name labels & collision avoidance:**
   - Emit station label points (e.g., pill centroids or offset anchor points) in a dedicated `stations_labels` MVT layer with priority metadata (`station_rank`, `routes`).
   - MapLibre's `symbol` layer natively handles real-time collision avoidance (`text-allow-overlap: false` / `text-overlap: "never"`), priority ordering (`symbol-sort-key`), automatic multi-position placement (`text-variable-anchor: ["right", "left", "top", "bottom"]`), and zoom-dependent filtering ([MapLibre Style Spec — Symbol Layer](https://maplibre.org/maplibre-style-spec/layers/#symbol)).
2. **Route shields & line badges:**
   - MapLibre's `symbol` layer with `symbol-placement: "line"`, `symbol-spacing` (e.g. `250`–`400 px`), `icon-text-fit: "both"`, and `text-rotation-alignment: "viewport"` places upright route shields along **Route Strokes** automatically, deduplicating crowded corridors via collision boxes ([MapLibre Style Spec — `symbol-placement` & `icon-text-fit`](https://maplibre.org/maplibre-style-spec/layers/#layout-symbol-symbol-placement)).
   - Tip: Long merged **Corridor** polylines (or dedicated shield-anchor lines) place shields much more cleanly than short fragmented segments; `jarrett` can emit a lightweight `route_shields` line layer or rely on MVT tile-level line merging where appropriate.
3. **Basemap pairing & styling:**
   - With a vector basemap (e.g., Protomaps Basemaps `.pmtiles`, OpenFreeMap, or CARTO vector styles), MapLibre lets `jarrett` insert its transit layers **below** the basemap's road/neighborhood/city label layers (`map.addLayer(transitLayer, firstLabelLayerId)`) and dim/hide conflicting basemap transit layers. This is impossible with Leaflet raster basemaps.

---

## 8. Handoff Notes for Map #13 Downstream Tickets

- **Zoom convention decision:** Explicitly standardize Zoom Band definitions on **MapLibre 512 px zoom** (and document the `z_256 = z_512 + 1` relationship to existing single-scale `style.zoom`), or convert internally at export time.
- **Zoom Band spacing:** Ground-locked `exponential` base-2 width scaling keeps strokes crisp and collision-free over **1–2 zoom levels per band**, suggesting Zoom Bands spaced roughly 1.5–2 zooms apart (e.g., regional `z8`, `z10`, `z12`; urban `z12`, `z14`, `z15+`).
- **Packager choice (`tippecanoe` vs. pure Python):** Both target the exact same PMTiles v3 / MVT 2.1 contract; implementation can start with `tippecanoe` (fastest validation) and optionally add a pure-Python `mapbox-vector-tile` + `pmtiles.writer` backend if zero external binary dependencies is prioritized.

---

## Sources

- **MapLibre GL JS & Style Specification:**
  - Expressions (`interpolate`, `exponential`, composite zoom+data): <https://maplibre.org/maplibre-style-spec/expressions/>
  - Layer properties (`line-width`, `line-offset`, `line-join`, `line-cap`, `line-miter-limit`, `symbol-placement`, `icon-text-fit`, `text-allow-overlap`): <https://maplibre.org/maplibre-style-spec/layers/>
  - Sources (`vector`, `geojson`, `maxzoom`, `buffer`, `tolerance`): <https://maplibre.org/maplibre-style-spec/sources/>
  - MapLibre GL JS API (`addProtocol`, `queryRenderedFeatures`): <https://maplibre.org/maplibre-gl-js/docs/API/>
- **Protomaps & PMTiles:**
  - PMTiles v3 Specification: <https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md>
  - PMTiles + MapLibre GL JS (`addProtocol`): <https://docs.protomaps.com/pmtiles/maplibre>
  - Static Cloud Storage, HTTP Range Requests & CORS: <https://docs.protomaps.com/pmtiles/cloud-storage>
  - Protomaps Python library (`pmtiles.writer`): <https://github.com/protomaps/PMTiles/tree/main/python>
  - `protomaps-leaflet`: <https://github.com/protomaps/protomaps-leaflet>
- **Mapbox Vector Tile (MVT) & Tile Builders:**
  - Mapbox Vector Tile Specification 2.1: <https://github.com/mapbox/vector-tile-spec/tree/master/2.1>
  - `felt/tippecanoe` README (`--no-line-simplification`, `--no-tiny-polygon-reduction`, `--no-tile-size-limit`, `--no-feature-limit`, `--buffer`, `--full-detail`, `tile-join`, per-feature `tippecanoe` GeoJSON object, `.pmtiles` output): <https://github.com/felt/tippecanoe>
  - `tilezen/mapbox-vector-tile`: <https://github.com/tilezen/mapbox-vector-tile>
  - GDAL/OGR PMTiles & MVT Vector Drivers: <https://gdal.org/en/stable/drivers/vector/pmtiles.html> and <https://gdal.org/en/stable/drivers/vector/mvt.html>
- **Leaflet & Python Standard Library:**
  - Leaflet Reference (`L.Canvas`, `Path.smoothFactor`, `Map.zoomSnap`): <https://leafletjs.com/reference.html>
  - Python `http.server` documentation: <https://docs.python.org/3/library/http.server.html>
- **Repository primary sources:**
  - `GLOSSARY.md`, `docs/architecture.md`, `jarrett.toml`, `examples/metrolinx.toml`, `jarret/transitmap.py`, `viewer/server.py`, `viewer/static/app.js`.
