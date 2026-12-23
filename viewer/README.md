# Jarrett Map Viewer

A lightweight, zero-build, zero-Python-dependency local HTTP server (with byte-range support) and interactive **MapLibre GL JS** (`5.24.2`) + **pmtiles** (`4.3.0`) viewer for inspecting multi-zoom `.pmtiles` archives (paired with `.overlay.json`) and single-band `.geojson` exports (defaults to `test.geojson` in the repo root).

## Quick Start

```bash
# Serve the configured multi-zoom PMTiles archive + overlay spec (jarrett.toml)
python3 viewer/server.py --config jarrett.toml --open

# Or serve a PMTiles archive directly (auto-loads <name>.overlay.json beside it)
python3 viewer/server.py grt.pmtiles --open

# Or serve the single-band test.geojson (default)
python3 viewer/server.py --open
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (`--open` launches it automatically).

## Options

```bash
python3 viewer/server.py [FILE | --config PATH] [--host 127.0.0.1] [--port 8000] [--carto-key-file PATH] [--issues-dir PATH] [--open]
```

Examples:

```bash
# Serve the Metrolinx PMTiles output configured in examples/metrolinx.toml
python3 viewer/server.py --config examples/metrolinx.toml --open

# Serve externally on a remote server
python3 viewer/server.py --config jarrett.toml --host 0.0.0.0 --port 8000

# Serve a specific archive or GeoJSON file on port 8080
python3 viewer/server.py path/to/map.pmtiles --port 8080 --open
```

When `--config` is passed, `viewer/server.py` prefers `[output].pmtiles` (with `[output.overlay].path` or `<pmtiles>.overlay.json`) over `[output].geojson`.

## HTTP Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /` & `/static/*` | Viewer HTML, CSS, `app.js`, and zero-dependency `jarrett-overlay.js`. |
| `GET /api/meta` | Active mode (`pmtiles` or `geojson`), file metadata, `etag`, config/overlay paths, and issue statuses. |
| `GET/HEAD /api/pmtiles` | Streams the `.pmtiles` archive with HTTP `Range` (`206 Partial Content`), `Accept-Ranges: bytes`, `ETag`, `Last-Modified`, `If-None-Match`, and `If-Range`. |
| `GET /api/overlay` | Serves the `.overlay.json` MapLibre overlay spec in `pmtiles` mode. |
| `GET /api/geojson` | Serves the target `.geojson` file in `geojson` mode. |
| `GET/POST/PATCH/DELETE /api/issues[/{id}]` | Reads and updates flagged map issues in `map_issues/` (including optional `zoom` and `band`). |
| `GET /api/tiles/carto/...` | Optional server-side proxy for CARTO raster basemaps (keeps `CARTO_API_KEY` out of the browser). |

## Basemaps & CARTO API Key

The viewer defaults to the hosted zero-key **OpenFreeMap Positron** vector basemap, and also offers **OpenFreeMap Dark**, **OpenFreeMap Liberty**, **OpenStreetMap (Raster)**, **None (Blank Canvas)**, and optional server-proxied **CARTO** raster presets (`Positron`, `Voyager`, `Dark Matter`).

To enable the CARTO raster presets without committing credentials or exposing them to the browser, supply `CARTO_API_KEY` via (checked in priority order):

1. `--carto-key-file ~/.config/carto_api_key`
2. Environment variable `export CARTO_API_KEY="your-key-here"`
3. Gitignored `.env` file (`viewer/.env` or repo-root `.env`)

## Features

- **Zoom Band HUD**: Shows the live MapLibre 512 px zoom level, active **Zoom Band** (and its **Reference Zoom**), and an `overzoom` indicator above `max_tile_zoom`.
- **Basemap Interleaving & Layering**: Composed through `viewer/static/jarrett-overlay.js`, splicing `routes` → `stations` below basemap place labels, moving basemap street names below transit, hiding redundant basemap transit POIs (keeping railway lines) and highway road shields, and placing `shields` → `labels` on top.
- **Display Controls**: Defaults to **Original Styled Colors** (plus **Distinct Color by Route** and **Highlight by Stroke Width**), with toggles for curves & corners, legacy junction debug colors, stations, station labels, **Route Shields**, basemap transit POIs, line width scale, and opacity.
- **Route Filtering**: Reads the route catalog directly from PMTiles metadata (or GeoJSON features), with search, individual toggles, and `only` isolation.
- **Feature Inspector**: Tolerance-box click selection with an overlap picker when multiple **Route Strokes**, **Junction Curves**, **Station Markers**, **Route Shields**, or labels overlap.
- **Live Reload & Drag-and-Drop**: Cache-busting reload and 2-second auto-reload polling (`ETag`/`mtime`), plus drag-and-drop for local `.pmtiles` archives and `.geojson` files.
- **Map Issue Flagging & Triage**: Click **+ Flag Map Issue** to draw a bounding box (or capture the current view) into gitignored `map_issues/`, storing the affected map/config, bbox, `zoom`, `band`, description, comments, `classification`, `github_issue`, and `status`. Clicking **Zoom** on a saved issue restores its bounding box and zoom level.

## Standalone Static Hosting

A generated `.pmtiles` archive, its `.overlay.json` spec, and `viewer/static/jarrett-overlay.js` require **no live tile server** and can be deployed directly to any static host that supports HTTP byte-range requests (GitHub Pages, Cloudflare Pages, S3/R2, nginx, etc.):

```html
<!DOCTYPE html>
<html>
<head>
  <link rel="stylesheet" href="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.css" />
  <style>html, body, #map { margin: 0; height: 100%; }</style>
</head>
<body>
  <div id="map"></div>
  <script src="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"></script>
  <script src="https://unpkg.com/pmtiles@4.3.0/dist/pmtiles.js"></script>
  <script src="./jarrett-overlay.js"></script>
  <script>
    (async () => {
      JarrettOverlay.registerPmtilesProtocol(maplibregl, pmtiles);
      const spec = await fetch("./grt.overlay.json").then((r) => r.json());
      const basemap = await fetch(spec.default_basemap).then((r) => r.json());
      const style = JarrettOverlay.composeStyle(basemap, spec, {
        theme: "light",
        pmtilesUrl: new URL(spec.pmtiles, location.href).href,
      });
      const map = new maplibregl.Map({ container: "map", style, bounds: spec.bounds });
      map.on("load", () => JarrettOverlay.registerShieldSprite(map));
    })();
  </script>
</body>
</html>
```

> **Note:** On CORS-protected cross-origin buckets, expose `Accept-Ranges`, `Content-Range`, `Content-Length`, and `ETag` headers and allow the `Range` request header. Also keep `pmtilesUrl` on the same host (or CORS-enabled) relative to the page URL.
