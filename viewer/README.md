# GeoJSON Map Viewer

A lightweight, zero-dependency local web server and interactive Leaflet map viewer for inspecting GeoJSON transit maps (defaults to `test.geojson` in the repo root).

## Quick Start

```bash
python3 viewer/server.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (or pass `--open` to launch it automatically).

## Options

```bash
python3 viewer/server.py [FILE | --config PATH] [--host 127.0.0.1] [--port 8000] [--carto-key-file PATH] [--issues-dir PATH] [--open]
```

Examples:

```bash
# Default: serves test.geojson on http://127.0.0.1:8000
python3 viewer/server.py

# Serve the GeoJSON output configured in a jarrett TOML file
python3 viewer/server.py --config examples/metrolinx.toml

# Serve externally on a remote server
python3 viewer/server.py --host 0.0.0.0 --port 8000

# Serve a different GeoJSON file on port 8080 and open the browser
python3 viewer/server.py path/to/other.geojson --port 8080 --open
```

## CARTO Basemap API Key (Kept Out of Git & Browser)

CARTO raster basemaps (`Positron`, `Voyager`, `Dark Matter`) require an API key from [carto.com/basemaps/apikey](https://carto.com/basemaps/apikey/). Without a key, the viewer automatically defaults to OpenStreetMap.

When a key is configured, `viewer/server.py` proxies CARTO tile requests server-side (`/api/tiles/carto/...`) so the key is **never committed to git and never exposed to the browser**.

Supply the key using any of these methods (checked in priority order):

1. **Key file outside the repo** (recommended on servers):
   ```bash
   chmod 600 ~/.config/carto_api_key
   python3 viewer/server.py --carto-key-file ~/.config/carto_api_key
   ```
2. **Environment variable**:
   ```bash
   export CARTO_API_KEY="your-key-here"
   python3 viewer/server.py
   ```
3. **Gitignored `.env` file** (`viewer/.env` or repo-root `.env`, see `viewer/.env.example`):
   ```bash
   cp viewer/.env.example viewer/.env
   # Edit viewer/.env and set CARTO_API_KEY=...
   python3 viewer/server.py
   ```

## Features

- **Smooth Canvas Rendering**: Uses Leaflet's HTML5 Canvas renderer for responsive pan/zoom on large GeoJSON files.
- **Basemap Switcher**: Switch between CartoDB Positron (Light), Voyager, Dark Matter, OpenStreetMap, or a blank canvas.
- **Color Modes**: View distinct deterministic colors per `route`, the GeoJSON's original `stroke` colors, or color-coded `stroke-width` frequency tiers, plus a debug toggle to highlight curves & corners in their legacy distinct colors.
- **Route Filtering**: Search routes, toggle individual routes or junction/unlabelled segments, or click `only` to isolate a single route.
- **Feature Inspector**: Click any line/point to highlight it and inspect all properties and vertex count.
- **Live Reload & Drag-and-Drop**: Reload the GeoJSON file on demand, enable 2-second auto-reload polling on file modification, or drag and drop any local `.geojson` file onto the map.
- **Map Issue Flagging & Triage**: Click **+ Flag Map Issue** to draw a bounding box on the map (or capture the current viewport) and save a JSON record into the git-ignored `map_issues/` folder (override with `--issues-dir`). Each record stores the affected map/config, description, bounding box, comments, `classification` (initially `null`), `github_issue` (initially `null`), and `status` (`new`, `classified`, `in-progress`, `in review`, `accepted`). Browse issues in the **Issues** sidebar tab, toggle displaying their bounding boxes on the map, filter by text, status, map/config, classification, or GitHub link, and edit status/classification/GitHub links or add comments in-place.
