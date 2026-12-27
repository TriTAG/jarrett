# Agent Guidelines

- Work in small atomic commits.
- Avoid raw numeric literals in equations unless they are `0` or (for incrementing/decrementing) `1`; extract descriptively named constants and document their role and origin.

## Performance Defaults

Apply these habits by default in geometry, graph, and classification loops so regional maps (e.g. Metrolinx) stay fast without premature micro-optimization:

- **Bound before scanning:** Filter candidates by `geom.bounds` and scalar distance thresholds before calling O(N) lookups or GEOS operations (`.distance()`, `.intersection()`, `.project()`).
- **Batch with Shapely 2.0:** Use `shapely.get_coordinates`, `shapely.points`, `shapely.distance`, `shapely.line_locate_point`, `shapely.line_interpolate_point`, and `shapely.STRtree` for multi-point or multi-edge geometry work.
- **Keep scalar 2D ops lightweight:** Index `geom.coords[0]` / `geom.coords[-1]` directly for endpoints, and use `math.hypot(dx, dy)` (or squared distance) for single 2D points.
- **Solve LP/MILP in-process:** Use `scipy.optimize.linprog` / `scipy.optimize.milp` (HiGHS) over sparse `csc_matrix` constraints.
- **Preserve graph iteration order:** When skipping unchanged items with a dirty set in iterative graph passes, filter `for edge in graph.edges: if key not in dirty: continue` rather than iterating an unordered `set`.

## Updating `test.geojson` and Multi-Zoom Outputs

Generated `*.geojson` maps are ignored by git; do not commit them.

After making changes that affect map generation, geometry, overlay specs, viewer code, or styling:

1. Run the test suite, linter, and (when touching `viewer/` or `overlay.py`) overlay composer checks:
   ```bash
   .venv/bin/pytest
   .venv/bin/ruff check .
   node viewer/test_overlay.js
   ```
2. Regenerate `test.geojson` (reusing cached `.topology_cache/` and `.gtfs_cache/` artifacts if available, or passing `--refresh` to re-download remote feeds):
   ```bash
   .venv/bin/python -m jarret.jarrett --output test.geojson
   ```
   Pass `--band <name>` to target a specific Zoom Band for single-band GeoJSON export, or build the full multi-zoom PMTiles archive and `.overlay.json` spec with:
   ```bash
   .venv/bin/python -m jarret.jarrett --output grt.pmtiles
   ```
3. Audit `test.geojson` (scale-aware via `jarrett.pixel_size` metadata, or override with `--reference-zoom`) and verify no new severe anomalies (`self_intersect`, `tortuous`, `sharp_bend`, `endpoint_reversal`, `asymmetric_y_radius`, `unshifted_station_interline`, `crammed_station_approach`) were introduced compared with a build of `main`:
   ```bash
   .venv/bin/python -m jarret.audit test.geojson
   ```
4. Check station approaches in **every** Zoom Band (`test.geojson` holds only the finest one). This writes no files, and exits with status 1 if routes overlap where they enter a station. CI runs it too, against the archived feeds in `testdata/grt/`:
   ```bash
   .venv/bin/python -m jarret.jarrett --audit-stations
   ```

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`TriTAG/jarrett`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Performance profiling

Profiling a slow map build or audit, optimizing pipeline stages, or verifying parity after performance changes. See `docs/agents/performance.md`.
