# Agent Guidelines

- Work in small atomic commits.
- Avoid raw numeric literals in equations unless they are `0` or (for incrementing/decrementing) `1`; extract descriptively named constants and document their role and origin.

## Updating `test.geojson` and Multi-Zoom Outputs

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
3. Audit `test.geojson` (scale-aware via `jarrett.pixel_size` metadata, or override with `--reference-zoom`) and verify no new severe anomalies (`self_intersect`, `tortuous`, `sharp_bend`, `endpoint_reversal`, `asymmetric_y_radius`, `unshifted_station_interline`, `crammed_station_approach`) were introduced:
   ```bash
   .venv/bin/python -m jarret.audit test.geojson
   ```
4. Check station approaches in **every** Zoom Band (`test.geojson` holds only the finest one). This writes no files, and exits with status 1 if routes overlap where they enter a station:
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
