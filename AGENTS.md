# Agent Guidelines

- Work in small atomic commits.

## Updating `test.geojson`

After making changes that affect map generation, geometry, or styling:

1. Run the test suite:
   ```bash
   .venv/bin/pytest
   ```
2. Regenerate `test.geojson` (using the cached topology pickle and local GTFS feeds if available, or a full run):
   ```bash
   .venv/bin/python -m jarret.jarrett --output test.geojson
   ```
