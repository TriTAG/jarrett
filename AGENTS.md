# Agent Guidelines

- Work in small atomic commits.

## Updating `e2e_test.geojson`

After making changes that affect map generation, geometry, or styling:

1. Run the test suite:
   ```bash
   .venv/bin/pytest
   ```
2. Regenerate `test.geojson` (using the cached topology pickle and local GTFS feeds if available, or a full run):
   ```bash
   .venv/bin/python -m jarret.jarrett --output test.geojson
   ```
3. Copy the updated output to `/home/mboos/dev/e2e_test.geojson`:
   ```bash
   cp /home/mboos/dev/jarrett/test.geojson /home/mboos/dev/e2e_test.geojson
   ```
