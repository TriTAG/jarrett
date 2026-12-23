# Agent Guidelines

- Work in small atomic commits.
- Avoid raw numeric literals in equations unless they are `0` or (for incrementing/decrementing) `1`; extract descriptively named constants and document their role and origin.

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
3. Audit `test.geojson` and verify no new severe anomalies (`self_intersect`, `tortuous`, `sharp_bend`, `endpoint_reversal`, `asymmetric_y_radius`, `unshifted_station_interline`) were introduced:
   ```bash
   .venv/bin/python -m jarret.audit test.geojson
   ```

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`TriTAG/jarrett`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.
