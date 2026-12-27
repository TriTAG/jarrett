# Performance Profiling & Optimization

Playbook for diagnosing and optimizing slow map builds or audits (especially regional configs like `examples/metrolinx.toml`) without altering map behaviour.

## 1. Capture a baseline

Before editing code:

1. Run the target build and `jarret.audit` **without** `cProfile` (or record per-stage wall-clock timings) and save the baseline GeoJSON to `/tmp/`.
2. Record the baseline `jarret.audit` summary (`total_features`, `severe_count`, `counts`) and `total crossings objective` from `sort_routes`.

Done when you have both wall-clock stage timings and baseline audit counts to compare against.

## 2. Profile hotspots

1. Run `cProfile` against the target band (e.g. `examples/metrolinx.toml --band street`) — or enable `cProfile` only around the slow stage(s) identified in step 1 — and inspect the top cumulative and internal (`tottime`) functions.
2. Separate Python-overhead inflation from native/C time (`shapely`, `scipy`, subprocess `waitpid`): `cProfile` inflates pure-Python loops ~1.5–2× while leaving C/solver calls near wall-clock.

Done when the top bottlenecks accounting for the majority of runtime are identified down to specific functions and call counts.

## 3. Optimize without altering behaviour

Apply fixes in small, atomic commits ordered by largest impact first:

- Check cheap spatial filters (`geom.bounds`, squared scalar distance) before O(N) scans or GEOS calls.
- Vectorize per-vertex or per-edge loops with Shapely 2.0 ufuncs (`shapely.distance`, `shapely.line_locate_point`, `shapely.line_interpolate_point`, `shapely.get_coordinates`) and `shapely.STRtree`.
- Cache invariant per-pass snapshots (keyed by edge, trim values, and `id(geom)`) when multiple resolution passes re-read mostly unchanged geometry.
- When restricting iterative graph passes to dirty edges, filter `graph.edges` in place (`if key not in dirty: continue`) so tie-breaking and edge-collapse order remain deterministic.
- Keep `scipy.optimize.milp` / `linprog` formulations mathematically equivalent to the original objective and constraints; equally-weighted route-ordering ties may flip between solvers, and faster solvers may find strictly better optima where a previous solver hit its time limit.

Done when every targeted bottleneck has a clean, minimal change and `ruff check .` passes.

## 4. Verify parity and report apples-to-apples savings

1. Re-run the target build **unprofiled** and compare per-stage wall-clock timings against the unprofiled baseline (never compare a `cProfile` baseline directly against an unprofiled optimized run without noting the `cProfile` overhead).
2. Confirm `jarret.audit` feature counts and severe anomalies match the baseline (modulo equally-weighted route-ordering ties).
3. Run the full verification suite:
   ```bash
   .venv/bin/pytest
   .venv/bin/ruff check .
   node viewer/test_overlay.js
   .venv/bin/python -m jarret.jarrett --output test.geojson
   .venv/bin/python -m jarret.audit test.geojson
   .venv/bin/python -m jarret.jarrett --audit-stations
   ```

Done when all checks pass, `--audit-stations` exits 0 across every Zoom Band, and before/after timings are recorded.
