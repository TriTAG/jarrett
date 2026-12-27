# Contributing to Jarrett

## Pull request flow

`main` is protected: changes land only through pull requests, and direct pushes are blocked.

1. Branch from an up-to-date `main`:
   ```bash
   git switch main && git pull
   git switch -c my-change
   ```
2. Make small, atomic commits.
3. Before pushing, run the checks CI will run:
   ```bash
   pip install -e ".[test,lint]"
   ruff check .
   pytest
   ```
   If your change affects map generation, geometry or styling, also regenerate and audit `test.geojson` (see `AGENTS.md`).
4. Push the branch and open a pull request against `main`.
5. The `checks (3.11)` and `checks (3.13)` CI checks (lint + tests on each Python version) must pass before merging. `checks (3.13)` also builds the GRT map from the archived feeds in [`testdata/grt/`](testdata/grt/README.md) and audits its station approaches (`jarrett --audit-stations`).
6. Merge once both checks are green. Repository admins can force-merge a PR if needed.

Note: Jarrett depends on [network-topology](https://github.com/TriTAG/network-topology); CI installs it from its `main` branch.
