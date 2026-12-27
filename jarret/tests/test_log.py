"""Tests for jarret.log and CLI logging controls."""

from __future__ import annotations

import io
import logging
import re

import gtfs_kit as gk
import pandas as pd
import pytest

from jarret.jarrett import main, parse_args
from jarret.log import (
    LOG_LEVEL_ENV_VAR,
    PACKAGE_LOGGER_NAME,
    band_log_context,
    configure_logging,
    current_band_context,
    format_duration,
    log_stage,
    resolve_log_level,
)

_WALL_CLOCK_RE = re.compile(r"^\d{2}:\d{2}:\d{2} ")


def test_resolve_log_level_precedence_and_validation():
    assert resolve_log_level(env={}) == logging.INFO
    assert resolve_log_level(verbose=True, env={}) == logging.DEBUG
    assert resolve_log_level(quiet=True, env={}) == logging.WARNING
    assert resolve_log_level("error", env={}) == logging.ERROR
    assert resolve_log_level(env={LOG_LEVEL_ENV_VAR: "debug"}) == logging.DEBUG
    assert resolve_log_level(quiet=True, env={LOG_LEVEL_ENV_VAR: "debug"}) == logging.WARNING
    assert resolve_log_level("info", env={LOG_LEVEL_ENV_VAR: "error"}) == logging.INFO

    with pytest.raises(ValueError, match="Unknown log level"):
        resolve_log_level("loud", env={})
    with pytest.raises(ValueError, match=LOG_LEVEL_ENV_VAR):
        resolve_log_level(env={LOG_LEVEL_ENV_VAR: "trace"})


def test_format_duration():
    assert format_duration(0.0) == "0.00s"
    assert format_duration(0.25) == "0.25s"
    assert format_duration(1.0) == "1.0s"
    assert format_duration(12.34) == "12.3s"
    assert format_duration(75.5) == "1m 15.5s"


def test_configure_logging_wall_clock_band_context_and_idempotency():
    buf = io.StringIO()
    configure_logging(logging.DEBUG, stream=buf)
    # Calling configure_logging again replaces the CLI handler instead of duplicating lines.
    buf2 = io.StringIO()
    pkg_logger = configure_logging(logging.DEBUG, stream=buf2)
    cli_handlers = [h for h in pkg_logger.handlers if getattr(h, "_jarrett_cli_handler", False)]
    assert len(cli_handlers) == 1

    child = logging.getLogger(f"{PACKAGE_LOGGER_NAME}.test_child")
    assert current_band_context() is None
    child.info("Top-level milestone")
    with band_log_context("fine"):
        assert current_band_context() == "fine"
        child.debug("Detailed step")
        child.warning("Heads up")
        with band_log_context("coarse"):
            assert current_band_context() == "coarse"
            child.info("Nested band")
        assert current_band_context() == "fine"
    assert current_band_context() is None

    assert buf.getvalue() == ""
    lines = buf2.getvalue().strip().splitlines()
    assert len(lines) == 4
    for line in lines:
        assert _WALL_CLOCK_RE.match(line), f"Expected wall-clock timestamp in {line!r}"
    assert "INFO" not in lines[0]
    assert lines[0].endswith("Top-level milestone")
    assert "DEBUG [fine] Detailed step" in lines[1]
    assert "WARNING [fine] Heads up" in lines[2]
    assert "[coarse] Nested band" in lines[3]


def test_log_stage_emits_start_and_optional_done_with_duration():
    buf = io.StringIO()
    configure_logging(logging.INFO, stream=buf)
    child = logging.getLogger(f"{PACKAGE_LOGGER_NAME}.stage_test")

    with log_stage(child, "[1/2] Loading...") as stage:
        stage.detail = "Loaded 5 items"

    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 2
    assert "[1/2] Loading..." in lines[0]
    assert "Loaded 5 items (" in lines[1]


def test_parse_args_logging_flags_and_mutual_exclusion():
    assert parse_args([]).log_level is None
    assert parse_args(["-v"]).verbose is True
    assert parse_args(["--verbose"]).verbose is True
    assert parse_args(["-q"]).quiet is True
    assert parse_args(["--quiet"]).quiet is True
    assert parse_args(["--log-level", "debug"]).log_level == "debug"

    with pytest.raises(SystemExit):
        parse_args(["-v", "-q"])
    with pytest.raises(SystemExit):
        parse_args(["--log-level", "info", "-v"])


def _write_minimal_gtfs_zip(tmp_path) -> str:
    feed = gk.Feed(
        dist_units="m",
        agency=pd.DataFrame(
            [
                {
                    "agency_id": "a1",
                    "agency_name": "Test Transit",
                    "agency_url": "https://example.com",
                    "agency_timezone": "America/Toronto",
                }
            ]
        ),
        routes=pd.DataFrame(
            [
                {
                    "route_id": "r1",
                    "agency_id": "a1",
                    "route_short_name": "1",
                    "route_long_name": "Main",
                    "route_type": 3,
                    "route_color": "0055AA",
                }
            ]
        ),
        trips=pd.DataFrame(
            [
                {
                    "route_id": "r1",
                    "service_id": "wkd",
                    "trip_id": f"t{i}",
                    "shape_id": "s1",
                    "direction_id": 0,
                }
                for i in range(6)
            ]
        ),
        stops=pd.DataFrame(
            [
                {"stop_id": "st1", "stop_name": "West", "stop_lat": 43.450, "stop_lon": -80.500},
                {"stop_id": "st2", "stop_name": "East", "stop_lat": 43.450, "stop_lon": -80.480},
            ]
        ),
        stop_times=pd.DataFrame(
            [
                row
                for i in range(6)
                for row in (
                    {
                        "trip_id": f"t{i}",
                        "arrival_time": f"{7 + i:02d}:00:00",
                        "departure_time": f"{7 + i:02d}:00:00",
                        "stop_id": "st1",
                        "stop_sequence": 1,
                    },
                    {
                        "trip_id": f"t{i}",
                        "arrival_time": f"{7 + i:02d}:10:00",
                        "departure_time": f"{7 + i:02d}:10:00",
                        "stop_id": "st2",
                        "stop_sequence": 2,
                    },
                )
            ]
        ),
        shapes=pd.DataFrame(
            [
                {"shape_id": "s1", "shape_pt_lat": 43.450, "shape_pt_lon": -80.500, "shape_pt_sequence": 1},
                {"shape_id": "s1", "shape_pt_lat": 43.450, "shape_pt_lon": -80.490, "shape_pt_sequence": 2},
                {"shape_id": "s1", "shape_pt_lat": 43.450, "shape_pt_lon": -80.480, "shape_pt_sequence": 3},
            ]
        ),
        calendar=pd.DataFrame(
            [
                {
                    "service_id": "wkd",
                    "monday": 1,
                    "tuesday": 1,
                    "wednesday": 1,
                    "thursday": 1,
                    "friday": 1,
                    "saturday": 0,
                    "sunday": 0,
                    "start_date": "20260101",
                    "end_date": "20261231",
                }
            ]
        ),
    )
    gtfs_path = tmp_path / "feed.zip"
    feed.to_file(gtfs_path)
    return str(gtfs_path)


def test_main_logging_levels_info_debug_and_quiet(tmp_path, capsys):
    gtfs_path = _write_minimal_gtfs_zip(tmp_path)
    cache_dir = tmp_path / "topo_cache"
    out_geojson = tmp_path / "out.geojson"
    cfg_path = tmp_path / "jarrett.toml"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["{gtfs_path}"]
service_date = "2026-06-03"

[cache]
topology_dir = "{cache_dir}"

[classification]
enabled = true

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 17
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )

    # Default (INFO): structured progress on stderr, service-level report on stdout, no debug noise.
    main(["--config", str(cfg_path), "--output", str(out_geojson)])
    cap_info = capsys.readouterr()
    assert "Service Levels:" in cap_info.out
    assert "[1/6] Loading GTFS feeds" in cap_info.err
    assert "[5/6] Laying out 1 Zoom Band(s)" in cap_info.err
    assert "[urban] (1/1) Done:" in cap_info.err
    assert "Finished in" in cap_info.err
    assert "Route-order MILP solved" not in cap_info.err
    assert "Built half-edge graph" not in cap_info.err

    # Verbose (-v / DEBUG): band-tagged sub-stage details appear on stderr.
    main(["--config", str(cfg_path), "--output", str(out_geojson), "-v"])
    cap_debug = capsys.readouterr()
    assert "DEBUG [urban] Built half-edge graph" in cap_debug.err
    assert "DEBUG [urban] Mapped" in cap_debug.err
    assert "DEBUG [urban] Route-order MILP solved: total crossings objective" in cap_debug.err
    assert "DEBUG [urban] Built scene:" in cap_debug.err

    # Quiet (-q / WARNING): suppresses both progress logs on stderr and summary reports on stdout.
    main(["--config", str(cfg_path), "--output", str(out_geojson), "-q"])
    cap_quiet = capsys.readouterr()
    assert cap_quiet.out == ""
    assert cap_quiet.err == ""
