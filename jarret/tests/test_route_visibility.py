"""Unit tests for Mon–Sun route visibility filtering, off-day restoration, and reporting (#107)."""

from __future__ import annotations

import datetime
import warnings

import gtfs_kit as gk
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString

from ..classify import (
    classify_service_levels,
    format_service_level_report,
    resolve_classification_overrides,
)
from ..config import (
    DEFAULT_SERVICE_LEVELS,
    ClassificationConfig,
    ClassificationOverrideConfig,
    RouteGroupConfig,
    StationsConfig,
)
from ..graph import TransitGraph
from ..gtfs import (
    OFF_DAY_TRIP_COL,
    ServiceDateError,
    WeekScheduleInfo,
    _fallback_week,
    filter_schedule_for_week,
    get_route_metadata,
    load_feeds_for_week,
    route_match_key,
    week_dates_for,
)
from ..route_groups import ALL_ROUTES_GROUP, ResolvedRouteGroups
from ..stations import StationCatalog
from ..util import utm_projector_for_lon

# Reference week: Monday 2027-01-18 .. Sunday 2027-01-24; default service_date = Wed 2027-01-20.
_MON = datetime.date(2027, 1, 18)
_TUE = datetime.date(2027, 1, 19)
_WED = datetime.date(2027, 1, 20)
_THU = datetime.date(2027, 1, 21)
_FRI = datetime.date(2027, 1, 22)
_SAT = datetime.date(2027, 1, 23)
_SUN = datetime.date(2027, 1, 24)
_WEEK = week_dates_for(_WED)
_DAY_COLS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _cal_row(
    service_id: str,
    days: tuple[int, int, int, int, int, int, int],
    start: str = "20270118",
    end: str = "20270124",
) -> dict[str, object]:
    row: dict[str, object] = {"service_id": service_id, "start_date": start, "end_date": end}
    for col, flag in zip(_DAY_COLS, days):
        row[col] = flag
    return row


def _write_feed_zip(feed: gk.Feed, path) -> str:
    feed.to_file(path)
    return str(path)


def _make_visibility_feed(
    *,
    routes_rows: list[dict[str, object]],
    calendar_rows: list[dict[str, object]],
    trips_rows: list[dict[str, object]],
    stop_times_rows: list[dict[str, object]],
    stops_rows: list[dict[str, object]] | None = None,
    shapes_rows: list[dict[str, object]] | None = None,
    frequencies_rows: list[dict[str, object]] | None = None,
    agency_rows: list[dict[str, object]] | None = None,
) -> gk.Feed:
    if agency_rows is None:
        agency_rows = [
            {
                "agency_id": "grt",
                "agency_name": "GRT",
                "agency_url": "https://grt.example",
                "agency_timezone": "America/Toronto",
            }
        ]
    if stops_rows is None:
        stops_rows = [
            {"stop_id": "S1", "stop_name": "Stop One", "stop_lat": 43.4500, "stop_lon": -80.5000},
            {"stop_id": "S2", "stop_name": "Stop Two", "stop_lat": 43.4550, "stop_lon": -80.4950},
        ]
    if shapes_rows is None:
        shapes_rows = [
            {"shape_id": "sh_main", "shape_pt_lat": 43.4500, "shape_pt_lon": -80.5000, "shape_pt_sequence": 1},
            {"shape_id": "sh_main", "shape_pt_lat": 43.4550, "shape_pt_lon": -80.4950, "shape_pt_sequence": 2},
        ]
    kwargs: dict[str, object] = {
        "agency": pd.DataFrame(agency_rows),
        "routes": pd.DataFrame(routes_rows),
        "calendar": pd.DataFrame(calendar_rows),
        "trips": pd.DataFrame(trips_rows),
        "stop_times": pd.DataFrame(stop_times_rows),
        "stops": pd.DataFrame(stops_rows),
        "shapes": pd.DataFrame(shapes_rows),
        "dist_units": "m",
    }
    if frequencies_rows is not None:
        kwargs["frequencies"] = pd.DataFrame(frequencies_rows)
    return gk.Feed(**kwargs)


def _pair_stop_times(
    trip_id: str,
    start_time: str,
    end_time: str,
    s1: str = "S1",
    s2: str = "S2",
) -> list[dict[str, object]]:
    return [
        {"trip_id": trip_id, "arrival_time": start_time, "departure_time": start_time, "stop_id": s1, "stop_sequence": 1},
        {"trip_id": trip_id, "arrival_time": end_time, "departure_time": end_time, "stop_id": s2, "stop_sequence": 2},
    ]


def _make_four_rules_feed() -> gk.Feed:
    """Build a feed exercising all four visibility rules in exact priority order."""
    routes = [
        # Rule 1: daytime on Wednesday.
        {"route_id": "r_day", "agency_id": "grt", "route_short_name": "1", "route_long_name": "Day", "route_type": 3},
        # Rule 2: early morning on Wed AND daytime on Fri -> MUST hit Rule 2, NOT Rule 3.
        {"route_id": "r_other_wkday", "agency_id": "grt", "route_short_name": "2", "route_long_name": "OtherWk", "route_type": 3},
        # Rule 3a: late night Thu/Fri/Sat only (no Wed trips).
        {"route_id": "r_night_offday", "agency_id": "grt", "route_short_name": "91", "route_long_name": "Night91", "route_type": 3},
        # Rule 3b: early morning + late night every weekday + daytime Saturday -> still Rule 3.
        {"route_id": "r_night_wed", "agency_id": "grt", "route_short_name": "90", "route_long_name": "Night90", "route_type": 3},
        # Rule 4: weekend only (Sat 3 trips, Sun 5 trips).
        {"route_id": "r_wknd", "agency_id": "grt", "route_short_name": "95", "route_long_name": "Weekend95", "route_type": 3},
        # Route with zero active trips in the week.
        {"route_id": "r_empty", "agency_id": "grt", "route_short_name": "99", "route_long_name": "Empty", "route_type": 3},
    ]
    cals = [
        _cal_row("S_WED", (0, 0, 1, 0, 0, 0, 0)),
        _cal_row("S_FRI", (0, 0, 0, 0, 1, 0, 0)),
        _cal_row("S_THU_FRI_SAT", (0, 0, 0, 1, 1, 1, 0)),
        _cal_row("S_WKDAY", (1, 1, 1, 1, 1, 0, 0)),
        _cal_row("S_SAT", (0, 0, 0, 0, 0, 1, 0)),
        _cal_row("S_SUN", (0, 0, 0, 0, 0, 0, 1)),
    ]
    trips = [
        {"route_id": "r_day", "service_id": "S_WED", "trip_id": "t_day", "shape_id": "sh_day"},
        {"route_id": "r_other_wkday", "service_id": "S_WED", "trip_id": "t_other_am", "shape_id": "sh_other"},
        {"route_id": "r_other_wkday", "service_id": "S_FRI", "trip_id": "t_other_fri", "shape_id": "sh_other"},
        {"route_id": "r_night_offday", "service_id": "S_THU_FRI_SAT", "trip_id": "t_91_a", "shape_id": "sh_91"},
        {"route_id": "r_night_offday", "service_id": "S_THU_FRI_SAT", "trip_id": "t_91_b", "shape_id": "sh_91"},
        {"route_id": "r_night_wed", "service_id": "S_WKDAY", "trip_id": "t_90_am", "shape_id": "sh_90"},
        {"route_id": "r_night_wed", "service_id": "S_WKDAY", "trip_id": "t_90_pm", "shape_id": "sh_90"},
        {"route_id": "r_night_wed", "service_id": "S_SAT", "trip_id": "t_90_sat_day", "shape_id": "sh_90"},
    ]
    for i in range(3):
        trips.append({"route_id": "r_wknd", "service_id": "S_SAT", "trip_id": f"t_95_sat_{i}", "shape_id": "sh_95"})
    for i in range(5):
        trips.append({"route_id": "r_wknd", "service_id": "S_SUN", "trip_id": f"t_95_sun_{i}", "shape_id": "sh_95"})

    stops = [
        {"stop_id": "S1", "stop_name": "Shared Hub", "stop_lat": 43.4500, "stop_lon": -80.5000},
        {"stop_id": "S2", "stop_name": "Day End", "stop_lat": 43.4550, "stop_lon": -80.4950},
        {"stop_id": "S_91_ONLY", "stop_name": "Night Only Stop", "stop_lat": 43.4800, "stop_lon": -80.5200},
    ]
    stop_times = [
        *_pair_stop_times("t_day", "10:00:00", "10:20:00", "S1", "S2"),
        *_pair_stop_times("t_other_am", "05:30:00", "06:00:00", "S1", "S2"),
        *_pair_stop_times("t_other_fri", "12:00:00", "12:30:00", "S1", "S2"),
        *_pair_stop_times("t_91_a", "24:00:00", "24:30:00", "S1", "S_91_ONLY"),
        *_pair_stop_times("t_91_b", "25:00:00", "25:30:00", "S1", "S_91_ONLY"),
        *_pair_stop_times("t_90_am", "04:00:00", "05:00:00", "S1", "S2"),
        *_pair_stop_times("t_90_pm", "23:40:00", "24:40:00", "S1", "S2"),
        *_pair_stop_times("t_90_sat_day", "12:00:00", "13:00:00", "S1", "S2"),
    ]
    for i in range(3):
        stop_times.extend(_pair_stop_times(f"t_95_sat_{i}", "10:00:00", "10:20:00", "S1", "S2"))
    for i in range(5):
        stop_times.extend(_pair_stop_times(f"t_95_sun_{i}", "10:00:00", "10:20:00", "S1", "S2"))

    shapes = []
    for sh_id in ("sh_day", "sh_other", "sh_91", "sh_90", "sh_95"):
        shapes.extend([
            {"shape_id": sh_id, "shape_pt_lat": 43.4500, "shape_pt_lon": -80.5000, "shape_pt_sequence": 1},
            {"shape_id": sh_id, "shape_pt_lat": 43.4550, "shape_pt_lon": -80.4950, "shape_pt_sequence": 2},
        ])
    return _make_visibility_feed(
        routes_rows=routes,
        calendar_rows=cals,
        trips_rows=trips,
        stop_times_rows=stop_times,
        stops_rows=stops,
        shapes_rows=shapes,
    )


def test_four_rules_priority_and_hidden_routes_dropped_from_everywhere():
    feed = _make_four_rules_feed()
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)
    res = filter_schedule_for_week(feed, info, ClassificationConfig())

    assert list(res.schedule.routes["route_id"]) == ["r_day"]
    assert list(res.schedule.trips["trip_id"]) == ["t_day"]
    assert set(res.schedule.shapes["shape_id"]) == {"sh_day"}
    assert "S_91_ONLY" not in set(res.schedule.stops["stop_id"])

    # Hidden routes absent from `all` and explicit `routes = [...]` Route Groups.
    meta = get_route_metadata(res.schedule)
    groups = ResolvedRouteGroups.from_metadata(
        {"explicit_hidden": RouteGroupConfig(routes=("91", "90", "95", "2"))},
        meta,
    )
    assert groups.members((ALL_ROUTES_GROUP,)) == frozenset({"r_day"})
    assert groups.members(("explicit_hidden",)) == frozenset()

    # Hidden route's exclusive stop absent from StationCatalog.
    utm = utm_projector_for_lon(-80.5, 43.45)
    catalog = StationCatalog.from_config(
        res.schedule,
        utm,
        StationsConfig(routes=("all",)),
        route_groups=groups,
    )
    assert {st.name for st in catalog.stations} == {"Shared Hub", "Day End"}

    # Exact categorization across Rules 2, 3, and 4 (route 2 hits Rule 2, NOT Rule 3!).
    assert res.hidden_routes.other_weekday == ("2",)
    assert res.hidden_routes.late_night_only == ("90", "91")
    assert res.hidden_routes.weekend_only == ("95",)
    assert res.hidden_routes.restored_days == {}


def test_show_late_night_and_show_weekend_only_restore_as_infrequent():
    feed = _make_four_rules_feed()
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)

    res_night = filter_schedule_for_week(
        feed, info, ClassificationConfig(show_late_night=True)
    )
    kept_rids = set(res_night.schedule.routes["route_id"])
    assert kept_rids == {"r_day", "r_night_offday", "r_night_wed"}
    # Route 2 (Rule 2: early-morning on Wed + daytime on Fri) stays hidden!
    assert "r_other_wkday" not in kept_rids
    assert res_night.hidden_routes.other_weekday == ("2",)
    assert res_night.hidden_routes.late_night_only == ()
    assert res_night.hidden_routes.weekend_only == ("95",)
    # Route 91 has no Wed trips -> picks Thu (tie-break: earliest among Thu/Fri/Sat with 2 trips).
    assert res_night.hidden_routes.restored_days == {"91": _THU}
    trips_91 = res_night.schedule.trips[res_night.schedule.trips["route_id"] == "r_night_offday"]
    assert trips_91[OFF_DAY_TRIP_COL].all()
    # Route 90 HAS Wed trips -> uses Wed trips, NOT marked off-day.
    trips_90 = res_night.schedule.trips[res_night.schedule.trips["route_id"] == "r_night_wed"]
    assert set(trips_90["trip_id"]) == {"t_90_am", "t_90_pm"}
    assert (~trips_90[OFF_DAY_TRIP_COL]).all()
    # Both restored Rule 3 routes default to infrequent and are excluded from auto discovery.
    assert res_night.default_route_levels == {
        "r_night_offday": "infrequent",
        "r_night_wed": "infrequent",
    }
    assert res_night.discovery_exclude_routes == frozenset({"r_night_offday", "r_night_wed"})

    res_wknd = filter_schedule_for_week(
        feed, info, ClassificationConfig(show_weekend_only=True)
    )
    assert set(res_wknd.schedule.routes["route_id"]) == {"r_day", "r_wknd"}
    # Sunday has 5 trips vs Saturday's 3 -> picks Sunday.
    assert res_wknd.hidden_routes.restored_days == {"95": _SUN}
    trips_95 = res_wknd.schedule.trips[res_wknd.schedule.trips["route_id"] == "r_wknd"]
    assert len(trips_95) == 5
    assert trips_95[OFF_DAY_TRIP_COL].all()
    assert res_wknd.default_route_levels == {"r_wknd": "infrequent"}
    assert res_wknd.discovery_exclude_routes == frozenset({"r_wknd"})


def test_manual_service_level_restores_hidden_routes_but_max_headway_does_not():
    feed = _make_four_rules_feed()
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)
    meta = get_route_metadata(feed)
    partial = ResolvedRouteGroups.partial_from_metadata(
        {
            "g_other": RouteGroupConfig(routes=("2",)),
            "g_91": RouteGroupConfig(routes=("91",)),
            "g_95": RouteGroupConfig(routes=("95",)),
        },
        meta,
    )
    # max_headway-only override on 95 MUST NOT restore it.
    manual_levels, _ = resolve_classification_overrides(
        (
            ClassificationOverrideConfig(groups=("g_other",), service_level="all-day"),
            ClassificationOverrideConfig(groups=("g_91",), service_level="peak-only"),
            ClassificationOverrideConfig(groups=("g_95",), max_headway={"frequent": 30.0}),
        ),
        partial,
    )
    res = filter_schedule_for_week(
        feed, info, ClassificationConfig(), manual_route_levels=manual_levels
    )
    assert set(res.schedule.routes["route_id"]) == {"r_day", "r_other_wkday", "r_night_offday"}
    assert "r_wknd" not in set(res.schedule.routes["route_id"])
    assert res.hidden_routes.weekend_only == ("95",)
    # Manual routes are NOT put in default_route_levels (their manual level applies).
    assert res.default_route_levels == {}
    # Still excluded from auto discovery!
    assert res.discovery_exclude_routes == frozenset({"r_other_wkday", "r_night_offday"})


def test_frequencies_expanded_for_daytime_check_and_best_day_count():
    routes = [
        {"route_id": "r_day_freq", "agency_id": "grt", "route_short_name": "10", "route_type": 3},
        {"route_id": "r_night_freq", "agency_id": "grt", "route_short_name": "11", "route_type": 3},
    ]
    cals = [
        _cal_row("S_WED", (0, 0, 1, 0, 0, 0, 0)),
        _cal_row("S_THU", (0, 0, 0, 1, 0, 0, 0)),
        _cal_row("S_FRI", (0, 0, 0, 0, 1, 0, 0)),
    ]
    trips = [
        # Template starts at 06:00 (outside daytime), but frequency expands into 07:00+!
        {"route_id": "r_day_freq", "service_id": "S_WED", "trip_id": "t_day_tpl", "shape_id": "sh_main"},
        # Late-night frequency: Thu has 4 instances (every 30 min 22:00-24:00), Fri has 8 (every 15 min).
        {"route_id": "r_night_freq", "service_id": "S_THU", "trip_id": "t_thu_tpl", "shape_id": "sh_main"},
        {"route_id": "r_night_freq", "service_id": "S_FRI", "trip_id": "t_fri_tpl", "shape_id": "sh_main"},
    ]
    stop_times = [
        *_pair_stop_times("t_day_tpl", "06:00:00", "06:15:00"),
        *_pair_stop_times("t_thu_tpl", "22:00:00", "22:20:00"),
        *_pair_stop_times("t_fri_tpl", "22:00:00", "22:20:00"),
    ]
    freqs = [
        {"trip_id": "t_day_tpl", "start_time": "06:00:00", "end_time": "08:00:00", "headway_secs": 900},
        {"trip_id": "t_thu_tpl", "start_time": "22:00:00", "end_time": "24:00:00", "headway_secs": 1800},
        {"trip_id": "t_fri_tpl", "start_time": "22:00:00", "end_time": "24:00:00", "headway_secs": 900},
    ]
    feed = _make_visibility_feed(
        routes_rows=routes,
        calendar_rows=cals,
        trips_rows=trips,
        stop_times_rows=stop_times,
        frequencies_rows=freqs,
    )
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)
    res = filter_schedule_for_week(feed, info, ClassificationConfig(show_late_night=True))
    assert set(res.schedule.routes["route_id"]) == {"r_day_freq", "r_night_freq"}
    # Friday wins because 8 expanded trips > 4 expanded trips.
    assert res.hidden_routes.restored_days == {"11": _FRI}
    assert list(res.schedule.trips.loc[res.schedule.trips["route_id"] == "r_night_freq", "trip_id"]) == ["t_fri_tpl"]


def test_route_matching_priority_short_long_id_and_agency():
    # Direct unit test for route_match_key precedence.
    assert route_match_key({"agency": "a1", "route_short_name": "7", "route_long_name": "King", "route_id": "r7"}) == ("a1", "7")
    assert route_match_key({"agency": "a1", "route_short_name": "  ", "route_long_name": "Airport", "route_id": "r_a"}) == ("a1", "Airport")
    assert route_match_key({"agency": "a1", "route_short_name": None, "route_long_name": "", "route_id": "r_x"}) == ("a1", "r_x")

    routes = [
        # Same agency + short name across different route_ids: merges Mon (day) + Wed (early) -> Rule 2!
        {"route_id": "go_old_90", "agency_id": "GO", "route_short_name": "90", "route_long_name": "L90", "route_type": 3},
        {"route_id": "go_new_90", "agency_id": "GO", "route_short_name": "90", "route_long_name": "L90", "route_type": 3},
        # Different agency, same short name "90", daytime on Wed -> Rule 1!
        {"route_id": "other_90", "agency_id": "UP", "route_short_name": "90", "route_long_name": "Other90", "route_type": 3},
        # Blank short name -> matched by (agency, route_long_name) across route_ids.
        {"route_id": "ln_a", "agency_id": "GO", "route_short_name": "", "route_long_name": "Express Shuttle", "route_type": 3},
        {"route_id": "ln_b", "agency_id": "GO", "route_short_name": "", "route_long_name": "Express Shuttle", "route_type": 3},
        # Blank short and long name -> matched by (agency, route_id).
        {"route_id": "id_only", "agency_id": "GO", "route_short_name": "", "route_long_name": "", "route_type": 3},
    ]
    cals = [_cal_row("S_MON", (1, 0, 0, 0, 0, 0, 0)), _cal_row("S_WED", (0, 0, 1, 0, 0, 0, 0))]
    trips = [
        {"route_id": "go_old_90", "service_id": "S_MON", "trip_id": "t1", "shape_id": "sh_main"},
        {"route_id": "go_new_90", "service_id": "S_WED", "trip_id": "t2", "shape_id": "sh_main"},
        {"route_id": "other_90", "service_id": "S_WED", "trip_id": "t3", "shape_id": "sh_main"},
        {"route_id": "ln_a", "service_id": "S_MON", "trip_id": "t4", "shape_id": "sh_main"},
        {"route_id": "ln_b", "service_id": "S_WED", "trip_id": "t5", "shape_id": "sh_main"},
        {"route_id": "id_only", "service_id": "S_WED", "trip_id": "t6", "shape_id": "sh_main"},
    ]
    stop_times = [
        *_pair_stop_times("t1", "10:00:00", "10:30:00"),
        *_pair_stop_times("t2", "05:00:00", "05:30:00"),
        *_pair_stop_times("t3", "12:00:00", "12:30:00"),
        *_pair_stop_times("t4", "10:00:00", "10:30:00"),
        *_pair_stop_times("t5", "05:00:00", "05:30:00"),
        *_pair_stop_times("t6", "23:00:00", "23:30:00"),
    ]
    agencies = [
        {"agency_id": "GO", "agency_name": "GO", "agency_url": "https://go.example", "agency_timezone": "America/Toronto"},
        {"agency_id": "UP", "agency_name": "UP", "agency_url": "https://up.example", "agency_timezone": "America/Toronto"},
    ]
    feed = _make_visibility_feed(
        agency_rows=agencies,
        routes_rows=routes,
        calendar_rows=cals,
        trips_rows=trips,
        stop_times_rows=stop_times,
    )
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)
    res = filter_schedule_for_week(feed, info, ClassificationConfig())
    assert list(res.schedule.routes["route_id"]) == ["other_90"]
    # UP also has a "90" (still shown), so the hidden one is named with its agency.
    assert set(res.hidden_routes.other_weekday) == {"90 (GO)", "Express Shuttle"}
    assert res.hidden_routes.late_night_only == ("id_only",)


def test_restored_routes_do_not_affect_auto_headway_discovery():
    # Normal route R1 has 30-min headway all day (all-day / frequent @ 30 min).
    # Restored weekend route R_WKND has 10-min headway on Saturday.
    # Without exclusion, discovery_share=0.5 would pick 10 min (1/2 = 50% meets 10 min)!
    # With exclusion, only R1 counts, so discovery picks 30 min!
    g = nx.MultiDiGraph()
    g.add_edge(1, 2, key=0, geom=LineString([(0, 0), (1000, 0)]), length=1000.0)
    g.add_edge(2, 1, key=0, geom=LineString([(1000, 0), (0, 0)]), length=1000.0)
    paths = {"sh1": [(1, 2, 0)], "sh2": [(1, 2, 0)]}

    routes = [
        {"route_id": "r1", "route_short_name": "1", "route_type": 3},
        {"route_id": "r_wknd", "route_short_name": "95", "route_type": 3},
    ]
    stops = [
        {"stop_id": "S1", "stop_name": "A", "stop_lat": 43.45, "stop_lon": -80.50},
        {"stop_id": "S2", "stop_name": "B", "stop_lat": 43.45, "stop_lon": -80.49},
    ]
    trips = []
    stop_times = []
    # R1 every 30 min 06:00..19:30 -> 28 trips
    for idx in range(28):
        tid = f"t1_{idx}"
        h = 6 + (idx * 30) // 60
        m = (idx * 30) % 60
        trips.append({"route_id": "r1", "service_id": "S1", "trip_id": tid, "shape_id": "sh1", "direction_id": 0})
        stop_times.extend(_pair_stop_times(tid, f"{h:02d}:{m:02d}:00", f"{h:02d}:{m:02d}:00"))
    # R_WKND every 10 min 06:00..19:30 -> 82 trips
    for idx in range(82):
        tid = f"tw_{idx}"
        h = 6 + (idx * 10) // 60
        m = (idx * 10) % 60
        trips.append({"route_id": "r_wknd", "service_id": "S2", "trip_id": tid, "shape_id": "sh2", "direction_id": 0})
        stop_times.extend(_pair_stop_times(tid, f"{h:02d}:{m:02d}:00", f"{h:02d}:{m:02d}:00"))

    feed = _make_visibility_feed(
        routes_rows=routes,
        calendar_rows=[_cal_row("S1", (0, 0, 1, 0, 0, 0, 0)), _cal_row("S2", (0, 0, 0, 0, 0, 1, 0))],
        trips_rows=trips,
        stop_times_rows=stop_times,
        stops_rows=stops,
    )
    def utm(lon, lat):
        return ((lon + 80.50) * 100_000.0, (lat - 43.45) * 100_000.0)
    cfg = ClassificationConfig(discovery_share=0.5, discovery_headways=(10.0, 20.0, 30.0))

    res = classify_service_levels(
        feed,
        g,
        paths,
        utm,
        cfg,
        DEFAULT_SERVICE_LEVELS,
        default_route_levels={"r_wknd": "infrequent"},
        discovery_exclude_routes={"r_wknd"},
    )
    assert res.discovered_headway == 30.0
    assert res.route_levels == {"r1": "frequent", "r_wknd": "infrequent"}
    assert res.manual_routes == frozenset()


def test_off_day_trips_excluded_from_block_and_interline_links_but_manual_works():
    g = nx.MultiDiGraph()
    g.add_edge(1, 2, key=0, geom=LineString([(0, 0), (100, 0)]), length=100.0)
    g.add_edge(2, 1, key=0, geom=LineString([(100, 0), (0, 0)]), length=100.0)
    g.add_edge(2, 3, key=0, geom=LineString([(100, 0), (200, 0)]), length=100.0)
    g.add_edge(3, 2, key=0, geom=LineString([(200, 0), (100, 0)]), length=100.0)
    paths = {"sh_a": [(1, 2, 0)], "sh_b": [(2, 3, 0)]}

    routes = [
        {"route_id": "ra", "route_short_name": "A", "route_type": 3},
        {"route_id": "rb", "route_short_name": "B", "route_type": 3},
    ]
    # Both routes share block_id="BLK1" and meet at node 2; rb is marked off-day.
    trips = [
        {"route_id": "ra", "service_id": "S1", "trip_id": "ta", "shape_id": "sh_a", "block_id": "BLK1", OFF_DAY_TRIP_COL: False},
        {"route_id": "rb", "service_id": "S1", "trip_id": "tb", "shape_id": "sh_b", "block_id": "BLK1", OFF_DAY_TRIP_COL: True},
    ]
    stop_times = [
        *_pair_stop_times("ta", "10:00:00", "10:10:00"),
        *_pair_stop_times("tb", "10:15:00", "10:25:00"),
    ]
    feed = _make_visibility_feed(
        routes_rows=routes,
        calendar_rows=[_cal_row("S1", (1, 1, 1, 1, 1, 1, 1))],
        trips_rows=trips,
        stop_times_rows=stop_times,
    )

    # Inferred Interline MUST be suppressed for off-day trip even sharing block_id.
    tg_auto = TransitGraph(g, paths, feed)
    junc_auto = tg_auto.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc_auto["interlines"] == {}

    # Control: without OFF_DAY_TRIP_COL, the same block DOES infer an Interline.
    trips_interline_ctrl = [dict(row, **{OFF_DAY_TRIP_COL: False}) for row in trips]
    feed_interline_ctrl = _make_visibility_feed(
        routes_rows=routes,
        calendar_rows=[_cal_row("S1", (1, 1, 1, 1, 1, 1, 1))],
        trips_rows=trips_interline_ctrl,
        stop_times_rows=stop_times,
    )
    tg_interline_ctrl = TransitGraph(g, paths, feed_interline_ctrl)
    assert len(tg_interline_ctrl.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]["interlines"]) == 1

    # Same-route block link MUST also be suppressed for off-day trips.
    # Add a third edge at node 2 so _linkHeadToTailEnds does not geometrically close
    # the single arriving/departing pair independently of vehicle blocks.
    g_blk = nx.MultiDiGraph(g)
    g_blk.add_edge(2, 4, key=0, geom=LineString([(100, 0), (100, 100)]), length=100.0)
    g_blk.add_edge(4, 2, key=0, geom=LineString([(100, 100), (100, 0)]), length=100.0)
    paths_blk = {"sh_a": [(1, 2, 0)], "sh_b": [(2, 3, 0)], "sh_c": [(2, 4, 0)]}
    trips_same = [
        {"route_id": "ra", "service_id": "S1", "trip_id": "ta1", "shape_id": "sh_a", "block_id": "BLK2", OFF_DAY_TRIP_COL: True},
        {"route_id": "ra", "service_id": "S1", "trip_id": "ta2", "shape_id": "sh_b", "block_id": "BLK2", OFF_DAY_TRIP_COL: False},
        {"route_id": "ra", "service_id": "S1", "trip_id": "ta3", "shape_id": "sh_c", "block_id": "", OFF_DAY_TRIP_COL: False},
    ]
    feed_same = _make_visibility_feed(
        routes_rows=routes[:1],
        calendar_rows=[_cal_row("S1", (1, 1, 1, 1, 1, 1, 1))],
        trips_rows=trips_same,
        stop_times_rows=[
            *_pair_stop_times("ta1", "10:00:00", "10:10:00"),
            *_pair_stop_times("ta2", "10:15:00", "10:25:00"),
            *_pair_stop_times("ta3", "11:00:00", "11:10:00"),
        ],
    )
    tg_same = TransitGraph(g_blk, paths_blk, feed_same)
    junc_same = tg_same.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc_same.get("block_pairs", {}) == {}

    # Control: without OFF_DAY_TRIP_COL, the same block DOES link.
    trips_ctrl = [dict(row, **{OFF_DAY_TRIP_COL: False}) for row in trips_same]
    feed_ctrl = _make_visibility_feed(
        routes_rows=routes[:1],
        calendar_rows=[_cal_row("S1", (1, 1, 1, 1, 1, 1, 1))],
        trips_rows=trips_ctrl,
        stop_times_rows=[
            *_pair_stop_times("ta1", "10:00:00", "10:10:00"),
            *_pair_stop_times("ta2", "10:15:00", "10:25:00"),
            *_pair_stop_times("ta3", "11:00:00", "11:10:00"),
        ],
    )
    tg_ctrl = TransitGraph(g_blk, paths_blk, feed_ctrl)
    junc_ctrl = tg_ctrl.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert junc_ctrl.get("block_pairs", {}) == {"ra": {("ta1", "ta2")}}

    # Manual Interlines MUST still work!
    tg_manual = TransitGraph(g, paths, feed, manual_interlines=(("A", "B"),))
    junc_manual = tg_manual.graph.edges[(2, (1, 2, 0)), (2, (2, 3, 0))]
    assert len(junc_manual["interlines"]) == 1


def test_weekend_service_date_errors_when_enabled_and_allowed_when_disabled(tmp_path):
    feed = _make_four_rules_feed()
    feed_path = _write_feed_zip(feed, tmp_path / "feed.zip")

    with pytest.raises(ServiceDateError, match=r"Saturday.*classification\.enabled = false"):
        load_feeds_for_week([feed_path], service_date="2027-01-23")

    with pytest.raises(ServiceDateError, match=r"Sunday.*classification\.enabled = false"):
        load_feeds_for_week([feed_path], service_date="2027-01-24")

    # When classification.enabled = false, main() allows weekend dates without hiding routes.
    from ..jarrett import main

    cfg_path = tmp_path / "jarrett.toml"
    out_path = tmp_path / "out.geojson"
    cfg_path.write_text(
        f"""
[inputs]
feeds = ["{feed_path}"]
service_date = "2027-01-23"

[classification]
enabled = false

[output]
geojson = "{out_path.as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache').as_posix()}"
""",
        encoding="utf-8",
    )
    main(["--config", str(cfg_path)])
    assert out_path.exists()


def test_partial_week_feed_emits_warning_and_treats_missing_days_as_no_service(tmp_path):
    # Feed covers only Wed 2027-01-20 .. Fri 2027-01-22 (missing Mon, Tue, Sat, Sun).
    feed = _make_visibility_feed(
        routes_rows=[{"route_id": "r1", "route_short_name": "1", "route_type": 3}],
        calendar_rows=[_cal_row("S1", (1, 1, 1, 1, 1, 1, 1), start="20270120", end="20270122")],
        trips_rows=[{"route_id": "r1", "service_id": "S1", "trip_id": "t1", "shape_id": "sh_main"}],
        stop_times_rows=_pair_stop_times("t1", "10:00:00", "10:30:00"),
    )
    feed_path = _write_feed_zip(feed, tmp_path / "partial.zip")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        combined, info = load_feeds_for_week([feed_path], service_date="2027-01-20")

    assert any("does not cover the full Monday–Sunday week" in str(w.message) for w in caught)
    assert info.missing_days_by_feed[feed_path] == (_MON, _TUE, _SAT, _SUN)
    res = filter_schedule_for_week(combined, info, ClassificationConfig())
    assert list(res.schedule.routes["route_id"]) == ["r1"]


def test_report_lists_hidden_routes_and_restored_days():
    feed = _make_four_rules_feed()
    info = WeekScheduleInfo(service_date=_WED, week_days=_WEEK)
    res_hidden = filter_schedule_for_week(feed, info, ClassificationConfig())
    from dataclasses import replace

    from ..classify import ServiceLevelResult

    resolved = (replace(DEFAULT_SERVICE_LEVELS[0], max_headway=15.0), *DEFAULT_SERVICE_LEVELS[1:])
    dummy_sl = ServiceLevelResult(
        resolved_levels=resolved,
        level_rank={lvl.name: idx for idx, lvl in enumerate(resolved)},
        auto_level_name="frequent",
        discovered_headway=15.0,
        route_levels={"r_day": "all-day"},
        corridor_levels={},
        route_level_lengths_m={"r_day": {"all-day": 1000.0}},
    )
    report = format_service_level_report(
        dummy_sl,
        get_route_metadata(res_hidden.schedule),
        hidden_routes=res_hidden.hidden_routes,
    )
    assert "Hidden routes:" in report
    assert "daytime on another weekday only (1): 2" in report
    assert "late-night-only (2): 90, 91" in report
    assert "weekend-only (1): 95" in report

    res_restored = filter_schedule_for_week(
        feed, info, ClassificationConfig(show_late_night=True)
    )
    report_restored = format_service_level_report(
        dummy_sl,
        get_route_metadata(res_restored.schedule),
        hidden_routes=res_restored.hidden_routes,
    )
    assert "Restored from another day:" in report_restored
    assert "91 (Thu 2027-01-21)" in report_restored


def test_main_hides_and_restores_routes_end_to_end(tmp_path, capsys):
    import json

    from ..jarrett import main

    feed = _make_four_rules_feed()
    feed_path = _write_feed_zip(feed, tmp_path / "feed.zip")

    # 1. Weekend date with classification enabled exits with code 2 suggesting enabled = false.
    cfg_wknd = tmp_path / "wknd.toml"
    cfg_wknd.write_text(
        f"""
[inputs]
feeds = ["{feed_path}"]
service_date = "2027-01-23"

[output]
geojson = "{(tmp_path / 'wknd.geojson').as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache_wknd').as_posix()}"
""",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        main(["--config", str(cfg_wknd)])
    assert exc_info.value.code == 2
    assert "classification.enabled = false" in capsys.readouterr().err

    # 2. Default Wednesday hides routes 2, 90, 91, 95 from output and names them in report.
    out_default = tmp_path / "default.geojson"
    cfg_default = tmp_path / "default.toml"
    cfg_default.write_text(
        f"""
[inputs]
feeds = ["{feed_path}"]
service_date = "2027-01-20"

[output]
geojson = "{out_default.as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache_default').as_posix()}"

[route_groups.explicit_hidden]
routes = ["91", "90", "95", "2"]

# Hidden routes are still in the feed, so listing them must not warn.
[style]
route_order = ["91", "95", "555"]

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 16
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="route_order") as caught:
        main(["--config", str(cfg_default)])
    order_warning = next(str(w.message) for w in caught if "route_order" in str(w.message))
    assert order_warning.endswith("loaded feeds: '555'")
    out_text = capsys.readouterr().out
    assert "late-night-only (2): 90, 91" in out_text
    assert "weekend-only (1): 95" in out_text
    assert "daytime on another weekday only (1): 2" in out_text
    data_default = json.loads(out_default.read_text(encoding="utf-8"))
    drawn_routes = {
        feat["properties"]["route"]
        for feat in data_default["features"]
        if feat["properties"].get("kind") in ("stroke", "junction")
    }
    assert drawn_routes == {"r_day"}

    # 3. show_late_night = true brings back 90 and 91 as infrequent (not manual).
    out_night = tmp_path / "night.geojson"
    cfg_night = tmp_path / "night.toml"
    cfg_night.write_text(
        f"""
[inputs]
feeds = ["{feed_path}"]
service_date = "2027-01-20"

[classification]
show_late_night = true

[output]
geojson = "{out_night.as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache_night').as_posix()}"

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 16
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )
    main(["--config", str(cfg_night)])
    night_stdout = capsys.readouterr().out
    assert "Restored from another day:" in night_stdout
    assert "91 (Thu 2027-01-21)" in night_stdout
    assert "91 (manual)" not in night_stdout
    data_night = json.loads(out_night.read_text(encoding="utf-8"))
    levels_by_route = {
        feat["properties"]["route"]: feat["properties"]["route_service_level"]
        for feat in data_night["features"]
        if feat["properties"].get("kind") == "stroke"
    }
    assert levels_by_route["r_night_offday"] == "infrequent"
    assert levels_by_route["r_night_wed"] == "infrequent"
    assert "r_other_wkday" not in levels_by_route
    assert "r_wknd" not in levels_by_route

    # 4. Manual service_level override restores 91 at all-day (marked manual).
    out_manual = tmp_path / "manual.geojson"
    cfg_manual = tmp_path / "manual.toml"
    cfg_manual.write_text(
        f"""
[inputs]
feeds = ["{feed_path}"]
service_date = "2027-01-20"

[route_groups.night91]
routes = ["91"]

[[classification_overrides]]
groups = ["night91"]
service_level = "all-day"

[output]
geojson = "{out_manual.as_posix()}"

[cache]
topology_dir = "{(tmp_path / 'cache_manual').as_posix()}"

[[bands]]
name = "urban"
min_zoom = 13
max_zoom = 16
reference_zoom = 14
routes = ["all"]
""",
        encoding="utf-8",
    )
    main(["--config", str(cfg_manual)])
    manual_stdout = capsys.readouterr().out
    assert "91 (manual)" in manual_stdout
    data_manual = json.loads(out_manual.read_text(encoding="utf-8"))
    manual_levels = {
        feat["properties"]["route"]: feat["properties"]["route_service_level"]
        for feat in data_manual["features"]
        if feat["properties"].get("kind") == "stroke"
    }
    assert manual_levels["r_night_offday"] == "all-day"


def _make_agency_feed(tmp_path, agency: str, short_name: str, start: str, end: str, times=("10:00:00", "10:30:00")) -> str:
    name = f"{agency}_{short_name}"
    feed = _make_visibility_feed(
        agency_rows=[
            {
                "agency_id": agency,
                "agency_name": agency,
                "agency_url": "https://agency.example",
                "agency_timezone": "America/Toronto",
            }
        ],
        routes_rows=[{"route_id": name, "agency_id": agency, "route_short_name": short_name, "route_type": 3}],
        calendar_rows=[_cal_row(f"svc_{name}", (1, 1, 1, 1, 1, 0, 0), start=start, end=end)],
        trips_rows=[{"route_id": name, "service_id": f"svc_{name}", "trip_id": f"t_{name}", "shape_id": "sh_main"}],
        stop_times_rows=_pair_stop_times(f"t_{name}", *times),
    )
    return _write_feed_zip(feed, tmp_path / f"{name}.zip")


def test_defaulted_date_keeps_routes_of_a_stale_feed_among_several(tmp_path):
    fresh = _make_agency_feed(tmp_path, "A", "1", "20270104", "20270430")
    stale = _make_agency_feed(tmp_path, "B", "2", "20261102", "20261231")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        combined, info = load_feeds_for_week(
            [fresh, stale], service_date=_WED, fallback_to_nearest_weekday=True
        )
    res = filter_schedule_for_week(combined, info, ClassificationConfig())

    assert info.service_date == _WED
    assert sorted(res.schedule.routes["route_short_name"]) == ["1", "2"]
    assert not res.hidden_routes.has_hidden
    messages = [str(w.message) for w in caught]
    assert any("falling back to nearest active weekday 2026-12-31" in m for m in messages)
    assert not any("as no service" in m for m in messages)


def test_report_labels_name_the_agency_when_short_names_clash(tmp_path):
    night = ("23:00:00", "23:30:00")
    feeds = [
        _make_agency_feed(tmp_path, agency, "90", "20270118", "20270124", times=night)
        for agency in ("A", "B")
    ]
    combined, info = load_feeds_for_week(feeds, service_date=_WED)

    res = filter_schedule_for_week(combined, info, ClassificationConfig())

    assert res.hidden_routes.late_night_only == ("90 (A)", "90 (B)")


def test_fallback_week_fills_days_past_the_feed_end_from_the_week_before():
    # The feed ends Thursday 2026-12-31, so its Friday to Sunday come from the previous week.
    source_days = _fallback_week(
        _WEEK,
        _WED,
        datetime.date(2026, 12, 31),
        datetime.date(2026, 11, 2),
        datetime.date(2026, 12, 31),
    )

    expected = [28, 29, 31, 31, 25, 26, 27]
    assert [source_days[day] for day in _WEEK] == [datetime.date(2026, 12, d) for d in expected]
