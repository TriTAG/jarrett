"""Unit tests for GTFS loading and query helpers in jarret.gtfs."""

from __future__ import annotations

import datetime
import logging

import gtfs_kit as gk
import pandas as pd
import pytest

from ..gtfs import (
    ServiceDateError,
    get_route_colors,
    get_route_metadata,
    get_route_stops,
    get_shape_points,
    get_stop_bounding_box,
    get_trip_start_times,
    load_feeds,
    next_weekday,
    parse_service_date,
    resolve_route_ids,
    restrict_feed_to_service_date,
)
from ..util import utm_projector_for_lon


def _make_sample_feed(
    route_id: str = "1",
    trip_id: str = "t1",
    shape_id: str = "s1",
    stop_id: str = "stop1",
    service_id: str = "svc1",
    route_color: str | None = "ff0000",
    include_color_col: bool = True,
) -> gk.Feed:
    agency = pd.DataFrame([
        {
            "agency_id": "grt",
            "agency_name": "GRT",
            "agency_url": "https://www.grt.ca",
            "agency_timezone": "America/Toronto",
        }
    ])
    stops = pd.DataFrame([
        {"stop_id": stop_id, "stop_name": "Stop A", "stop_lat": 43.45, "stop_lon": -80.49},
        {"stop_id": f"{stop_id}_b", "stop_name": "Stop B", "stop_lat": 43.46, "stop_lon": -80.48},
    ])
    route_row = {
        "route_id": route_id,
        "agency_id": "grt",
        "route_short_name": route_id,
        "route_long_name": f"Route {route_id}",
        "route_type": 3,
    }
    if include_color_col:
        route_row["route_color"] = route_color
    routes = pd.DataFrame([route_row])
    trips = pd.DataFrame([
        {
            "route_id": route_id,
            "service_id": service_id,
            "trip_id": trip_id,
            "shape_id": shape_id,
        }
    ])
    stop_times = pd.DataFrame([
        {
            "trip_id": trip_id,
            "arrival_time": "25:10:00",
            "departure_time": "25:10:00",
            "stop_id": f"{stop_id}_b",
            "stop_sequence": 2,
        },
        {
            "trip_id": trip_id,
            "arrival_time": "08:30:00",
            "departure_time": "08:30:00",
            "stop_id": stop_id,
            "stop_sequence": 1,
        },
    ])
    shapes = pd.DataFrame([
        {"shape_id": shape_id, "shape_pt_lat": 43.46, "shape_pt_lon": -80.48, "shape_pt_sequence": 2},
        {"shape_id": shape_id, "shape_pt_lat": 43.45, "shape_pt_lon": -80.49, "shape_pt_sequence": 1},
    ])
    calendar_dates = pd.DataFrame([
        {"service_id": service_id, "date": "20261201", "exception_type": 1}
    ])
    return gk.Feed(
        dist_units="m",
        agency=agency,
        stops=stops,
        routes=routes,
        trips=trips,
        stop_times=stop_times,
        shapes=shapes,
        calendar_dates=calendar_dates,
    )


def test_load_disjoint_feeds_preserves_ids(tmp_path):
    f1 = _make_sample_feed(route_id="7", trip_id="t7", shape_id="s7", stop_id="st7", service_id="sv7", include_color_col=False)
    f2 = _make_sample_feed(route_id="301", trip_id="t301", shape_id="s301", stop_id="st301", service_id="sv301", route_color="#006bb7")
    p1 = tmp_path / "feed1.zip"
    p2 = tmp_path / "feed2.zip"
    f1.to_file(p1)
    f2.to_file(p2)

    combined = load_feeds([p1, p2], cache_dir=tmp_path / "cache")
    assert set(combined.routes["route_id"]) == {"7", "301"}
    colors = get_route_colors(combined)
    assert colors["7"] == "666666"
    assert colors["301"] == "006bb7"


def test_load_overlapping_feeds_combines_safely(tmp_path):
    f1 = _make_sample_feed(route_id="1", trip_id="t1", shape_id="s1", stop_id="st1", service_id="sv1")
    f2 = _make_sample_feed(route_id="1", trip_id="t1", shape_id="s2", stop_id="st2", service_id="sv2")
    p1 = tmp_path / "feed1.zip"
    p2 = tmp_path / "feed2.zip"
    f1.to_file(p1)
    f2.to_file(p2)

    combined = load_feeds([p1, p2], cache_dir=tmp_path / "cache")
    assert len(combined.trips) >= 1


def test_shape_points_and_bbox_and_trip_start_times():
    feed = _make_sample_feed()
    shapes = get_shape_points(feed)
    assert shapes["s1"] == [(43.45, -80.49), (43.46, -80.48)]
    assert get_stop_bounding_box(feed) == (43.45, -80.49, 43.46, -80.48)
    starts = get_trip_start_times(feed)
    assert starts["t1"] == 8 * 3600 + 30 * 60


def test_get_route_stops_filters_by_route_ids():
    feed = _make_sample_feed(route_id="301", trip_id="t301", stop_id="st1")
    stops = get_route_stops(feed, ["301"])
    assert {s["stop_id"] for s in stops} == {"st1", "st1_b"}
    assert all(s["routes"] == ["301"] for s in stops)
    assert get_route_stops(feed, ["999"]) == []
    assert get_route_stops(feed, []) == []


def test_resolve_route_ids_matches_short_name_and_route_id():
    feed = _make_sample_feed(route_id="opaque_66210", trip_id="t1", stop_id="st1")
    feed.routes["route_short_name"] = ["301"]
    assert resolve_route_ids(feed, ["301"]) == ["opaque_66210"]
    assert resolve_route_ids(feed, ["opaque_66210"]) == ["opaque_66210"]
    assert resolve_route_ids(feed, ["301", "opaque_66210"]) == ["opaque_66210"]
    assert resolve_route_ids(feed, ["missing"]) == ["missing"]

    meta = get_route_metadata(feed)
    assert meta["opaque_66210"]["route_short_name"] == "301"
    assert meta["opaque_66210"]["route_type"] == 3


def test_utm_projector_handles_southern_hemisphere():
    # Sydney, Australia (-33.8688, 151.2093) -> UTM zone 56S, positive northing (~6.25M m).
    proj_south = utm_projector_for_lon(151.2093, -33.8688)
    x, y = proj_south(151.2093, -33.8688)
    assert 300_000 < x < 400_000
    assert 6_000_000 < y < 7_000_000
    lon, lat = proj_south(x, y, inverse=True)
    assert abs(lon - 151.2093) < 1e-5
    assert abs(lat - (-33.8688)) < 1e-5


def test_next_weekday_and_parse_service_date():
    # Mon -> Tue, Thu -> Fri, Fri -> Mon, Sat -> Mon, Sun -> Mon
    assert next_weekday(datetime.date(2026, 12, 14)) == datetime.date(2026, 12, 15)
    assert next_weekday(datetime.date(2026, 12, 17)) == datetime.date(2026, 12, 18)
    assert next_weekday(datetime.date(2026, 12, 18)) == datetime.date(2026, 12, 21)
    assert next_weekday(datetime.date(2026, 12, 19)) == datetime.date(2026, 12, 21)
    assert next_weekday(datetime.date(2026, 12, 20)) == datetime.date(2026, 12, 21)

    assert parse_service_date("2026-12-14") == datetime.date(2026, 12, 14)
    assert parse_service_date(datetime.date(2026, 12, 14)) == datetime.date(2026, 12, 14)
    for bad in (
        "2026-13-01",
        "20261214",
        "2026-W51-1",
        "not-a-date",
        datetime.datetime(2026, 12, 14, 8, 0),
        True,
        20261214,
    ):
        with pytest.raises(ValueError):
            parse_service_date(bad)


def test_restrict_feed_to_service_date_and_fallback(tmp_path):
    f_old = _make_sample_feed(route_id="old", trip_id="t_old", shape_id="s_old", stop_id="st1", service_id="sv_old")
    f_old.calendar_dates = pd.DataFrame([
        {"service_id": "sv_old", "date": "20261214", "exception_type": 1}
    ])
    # Add a parent station to verify restrict_to_dates keeps parent stations.
    f_old.stops = pd.concat(
        [
            pd.DataFrame([{"stop_id": "parent1", "stop_name": "Hub", "stop_lat": 43.45, "stop_lon": -80.49, "location_type": 1}]),
            f_old.stops.assign(parent_station="parent1"),
        ],
        ignore_index=True,
    )
    f_new = _make_sample_feed(route_id="new", trip_id="t_new", shape_id="s_new", stop_id="st2", service_id="sv_new")
    f_new.calendar_dates = pd.DataFrame([
        {"service_id": "sv_new", "date": "20270111", "exception_type": 1}
    ])
    p_old = tmp_path / "old.zip"
    p_new = tmp_path / "new.zip"
    f_old.to_file(p_old)
    f_new.to_file(p_new)

    # Multi-feed load filters each feed individually (2026-12-14 -> only f_old matches; f_new raises).
    with pytest.raises(ServiceDateError, match="2027-01-11 to 2027-01-11"):
        load_feeds([p_old, p_new], cache_dir=tmp_path / "cache", service_date="2026-12-14")

    # Fallback warns and selects nearest active weekday for f_new.
    with pytest.warns(UserWarning, match="falling back to nearest active weekday 2027-01-11"):
        combined = load_feeds(
            [p_old, p_new],
            cache_dir=tmp_path / "cache",
            service_date="2026-12-14",
            fallback_to_nearest_weekday=True,
        )
    assert set(combined.routes["route_id"]) == {"old", "new"}
    assert "parent1" in set(combined.stops["stop_id"])

    # Direct single-feed restriction drops inactive routes cleanly.
    merged = gk.concatenate_feeds([f_old, f_new])
    only_dec = restrict_feed_to_service_date(merged, "2026-12-14")
    assert set(only_dec.routes["route_id"]) == {"old"}

    # Calendar-less feed passes through unchanged.
    no_cal = _make_sample_feed(route_id="nc")
    no_cal.calendar_dates = None
    no_cal.calendar = None
    assert set(restrict_feed_to_service_date(no_cal, "2026-12-14").routes["route_id"]) == {"nc"}


def test_restrict_feed_fallback_calls_restrict_to_dates_once(monkeypatch):
    feed = _make_sample_feed(route_id="sparse", service_id="sv_sparse")
    feed.calendar = pd.DataFrame([
        {
            "service_id": "sv_sparse",
            "monday": 1,
            "tuesday": 1,
            "wednesday": 1,
            "thursday": 1,
            "friday": 1,
            "saturday": 0,
            "sunday": 0,
            "start_date": "20260101",
            "end_date": "20260109",
        }
    ])
    feed.calendar_dates = pd.DataFrame([
        {"service_id": "sv_sparse", "date": "20260109", "exception_type": 2},
        {"service_id": "sv_sparse", "date": "20260202", "exception_type": 1},
    ])
    calls: list[list[str]] = []
    orig_restrict = feed.restrict_to_dates

    def spy_restrict(dates):
        calls.append(list(dates))
        return orig_restrict(dates)

    monkeypatch.setattr(feed, "restrict_to_dates", spy_restrict)
    with pytest.warns(UserWarning, match="falling back to nearest active weekday 2026-01-08"):
        restricted = restrict_feed_to_service_date(
            feed,
            "2026-01-20",
            fallback_to_nearest_weekday=True,
        )
    assert calls == [["20260108"]]
    assert set(restricted.routes["route_id"]) == {"sparse"}


def test_load_feeds_shared_fallback_date_for_overlapping_feeds(tmp_path):
    # Feed A active Mon Jan 5 - Fri Jan 9; Feed B active Wed Jan 7 - Wed Jan 14.
    # Default target Tue Jan 20 -> both feeds should fall back together to shared Fri Jan 9.
    f_a = _make_sample_feed(route_id="a", trip_id="ta", shape_id="sa", stop_id="sta", service_id="sva")
    f_a.calendar = pd.DataFrame([
        {
            "service_id": "sva",
            "monday": 1,
            "tuesday": 1,
            "wednesday": 1,
            "thursday": 1,
            "friday": 1,
            "saturday": 0,
            "sunday": 0,
            "start_date": "20260105",
            "end_date": "20260109",
        }
    ])
    f_a.calendar_dates = None

    f_b = _make_sample_feed(route_id="b", trip_id="tb", shape_id="sb", stop_id="stb", service_id="svb")
    f_b.calendar = pd.DataFrame([
        {
            "service_id": "svb",
            "monday": 1,
            "tuesday": 1,
            "wednesday": 1,
            "thursday": 1,
            "friday": 1,
            "saturday": 0,
            "sunday": 0,
            "start_date": "20260107",
            "end_date": "20260114",
        },
        {
            "service_id": "svb_late",
            "monday": 1,
            "tuesday": 1,
            "wednesday": 1,
            "thursday": 1,
            "friday": 1,
            "saturday": 0,
            "sunday": 0,
            "start_date": "20260112",
            "end_date": "20260114",
        },
    ])
    f_b.routes = pd.concat(
        [
            f_b.routes,
            pd.DataFrame([
                {
                    "route_id": "b_late",
                    "agency_id": "grt",
                    "route_short_name": "b_late",
                    "route_long_name": "Route b_late",
                    "route_type": 3,
                    "route_color": "00ff00",
                }
            ]),
        ],
        ignore_index=True,
    )
    f_b.trips = pd.concat(
        [
            f_b.trips,
            pd.DataFrame([
                {"route_id": "b_late", "service_id": "svb_late", "trip_id": "tb_late", "shape_id": "sb"}
            ]),
        ],
        ignore_index=True,
    )
    f_b.calendar_dates = None

    p_a = tmp_path / "a.zip"
    p_b = tmp_path / "b.zip"
    f_a.to_file(p_a)
    f_b.to_file(p_b)

    with pytest.warns(UserWarning, match="shared nearest active weekday 2026-01-09"):
        combined = load_feeds(
            [p_a, p_b],
            cache_dir=tmp_path / "cache",
            service_date="2026-01-20",
            fallback_to_nearest_weekday=True,
        )
    # Both feeds restricted to shared 2026-01-09: b_late (active only Jan 12-14) is excluded.
    assert set(combined.routes["route_id"]) == {"a", "b"}
    assert set(combined.trips["trip_id"]) == {"ta", "tb"}


def test_load_feeds_default_date_skips_holidays_and_reduced_service(tmp_path, caplog):
    # Thu Dec 24 - Fri Jan 1 runs reduced service (one trip, none on Dec 25); regular service has three.
    feed = _make_sample_feed(route_id="r", trip_id="t_hol", shape_id="s", stop_id="st", service_id="hol")
    feed.trips = pd.concat(
        [feed.trips, *(feed.trips.assign(trip_id=f"t{i}", service_id="reg") for i in range(3))],
        ignore_index=True,
    )
    feed.stop_times = pd.concat(
        [feed.stop_times, *(feed.stop_times.assign(trip_id=f"t{i}") for i in range(3))],
        ignore_index=True,
    )
    holiday = [d for d in pd.date_range("2026-12-24", "2027-01-01") if d.day != 25]
    regular = pd.date_range("2027-01-02", "2027-02-28")
    feed.calendar = None
    feed.calendar_dates = pd.DataFrame(
        [
            {"service_id": sid, "date": d.strftime("%Y%m%d"), "exception_type": 1}
            for sid, days in (("hol", holiday), ("reg", regular))
            for d in days
        ]
    )
    path = tmp_path / "feed.zip"
    feed.to_file(path)

    with caplog.at_level(logging.INFO, logger="jarret.gtfs"):
        default = load_feeds([path], service_date="2026-12-24", fallback_to_nearest_weekday=True)
    assert set(default.trips["trip_id"]) == {"t0", "t1", "t2"}
    assert "2027-01-04" in caplog.text

    # An explicit date is used exactly as given.
    explicit = load_feeds([path], service_date="2026-12-24")
    assert set(explicit.trips["trip_id"]) == {"t_hol"}


def test_get_route_metadata_includes_agency_fields_on_standalone_feed():
    feed = _make_sample_feed(route_id="r1", trip_id="t1", stop_id="st1")
    meta = get_route_metadata(feed)
    assert meta["r1"]["agency_id"] == "grt"
    assert meta["r1"]["agency_name"] == "GRT"
    assert meta["r1"]["agency"] == "grt"

    # Multi-agency standalone feed maps each route to its agency row.
    multi = _make_sample_feed(route_id="r1", trip_id="t1", stop_id="st1")
    multi.agency = pd.DataFrame([
        {
            "agency_id": "a1",
            "agency_name": "Agency One",
            "agency_url": "https://one.example",
            "agency_timezone": "America/Toronto",
        },
        {
            "agency_id": "a2",
            "agency_name": "Agency Two",
            "agency_url": "https://two.example",
            "agency_timezone": "America/Toronto",
        },
    ])
    multi.routes = pd.DataFrame([
        {"route_id": "r1", "agency_id": "a1", "route_short_name": "1", "route_type": 3},
        {"route_id": "r2", "agency_id": "a2", "route_short_name": "2", "route_type": 2},
        {"route_id": "r3", "agency_id": "", "route_short_name": "3", "route_type": 3},
    ])
    multi_meta = get_route_metadata(multi)
    assert multi_meta["r1"]["agency_id"] == "a1"
    assert multi_meta["r1"]["agency_name"] == "Agency One"
    assert multi_meta["r1"]["agency"] == "a1"
    assert multi_meta["r2"]["agency_id"] == "a2"
    assert multi_meta["r2"]["agency_name"] == "Agency Two"
    assert multi_meta["r3"]["agency_id"] is None
    assert multi_meta["r3"]["agency_name"] is None
    assert multi_meta["r3"]["agency"] is None


def test_load_feeds_resolves_blank_agencies_in_single_agency_feeds(tmp_path):
    # Feed 1: blank agency_id on route, populated agency_id + agency_name in agency.txt.
    f1 = _make_sample_feed(route_id="10", trip_id="t10", shape_id="s10", stop_id="st10", service_id="sv10")
    f1.agency = pd.DataFrame([
        {
            "agency_id": "go",
            "agency_name": "GO Transit",
            "agency_url": "https://gotransit.example",
            "agency_timezone": "America/Toronto",
        }
    ])
    f1.routes = f1.routes.assign(agency_id="")

    # Feed 2: blank agency_id in BOTH agency.txt and routes.txt; only agency_name is set.
    f2 = _make_sample_feed(route_id="20", trip_id="t20", shape_id="s20", stop_id="st20", service_id="sv20")
    f2.agency = pd.DataFrame([
        {
            "agency_id": "",
            "agency_name": "UP Express",
            "agency_url": "https://upexpress.example",
            "agency_timezone": "America/Toronto",
        }
    ])
    f2.routes = f2.routes.drop(columns=["agency_id"])

    p1 = tmp_path / "f1.zip"
    p2 = tmp_path / "f2.zip"
    f1.to_file(p1)
    f2.to_file(p2)

    combined = load_feeds([p1, p2], cache_dir=tmp_path / "cache")
    meta = get_route_metadata(combined)
    assert meta["10"]["agency_id"] == "go"
    assert meta["10"]["agency_name"] == "GO Transit"
    assert meta["10"]["agency"] == "go"
    assert meta["20"]["agency_id"] is None
    assert meta["20"]["agency_name"] == "UP Express"
    assert meta["20"]["agency"] == "UP Express"


def test_load_feeds_preserves_unprefixed_agencies_on_combine_feeds(tmp_path):
    # Both feeds collide on route_id="1", trip_id="t1", agency_id="shared", triggering combine_feeds().
    f1 = _make_sample_feed(route_id="1", trip_id="t1", shape_id="s1", stop_id="st1", service_id="sv1")
    f1.agency = pd.DataFrame([
        {
            "agency_id": "shared",
            "agency_name": "North Transit",
            "agency_url": "https://north.example",
            "agency_timezone": "America/Toronto",
        }
    ])
    f1.routes = f1.routes.assign(agency_id="shared")

    f2 = _make_sample_feed(route_id="1", trip_id="t1", shape_id="s2", stop_id="st2", service_id="sv2")
    f2.agency = pd.DataFrame([
        {
            "agency_id": "shared",
            "agency_name": "South Transit",
            "agency_url": "https://south.example",
            "agency_timezone": "America/Toronto",
        }
    ])
    f2.routes = f2.routes.assign(agency_id="shared")

    p1 = tmp_path / "north.zip"
    p2 = tmp_path / "south.zip"
    f1.to_file(p1)
    f2.to_file(p2)

    combined = load_feeds([p1, p2], cache_dir=tmp_path / "cache")
    assert len(combined.routes) == 2
    # gtfs_kit prefixes route_id and agency_id during combine_feeds.
    assert any(rid.startswith(("0_", "1_")) for rid in combined.routes["route_id"])
    meta = get_route_metadata(combined)
    assert {info["agency_id"] for info in meta.values()} == {"shared"}
    assert {info["agency_name"] for info in meta.values()} == {"North Transit", "South Transit"}
    assert {info["agency"] for info in meta.values()} == {"shared"}
