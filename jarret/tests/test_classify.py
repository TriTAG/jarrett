"""Unit tests for schedule-based Service Level classification."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString

from jarret.classify import (
    classify_service_levels,
    detect_stopping_patterns,
    format_service_level_report,
    format_stopping_pattern_report,
    resolve_classification_overrides,
    resolve_stopping_pattern_overrides,
)
from jarret.config import (
    DEFAULT_SERVICE_LEVELS,
    ClassificationConfig,
    ClassificationOverrideConfig,
    ClassificationWindowsConfig,
    ServiceLevelConfig,
    StoppingPatternsConfig,
    TimeWindow,
)
from jarret.route_groups import ResolvedRouteGroups, RouteGroupConfig
from jarret.topology import canonical_edge


class _IdentityUTM:
    """Planar 1:1 projector treating ``(lon, lat)`` directly as metres ``(x, y)``."""

    def __call__(self, x, y, inverse: bool = False):
        return x, y


def _fmt_time(seconds: float) -> str:
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _edge_graph(
    nodes: dict[int, tuple[float, float]],
    edges: list[tuple[int, int, int] | tuple[int, int, int, LineString]],
) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for nid, (x, y) in nodes.items():
        g.add_node(nid, x=float(x), y=float(y))
    for entry in edges:
        if len(entry) == 3:
            u, v, k = entry
            geom_uv = LineString([nodes[u], nodes[v]])
        else:
            u, v, k, geom_uv = entry
        g.add_edge(u, v, key=k, geom=geom_uv, length=geom_uv.length)
        rev = LineString(list(reversed(geom_uv.coords)))
        g.add_edge(v, u, key=k, geom=rev, length=rev.length)
    return g


@dataclass
class _TripSpec:
    trip_id: str
    route_id: str
    shape_id: str
    stop_ids: list[str]
    times_s: list[float]
    direction_id: int | str | None = None


def _make_schedule(
    stops: dict[str, tuple[float, float]],
    trip_specs: list[_TripSpec],
    *,
    frequencies: list[dict[str, object]] | None = None,
    include_direction_id: bool = True,
):
    stops_df = pd.DataFrame(
        [
            {"stop_id": sid, "stop_name": sid, "stop_lat": y, "stop_lon": x}
            for sid, (x, y) in stops.items()
        ]
    )
    trip_rows = []
    st_rows = []
    for spec in trip_specs:
        row: dict[str, object] = {
            "trip_id": spec.trip_id,
            "route_id": spec.route_id,
            "shape_id": spec.shape_id,
        }
        if include_direction_id:
            row["direction_id"] = spec.direction_id
        trip_rows.append(row)
        for seq, (sid, t_s) in enumerate(zip(spec.stop_ids, spec.times_s)):
            t_str = _fmt_time(t_s)
            st_rows.append(
                {
                    "trip_id": spec.trip_id,
                    "stop_id": sid,
                    "stop_sequence": seq,
                    "arrival_time": t_str,
                    "departure_time": t_str,
                }
            )
    trips_df = pd.DataFrame(trip_rows)
    stop_times_df = pd.DataFrame(st_rows)
    freq_df = pd.DataFrame(frequencies) if frequencies is not None else None
    return SimpleNamespace(
        stops=stops_df,
        trips=trips_df,
        stop_times=stop_times_df,
        frequencies=freq_df,
    )


def _even_times(start_s: float, end_s: float, step_s: float) -> list[float]:
    times: list[float] = []
    t = start_s
    while t < end_s - 1e-6:
        times.append(t)
        t += step_s
    return times


def _fixed_frequent_levels(max_headway_min: float = 15.0) -> tuple[ServiceLevelConfig, ...]:
    return (
        ServiceLevelConfig(
            name="frequent",
            kind="headway",
            max_headway=max_headway_min,
            width=6.0,
            color="c8102e",
        ),
        *DEFAULT_SERVICE_LEVELS[1:],
    )


def _single_corridor_trips(
    route_id: str,
    fwd_times: list[float],
    rev_times: list[float] | None = None,
    *,
    shape_fwd: str = "sf",
    shape_rev: str = "sr",
    stops_fwd: list[str] | None = None,
    stops_rev: list[str] | None = None,
    travel_s: float = 60.0,
) -> list[_TripSpec]:
    sf_stops = stops_fwd or ["s0", "s1"]
    sr_stops = stops_rev or ["s1", "s0"]
    specs: list[_TripSpec] = []
    for idx, t in enumerate(fwd_times):
        # Passing time at edge midpoint is t; offset stops symmetrically by travel_s / 2.
        half = travel_s / 2.0
        specs.append(
            _TripSpec(
                trip_id=f"{route_id}_f_{idx}",
                route_id=route_id,
                shape_id=shape_fwd,
                stop_ids=sf_stops,
                times_s=[t - half, t + half],
                direction_id=0,
            )
        )
    if rev_times is not None:
        for idx, t in enumerate(rev_times):
            half = travel_s / 2.0
            specs.append(
                _TripSpec(
                    trip_id=f"{route_id}_r_{idx}",
                    route_id=route_id,
                    shape_id=shape_rev,
                    stop_ids=sr_stops,
                    times_s=[t - half, t + half],
                    direction_id=1,
                )
            )
    return specs


def _single_corridor_setup():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0)])
    paths = {"sf": [(0, 1, 0)], "sr": [(1, 0, 0)]}
    stops = {"s0": (0.0, 0.0), "s1": (1000.0, 0.0)}
    return g, paths, stops


def test_every_window_required_independently():
    g, paths, stops = _single_corridor_setup()
    am = _even_times(7 * 3600, 9 * 3600, 900)
    mid = _even_times(9 * 3600, 15 * 3600, 900)
    pm = _even_times(15 * 3600, 18.5 * 3600, 900)
    sparse_am = [7 * 3600 + 600, 8 * 3600 + 1800]
    sparse_mid = [10 * 3600, 12 * 3600, 14 * 3600]
    sparse_pm = [15 * 3600 + 600, 18 * 3600]

    trips = (
        _single_corridor_trips("all_ok", am + mid + pm, am + mid + pm)
        + _single_corridor_trips("am_fail", sparse_am + mid + pm, am + mid + pm)
        + _single_corridor_trips("mid_fail", am + sparse_mid + pm, am + mid + pm)
        + _single_corridor_trips("pm_fail", am + mid + sparse_pm, am + mid + pm)
    )
    sched = _make_schedule(stops, trips)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels == {
        "all_ok": "frequent",
        "am_fail": "all-day",
        "mid_fail": "all-day",
        "pm_fail": "all-day",
    }


def test_window_edges_and_waits_vs_median():
    g, paths, stops = _single_corridor_setup()
    # AM window [07:00, 09:00):
    # Keep internal gaps tightly at 15m except a 33m start wait (2.2x 15m <= 2.25x).
    am_start_wait_ok = [7 * 3600 + 33 * 60 + k * 900 for k in range(5)]  # last = 08:33 -> end wait 27m
    # A 35m start wait (> 2.25 * 15 = 33.75m) fails max gap even though median is 15m.
    am_start_wait_fail = [7 * 3600 + 35 * 60 + k * 900 for k in range(5)]
    # Exact boundary: 09:00 trip is excluded from AM, so only 1 trip [07:00] remains in AM -> fails.
    am_one_trip_plus_boundary = [7 * 3600, 9 * 3600]

    # Exact 07:00 included in AM with 15m gaps -> passes!
    am_exact_start = _even_times(7 * 3600, 9 * 3600, 900)
    mid_ok = _even_times(9 * 3600, 15 * 3600, 900)
    pm_ok = _even_times(15 * 3600, 18.5 * 3600, 900)

    trips = (
        _single_corridor_trips("exact_start", am_exact_start + mid_ok + pm_ok)
        + _single_corridor_trips("wait_ok", am_start_wait_ok + mid_ok + pm_ok)
        + _single_corridor_trips("wait_fail", am_start_wait_fail + mid_ok + pm_ok)
        + _single_corridor_trips("boundary_fail", am_one_trip_plus_boundary + mid_ok + pm_ok)
    )
    sched = _make_schedule(stops, trips)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels["exact_start"] == "frequent"
    assert res.route_levels["wait_ok"] == "frequent"
    assert res.route_levels["wait_fail"] == "all-day"
    assert res.route_levels["boundary_fail"] == "all-day"


def test_zero_or_one_trip_fails_headway_and_all_day():
    g, paths, stops = _single_corridor_setup()
    # 1 midday trip fails both frequent and all-day -> peak-only.
    # 0 midday trips with AM+PM trips -> peak-only.
    # 0 daytime trips -> infrequent.
    trips = (
        _single_corridor_trips("one_mid", [8 * 3600, 12 * 3600, 16 * 3600])
        + _single_corridor_trips("zero_mid", [7.5 * 3600, 8 * 3600, 16 * 3600, 17 * 3600])
        + _single_corridor_trips("night_only", [0.5 * 3600, 23.0 * 3600])
        + _single_corridor_trips("at_pm_end", [18.5 * 3600])  # exact end excluded from daytime
    )
    sched = _make_schedule(stops, trips)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels == {
        "one_mid": "peak-only",
        "zero_mid": "peak-only",
        "night_only": "infrequent",
        "at_pm_end": "infrequent",
    }


def test_headway_allowance_and_max_gap_factor():
    g, paths, stops = _single_corridor_setup()
    # 15m headway, 10% allowance -> 16.5m median passes, 17m fails.
    am_16m = _even_times(7 * 3600, 9 * 3600, 16 * 60)
    mid_16m = _even_times(9 * 3600, 15 * 3600, 16 * 60)
    pm_16m = _even_times(15 * 3600, 18.5 * 3600, 16 * 60)
    am_17m = _even_times(7 * 3600, 9 * 3600, 17 * 60)
    mid_17m = _even_times(9 * 3600, 15 * 3600, 17 * 60)
    pm_17m = _even_times(15 * 3600, 18.5 * 3600, 17 * 60)
    # Internal max gap: 15m * 2.25 = 33.75m (33m ok, 34m fails).
    mid_gap_ok = [9 * 3600 + k * 900 for k in range(10)] + [
        9 * 3600 + 9 * 900 + 33 * 60 + k * 900 for k in range(14)
    ]
    mid_gap_fail = [9 * 3600 + k * 900 for k in range(10)] + [
        9 * 3600 + 9 * 900 + 34 * 60 + k * 900 for k in range(14)
    ]
    am_15m = _even_times(7 * 3600, 9 * 3600, 900)
    pm_15m = _even_times(15 * 3600, 18.5 * 3600, 900)

    trips = (
        _single_corridor_trips("allow_pass", am_16m + mid_16m + pm_16m)
        + _single_corridor_trips("allow_fail", am_17m + mid_17m + pm_17m)
        + _single_corridor_trips("gap_pass", am_15m + mid_gap_ok + pm_15m)
        + _single_corridor_trips("gap_fail", am_15m + mid_gap_fail + pm_15m)
    )
    sched = _make_schedule(stops, trips)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels == {
        "allow_pass": "frequent",
        "allow_fail": "all-day",
        "gap_pass": "frequent",
        "gap_fail": "all-day",
    }


def test_worse_direction_one_way_loop_and_commuter_with_stray_night_trip():
    g, paths, stops = _single_corridor_setup()
    freq = _even_times(7 * 3600, 18.5 * 3600, 900)
    all_day_only = _even_times(9 * 3600, 15 * 3600, 3600)
    trips = (
        # One dir frequent, other dir all-day -> all-day
        _single_corridor_trips("worse_dir", freq, all_day_only)
        # One-way route uses only its one direction -> frequent
        + _single_corridor_trips("one_way", freq)
        # Directional peak commuter with stray night trip in opposite direction -> peak-only
        + _single_corridor_trips("commuter", [8 * 3600], [23 * 3600])
    )
    sched = _make_schedule(stops, trips)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels == {
        "worse_dir": "all-day",
        "one_way": "frequent",
        "commuter": "peak-only",
    }


def test_doubling_back_with_and_without_direction_id_and_first_pass_dedup():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (2000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0)])
    # Trip travels 0->1->2->1->0 (doubles back over edges (0,1,0) and (1,2,0)).
    paths = {"double": [(0, 1, 0), (1, 2, 0), (2, 1, 0), (1, 0, 0)]}
    stops = {"s0": (0.0, 0.0), "s1": (1000.0, 0.0), "s2": (2000.0, 0.0)}

    # With frequent outbound (0->1) and sparse return (1->0):
    # Wait: single trip passing both dirs counts once in EACH direction!
    # So hourly trips every 15 min gives frequent in both directions.
    base_times = _even_times(7 * 3600, 18.5 * 3600, 900)
    # Also test a trip passing (0,1,0) twice in the SAME direction (loop):
    # 0->1->0->1 should count only ONCE per trip at its first pass!
    nodes_loop = {0: (0.0, 0.0), 1: (1000.0, 0.0)}
    g_loop = _edge_graph(nodes_loop, [(0, 1, 0), (0, 1, 1)])
    # Replays edge (0,1,0) in same direction twice during one trip (0->1[k=0] -> 1->0[k=1] -> 0->1[k=0])
    paths_loop = {"replay": [(0, 1, 0), (1, 0, 1), (0, 1, 0)]}
    stops_loop = {"a": (0.0, 0.0), "b": (1000.0, 0.0)}
    # Only 1 trip in AM window at 08:00; if counted twice it would falsely satisfy len >= 2!
    trip_replay = [
        _TripSpec(
            trip_id="r_only",
            route_id="loop_dedup",
            shape_id="replay",
            stop_ids=["a", "b", "a", "b"],
            times_s=[7 * 3600 + 1800, 8 * 3600, 8 * 3600 + 100, 8 * 3600 + 600],
            direction_id=0,
        )
    ]
    res_loop = classify_service_levels(
        _make_schedule(stops_loop, trip_replay),
        g_loop,
        paths_loop,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    assert res_loop.route_levels["loop_dedup"] == "peak-only"

    # Doubling back WITHOUT direction_id: trip creates (None, +1) and (None, -1) groups.
    double_trips = [
        _TripSpec(
            trip_id=f"d_{i}",
            route_id="dbl",
            shape_id="double",
            stop_ids=["s0", "s1", "s2", "s1", "s0"],
            times_s=[t, t + 120, t + 240, t + 360, t + 480],
            direction_id=None,
        )
        for i, t in enumerate(base_times)
    ]
    res_no_dir = classify_service_levels(
        _make_schedule(stops, double_trips, include_direction_id=False),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    assert res_no_dir.route_levels["dbl"] == "frequent"

    # Doubling back WITH direction_id=0.
    double_trips_dir = [
        _TripSpec(
            trip_id=f"dd_{i}",
            route_id="dbl_dir",
            shape_id="double",
            stop_ids=["s0", "s1", "s2", "s1", "s0"],
            times_s=[t, t + 120, t + 240, t + 360, t + 480],
            direction_id=0,
        )
        for i, t in enumerate(base_times)
    ]
    res_with_dir = classify_service_levels(
        _make_schedule(stops, double_trips_dir, include_direction_id=True),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    assert res_with_dir.route_levels["dbl_dir"] == "frequent"


def test_split_street_pairing_rules():
    # Pair: e0 (0->1 at y=0) and e1 (3->2 at y=200), anti-parallel within 1 km -> PAIRED.
    # Perpendicular: e2 (4->5 vertical) -> NOT paired.
    # Same direction parallel: e3 (6->7 at y=200) -> NOT paired.
    # Too far: e4 (9->8 at y=1200) -> NOT paired.
    nodes = {
        0: (0.0, 0.0),
        1: (1000.0, 0.0),
        2: (0.0, 200.0),
        3: (1000.0, 200.0),
        4: (2000.0, 0.0),
        5: (2000.0, 1000.0),
        6: (0.0, 400.0),
        7: (1000.0, 400.0),
        8: (0.0, 1200.0),
        9: (1000.0, 1200.0),
    }
    g = _edge_graph(nodes, [(0, 1, 0), (2, 3, 0), (4, 5, 0), (6, 7, 0), (8, 9, 0)])
    paths = {
        "p0": [(0, 1, 0)],
        "p1": [(3, 2, 0)],
        "p2": [(4, 5, 0)],
        "p3": [(6, 7, 0)],
        "p4": [(9, 8, 0)],
    }
    stops = {f"n{nid}": xy for nid, xy in nodes.items()}
    freq = _even_times(7 * 3600, 18.5 * 3600, 900)
    all_day = _even_times(9 * 3600, 15 * 3600, 3600)

    def _leg(route_id, trip_prefix, shape_id, stop_ids, times, direction_id):
        return [
            _TripSpec(
                trip_id=f"{trip_prefix}_{i}",
                route_id=route_id,
                shape_id=shape_id,
                stop_ids=stop_ids,
                times_s=[t - 30, t + 30],
                direction_id=direction_id,
            )
            for i, t in enumerate(times)
        ]

    trips = (
        # Paired anti-parallel within 1 km: worse (all-day) applies to BOTH e0 and e1.
        _leg("paired", "pa", "p0", ["n0", "n1"], freq, 0)
        + _leg("paired", "pb", "p1", ["n3", "n2"], all_day, 1)
        # Perpendicular leg: e0 stays frequent even though e2 is all-day.
        + _leg("perp", "xa", "p0", ["n0", "n1"], freq, 0)
        + _leg("perp", "xb", "p2", ["n4", "n5"], all_day, 1)
        # Same-direction parallel: NOT paired, e0 stays frequent.
        + _leg("same_dir", "sa", "p0", ["n0", "n1"], freq, 0)
        + _leg("same_dir", "sb", "p3", ["n6", "n7"], all_day, 1)
        # Too far (> 1 km): NOT paired, e0 stays frequent.
        + _leg("too_far", "fa", "p0", ["n0", "n1"], freq, 0)
        + _leg("too_far", "fb", "p4", ["n9", "n8"], all_day, 1)
    )
    res = classify_service_levels(
        _make_schedule(stops, trips),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    e0 = canonical_edge(0, 1, 0)
    e1 = canonical_edge(2, 3, 0)
    assert res.corridor_levels[(e0, "paired")] == "all-day"
    assert res.corridor_levels[(e1, "paired")] == "all-day"
    assert res.corridor_levels[(e0, "perp")] == "frequent"
    assert res.corridor_levels[(e0, "same_dir")] == "frequent"
    assert res.corridor_levels[(e0, "too_far")] == "frequent"


def test_trip_change_stretch_and_drift_rules():
    # Three 1000m edges: 0-1-2-3.
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (2000.0, 0.0), 3: (3000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0), (2, 3, 0)])
    # Long path covers all 3 edges; short path covers edges 0-1 only.
    paths = {
        "full": [(0, 1, 0), (1, 2, 0), (2, 3, 0)],
        "short": [(0, 1, 0)],
    }
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    freq_times = _even_times(7 * 3600, 18.5 * 3600, 900)  # 46 trips
    # Case A: 50% of trips drop off after edge 0 -> > 10% change -> separate stretches:
    # edge 0 is frequent, edges 1 & 2 are all-day.
    trips_split: list[_TripSpec] = []
    for i, t in enumerate(freq_times):
        if i % 2 == 0:
            trips_split.append(
                _TripSpec(f"sp_f_{i}", "split_r", "full", ["s0", "s1", "s2", "s3"], [t, t + 60, t + 120, t + 180], 0)
            )
        else:
            trips_split.append(
                _TripSpec(f"sp_s_{i}", "split_r", "short", ["s0", "s1"], [t, t + 60], 0)
            )

    # Case B: <= 10% trip change across edges (only 1 short-turn out of 46 trips = 2.2%)
    # and drift: 1 edge out of 3 (33% >= 10%) meets frequent -> whole stretch upgrades to frequent!
    # Also test drift < 10%: 950m all-day + 50m frequent (5% < 10%) -> stays all-day.
    nodes_drift = {0: (0.0, 0.0), 1: (50.0, 0.0), 2: (1000.0, 0.0)}
    g_drift = _edge_graph(nodes_drift, [(0, 1, 0), (1, 2, 0)])
    paths_drift = {"full": [(0, 1, 0), (1, 2, 0)], "stub": [(0, 1, 0)]}
    stops_drift = {f"s{i}": xy for i, xy in nodes_drift.items()}
    all_day_times = _even_times(7 * 3600, 18.5 * 3600, 1800)  # 23 trips (every 30m -> all-day)
    # Add 2 stub trips in AM/mid/PM so total change across edge 0/1 stays? Better: use
    # 950m all-day (100 trips? No, just 10% of length threshold with level_change_share=0.5).
    trips_drift = [
        _TripSpec(f"df_{i}", "drift_low", "full", ["s0", "s1", "s2"], [t, t + 10, t + 100], 0)
        for i, t in enumerate(all_day_times)
    ] + [
        _TripSpec(f"ds_{i}", "drift_low", "stub", ["s0", "s1"], [t + 900, t + 910], 0)
        for i, t in enumerate(all_day_times)
    ]

    res_split = classify_service_levels(
        _make_schedule(stops, trips_split),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    assert res_split.corridor_levels[(canonical_edge(0, 1, 0), "split_r")] == "frequent"
    assert res_split.corridor_levels[(canonical_edge(1, 2, 0), "split_r")] == "all-day"
    assert res_split.corridor_levels[(canonical_edge(2, 3, 0), "split_r")] == "all-day"

    # With level_change_share = 1.0, both edges are forced into one stretch.
    # Edge 0 (50m) is frequent (5% of 1000m < 10%), so whole stretch stays all-day!
    res_drift_low = classify_service_levels(
        _make_schedule(stops_drift, trips_drift),
        g_drift,
        paths_drift,
        _IdentityUTM(),
        ClassificationConfig(level_change_share=1.0),
        _fixed_frequent_levels(15.0),
    )
    assert res_drift_low.route_levels["drift_low"] == "all-day"

    # Same setup on 100m + 900m (10% >= 10%) upgrades whole stretch to frequent!
    nodes_drift_ok = {0: (0.0, 0.0), 1: (100.0, 0.0), 2: (1000.0, 0.0)}
    g_drift_ok = _edge_graph(nodes_drift_ok, [(0, 1, 0), (1, 2, 0)])
    stops_drift_ok = {f"s{i}": xy for i, xy in nodes_drift_ok.items()}
    res_drift_ok = classify_service_levels(
        _make_schedule(stops_drift_ok, trips_drift),
        g_drift_ok,
        paths_drift,
        _IdentityUTM(),
        ClassificationConfig(level_change_share=1.0),
        _fixed_frequent_levels(15.0),
    )
    assert res_drift_ok.route_levels["drift_low"] == "frequent"


def test_short_piece_absorption_tie_break_and_overall_level():
    # Build 0-1 (200m, frequent) -- 1-2 (500m, all-day) -- 2-3 (500m, peak-only)
    # Use level_change_share=0.0 so each edge is its own stretch before absorption.
    # Edge 0-1 (200m < 300m) is absorbed by its neighbour 1-2 (all-day) ->
    # overall route level becomes all-day (computed AFTER absorption)!
    nodes = {0: (0.0, 0.0), 1: (200.0, 0.0), 2: (700.0, 0.0), 3: (1200.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0), (2, 3, 0)])
    paths = {
        "p0": [(0, 1, 0)],
        "p01": [(0, 1, 0), (1, 2, 0)],
        "p_all": [(0, 1, 0), (1, 2, 0), (2, 3, 0)],
    }
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    freq_times = _even_times(7 * 3600, 18.5 * 3600, 900)
    # Give p0 extra trips so e0 is frequent, p01 has 30m trips (all-day), p_all has AM/PM only (peak-only).
    trips = (
        [
            _TripSpec(f"f_{i}", "abs", "p0", ["s0", "s1"], [t, t + 20], 0)
            for i, t in enumerate(freq_times)
        ]
        + [
            _TripSpec(f"a_{i}", "abs", "p01", ["s0", "s1", "s2"], [t, t + 20, t + 70], 0)
            for i, t in enumerate(_even_times(7 * 3600, 18.5 * 3600, 1800))
        ]
        + [
            _TripSpec(f"p_{i}", "abs", "p_all", ["s0", "s1", "s2", "s3"], [t, t + 20, t + 70, t + 120], 0)
            for i, t in enumerate([7.5 * 3600, 8.0 * 3600, 16.0 * 3600, 17.0 * 3600])
        ]
    )
    res = classify_service_levels(
        _make_schedule(stops, trips),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(level_change_share=0.0, min_stretch_m=300.0),
        _fixed_frequent_levels(15.0),
    )
    # Short 200m frequent stub is absorbed into 500m all-day neighbour -> overall level is all-day!
    assert res.corridor_levels[(canonical_edge(0, 1, 0), "abs")] == "all-day"
    assert res.corridor_levels[(canonical_edge(1, 2, 0), "abs")] == "all-day"
    assert res.corridor_levels[(canonical_edge(2, 3, 0), "abs")] == "peak-only"
    assert res.route_levels["abs"] == "all-day"

    # Tie-break: equal-length neighbours (500m frequent vs 500m all-day) around a 200m peak-only middle.
    nodes_t = {0: (0.0, 0.0), 1: (500.0, 0.0), 2: (700.0, 0.0), 3: (1200.0, 0.0)}
    g_t = _edge_graph(nodes_t, [(0, 1, 0), (1, 2, 0), (2, 3, 0)])
    stops_t = {f"s{i}": xy for i, xy in nodes_t.items()}
    paths_t = {
        "left": [(0, 1, 0)],
        "mid": [(1, 2, 0)],
        "right": [(2, 3, 0)],
    }
    trips_t = (
        [
            _TripSpec(f"l_{i}", "tie", "left", ["s0", "s1"], [t, t + 20], 0)
            for i, t in enumerate(freq_times)
        ]
        + [
            _TripSpec(f"m_{i}", "tie", "mid", ["s1", "s2"], [t, t + 20], 0)
            for i, t in enumerate([7.5 * 3600, 16.5 * 3600])
        ]
        + [
            _TripSpec(f"r_{i}", "tie", "right", ["s2", "s3"], [t, t + 20], 0)
            for i, t in enumerate(_even_times(7 * 3600, 18.5 * 3600, 1800))
        ]
    )
    res_t = classify_service_levels(
        _make_schedule(stops_t, trips_t),
        g_t,
        paths_t,
        _IdentityUTM(),
        ClassificationConfig(level_change_share=0.0, min_stretch_m=300.0),
        _fixed_frequent_levels(15.0),
    )
    # Tie between 500m frequent and 500m all-day breaks to higher level (frequent)!
    assert res_t.corridor_levels[(canonical_edge(1, 2, 0), "tie")] == "frequent"


def test_frequencies_txt_expansion_multiple_windows():
    g, paths, stops = _single_corridor_setup()
    # One template trip expanded across three separate frequency windows.
    template = [_TripSpec("tmpl_1", "freq_r", "sf", ["s0", "s1"], [0.0, 60.0], direction_id=0)]
    freq_rows = [
        {"trip_id": "tmpl_1", "start_time": "07:00:00", "end_time": "09:00:00", "headway_secs": 600},
        {"trip_id": "tmpl_1", "start_time": "09:00:00", "end_time": "15:00:00", "headway_secs": 900},
        {"trip_id": "tmpl_1", "start_time": "15:00:00", "end_time": "18:30:00", "headway_secs": 600},
    ]
    sched = _make_schedule(stops, template, frequencies=freq_rows)
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert res.route_levels["freq_r"] == "frequent"


def test_moving_windows_shifts_daytime_span():
    g, paths, stops = _single_corridor_setup()
    # Trip at 20:00 is infrequent under default [07:00, 18:30), peak-only under extended PM window.
    trips = _single_corridor_trips("eve", [20 * 3600])
    sched = _make_schedule(stops, trips)
    default_res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), _fixed_frequent_levels(15.0)
    )
    assert default_res.route_levels["eve"] == "infrequent"

    extended_cfg = ClassificationConfig(
        windows=ClassificationWindowsConfig(
            am_peak=TimeWindow(7 * 3600, 9 * 3600),
            midday=TimeWindow(9 * 3600, 15 * 3600),
            pm_peak=TimeWindow(15 * 3600, 22 * 3600),
        )
    )
    ext_res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), extended_cfg, _fixed_frequent_levels(15.0)
    )
    assert ext_res.route_levels["eve"] == "peak-only"


def test_custom_headway_auto_discovery_and_report_format():
    g, paths, stops = _single_corridor_setup()
    t10 = _even_times(7 * 3600, 18.5 * 3600, 600)
    t20 = _even_times(7 * 3600, 18.5 * 3600, 1200)
    t60 = _even_times(9 * 3600, 15 * 3600, 3600)
    trips = (
        _single_corridor_trips("r10", t10)
        + _single_corridor_trips("r20", t20)
        + _single_corridor_trips("r60", t60)
    )
    sched = _make_schedule(stops, trips)
    custom_levels = (
        ServiceLevelConfig(name="very-frequent", kind="headway", max_headway=10.0, width=8.0, color="c8102e"),
        ServiceLevelConfig(name="frequent", kind="headway", max_headway="auto", width=6.0, color="e11d48"),
        *DEFAULT_SERVICE_LEVELS[1:],
    )
    # Candidate headways strictly > 10 are (15, 20, 30, 60).
    # At 15 min: 1/3 (r10) meets auto_rank -> >= 10%, so discovers 15!
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), ClassificationConfig(), custom_levels
    )
    assert res.auto_level_name == "frequent"
    assert res.discovered_headway == 15.0
    assert res.route_levels == {"r10": "very-frequent", "r20": "all-day", "r60": "all-day"}

    report = format_service_level_report(
        res,
        route_metadata={
            "r10": {"route_short_name": "10"},
            "r20": {"route_short_name": "20"},
            "r60": {"route_short_name": "60"},
        },
    )
    assert "very-frequent: <= 10 min (configured)" in report
    assert "frequent: <= 15 min (discovered)" in report
    assert "very-frequent (1): 10" in report
    assert "all-day (2): 20, 60" in report

    # Fallback warning when NO candidate reaches discovery_share
    only_all_day = _make_schedule(stops, _single_corridor_trips("slow", t60))
    with pytest.warns(UserWarning, match="falling back"):
        fallback_res = classify_service_levels(
            only_all_day,
            g,
            paths,
            _IdentityUTM(),
            ClassificationConfig(discovery_headways=(10.0, 15.0, 20.0)),
            DEFAULT_SERVICE_LEVELS,
        )
    assert fallback_res.discovered_headway == 20.0


def test_report_lists_routes_changing_level_along_length():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (3000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0)])
    paths = {"full": [(0, 1, 0), (1, 2, 0)], "short": [(0, 1, 0)]}
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    freq_times = _even_times(7 * 3600, 18.5 * 3600, 900)
    trips = [
        _TripSpec(f"f_{i}", "r51", "full", ["s0", "s1", "s2"], [t, t + 60, t + 180], 0)
        if i % 2 == 0
        else _TripSpec(f"s_{i}", "r51", "short", ["s0", "s1"], [t, t + 60], 0)
        for i, t in enumerate(freq_times)
    ]
    res = classify_service_levels(
        _make_schedule(stops, trips),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    report = format_service_level_report(res, {"r51": {"route_short_name": "51"}})
    assert "Route 51 (frequent): frequent 1.0 km, all-day 2.0 km" in report


def test_trip_change_ten_percent_boundary_and_late_night_25h():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (2000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0)])
    paths = {"full": [(0, 1, 0), (1, 2, 0)], "short": [(0, 1, 0)]}
    stops = {f"s{i}": xy for i, xy in nodes.items()}

    # 10 total trips on edge 0: 9 continue to edge 1, 1 terminates (1/10 = 10% <= 10%).
    # Make edge 0 frequent and edge 1 all-day by putting all 10 trips evenly except 1 extra short trip
    # at exact boundary: use 10 trips over a compressed custom window so 10% = 1 trip!
    compact_cfg = ClassificationConfig(
        windows=ClassificationWindowsConfig(
            am_peak=TimeWindow(7 * 3600, 7 * 3600 + 3600),
            midday=TimeWindow(8 * 3600, 9 * 3600),
            pm_peak=TimeWindow(9 * 3600, 10 * 3600),
        ),
        level_change_share=0.10,
    )
    # Put 1 short trip in midday (1/11 = 9.1% <= 10%) vs 2 short trips (2/12 = 16.7% > 10%).
    am_ok = [7 * 3600 + 600, 7 * 3600 + 1500, 7 * 3600 + 2400, 7 * 3600 + 3300]
    pm_ok = [9 * 3600 + 600, 9 * 3600 + 1500, 9 * 3600 + 2400, 9 * 3600 + 3300]
    mid_sparse = [8 * 3600 + 900, 8 * 3600 + 2700]
    sched = _make_schedule(
        stops,
        [
            # Late-night-only route past 24:00:00
            _TripSpec("ln_1", "late_night", "short", ["s0", "s1"], [24 * 3600 + 1800, 24 * 3600 + 1860], 0),
            _TripSpec("ln_2", "late_night", "short", ["s0", "s1"], [25 * 3600 + 900, 25 * 3600 + 960], 0),
        ]
        + [
            _TripSpec(f"f15_{i}", "mid_split_10", "full", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
            for i, t in enumerate(am_ok + mid_sparse + pm_ok)
        ]
        + [
            # 1 short trip in midday (1/11 = 9.1% <= 10%) upgrades edge 0 raw level to frequent!
            _TripSpec("s15_0", "mid_split_10", "short", ["s0", "s1"], [8 * 3600 + 1800, 8 * 3600 + 1860], 0)
        ]
        + [
            _TripSpec(f"f15b_{i}", "mid_split_over", "full", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
            for i, t in enumerate(am_ok + mid_sparse + pm_ok)
        ]
        + [
            # 2 short trips (2/12 = 16.7% > 10%) keep edge 0 and edge 1 separate!
            _TripSpec("s15b_0", "mid_split_over", "short", ["s0", "s1"], [8 * 3600 + 1800, 8 * 3600 + 1860], 0),
            _TripSpec("s15b_1", "mid_split_over", "short", ["s0", "s1"], [8 * 3600 + 1830, 8 * 3600 + 1890], 0),
        ],
    )
    res = classify_service_levels(
        sched, g, paths, _IdentityUTM(), compact_cfg, _fixed_frequent_levels(15.0)
    )
    e0 = canonical_edge(0, 1, 0)
    e1 = canonical_edge(1, 2, 0)
    assert res.route_levels["late_night"] == "infrequent"
    # <= 10% change merges both edges into one stretch, so drift upgrades BOTH to frequent!
    assert res.corridor_levels[(e0, "mid_split_10")] == "frequent"
    assert res.corridor_levels[(e1, "mid_split_10")] == "frequent"
    # > 10% change keeps edges separate, so edge 1 remains all-day!
    assert res.corridor_levels[(e0, "mid_split_over")] == "frequent"
    assert res.corridor_levels[(e1, "mid_split_over")] == "all-day"


def test_short_pieces_absorbed_shortest_first():
    # Chain: 0-1 (500m, frequent) -- 1-2 (200m, peak-only) -- 2-3 (100m, all-day) -- 3-4 (500m, peak-only)
    # Shortest short piece is 2-3 (100m, all-day). Its neighbours are 1-2 (200m, peak-only)
    # and 3-4 (500m, peak-only), so 2-3 becomes peak-only and merges with 1-2 and 3-4 into 800m peak-only!
    # Therefore 1-2 is NO longer short and stays peak-only (instead of being absorbed into 500m frequent!).
    nodes = {
        0: (0.0, 0.0),
        1: (500.0, 0.0),
        2: (700.0, 0.0),
        3: (800.0, 0.0),
        4: (1300.0, 0.0),
    }
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0)])
    paths = {
        "e0": [(0, 1, 0)],
        "e1": [(1, 2, 0)],
        "e2": [(2, 3, 0)],
        "e3": [(3, 4, 0)],
    }
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    freq_times = _even_times(7 * 3600, 18.5 * 3600, 900)
    all_day_times = _even_times(7 * 3600, 18.5 * 3600, 1800)
    peak_times = [7.5 * 3600, 16.5 * 3600]
    trips = (
        [_TripSpec(f"a_{i}", "ord", "e0", ["s0", "s1"], [t, t + 20], 0) for i, t in enumerate(freq_times)]
        + [_TripSpec(f"b_{i}", "ord", "e1", ["s1", "s2"], [t, t + 20], 0) for i, t in enumerate(peak_times)]
        + [_TripSpec(f"c_{i}", "ord", "e2", ["s2", "s3"], [t, t + 20], 0) for i, t in enumerate(all_day_times)]
        + [_TripSpec(f"d_{i}", "ord", "e3", ["s3", "s4"], [t, t + 20], 0) for i, t in enumerate(peak_times)]
    )
    res = classify_service_levels(
        _make_schedule(stops, trips),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(level_change_share=0.0, min_stretch_m=300.0),
        _fixed_frequent_levels(15.0),
    )
    assert res.corridor_levels[(canonical_edge(0, 1, 0), "ord")] == "frequent"
    assert res.corridor_levels[(canonical_edge(1, 2, 0), "ord")] == "peak-only"
    assert res.corridor_levels[(canonical_edge(2, 3, 0), "ord")] == "peak-only"
    assert res.corridor_levels[(canonical_edge(3, 4, 0), "ord")] == "peak-only"


@pytest.mark.parametrize(("stray_count", "main_level"), [(1, "all-day"), (7, "peak-only")])
def test_stray_trips_do_not_count_as_a_direction(stray_count, main_level):
    # Direction 0 runs on e0, direction 1 on the parallel street e1, except for a few
    # variant trips that use e0 the other way. e0 carries 64 direction-0 trips, so 1
    # stray is under level_change_share (10%) and 7 are over it.
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (0.0, 200.0), 3: (1000.0, 200.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (2, 3, 0)])
    paths = {"east": [(0, 1, 0)], "west": [(3, 2, 0)], "stray": [(1, 0, 0)]}
    stops = {f"n{nid}": xy for nid, xy in nodes.items()}
    frequent = _even_times(7 * 3600, 18.5 * 3600, 650)
    hourly = _even_times(9 * 3600, 15 * 3600, 3600)

    def _leg(prefix, shape_id, stop_ids, times, direction_id):
        return [
            _TripSpec(f"{prefix}_{i}", "r", shape_id, stop_ids, [t - 30, t + 30], direction_id)
            for i, t in enumerate(times)
        ]

    trips = (
        _leg("e", "east", ["n0", "n1"], frequent, 0)
        + _leg("w", "west", ["n3", "n2"], hourly, 1)
        + _leg("s", "stray", ["n1", "n0"], [hourly[0]] + [16 * 3600 + 60 * i for i in range(stray_count - 1)], 1)
    )
    res = classify_service_levels(
        _make_schedule(stops, trips),
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
    )
    # With the stray ignored, e0 is paired with e1 and takes its All-day level.
    assert res.corridor_levels[(canonical_edge(0, 1, 0), "r")] == main_level


def test_classification_overrides_manual_level_headway_precedence_and_report():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (2000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0)])
    paths = {
        "s7_full": [(0, 1, 0), (1, 2, 0)],
        "s7_short": [(0, 1, 0)],
        "s10": [(0, 1, 0), (1, 2, 0)],
        "s20": [(0, 1, 0), (1, 2, 0)],
    }
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    t20 = _even_times(7 * 3600, 18.5 * 3600, 1200)
    t60 = _even_times(7 * 3600, 18.5 * 3600, 3600)

    # r7 runs every 20 min on edge 0 and every 40 min on edge 1 (would normally split).
    trips = [
        _TripSpec(f"r7_{i}", "r7", "s7_full", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
        if i % 2 == 0
        else _TripSpec(f"r7_{i}", "r7", "s7_short", ["s0", "s1"], [t, t + 60], 0)
        for i, t in enumerate(t20)
    ]
    # r10 runs every 20 min; r20 runs every 20 min too.
    trips += [
        _TripSpec(f"r10_{i}", "r10", "s10", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
        for i, t in enumerate(t20)
    ]
    trips += [
        _TripSpec(f"r20_{i}", "r20", "s20", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
        for i, t in enumerate(t20)
    ]
    # r60 runs hourly so auto discovery wouldn't pick 10/15 from r10/r20 alone.
    trips += [
        _TripSpec(f"r60_{i}", "r60", "s20", ["s0", "s1", "s2"], [t, t + 60, t + 120], 0)
        for i, t in enumerate(t60)
    ]
    sched = _make_schedule(stops, trips)
    metadata = {
        "r7": {"route_id": "r7", "route_short_name": "7"},
        "r10": {"route_id": "r10", "route_short_name": "10"},
        "r20": {"route_id": "r20", "route_short_name": "20"},
        "r60": {"route_id": "r60", "route_short_name": "60"},
    }
    groups = {
        "g7": RouteGroupConfig(routes=("7",)),
        "g10": RouteGroupConfig(routes=("10",)),
        "g20": RouteGroupConfig(routes=("20",)),
    }
    partial = ResolvedRouteGroups.partial_from_metadata(groups, metadata)
    overrides = (
        # First set r7 to all-day, then override to frequent (later wins).
        ClassificationOverrideConfig(groups=("g7",), service_level="all-day"),
        ClassificationOverrideConfig(groups=("g7",), service_level="frequent"),
        # First relax r10 to 25 min, then tighten r10 to 15 min (later wins).
        ClassificationOverrideConfig(groups=("g10",), max_headway={"frequent": 25.0}),
        ClassificationOverrideConfig(groups=("g10",), max_headway={"frequent": 15.0}),
        # Relax r20 only to 25 min so it passes frequent while r10 (15 min) does not.
        ClassificationOverrideConfig(groups=("g20",), max_headway={"frequent": 25.0}),
    )
    manual_map, hw_map = resolve_classification_overrides(overrides, partial)
    assert manual_map == {"r7": "frequent"}
    assert hw_map == {"r10": {"frequent": 15.0}, "r20": {"frequent": 25.0}}

    res = classify_service_levels(
        sched,
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        _fixed_frequent_levels(15.0),
        manual_route_levels=manual_map,
        route_max_headways=hw_map,
    )
    # r7 is forced to 'frequent' on the whole route AND every Corridor.
    assert res.route_levels["r7"] == "frequent"
    assert res.corridor_levels[(canonical_edge(0, 1, 0), "r7")] == "frequent"
    assert res.corridor_levels[(canonical_edge(1, 2, 0), "r7")] == "frequent"
    assert res.manual_routes == frozenset({"r7"})
    # r20 passes because of its 25-min override; r10 stays all-day because later override set 15 min.
    assert res.route_levels["r20"] == "frequent"
    assert res.route_levels["r10"] == "all-day"
    assert res.route_levels["r60"] == "all-day"

    report = format_service_level_report(res, metadata)
    # Numeric sort keeps '7 (manual)' before '20'.
    assert "frequent (2): 7 (manual), 20" in report
    assert "all-day (2): 10, 60" in report


def test_classification_overrides_do_not_shift_auto_discovery():
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0)}
    g = _edge_graph(nodes, [(0, 1, 0)])
    paths = {"s": [(0, 1, 0)]}
    stops = {f"s{i}": xy for i, xy in nodes.items()}
    t15 = _even_times(7 * 3600, 18.5 * 3600, 900)
    t60 = _even_times(7 * 3600, 18.5 * 3600, 3600)
    trips = [
        _TripSpec(f"a_{i}", "r_a", "s", ["s0", "s1"], [t, t + 60], 0)
        for i, t in enumerate(t15)
    ] + [
        _TripSpec(f"b_{i}", "r_b", "s", ["s0", "s1"], [t, t + 60], 0)
        for i, t in enumerate(t60)
    ]
    sched = _make_schedule(stops, trips)

    # Without overrides, 15-min route sets the discovered headway to 15 min.
    res_plain = classify_service_levels(
        sched,
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        DEFAULT_SERVICE_LEVELS,
    )
    assert res_plain.discovered_headway == 15.0
    assert res_plain.route_levels == {"r_a": "frequent", "r_b": "all-day"}

    # Manual service_level override applies after discovery and does not shift r_a.
    res_manual = classify_service_levels(
        sched,
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        DEFAULT_SERVICE_LEVELS,
        manual_route_levels={"r_b": "frequent"},
    )
    assert res_manual.discovered_headway == 15.0
    assert res_manual.route_levels == {"r_a": "frequent", "r_b": "frequent"}
    assert res_manual.manual_routes == frozenset({"r_b"})

    # Per-route max_headway override applies after discovery and does not shift r_a.
    res_hw = classify_service_levels(
        sched,
        g,
        paths,
        _IdentityUTM(),
        ClassificationConfig(),
        DEFAULT_SERVICE_LEVELS,
        route_max_headways={"r_b": {"frequent": 60.0}},
    )
    assert res_hw.discovered_headway == 15.0
    assert res_hw.route_levels == {"r_a": "frequent", "r_b": "frequent"}
    assert res_hw.manual_routes == frozenset()

def _make_service_level_result(corridor_levels, route_levels, level_rank=None):
    from jarret.classify import ServiceLevelResult

    levels = _fixed_frequent_levels(15.0)
    ranks = (
        {lvl.name: idx for idx, lvl in enumerate(levels)}
        if level_rank is None
        else level_rank
    )
    return ServiceLevelResult(
        resolved_levels=levels,
        level_rank=ranks,
        auto_level_name=None,
        discovered_headway=None,
        route_levels=route_levels,
        corridor_levels=corridor_levels,
        route_level_lengths_m={},
    )


def test_carry_service_levels_unprojected_band_returns_unchanged():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology

    g = _edge_graph({0: (0.0, 0.0), 1: (1000.0, 0.0)}, [(0, 1, 0)])
    bt = BandTopology(band_name="urban", graph=g, paths={"s": [(0, 1, 0)]}, provenance=None)
    levels = {(canonical_edge(0, 1, 0), "r1"): "frequent"}
    res = _make_service_level_result(levels, {"r1": "frequent"})

    out_bt, out_levels = carry_service_levels_to_band(g, res, bt, ["r1"])
    assert out_bt is bt
    assert out_levels is levels


def test_carry_service_levels_splits_corridor_and_preserves_original():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    fine_nodes = {0: (0.0, 0.0), 1: (400.0, 0.0), 2: (1000.0, 0.0)}
    fine_g = _edge_graph(fine_nodes, [(0, 1, 0), (1, 2, 0)])
    fe0 = canonical_edge(0, 1, 0)
    fe1 = canonical_edge(1, 2, 0)

    coarse_g = _edge_graph({10: (0.0, 0.0), 20: (1000.0, 0.0)}, [(10, 20, 0)])
    ce = canonical_edge(10, 20, 0)
    prov = ProvenanceMap(
        {
            fe0: [ProvenanceTarget(coarse_edge=ce, orientation=1, overlap_m=400.0)],
            fe1: [ProvenanceTarget(coarse_edge=ce, orientation=1, overlap_m=600.0)],
        }
    )
    bt = BandTopology(
        band_name="city",
        graph=coarse_g,
        paths={"fwd": [(10, 20, 0)], "rev": [(20, 10, 0)]},
        provenance=prov,
    )
    res = _make_service_level_result(
        {(fe0, "r1"): "frequent", (fe1, "r1"): "all-day"},
        {"r1": "frequent"},
    )

    out_bt, out_levels = carry_service_levels_to_band(fine_g, res, bt, ["r1"])

    # Original cached BandTopology must not be mutated.
    assert set(coarse_g.nodes) == {10, 20}
    assert coarse_g.has_edge(10, 20, key=0)
    assert bt.paths["fwd"] == [(10, 20, 0)]
    assert bt.provenance is prov

    # New graph splits (10, 20, 0) at x=400 with level_split=True.
    split_nodes = [n for n, d in out_bt.graph.nodes(data=True) if d.get("level_split")]
    assert len(split_nodes) == 1
    sn = split_nodes[0]
    assert out_bt.graph.nodes[sn]["x"] == pytest.approx(400.0)
    assert out_bt.graph.nodes[sn]["y"] == pytest.approx(0.0)
    assert not out_bt.graph.has_edge(10, 20, key=0)
    assert out_bt.paths["fwd"] == [(10, sn, 0), (sn, 20, 0)]
    assert out_bt.paths["rev"] == [(20, sn, 0), (sn, 10, 0)]
    assert out_bt.graph[10][sn][0]["length"] == pytest.approx(400.0)
    assert out_bt.graph[sn][20][0]["length"] == pytest.approx(600.0)

    # Provenance and per-piece levels point to the right fine edges with exact signed orientations.
    assert out_bt.provenance is not None
    p0 = canonical_edge(10, sn, 0)
    p1 = canonical_edge(sn, 20, 0)
    assert out_bt.provenance.fine_sources(p0) == ((fe0, 1, 400.0),)
    # sn > 20 so canonical edge p1 is (20, sn, 0), flipping orientation to -1.
    assert out_bt.provenance.fine_sources(p1) == ((fe1, -1, 600.0),)
    assert out_levels[(p0, "r1")] == "frequent"
    assert out_levels[(p1, "r1")] == "all-day"


def test_carry_service_levels_merges_close_splits_and_handles_zero_overlap_fallback():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    # Two routes switch level 0.5 m apart (within _SPLIT_MERGE_TOL_M=1.0) -> single split.
    # Also include a fine edge near x=0.5 (within _SPLIT_END_MARGIN_M=1.0) -> ignored.
    # Also include a perpendicular stub projecting to a single point x=750 -> midpoint fallback.
    fine_nodes = {
        0: (0.0, 0.0),
        1: (0.5, 0.0),
        2: (500.0, 0.0),
        3: (500.5, 0.0),
        4: (1000.0, 0.0),
        5: (750.0, 0.0),
        6: (750.0, 10.0),
    }
    fine_g = _edge_graph(
        fine_nodes,
        [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (5, 6, 0)],
    )
    fe_margin = canonical_edge(0, 1, 0)
    fe_a = canonical_edge(1, 2, 0)
    fe_mid = canonical_edge(2, 3, 0)
    fe_b = canonical_edge(3, 4, 0)
    fe_perp = canonical_edge(5, 6, 0)

    coarse_g = _edge_graph({10: (0.0, 0.0), 20: (1000.0, 0.0)}, [(10, 20, 0)])
    ce = canonical_edge(10, 20, 0)
    prov = ProvenanceMap(
        {
            fe_margin: [ProvenanceTarget(ce, 1, 0.5)],
            fe_a: [ProvenanceTarget(ce, 1, 499.5)],
            fe_mid: [ProvenanceTarget(ce, 1, 0.5)],
            fe_b: [ProvenanceTarget(ce, 1, 499.5)],
            fe_perp: [ProvenanceTarget(ce, 1, 10.0)],
        }
    )
    bt = BandTopology("city", coarse_g, {"s": [(10, 20, 0)]}, prov)
    res = _make_service_level_result(
        {
            (fe_margin, "r1"): "peak-only",
            (fe_a, "r1"): "frequent",
            (fe_mid, "r1"): "frequent",
            (fe_b, "r1"): "all-day",
            (fe_a, "r2"): "frequent",
            (fe_mid, "r2"): "all-day",
            (fe_b, "r2"): "all-day",
            (fe_perp, "r3"): "infrequent",
        },
        {"r1": "frequent", "r2": "frequent", "r3": "infrequent"},
    )
    out_bt, out_levels = carry_service_levels_to_band(fine_g, res, bt, ["r1", "r2", "r3"])
    split_nodes = [n for n, d in out_bt.graph.nodes(data=True) if d.get("level_split")]
    assert len(split_nodes) == 1
    sn = split_nodes[0]
    assert out_bt.graph.nodes[sn]["x"] == pytest.approx(500.25)
    p1 = canonical_edge(sn, 20, 0)
    assert out_levels[(p1, "r3")] == "infrequent"
    assert any(src.fine_edge == fe_perp and src.overlap_m == pytest.approx(10.0) for src in out_bt.provenance.fine_sources(p1))


def test_carry_service_levels_dominant_overlap_and_higher_level_tie_break():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    # Two separate parallel fine edges mapped to the same coarse edge (no level change at a shared node).
    fine_g = _edge_graph(
        {0: (0.0, 0.0), 1: (300.0, 0.0), 2: (0.0, 20.0), 3: (700.0, 20.0), 4: (0.0, 40.0), 5: (500.0, 40.0), 6: (0.0, 60.0), 7: (500.0, 60.0)},
        [(0, 1, 0), (2, 3, 0), (4, 5, 0), (6, 7, 0)],
    )
    ce = canonical_edge(10, 20, 0)
    coarse_g = _edge_graph({10: (0.0, 0.0), 20: (1000.0, 0.0)}, [(10, 20, 0)])
    prov = ProvenanceMap(
        {
            canonical_edge(0, 1, 0): [ProvenanceTarget(ce, 1, 300.0)],
            canonical_edge(2, 3, 0): [ProvenanceTarget(ce, 1, 700.0)],
            canonical_edge(4, 5, 0): [ProvenanceTarget(ce, 1, 500.0)],
            canonical_edge(6, 7, 0): [ProvenanceTarget(ce, 1, 500.0)],
        }
    )
    bt = BandTopology("city", coarse_g, {"s": [(10, 20, 0)]}, prov)
    res = _make_service_level_result(
        {
            (canonical_edge(0, 1, 0), "maj"): "frequent",
            (canonical_edge(2, 3, 0), "maj"): "all-day",
            (canonical_edge(4, 5, 0), "tie"): "all-day",
            (canonical_edge(6, 7, 0), "tie"): "frequent",
        },
        {"maj": "frequent", "tie": "frequent"},
    )
    _, out_levels = carry_service_levels_to_band(fine_g, res, bt, ["maj", "tie"])
    assert out_levels[(ce, "maj")] == "all-day"
    assert out_levels[(ce, "tie")] == "frequent"


def test_sort_routes_identical_with_and_without_level_split():
    from jarret.config import StyleConfig
    from jarret.corridors import LayoutConfig, sort_routes
    from jarret.graph import TransitGraph

    def _build_layout(split: bool):
        nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (1500.0, 400.0), 3: (1500.0, -400.0)}
        edges = [(0, 1, 0), (1, 2, 0), (1, 3, 0)]
        trunk_fwd = [(0, 1, 0)]
        if split:
            nodes[10] = (400.0, 0.0)
            edges = [(0, 10, 0), (10, 1, 0), (1, 2, 0), (1, 3, 0)]
            trunk_fwd = [(0, 10, 0), (10, 1, 0)]
        g = _edge_graph(nodes, edges)
        if split:
            g.nodes[10]["level_split"] = True
        paths = {"pA": trunk_fwd + [(1, 2, 0)], "pB": trunk_fwd + [(1, 3, 0)]}
        sched = SimpleNamespace(
            trips=pd.DataFrame(
                [
                    {"trip_id": "tA", "route_id": "rA", "shape_id": "pA"},
                    {"trip_id": "tB", "route_id": "rB", "shape_id": "pB"},
                ]
            )
        )
        tg = TransitGraph(g, paths, sched)
        cfg = LayoutConfig.from_style(
            StyleConfig(),
            {"rA": {"route_color": "FF0000"}, "rB": {"route_color": "0000FF"}},
            latitude=43.45,
            reference_zoom=10.0,
        )
        sort_routes(tg.graph, cfg)
        seqs = [
            list(tg.graph.edges[e]["sequence"])
            if tg.graph.edges[e]["geom"].coords[0][0]
            < tg.graph.edges[e]["geom"].coords[-1][0]
            else list(reversed(tg.graph.edges[e]["sequence"]))
            for e in tg.graph.edges
            if not tg.graph.edges[e]["junction"] and set(tg.graph.edges[e]["routes"]) == {"rA", "rB"}
        ]
        return seqs

    unsplit = _build_layout(split=False)
    split = _build_layout(split=True)
    assert len(unsplit) == 1
    assert len(split) == 2
    assert split[0] == unsplit[0]
    assert split[1] == unsplit[0]


def test_short_level_split_piece_not_trimmed_or_collapsed_and_separates_parallel():
    from jarret.config import StyleConfig
    from jarret.corridors import (
        PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS,
        LayoutConfig,
        separate_linked_parallel_blocks,
        separate_parallel_corridors,
    )
    from jarret.graph import TransitGraph
    from jarret.trimming import (
        calc_edge_trim,
        collapse_crowded_branch_stubs,
        run_trim_collapses,
    )

    # At z=10, slot ≈ 222 m so min_corridor_len (4.3 slots) ≈ 956 m.
    # A 300 m split piece is far below that threshold, while the full corridor is 2000 m.
    cfg = LayoutConfig.from_style(
        StyleConfig(),
        {"r1": {"route_color": "FF0000"}, "r2": {"route_color": "0000FF"}},
        latitude=43.45,
        reference_zoom=10.0,
    )
    assert 300.0 < PARALLEL_CORRIDOR_MIN_LENGTH_SLOTS * cfg.standard_slot < 2000.0

    # 1. Trimming & collapse behavior on a 300 m split piece at a 90-degree turn at node 0.
    g_trim = _edge_graph(
        {0: (0.0, 0.0), 1: (0.0, 2000.0), 2: (300.0, 0.0), 3: (2000.0, 0.0)},
        [(1, 0, 0), (0, 2, 0), (2, 3, 0)],
    )
    g_trim.nodes[2]["level_split"] = True
    sched = SimpleNamespace(
        trips=pd.DataFrame([{"trip_id": "t1", "route_id": "r1", "shape_id": "s1"}])
    )
    tg = TransitGraph(g_trim, {"s1": [(1, 0, 0), (0, 2, 0), (2, 3, 0)]}, sched)
    for e in tg.graph.edges:
        if not tg.graph.edges[e]["junction"]:
            tg.graph.edges[e]["sequence"] = ["r1"]
            tg.graph.edges[e]["offsets"] = {"r1": 0.0}
            tg.graph.edges[e]["width"] = cfg.standard_slot
            tg.graph.edges[e]["trim"] = 0.0
    # 1a. A level change close to a junction (piece shorter than required junction trim)
    # collapses cleanly so the junction gets its full trim instead of doubling back,
    # and clears level_split on the reconnected non-split endpoint.
    big_cfg = LayoutConfig.from_style(
        StyleConfig(min_radius=20.0),
        {"r1": {"route_color": "FF0000"}},
        latitude=43.45,
        reference_zoom=10.0,
    )
    ek_piece = (0, 2, 0)
    ek_rest = (2, 3, 0)
    assert (
        calc_edge_trim(
            tg.graph, (2, ek_piece), tg.graph.edges[(0, ek_piece), (2, ek_piece)], big_cfg
        )
        == 0.0
    )
    run_trim_collapses(tg.graph, big_cfg)
    assert not tg.graph.has_edge((0, ek_piece), (2, ek_piece))
    assert tg.graph.has_edge((2, ek_rest), (3, ek_rest))
    assert not tg.graph.nodes[(2, ek_rest)].get("level_split")
    assert tg.graph.nodes[(2, ek_rest)]["trim"] > 300.0

    # 1b. A surviving straight split piece (where trimA + trimB <= length) is kept
    # intact by run_trim_collapses and collapse_crowded_branch_stubs.
    g_survive = _edge_graph(
        {0: (0.0, 0.0), 1: (0.0, 1000.0), 2: (300.0, 0.0), 3: (2000.0, 0.0)},
        [(1, 0, 0), (0, 2, 0), (2, 3, 0)],
    )
    g_survive.nodes[2]["level_split"] = True
    tg_survive = TransitGraph(g_survive, {"s1": [(1, 0, 0), (0, 2, 0), (2, 3, 0)]}, sched)
    for e in tg_survive.graph.edges:
        if not tg_survive.graph.edges[e]["junction"]:
            tg_survive.graph.edges[e]["sequence"] = ["r1"]
            tg_survive.graph.edges[e]["offsets"] = {"r1": 0.0}
            tg_survive.graph.edges[e]["width"] = cfg.standard_slot
            tg_survive.graph.edges[e]["trim"] = 0.0
    small_cfg = LayoutConfig.from_style(
        StyleConfig(min_radius=0.5),
        {"r1": {"route_color": "FF0000"}},
        latitude=43.45,
        reference_zoom=10.0,
    )
    run_trim_collapses(tg_survive.graph, small_cfg)
    collapse_crowded_branch_stubs(tg_survive.graph, small_cfg)
    assert tg_survive.graph.has_edge((0, ek_piece), (2, ek_piece))
    assert tg_survive.graph.nodes[(2, ek_piece)]["trim"] == 0.0

    # 2. Parallel separation uses unsplit corridor length (2000 m), pushing the 300 m piece away.
    g_par = _edge_graph(
        {
            0: (0.0, 0.0),
            1: (300.0, 0.0),
            2: (2000.0, 0.0),
            10: (0.0, 50.0),
            11: (2000.0, 50.0),
        },
        [(0, 1, 0), (1, 2, 0), (10, 11, 0)],
    )
    g_par.nodes[1]["level_split"] = True
    tg_par = TransitGraph(
        g_par,
        {"s1": [(0, 1, 0), (1, 2, 0)], "s2": [(10, 11, 0)]},
        SimpleNamespace(
            trips=pd.DataFrame(
                [
                    {"trip_id": "t1", "route_id": "r1", "shape_id": "s1"},
                    {"trip_id": "t2", "route_id": "r2", "shape_id": "s2"},
                ]
            )
        ),
    )
    for e in tg_par.graph.edges:
        if tg_par.graph.edges[e]["junction"]:
            continue
        is_wide = "r2" in tg_par.graph.edges[e]["routes"]
        tg_par.graph.edges[e]["sequence"] = ["r1", "r2"] if is_wide else ["r1"]
        tg_par.graph.edges[e]["width"] = (
            cfg.standard_slot * 3.0 if is_wide else cfg.standard_slot
        )
    separate_linked_parallel_blocks(tg_par.graph, cfg)
    separate_parallel_corridors(tg_par.graph, cfg)
    piece_geom = tg_par.graph.edges[(0, (0, 1, 0)), (1, (0, 1, 0))]["geom"]
    # Split joint at x=300 must have been pushed in -y away from the wide corridor at y=50.
    assert piece_geom.coords[-1][1] < -1.0


def test_curved_mid_corridor_split_computes_bend_trim_without_reversal():
    from jarret.config import StyleConfig
    from jarret.corridors import LayoutConfig
    from jarret.graph import TransitGraph
    from jarret.trimming import calc_edge_trim

    cfg = LayoutConfig.from_style(
        StyleConfig(min_radius=5.0),
        {
            "r1": {"route_color": "FF0000"},
            "r2": {"route_color": "00FF00"},
            "r3": {"route_color": "0000FF"},
        },
        latitude=43.45,
        reference_zoom=12.0,
    )
    # 45-degree mid-corridor bend with a level_split node carrying a 3-route bundle.
    nodes = {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (1707.1, 707.1)}
    g = _edge_graph(nodes, [(0, 1, 0), (1, 2, 0)])
    g.nodes[1]["level_split"] = True
    tg = TransitGraph(
        g,
        {
            "s1": [(0, 1, 0), (1, 2, 0)],
            "s2": [(0, 1, 0), (1, 2, 0)],
            "s3": [(0, 1, 0), (1, 2, 0)],
        },
        SimpleNamespace(
            trips=pd.DataFrame(
                [
                    {"trip_id": "t1", "route_id": "r1", "shape_id": "s1"},
                    {"trip_id": "t2", "route_id": "r2", "shape_id": "s2"},
                    {"trip_id": "t3", "route_id": "r3", "shape_id": "s3"},
                ]
            )
        ),
    )
    slot = cfg.standard_slot
    for e in tg.graph.edges:
        if tg.graph.edges[e]["junction"]:
            continue
        tg.graph.edges[e]["sequence"] = ["r1", "r2", "r3"]
        tg.graph.edges[e]["offsets"] = {"r1": -slot, "r2": 0.0, "r3": slot}
        tg.graph.edges[e]["width"] = 3.0 * slot
    e_in = ((0, (0, 1, 0)), (1, (0, 1, 0)))
    e_out = ((1, (1, 2, 0)), (2, (1, 2, 0)))
    trim_in = calc_edge_trim(tg.graph, (1, (0, 1, 0)), tg.graph.edges[e_in], cfg)
    trim_out = calc_edge_trim(tg.graph, (1, (1, 2, 0)), tg.graph.edges[e_out], cfg)
    # 45-degree bend setback is positive (not zeroed out) and matches on both sides.
    assert trim_in > 0.5 * slot
    assert trim_out > 0.5 * slot
    assert trim_in == pytest.approx(trim_out, rel=1e-3)


def test_carry_service_levels_prunes_noop_splits_and_boundary_spillovers():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    # 1. No-op split pruning: two fine edges with different levels exist on ce, but
    # a third dominant parallel edge gives BOTH sides the same voted level ("all-day").
    fine_noop = _edge_graph(
        {
            0: (0.0, 0.0),
            1: (500.0, 0.0),
            2: (1000.0, 0.0),
            3: (0.0, 10.0),
            4: (1000.0, 10.0),
        },
        [(0, 1, 0), (1, 2, 0), (3, 4, 0)],
    )
    ce = canonical_edge(10, 20, 0)
    coarse_g = _edge_graph({10: (0.0, 0.0), 20: (1000.0, 0.0)}, [(10, 20, 0)])
    prov_noop = ProvenanceMap(
        {
            canonical_edge(0, 1, 0): [ProvenanceTarget(ce, 1, 100.0)],
            canonical_edge(1, 2, 0): [ProvenanceTarget(ce, 1, 100.0)],
            canonical_edge(3, 4, 0): [ProvenanceTarget(ce, 1, 1000.0)],
        }
    )
    bt_noop = BandTopology("city", coarse_g, {"s": [(10, 20, 0)]}, prov_noop)
    res_noop = _make_service_level_result(
        {
            (canonical_edge(0, 1, 0), "r1"): "frequent",
            (canonical_edge(1, 2, 0), "r1"): "all-day",
            (canonical_edge(3, 4, 0), "r1"): "all-day",
        },
        {"r1": "all-day"},
    )
    out_noop, out_levels = carry_service_levels_to_band(fine_noop, res_noop, bt_noop, ["r1"])
    assert not any(d.get("level_split") for _, d in out_noop.graph.nodes(data=True))
    assert out_levels[(ce, "r1")] == "all-day"

    # 2. Boundary spillover: fe_spill spans 10 m on ce and 500 m on adjacent ce_next (2% on ce).
    # Must NOT create a spurious near-end split on ce.
    fine_spill = _edge_graph(
        {0: (0.0, 0.0), 1: (990.0, 0.0), 2: (1500.0, 0.0)},
        [(0, 1, 0), (1, 2, 0)],
    )
    coarse_spill = _edge_graph(
        {10: (0.0, 0.0), 20: (1000.0, 0.0), 30: (1500.0, 0.0)},
        [(10, 20, 0), (20, 30, 0)],
    )
    ce_next = canonical_edge(20, 30, 0)
    prov_spill = ProvenanceMap(
        {
            canonical_edge(0, 1, 0): [ProvenanceTarget(ce, 1, 990.0)],
            canonical_edge(1, 2, 0): [
                ProvenanceTarget(ce, 1, 10.0),
                ProvenanceTarget(ce_next, 1, 500.0),
            ],
        }
    )
    bt_spill = BandTopology(
        "city", coarse_spill, {"s": [(10, 20, 0), (20, 30, 0)]}, prov_spill
    )
    res_spill = _make_service_level_result(
        {
            (canonical_edge(0, 1, 0), "r1"): "frequent",
            (canonical_edge(1, 2, 0), "r1"): "all-day",
        },
        {"r1": "frequent"},
    )
    out_spill, spill_levels = carry_service_levels_to_band(
        fine_spill, res_spill, bt_spill, ["r1"]
    )
    assert not any(d.get("level_split") for _, d in out_spill.graph.nodes(data=True))
    assert spill_levels[(ce, "r1")] == "frequent"
    assert spill_levels[(ce_next, "r1")] == "all-day"

    # 3. Distance floor on long multi-target fine edges: 200 m on ce_short is only 2% of
    # a 10,000 m fine edge (< 20% share), yet >= 100 m, so it must still split ce_short.
    # A 20 m sliver (< 20% and < 100 m) is still ignored.
    fine_long = _edge_graph(
        {0: (0.0, 0.0), 1: (1000.0, 0.0), 2: (11000.0, 0.0)},
        [(0, 1, 0), (1, 2, 0)],
    )
    coarse_long = _edge_graph(
        {10: (0.0, 0.0), 20: (1200.0, 0.0), 30: (11000.0, 0.0)},
        [(10, 20, 0), (20, 30, 0)],
    )
    ce_short = canonical_edge(10, 20, 0)
    ce_far = canonical_edge(20, 30, 0)
    prov_long = ProvenanceMap(
        {
            canonical_edge(0, 1, 0): [ProvenanceTarget(ce_short, 1, 1000.0)],
            canonical_edge(1, 2, 0): [
                ProvenanceTarget(ce_short, 1, 200.0),
                ProvenanceTarget(ce_far, 1, 9800.0),
            ],
        }
    )
    bt_long = BandTopology(
        "region", coarse_long, {"s": [(10, 20, 0), (20, 30, 0)]}, prov_long
    )
    out_long, long_levels = carry_service_levels_to_band(
        fine_long, res_spill, bt_long, ["r1"]
    )
    split_nodes = [n for n, d in out_long.graph.nodes(data=True) if d.get("level_split")]
    assert len(split_nodes) == 1
    sn = split_nodes[0]
    assert long_levels[(canonical_edge(10, sn, 0), "r1")] == "frequent"
    assert long_levels[(canonical_edge(sn, 20, 0), "r1")] == "all-day"
    assert long_levels[(ce_far, "r1")] == "all-day"

    # With only 20 m on ce_short (< 20% and < 100 m), no split is created.
    prov_sliver = ProvenanceMap(
        {
            canonical_edge(0, 1, 0): [ProvenanceTarget(ce_short, 1, 1000.0)],
            canonical_edge(1, 2, 0): [
                ProvenanceTarget(ce_short, 1, 20.0),
                ProvenanceTarget(ce_far, 1, 9980.0),
            ],
        }
    )
    bt_sliver = BandTopology(
        "region", coarse_long, {"s": [(10, 20, 0), (20, 30, 0)]}, prov_sliver
    )
    out_sliver, _ = carry_service_levels_to_band(
        fine_long, res_spill, bt_sliver, ["r1"]
    )
    assert not any(d.get("level_split") for _, d in out_sliver.graph.nodes(data=True))


def test_separate_linked_parallel_blocks_with_level_split_cross_street():
    from jarret.config import StyleConfig
    from jarret.corridors import LayoutConfig, separate_linked_parallel_blocks
    from jarret.graph import TransitGraph

    cfg = LayoutConfig.from_style(
        StyleConfig(),
        {"r1": {"route_color": "FF0000"}, "r2": {"route_color": "0000FF"}},
        latitude=43.45,
        reference_zoom=10.0,
    )

    def _run(split_link: bool):
        nodes = {
            0: (0.0, 0.0),
            1: (300.0, 0.0),
            2: (600.0, 0.0),
            10: (0.0, 50.0),
            11: (300.0, 50.0),
            12: (600.0, 50.0),
        }
        edges = [(0, 1, 0), (1, 2, 0), (10, 11, 0), (11, 12, 0)]
        if split_link:
            nodes[20] = (300.0, 25.0)
            edges.extend([(1, 20, 0), (20, 11, 0)])
        else:
            edges.append((1, 11, 0))
        g = _edge_graph(nodes, edges)
        if split_link:
            g.nodes[20]["level_split"] = True
        tg = TransitGraph(
            g,
            {"s1": [(0, 1, 0), (1, 2, 0)], "s2": [(10, 11, 0), (11, 12, 0)]},
            SimpleNamespace(
                trips=pd.DataFrame(
                    [
                        {"trip_id": "t1", "route_id": "r1", "shape_id": "s1"},
                        {"trip_id": "t2", "route_id": "r2", "shape_id": "s2"},
                    ]
                )
            ),
        )
        for e in tg.graph.edges:
            if tg.graph.edges[e]["junction"]:
                continue
            is_top = "r2" in tg.graph.edges[e]["routes"]
            tg.graph.edges[e]["sequence"] = ["r2"] if is_top else ["r1"]
            tg.graph.edges[e]["width"] = cfg.standard_slot
        separate_linked_parallel_blocks(tg.graph, cfg)
        y_bot = tg.graph.edges[(0, (0, 1, 0)), (1, (0, 1, 0))]["geom"].coords[0][1]
        y_top = tg.graph.edges[(10, (10, 11, 0)), (11, (10, 11, 0))]["geom"].coords[0][1]
        y_mid = (
            tg.graph.edges[(1, (1, 20, 0)), (20, (1, 20, 0))]["geom"].coords[-1][1]
            if split_link
            else None
        )
        return y_bot, y_top, y_mid

    bot_u, top_u, _ = _run(split_link=False)
    bot_s, top_s, mid_s = _run(split_link=True)
    # Blocks must actually separate identically whether or not the cross street is split.
    assert bot_u < -1.0
    assert top_u > 51.0
    assert bot_s == pytest.approx(bot_u)
    assert top_s == pytest.approx(top_u)
    assert mid_s == pytest.approx(0.5 * (bot_s + top_s))


def test_couplet_stations_still_merge_across_split_corridor():
    from jarret.classify import carry_service_levels_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget
    from jarret.stations import StationCatalog, StationRecord, merge_couplet_stations

    # Couplet: fe_east on y=0 (dir +1), fe_west on y=20 (dir -1), folded onto ce (y=10).
    fine_g = _edge_graph(
        {0: (0.0, 0.0), 1: (400.0, 0.0), 2: (1000.0, 0.0), 3: (0.0, 20.0), 4: (1000.0, 20.0)},
        [(0, 1, 0), (1, 2, 0), (3, 4, 0)],
    )
    fe_e0 = canonical_edge(0, 1, 0)
    fe_e1 = canonical_edge(1, 2, 0)
    fe_w = canonical_edge(3, 4, 0)
    ce = canonical_edge(10, 20, 0)
    coarse_g = _edge_graph({10: (0.0, 10.0), 20: (1000.0, 10.0)}, [(10, 20, 0)])
    prov = ProvenanceMap(
        {
            fe_e0: [ProvenanceTarget(ce, 1, 400.0)],
            fe_e1: [ProvenanceTarget(ce, 1, 600.0)],
            fe_w: [ProvenanceTarget(ce, -1, 1000.0)],
        }
    )
    bt = BandTopology("city", coarse_g, {"s": [(10, 20, 0)]}, prov)
    res = _make_service_level_result(
        {(fe_e0, "r1"): "frequent", (fe_e1, "r1"): "all-day", (fe_w, "r1"): "frequent"},
        {"r1": "frequent"},
    )
    split_bt, _ = carry_service_levels_to_band(fine_g, res, bt, ["r1"])

    cat = StationCatalog(
        stations=(
            StationRecord(name="King", stop_ids=["a"], station_routes=["r1"], x=200.0, y=0.0),
            StationRecord(name="Queen", stop_ids=["b"], station_routes=["r1"], x=200.0, y=20.0),
        ),
        _stops_by_key={},
    )
    merged = merge_couplet_stations(cat, fine_g, split_bt.graph, split_bt.provenance, marker_len_m=50.0)
    assert len(merged.stations) == 1
    assert set(merged.stations[0].stop_ids) == {"a", "b"}


def _make_corridor_fixture(
    stop_xs: list[float],
    length_m: float,
    route_stops_and_types: list[tuple[str, int, list[int], bool]],
):
    """Build a single straight corridor (0 -> 1, optional reverse 1 -> 0) for Stopping Pattern tests.

    Each entry in *route_stops_and_types* is ``(route_id, route_type, stop_indices, reverse)``.
    """
    g = _edge_graph({0: (0.0, 0.0), 1: (length_m, 0.0)}, [(0, 1, 0)])
    stops = {f"s{i}": (x, 0.0) for i, x in enumerate(stop_xs)}
    fine_paths = {}
    trips = []
    routes_meta = {}
    for route_id, route_type, idxs, reverse in route_stops_and_types:
        sh = f"sh_{route_id}"
        fine_paths[sh] = [(1, 0, 0)] if reverse else [(0, 1, 0)]
        stop_ids = [f"s{i}" for i in idxs]
        trips.append(
            _TripSpec(
                trip_id=f"t_{route_id}",
                route_id=route_id,
                shape_id=sh,
                stop_ids=stop_ids,
                times_s=[300.0 * k for k in range(len(stop_ids))],
            )
        )
        routes_meta[route_id] = {
            "route_id": route_id,
            "route_short_name": route_id,
            "route_type": route_type,
        }
    sched = _make_schedule(stops, trips)
    return sched, g, fine_paths, routes_meta


def test_detect_stopping_patterns_lse_vs_conventional_and_mode_direction():
    # 13 stops spaced 300 m apart along a 3600 m corridor (x = 0, 300, ..., 3600).
    stop_xs = [300.0 * i for i in range(13)]
    sched, g, fine_paths, meta = _make_corridor_fixture(
        stop_xs,
        3600.0,
        [
            # Local bus stops everywhere (0..12): spacing 300 m -> conventional.
            ("local", 3, list(range(13)), False),
            # Express bus stops at 0, 3, 6, 9, 12: spacing 900 m, passes 8/11 = 73% -> LSE.
            ("express", 3, [0, 3, 6, 9, 12], False),
            # Frequent-stop express skips only 4 stops (passes 4 < 5): -> conventional.
            ("almost_lse", 3, [0, 2, 4, 5, 7, 9, 11, 12], False),
            # Light rail (route_type=0) stops at 0, 6, 12: no same-mode peer -> conventional!
            ("tram", 0, [0, 6, 12], False),
            # Opposite-direction bus (1 -> 0) stops at 12, 6, 0: no same-direction peer -> conventional!
            ("opp_bus", 3, [12, 6, 0], True),
        ],
    )
    res = detect_stopping_patterns(
        sched, g, fine_paths, _IdentityUTM(), StoppingPatternsConfig(), route_metadata=meta
    )
    assert res.route_patterns == {
        "almost_lse": "conventional",
        "express": "limited-stop-express",
        "local": "conventional",
        "opp_bus": "conventional",
        "tram": "conventional",
    }
    assert res.manual_routes == frozenset()

    # Raising min_spacing_m above 900 m drops 'express' to conventional.
    tight = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(min_spacing_m=1000.0),
        route_metadata=meta,
    )
    assert tight.route_patterns["express"] == "conventional"

    # Lowering min_passed_stops to 4 promotes 'almost_lse' (passes 4, wait avg spacing 3600/7=514m)
    # when min_spacing_m is also lowered to 500 m.
    relaxed = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(
            min_spacing_m=500.0, min_passed_stops=4, min_passed_share=0.30
        ),
        route_metadata=meta,
    )
    assert relaxed.route_patterns["almost_lse"] == "limited-stop-express"


def test_detect_stopping_patterns_lse_checked_before_intercity():
    # Corridor of 12 km: local bus stops every 300 m in first 2100 m (x = 0..2100) -> 8 stops.
    # Route 'r302' stops at 0, 2100, and 12000 (passes 6 interior stops in [0, 2100],
    # avg spacing = 6000 m, and 9900/12000 = 82.5% in a gap > 3000 m).
    # Must be limited-stop-express, NOT inter-city!
    # Route 'coach' stops only at 0, 4000, 8000, 12000 (passes 0 shared? Wait: passes 0..2100 too!).
    # So give 'coach' its own corridor to test pure inter-city.
    stop_xs = [300.0 * i for i in range(8)] + [4000.0, 8000.0, 12000.0]
    g = _edge_graph(
        {0: (0.0, 0.0), 1: (12000.0, 0.0), 2: (0.0, 1000.0), 3: (12000.0, 1000.0)},
        [(0, 1, 0), (2, 3, 0)],
    )
    stops = {f"s{i}": (x, 0.0) for i, x in enumerate(stop_xs)}
    stops.update({"c0": (0.0, 1000.0), "c1": (4000.0, 1000.0), "c2": (12000.0, 1000.0)})
    fine_paths = {
        "sh_local": [(0, 1, 0)],
        "sh_r302": [(0, 1, 0)],
        "sh_coach": [(2, 3, 0)],
        "sh_suburban": [(2, 3, 0)],
    }
    trips = [
        _TripSpec("t_local", "local", "sh_local", [f"s{i}" for i in range(8)], [60.0 * i for i in range(8)]),
        _TripSpec("t_r302", "r302", "sh_r302", ["s0", "s7", "s10"], [0.0, 300.0, 900.0]),
        _TripSpec("t_coach", "coach", "sh_coach", ["c0", "c1", "c2"], [0.0, 300.0, 900.0]),
    ]
    # Add a mixed-gap route on a third corridor: 3000 m gap (NOT > 3000 m) + 2000 m gap -> conventional.
    g.add_node(4, x=0.0, y=2000.0)
    g.add_node(5, x=5000.0, y=2000.0)
    g.add_edge(4, 5, key=0, geom=LineString([(0.0, 2000.0), (5000.0, 2000.0)]), length=5000.0)
    stops.update({"m0": (0.0, 2000.0), "m1": (3000.0, 2000.0), "m2": (5000.0, 2000.0)})
    fine_paths["sh_mixed"] = [(4, 5, 0)]
    trips.append(_TripSpec("t_mixed", "mixed", "sh_mixed", ["m0", "m1", "m2"], [0.0, 300.0, 600.0]))
    meta = {
        rid: {"route_id": rid, "route_short_name": rid, "route_type": 3}
        for rid in ("local", "r302", "coach", "mixed")
    }
    sched = _make_schedule(stops, trips)

    res = detect_stopping_patterns(
        sched, g, fine_paths, _IdentityUTM(), StoppingPatternsConfig(), route_metadata=meta
    )
    assert res.route_patterns == {
        "coach": "inter-city",
        "local": "conventional",
        "mixed": "conventional",
        "r302": "limited-stop-express",
    }

    # Lowering intercity_gap_m below 3000 m turns 'mixed' (60% in 3000 m gap) into inter-city.
    res_ic = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(intercity_gap_m=2500.0, intercity_share=0.5),
        route_metadata=meta,
    )
    assert res_ic.route_patterns["mixed"] == "inter-city"

    # Raising intercity_share above 0.6 drops 'mixed' back to conventional.
    res_ic_strict = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(intercity_gap_m=2500.0, intercity_share=0.7),
        route_metadata=meta,
    )
    assert res_ic_strict.route_patterns["mixed"] == "conventional"


def test_detect_stopping_patterns_manual_override_detect_false_and_report():
    stop_xs = [300.0 * i for i in range(13)]
    sched, g, fine_paths, meta = _make_corridor_fixture(
        stop_xs,
        3600.0,
        [
            ("local", 3, list(range(13)), False),
            ("express", 3, [0, 3, 6, 9, 12], False),
            ("solo", 3, [0, 6, 12], False),
        ],
    )
    groups = {
        "local_g": RouteGroupConfig(routes=("local",)),
        "solo_g": RouteGroupConfig(routes=("solo",)),
        "all_bus": RouteGroupConfig(route_types=(3,)),
    }
    partial = ResolvedRouteGroups.partial_from_metadata(groups, meta)
    # Later override entry wins per route.
    manual = resolve_stopping_pattern_overrides(
        (
            ClassificationOverrideConfig(groups=("all_bus",), stopping_pattern="inter-city"),
            ClassificationOverrideConfig(groups=("local_g",), stopping_pattern="conventional"),
        ),
        partial,
    )
    assert manual == {
        "local": "conventional",
        "express": "inter-city",
        "solo": "inter-city",
    }

    # detect = False: only manually overridden routes appear.
    manual_only = resolve_stopping_pattern_overrides(
        (ClassificationOverrideConfig(groups=("solo_g",), stopping_pattern="inter-city"),),
        partial,
    )
    res_off = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(detect=False),
        route_metadata=meta,
        manual_stopping_patterns=manual_only,
    )
    assert res_off.route_patterns == {"solo": "inter-city"}
    assert res_off.manual_routes == frozenset({"solo"})

    # detect = True: manual override wins over detected pattern.
    res_on = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(detect=True),
        route_metadata=meta,
        manual_stopping_patterns=manual_only,
    )
    assert res_on.route_patterns == {
        "express": "limited-stop-express",
        "local": "conventional",
        "solo": "inter-city",
    }
    assert res_on.manual_routes == frozenset({"solo"})

    report = format_stopping_pattern_report(res_on, meta)
    assert report.startswith("Stopping Patterns:")
    assert "limited-stop-express (1): express" in report
    assert "inter-city (1): solo (manual)" in report
    assert "conventional (1): local" in report


def test_detect_stopping_patterns_uses_restored_off_day_trips():
    # Simulate a schedule where route 'wknd' carries restored off-day trips
    # (_jarrett_off_day = True) running on the same corridor with long inter-city gaps.
    g = _edge_graph({0: (0.0, 0.0), 1: (10000.0, 0.0)}, [(0, 1, 0)])
    stops = {
        "s0": (0.0, 0.0),
        "s1": (5000.0, 0.0),
        "s2": (10000.0, 0.0),
    }
    sched = _make_schedule(
        stops,
        [
            _TripSpec("t_wknd", "wknd", "sh_wknd", ["s0", "s1", "s2"], [0.0, 300.0, 600.0]),
        ],
    )
    sched.trips["_jarrett_off_day"] = True
    meta = {"wknd": {"route_id": "wknd", "route_short_name": "wknd", "route_type": 3}}
    res = detect_stopping_patterns(
        sched,
        g,
        {"sh_wknd": [(0, 1, 0)]},
        _IdentityUTM(),
        StoppingPatternsConfig(),
        route_metadata=meta,
    )
    assert res.route_patterns == {"wknd": "inter-city"}


def test_detect_stopping_patterns_excludes_terminal_stops_outside_trip_span():
    # Reproduces GRT route 62: a local bus stops at terminal stub stops s0 (x=0) and
    # s1 (x=50) outside route 'r62's first/last stop (x=200..3000), while 'r62' serves
    # every shared stop within its own span -> 0 passed stops -> conventional.
    stop_xs = [0.0, 50.0, 200.0, 1000.0, 1800.0, 2600.0, 3000.0]
    sched, g, fine_paths, meta = _make_corridor_fixture(
        stop_xs,
        3000.0,
        [
            ("feeder", 3, list(range(len(stop_xs))), False),
            ("r62", 3, [2, 3, 4, 5, 6], False),
        ],
    )
    res = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(min_spacing_m=550.0, min_passed_stops=1, min_passed_share=0.1),
        route_metadata=meta,
    )
    assert res.route_patterns["r62"] == "conventional"


def test_detect_stopping_patterns_ignores_route_absent_from_fine_topology():
    # AC 9: passed stops are compared only among routes present in fine_paths.
    stop_xs = [300.0 * i for i in range(13)]
    sched, g, fine_paths, meta = _make_corridor_fixture(
        stop_xs,
        3600.0,
        [
            ("excluded_local", 3, list(range(13)), False),
            ("expr", 3, [0, 3, 6, 9, 12], False),
        ],
    )
    # Remove 'excluded_local' from fine_paths: 'expr' now has no peers in G_fine.
    del fine_paths["sh_excluded_local"]
    res = detect_stopping_patterns(
        sched, g, fine_paths, _IdentityUTM(), StoppingPatternsConfig(), route_metadata=meta
    )
    assert res.route_patterns == {"expr": "conventional"}


def test_detect_stopping_patterns_treats_twin_stops_within_60m_as_served():
    # Twin bays 20 m away from stops served by 'local_b' must count as served (not passed),
    # while genuinely skipped stops > 60 m away still count as passed.
    base_xs = [600.0 * i for i in range(9)]  # 0..4800 m (spacing = 600 m >= 550 m)
    twin_xs = [x + 20.0 for x in base_xs[1:-1]]  # 7 twin bays 20 m past served stops
    skipped_xs = [300.0, 900.0]  # 2 genuinely skipped stops (> 60 m away)
    stop_xs = base_xs + twin_xs + skipped_xs
    local_a_idxs = list(range(len(base_xs)))
    # local_a serves 0..8 plus the 7 twin bays and the 2 skipped stops.
    local_a_stops = [0, 16, 9, 17, 10, 11, 12, 13, 14, 15, 8]
    local_b_stops = local_a_idxs  # serves 0..8 (600 m spacing)
    sched, g, fine_paths, meta = _make_corridor_fixture(
        stop_xs,
        4800.0,
        [
            ("local_a", 3, local_a_stops, False),
            ("local_b", 3, local_b_stops, False),
        ],
    )
    # Without the 60 m radius, local_b would appear to pass 7 twin bays + 2 real skips = 9 stops.
    # With it, only the 2 skipped stops (> 60 m away) count as passed (2/9 = 22% < 35%).
    res = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(min_spacing_m=550.0, min_passed_stops=5, min_passed_share=0.35),
        route_metadata=meta,
    )
    assert res.route_patterns["local_b"] == "conventional"

    # With min_passed_stops=2 and min_passed_share=0.20, the 2 genuinely skipped stops qualify.
    res_relaxed = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(min_spacing_m=550.0, min_passed_stops=2, min_passed_share=0.20),
        route_metadata=meta,
    )
    assert res_relaxed.route_patterns["local_b"] == "limited-stop-express"

    # With min_passed_stops=3, only 2 real skips exist (twin bays do NOT push it to 9).
    res_three = detect_stopping_patterns(
        sched,
        g,
        fine_paths,
        _IdentityUTM(),
        StoppingPatternsConfig(min_spacing_m=550.0, min_passed_stops=3, min_passed_share=0.20),
        route_metadata=meta,
    )
    assert res_three.route_patterns["local_b"] == "conventional"


def test_carry_one_way_corridors_merges_couplet_and_keeps_one_way_loop():
    from jarret.classify import ServiceLevelResult, carry_one_way_corridors_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    fe_a = (0, 1, 0)
    fe_b = (2, 3, 0)
    fe_loop = (3, 4, 0)
    res = ServiceLevelResult(
        resolved_levels=(),
        level_rank={},
        auto_level_name=None,
        discovered_headway=None,
        route_levels={"r1": "all-day"},
        corridor_levels={
            (fe_a, "r1"): "all-day",
            (fe_b, "r1"): "all-day",
            (fe_loop, "r1"): "all-day",
        },
        route_level_lengths_m={},
        corridor_orientations={
            (fe_a, "r1"): frozenset({1}),
            (fe_b, "r1"): frozenset({-1}),
            (fe_loop, "r1"): frozenset({1}),
        },
    )

    # Fine band (provenance=None): all three single-direction corridors are one-way.
    fine_bt = BandTopology(band_name="urban", graph=nx.MultiDiGraph(), paths={}, provenance=None)
    assert carry_one_way_corridors_to_band(res, fine_bt, ["r1"]) == frozenset(
        {(fe_a, "r1"), (fe_b, "r1"), (fe_loop, "r1")}
    )

    # Coarse band: fe_a (+1) and fe_b (-1) fold onto ce_merged -> two-way!
    # fe_loop (+1) stays alone on ce_loop -> still one-way!
    coarse_g = nx.MultiDiGraph()
    ce_merged = (10, 11, 0)
    ce_loop = (11, 12, 0)
    coarse_g.add_edge(10, 11, key=0)
    coarse_g.add_edge(11, 12, key=0)
    prov = ProvenanceMap(
        {
            fe_a: [ProvenanceTarget(coarse_edge=ce_merged, orientation=1, overlap_m=100.0)],
            fe_b: [ProvenanceTarget(coarse_edge=ce_merged, orientation=1, overlap_m=100.0)],
            fe_loop: [ProvenanceTarget(coarse_edge=ce_loop, orientation=1, overlap_m=100.0)],
        }
    )
    coarse_bt = BandTopology(band_name="city", graph=coarse_g, paths={}, provenance=prov)
    assert carry_one_way_corridors_to_band(res, coarse_bt, ["r1"]) == frozenset(
        {(ce_loop, "r1")}
    )


def test_carry_one_way_corridors_ignores_junction_spillover():
    from jarret.classify import ServiceLevelResult, carry_one_way_corridors_to_band
    from jarret.multiscale import BandTopology, ProvenanceMap, ProvenanceTarget

    fe_one_way, fe_two_way = (0, 1, 0), (1, 2, 0)
    ce = (10, 11, 0)
    res = ServiceLevelResult(
        resolved_levels=(),
        level_rank={},
        auto_level_name=None,
        discovered_headway=None,
        route_levels={},
        corridor_levels={},
        route_level_lengths_m={},
        corridor_orientations={
            (fe_one_way, "r1"): frozenset({1}),
            (fe_two_way, "r1"): frozenset({-1, 1}),
        },
    )
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 11, key=0)

    def one_way(two_way_overlap_m: float):
        prov = ProvenanceMap(
            {
                fe_one_way: [ProvenanceTarget(ce, orientation=1, overlap_m=600.0)],
                fe_two_way: [
                    ProvenanceTarget(ce, orientation=1, overlap_m=two_way_overlap_m)
                ],
            }
        )
        bt = BandTopology(band_name="city", graph=graph, paths={}, provenance=prov)
        return carry_one_way_corridors_to_band(res, bt, ["r1"])

    # A few metres of a two-way street at the junction don't widen the whole Corridor.
    assert one_way(8.0) == frozenset({(ce, "r1")})
    # A long two-way share does.
    assert one_way(700.0) == frozenset()


def test_fill_terminus_tails_leaves_loops_and_long_ends_one_way():
    from jarret.classify import _fill_terminus_tails

    trunk, tail = (0, 1, 0), (1, 2, 0)
    loop_a, loop_b, loop_c = (0, 3, 0), (3, 4, 0), (0, 4, 0)
    edges = [trunk, tail, loop_a, loop_b, loop_c]
    adj: dict = {}
    for ce in edges:
        adj.setdefault(ce[0], []).append(ce)
        adj.setdefault(ce[1], []).append(ce)

    def fill(tail_m: float):
        oris = {(ce, "r1"): frozenset({1}) for ce in edges}
        oris[(trunk, "r1")] = frozenset({-1, 1})
        _fill_terminus_tails("r1", adj, {ce: tail_m for ce in edges}, oris)
        return {ce for ce in edges if len(oris[(ce, "r1")]) == 1}

    assert fill(100.0) == {loop_a, loop_b, loop_c}
    assert fill(500.0) == {tail, loop_a, loop_b, loop_c}


def test_one_way_loop_stays_in_its_trunk_stretch():
    from jarret.classify import _group_stretches, _pool_split_street_trips

    # Trunk 0-1, then out along 1-2 and back along 1-3 (2-3 closes the loop).
    trunk, out, across, back = (0, 1, 0), (1, 2, 0), (2, 3, 0), (1, 3, 0)
    edges = {trunk, out, across, back}
    outbound, inbound = {"a", "b"}, {"c", "d"}
    trips = {
        ("r1", trunk): {(0, 1): outbound, (1, -1): inbound},
        ("r1", out): {(0, 1): outbound},
        ("r1", across): {(0, 1): outbound},
        ("r1", back): {(1, -1): inbound},
    }
    adj: dict = {}
    for ce in sorted(edges):
        adj.setdefault(ce[0], []).append(ce)
        adj.setdefault(ce[1], []).append(ce)

    pooled = _pool_split_street_trips("r1", trips, trips, {out: back, back: out})
    stretches = _group_stretches("r1", edges, adj, pooled, 0.10)

    assert any({trunk, out, back} <= set(s) for s in stretches)
