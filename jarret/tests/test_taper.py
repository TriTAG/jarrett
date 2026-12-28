"""Unit and integration tests for route width tapering at Service Level changes (#110)."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest
from shapely.geometry import LineString, Point

from ..audit import audit_geojson_data
from ..config import ServiceLevelConfig
from ..corridors import LayoutConfig, find_offsets
from ..junctions import TAPER_LENGTH_PX, TAPER_PIECE_COUNT
from ..packager import serialize_scene_layers
from ..scene import (
    LIGHT_THEME_BG_COLOR,
    JunctionCurve,
    MapScene,
    RouteStroke,
    apply_service_level_fades,
    apply_width_tapers,
    build_scene,
    fade_hex_color,
)
from ..trimming import trim_and_collapse_edges
from ..util import utm_projector_for_lon

_UTM = utm_projector_for_lon(-80.5, 43.45)
_PX = 2.0
_TAPER_LEN_M = TAPER_LENGTH_PX * _PX


def _make_config(
    corridor_route_widths: dict[tuple[object, str], float],
    *,
    route_widths: dict[str, float] | None = None,
    route_colors: dict[str, str] | None = None,
    pixel_size: float = _PX,
) -> LayoutConfig:
    return LayoutConfig(
        thickness=3.5,
        standard_thickness=3.5,
        spacing=1.0,
        pixel_size=pixel_size,
        min_radius=5.8,
        route_widths=route_widths or {},
        route_colors=route_colors or {},
        corridor_route_widths=corridor_route_widths,
    )


def _setup_straight_pair(
    *,
    w_a: float,
    w_b: float,
    other_width: float | None = None,
    len_a: float = 200.0,
    len_b: float = 200.0,
    service_levels: list[ServiceLevelConfig] | None = None,
    level_a: str | None = None,
    level_b: str | None = None,
    route_levels: dict[str, str] | None = None,
    station_catalog=None,
):
    e_a = (1, 2, 0)
    e_b = (2, 3, 0)
    fe_a = ((1, e_a), (2, e_a))
    fe_b = ((2, e_b), (3, e_b))
    n_a, n_b = (2, e_a), (2, e_b)
    seq = ["51"] if other_width is None else ["51", "other"]
    routes = {r: [("t_" + r, 1)] for r in seq}

    g = nx.Graph()
    g.add_edge(
        *fe_a,
        junction=False,
        geom=LineString([(0.0, 0.0), (len_a, 0.0)]),
        routes=routes,
        sequence=list(seq),
    )
    g.add_edge(
        *fe_b,
        junction=False,
        geom=LineString([(len_a, 0.0), (len_a + len_b, 0.0)]),
        routes=routes,
        sequence=list(seq),
    )
    g.add_edge(n_a, n_b, junction=True, routes=routes)
    for n in (*fe_a, *fe_b):
        g.nodes[n]["order"] = []
        g.nodes[n]["trim"] = 0.0
    g.nodes[n_a]["order"] = [n_b]
    g.nodes[n_b]["order"] = [n_a]
    g.nodes[n_a]["level_split"] = True
    g.nodes[n_b]["level_split"] = True

    cw: dict[tuple[object, str], float] = {(e_a, "51"): w_a, (e_b, "51"): w_b}
    rw = {"51": w_a}
    rc = {"51": "c8102e"}
    if other_width is not None:
        cw[(e_a, "other")] = other_width
        cw[(e_b, "other")] = other_width
        rw["other"] = other_width
        rc["other"] = "00857c"

    cfg = _make_config(cw, route_widths=rw, route_colors=rc)
    for fe in (fe_a, fe_b):
        g.edges[fe]["width"] = sum(
            cfg.corridor_route_total_thickness(fe, r) for r in g.edges[fe]["sequence"]
        )
    find_offsets(g, cfg)
    trim_and_collapse_edges(g, cfg)
    corridor_levels = None
    if level_a is not None and level_b is not None:
        corridor_levels = {(e_a, "51"): level_a, (e_b, "51"): level_b}
    rank = {lvl.name: i for i, lvl in enumerate(service_levels)} if service_levels else None
    scene = build_scene(
        g,
        cfg,
        _UTM,
        station_catalog=station_catalog,
        corridor_service_levels=corridor_levels,
        route_service_levels=route_levels,
        service_level_rank=rank,
        service_levels=service_levels,
    )
    return scene, cfg, e_a, e_b


def test_straight_width_change_tapers_on_thinner_side_with_smooth_neighbour():
    """Straight 6.0 -> 3.5 and 6.0 -> 1.5 tapers span TAPER_LENGTH_PX in 7 pieces with clear neighbour gaps."""
    for w_thin in (3.5, 1.5):
        scene, cfg, _, _ = _setup_straight_pair(w_a=6.0, w_b=w_thin, other_width=3.5)
        r51 = [s for s in (*scene.strokes, *scene.junctions) if s.route == "51"]
        tapers = sorted([i for i in r51 if i.taper], key=lambda it: it.geometry.coords[0][0])
        assert len(tapers) == TAPER_PIECE_COUNT
        assert sum(t.geometry.length for t in tapers) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
        widths = [t.stroke_width for t in tapers]
        # Strictly shrinking and strictly between 6.0 and w_thin.
        assert widths[0] < 6.0
        assert widths[-1] > w_thin
        assert all(a > b for a, b in zip(widths[:-1], widths[1:]))
        # Wider stroke keeps full 6.0 width right up to x = 200 m.
        wide_strokes = [s for s in scene.strokes if s.route == "51" and not s.taper and s.stroke_width == 6.0]
        assert len(wide_strokes) == 1
        assert wide_strokes[0].geometry.coords[-1][0] == pytest.approx(200.0)
        # Neighbour route stays 3.5 px and clears every taper piece with no overlap.
        other_juncs = [j for j in scene.junctions if j.route == "other"]
        assert len(other_juncs) == 1
        assert other_juncs[0].geometry.length == pytest.approx(_TAPER_LEN_M, abs=1.0)
        other_line = other_juncs[0].geometry
        for t in tapers:
            center_gap = float(t.geometry.distance(other_line))
            edge_gap = center_gap - 0.5 * (t.stroke_width + 3.5) * cfg.pixel_size
            assert edge_gap > 0.5 * cfg.spacing * cfg.pixel_size
        # No severe audit defects.
        report = audit_geojson_data(scene.to_geojson(), pixel_size=cfg.pixel_size)
        assert report["severe_count"] == 0


def test_equal_width_level_change_emits_no_taper():
    """Where both sides of a level change share the same drawn width, no taper is created."""
    levels = [
        ServiceLevelConfig(name="all-day", kind="all-day", width=3.5, color="00857c"),
        ServiceLevelConfig(
            name="peak-only", kind="peak-only", width=3.5, color="7a5195", dash=(2.6, 1.4)
        ),
    ]
    scene, _, _, _ = _setup_straight_pair(
        w_a=3.5,
        w_b=3.5,
        service_levels=levels,
        level_a="all-day",
        level_b="peak-only",
        route_levels={"51": "all-day"},
    )
    items = [*scene.strokes, *scene.junctions]
    assert not any(i.taper for i in items)
    assert {i.service_level for i in items} == {"all-day", "peak-only"}


def test_taper_before_peak_only_dash_and_infrequent_fade_is_solid_and_unfaded():
    """Tapers leading into Peak-only or Infrequent stretches are solid, unfaded, and excluded from dash chains."""
    levels = [
        ServiceLevelConfig(name="all-day", kind="all-day", width=3.5, color="00857c"),
        ServiceLevelConfig(
            name="peak-only", kind="peak-only", width=2.5, color="7a5195", dash=(2.6, 1.4)
        ),
        ServiceLevelConfig(
            name="infrequent", kind="infrequent", width=1.5, color="94a3b8", fade=0.55
        ),
    ]
    # Peak-only case
    scene_peak, _, _, _ = _setup_straight_pair(
        w_a=3.5,
        w_b=2.5,
        service_levels=levels,
        level_a="all-day",
        level_b="peak-only",
        route_levels={"51": "all-day"},
    )
    r51_peak = [*scene_peak.strokes, *scene_peak.junctions]
    taper_peak = [i for i in r51_peak if i.taper]
    assert len(taper_peak) == TAPER_PIECE_COUNT
    assert all(i.stroke_color == "#c8102e" and i.stroke_color_dark is None for i in taper_peak)
    # Dashed remainder starts right where the taper ends (TAPER_LENGTH_PX past x=200).
    dashed_rem = [s for s in scene_peak.strokes if s.service_level == "peak-only" and not s.taper]
    assert len(dashed_rem) == 1
    assert dashed_rem[0].geometry.coords[0][0] == pytest.approx(200.0 + _TAPER_LEN_M, abs=1e-2)
    # Packager must not chain taper pieces into the dashed segment.
    packed = serialize_scene_layers(scene_peak, "urban", dashed_levels={"peak-only"})["routes"]
    assert sum(1 for f in packed if f["properties"].get("taper") is True) == TAPER_PIECE_COUNT

    # Infrequent case
    scene_inf, _, _, _ = _setup_straight_pair(
        w_a=3.5,
        w_b=1.5,
        service_levels=levels,
        level_a="all-day",
        level_b="infrequent",
        route_levels={"51": "all-day"},
    )
    r51_inf = [*scene_inf.strokes, *scene_inf.junctions]
    taper_inf = [i for i in r51_inf if i.taper]
    assert len(taper_inf) == TAPER_PIECE_COUNT
    assert all(i.stroke_color == "#c8102e" and i.stroke_color_dark is None for i in taper_inf)
    faded_rem = [s for s in scene_inf.strokes if s.service_level == "infrequent" and not s.taper]
    assert len(faded_rem) == 1
    expected_light = fade_hex_color("#c8102e", LIGHT_THEME_BG_COLOR, 0.55)
    assert faded_rem[0].stroke_color == expected_light
    assert faded_rem[0].stroke_color_dark is not None


def test_curve_taper_starts_on_junction_and_continues_onto_stroke():
    """On a curved transition with a short Junction Curve, taper spans both curve and stroke."""
    cfg = _make_config({})
    curve = JunctionCurve(
        route="10",
        geometry=LineString([(100.0, 0.0), (104.0, 2.0), (106.0, 6.0)]),
        stroke_color="#006bb7",
        stroke_width=3.5,
    )
    stroke_wide = RouteStroke(
        route="10",
        geometry=LineString([(0.0, 0.0), (100.0, 0.0)]),
        stroke_color="#006bb7",
        stroke_width=6.0,
    )
    stroke_thin = RouteStroke(
        route="10",
        geometry=LineString([(106.0, 6.0), (106.0, 200.0)]),
        stroke_color="#006bb7",
        stroke_width=3.5,
    )
    result = apply_width_tapers([stroke_wide, curve, stroke_thin], cfg)
    tapers = [i for i in result if i.taper]
    assert len(tapers) >= TAPER_PIECE_COUNT
    assert any(isinstance(i, JunctionCurve) for i in tapers)
    assert any(isinstance(i, RouteStroke) for i in tapers)
    assert sum(i.geometry.length for i in tapers) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
    distinct_widths = {round(i.stroke_width, 6) for i in tapers}
    assert len(distinct_widths) == TAPER_PIECE_COUNT
    # Wide stroke untouched.
    wide_after = [i for i in result if not i.taper and i.stroke_width == 6.0]
    assert len(wide_after) == 1
    assert wide_after[0].geometry.length == pytest.approx(100.0)


def test_split_tapers_both_thinner_branches_continuing_onto_strokes():
    """At a split, each thinner branch starts narrowing on its Junction Curve and continues onto its stroke."""
    cfg = _make_config({})
    trunk = RouteStroke(
        route="51",
        geometry=LineString([(0.0, 0.0), (100.0, 0.0)]),
        stroke_color="#c8102e",
        stroke_width=6.0,
    )
    j_up = JunctionCurve(
        route="51",
        geometry=LineString([(100.0, 0.0), (110.0, 5.0)]),
        stroke_color="#c8102e",
        stroke_width=3.5,
    )
    s_up = RouteStroke(
        route="51",
        geometry=LineString([(110.0, 5.0), (250.0, 5.0)]),
        stroke_color="#c8102e",
        stroke_width=3.5,
    )
    j_dn = JunctionCurve(
        route="51",
        geometry=LineString([(100.0, 0.0), (110.0, -5.0)]),
        stroke_color="#c8102e",
        stroke_width=3.5,
    )
    s_dn = RouteStroke(
        route="51",
        geometry=LineString([(110.0, -5.0), (250.0, -5.0)]),
        stroke_color="#c8102e",
        stroke_width=3.5,
    )
    result = apply_width_tapers([trunk, j_up, s_up, j_dn, s_dn], cfg)
    tapers = [i for i in result if i.taper]
    up_tapers = [i for i in tapers if i.geometry.coords[-1][1] > 0.0]
    dn_tapers = [i for i in tapers if i.geometry.coords[-1][1] < 0.0]
    for branch in (up_tapers, dn_tapers):
        assert sum(i.geometry.length for i in branch) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
        assert any(isinstance(i, JunctionCurve) for i in branch)
        assert any(isinstance(i, RouteStroke) for i in branch)
        assert len({round(i.stroke_width, 6) for i in branch}) == TAPER_PIECE_COUNT
    # Trunk keeps full 6.0 width right up to x=100.
    wide_after = [i for i in result if not i.taper and i.stroke_width == 6.0]
    assert len(wide_after) == 1
    assert wide_after[0].geometry.coords[-1] == (100.0, 0.0)


def test_short_thin_stretch_shortens_both_tapers_proportionally():
    """Where a thin stretch cannot hold two full tapers, both shorten to meet cleanly in the middle."""
    cfg = _make_config({})
    thin_len = 20.0  # 10 px < 2 * 8 px
    items = [
        RouteStroke("51", LineString([(0.0, 0.0), (100.0, 0.0)]), "#c8102e", 6.0),
        RouteStroke("51", LineString([(100.0, 0.0), (100.0 + thin_len, 0.0)]), "#c8102e", 3.5),
        RouteStroke(
            "51",
            LineString([(100.0 + thin_len, 0.0), (200.0 + thin_len, 0.0)]),
            "#c8102e",
            6.0,
        ),
    ]
    result = apply_width_tapers(items, cfg)
    tapers = sorted([i for i in result if i.taper], key=lambda it: it.geometry.coords[0][0])
    # Breakpoint sweep coalesces the two abutting narrowest pieces at x = 130 m into one.
    assert len(tapers) == 2 * TAPER_PIECE_COUNT - 1
    assert sum(i.geometry.length for i in tapers) == pytest.approx(thin_len, abs=1e-3)
    assert tapers[0].geometry.coords[0][0] == pytest.approx(100.0, abs=1e-3)
    assert tapers[-1].geometry.coords[-1][0] == pytest.approx(100.0 + thin_len, abs=1e-3)
    for prev_t, next_t in zip(tapers[:-1], tapers[1:]):
        assert prev_t.geometry.coords[-1][0] == pytest.approx(
            next_t.geometry.coords[0][0], abs=1e-3
        )
    mid_idx = TAPER_PIECE_COUNT - 1
    left = tapers[:TAPER_PIECE_COUNT]
    right = tapers[mid_idx:]
    mid_piece = tapers[mid_idx]
    mid_x = 100.0 + 0.5 * thin_len
    assert 0.5 * (mid_piece.geometry.coords[0][0] + mid_piece.geometry.coords[-1][0]) == pytest.approx(
        mid_x, abs=1e-3
    )
    assert all(a.stroke_width > b.stroke_width for a, b in zip(left[:-1], left[1:]))
    assert all(a.stroke_width < b.stroke_width for a, b in zip(right[:-1], right[1:]))


def test_interline_with_different_widths_tapers_from_midpoint_on_thinner_route():
    """At a cross-route Interline between 6.0 and 3.5 routes, taper begins at the midpoint on the thinner side."""
    cfg = _make_config({})
    half_a = JunctionCurve(
        route="301",
        geometry=LineString([(0.0, 0.0), (10.0, 0.0)]),
        stroke_color="#006bb7",
        stroke_width=6.0,
        interline=("301", "302"),
        service_level="frequent",
    )
    half_b = JunctionCurve(
        route="302",
        geometry=LineString([(10.0, 0.0), (20.0, 0.0)]),
        stroke_color="#00857c",
        stroke_width=3.5,
        interline=("301", "302"),
        service_level="infrequent",
    )
    stroke_b = RouteStroke(
        route="302",
        geometry=LineString([(20.0, 0.0), (200.0, 0.0)]),
        stroke_color="#00857c",
        stroke_width=3.5,
        service_level="infrequent",
    )
    levels = [
        ServiceLevelConfig(name="frequent", kind="headway", width=6.0, color="006bb7"),
        ServiceLevelConfig(
            name="infrequent", kind="infrequent", width=3.5, color="00857c", fade=0.55
        ),
    ]
    result = apply_width_tapers([half_a, half_b, stroke_b], cfg)
    apply_service_level_fades(result, levels)

    r301 = [i for i in result if i.route == "301"]
    assert len(r301) == 1
    assert not r301[0].taper
    assert r301[0].stroke_width == 6.0

    r302_tapers = sorted(
        [i for i in result if i.route == "302" and i.taper],
        key=lambda it: it.geometry.coords[0][0],
    )
    assert r302_tapers[0].geometry.coords[0][0] == pytest.approx(10.0, abs=1e-3)
    assert sum(i.geometry.length for i in r302_tapers) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
    assert any(isinstance(i, JunctionCurve) for i in r302_tapers)
    assert any(isinstance(i, RouteStroke) for i in r302_tapers)
    assert all(i.stroke_color == "#00857c" and i.stroke_color_dark is None for i in r302_tapers)
    # Remainder beyond the taper is faded.
    rem = [i for i in result if i.route == "302" and not i.taper]
    assert len(rem) == 1
    assert rem[0].stroke_color_dark is not None
    assert math.isclose(rem[0].geometry.coords[0][0], 10.0 + _TAPER_LEN_M, abs_tol=1e-2)


def test_taper_under_station_marker_is_preserved():
    """A Station Marker covering part of a taper leaves all taper pieces intact underneath."""
    from ..stations import StationCatalog, StationRecord

    catalog = StationCatalog(
        stations=(
            StationRecord(
                name="Mid Taper",
                x=210.0,
                y=0.0,
                stop_ids=("s1",),
                station_routes=("51",),
            ),
        ),
        _stops_by_key={},
    )
    scene, cfg, _, _ = _setup_straight_pair(w_a=6.0, w_b=3.5, station_catalog=catalog)
    assert len(scene.stations) == 1
    station_poly = scene.stations[0].polygon
    tapers = [i for i in (*scene.strokes, *scene.junctions) if i.taper]
    assert len(tapers) == TAPER_PIECE_COUNT
    assert any(i.geometry.intersects(station_poly) for i in tapers)
    geo = MapScene(
        strokes=scene.strokes,
        junctions=scene.junctions,
        stations=scene.stations,
        utm=_UTM,
        pixel_size=cfg.pixel_size,
    ).to_geojson()
    assert sum(1 for f in geo["features"] if f["properties"].get("taper") is True) == TAPER_PIECE_COUNT


def test_wye_split_and_merge_continue_onto_stem_keeping_wider_slice():
    """At a Y-split, taper continues past a thin-to-thin wye link onto the branch stroke;
    when two wide-to-thin curves merge into one thin stem, both continue onto the stem and
    keep the wider width where they overlap."""
    cfg = _make_config({})
    # Case 1: thick trunk -> 2 thin branches with a thin-to-thin wye connector between branches.
    trunk = RouteStroke("51", LineString([(0.0, 0.0), (100.0, 0.0)]), "#c8102e", 6.0)
    j_up = JunctionCurve("51", LineString([(100.0, 0.0), (110.0, 5.0)]), "#c8102e", 3.5)
    j_dn = JunctionCurve("51", LineString([(100.0, 0.0), (110.0, -5.0)]), "#c8102e", 3.5)
    j_wye = JunctionCurve("51", LineString([(110.0, 5.0), (110.0, -5.0)]), "#c8102e", 3.5)
    s_up = RouteStroke("51", LineString([(110.0, 5.0), (250.0, 5.0)]), "#c8102e", 3.5)
    s_dn = RouteStroke("51", LineString([(110.0, -5.0), (250.0, -5.0)]), "#c8102e", 3.5)
    res_split = apply_width_tapers([trunk, j_up, j_dn, j_wye, s_up, s_dn], cfg)
    up_tapers = [i for i in res_split if i.taper and i.geometry.coords[-1][1] > 0.0]
    dn_tapers = [i for i in res_split if i.taper and i.geometry.coords[-1][1] < 0.0]
    assert sum(i.geometry.length for i in up_tapers) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
    assert sum(i.geometry.length for i in dn_tapers) == pytest.approx(_TAPER_LEN_M, abs=1e-3)
    assert any(isinstance(i, RouteStroke) for i in up_tapers)
    assert any(isinstance(i, RouteStroke) for i in dn_tapers)

    # Case 2: two 3.5 px trunks merging via two 5.0 px curves into one 2.5 px stem (pixel_size=1.0).
    # Both tapers must run the full TAPER_LENGTH_PX onto the stem, merging overlapping slices by max width.
    cfg_px1 = _make_config({}, pixel_size=1.0)
    t1 = RouteStroke("5", LineString([(0.0, 3.0), (100.0, 3.0)]), "#00529b", 3.5)
    t2 = RouteStroke("5", LineString([(0.0, -3.0), (100.0, -3.0)]), "#00529b", 3.5)
    m1 = JunctionCurve("5", LineString([(100.0, 3.0), (104.0, 0.0)]), "#00529b", 2.5)
    m2 = JunctionCurve("5", LineString([(100.0, -3.0), (104.0, 0.0)]), "#00529b", 2.5)
    thin = RouteStroke("5", LineString([(104.0, 0.0), (250.0, 0.0)]), "#00529b", 2.5)
    res_merge = apply_width_tapers([t1, t2, m1, m2, thin], cfg_px1)
    curve_len = math.hypot(4.0, 3.0)
    expected_stem_taper = TAPER_LENGTH_PX * cfg_px1.pixel_size - curve_len
    stem_tapers = [i for i in res_merge if isinstance(i, RouteStroke) and i.taper]
    stem_rest = [
        i
        for i in res_merge
        if isinstance(i, RouteStroke) and not i.taper and i.geometry.coords[0][0] > 104.0
    ]
    assert sum(i.geometry.length for i in stem_tapers) == pytest.approx(
        expected_stem_taper, abs=1e-3
    )
    # Non-overlapping slices along the stem shrink monotonically down to 2.5 px.
    stem_tapers.sort(key=lambda s: s.geometry.coords[0][0])
    for prev_s, next_s in zip(stem_tapers, stem_tapers[1:]):
        assert prev_s.geometry.coords[-1][0] == pytest.approx(next_s.geometry.coords[0][0])
        assert prev_s.stroke_width >= next_s.stroke_width
    assert len(stem_rest) == 1
    assert stem_rest[0].stroke_width == 2.5
    assert stem_rest[0].geometry.coords[0][0] == pytest.approx(104.0 + expected_stem_taper, abs=1e-3)


def test_taper_widens_only_into_the_room_beside_parallel_routes():
    """Two routes side by side that both widen must not be drawn over each other, while a
    route crossing the taper does not limit it."""
    cfg = _make_config({}, pixel_size=1.0)
    spacing_px = 1.0
    thin_w, wide_w = 3.0, 8.0
    gap = thin_w + spacing_px  # centre distance of two thin Route Slots at 1 m per px

    def _pair(route: str, y: float) -> list[RouteStroke]:
        return [
            RouteStroke(route, LineString([(0.0, y), (100.0, y)]), "#00529b", wide_w),
            RouteStroke(route, LineString([(100.0, y), (250.0, y)]), "#00529b", thin_w),
        ]

    crossing = RouteStroke("x", LineString([(105.0, -50.0), (105.0, 50.0)]), "#000000", thin_w)

    alone = apply_width_tapers([*_pair("a", 0.0), crossing], cfg)
    assert max(i.stroke_width for i in alone if i.taper) > gap

    beside = apply_width_tapers([*_pair("a", 0.0), *_pair("b", gap)], cfg)
    for route in ("a", "b"):
        widths = [i.stroke_width for i in beside if i.taper and i.route == route]
        assert widths
        assert all(thin_w <= w <= gap for w in widths)


def _fork(w_up: float, w_dn: float) -> list:
    """A 6 px trunk forking into two branches that part slowly (5% each) towards +x."""

    def _item(cls, points, width):
        return cls(
            route="51",
            geometry=LineString(points),
            stroke_color="#c8102e",
            stroke_width=width,
        )

    return [
        _item(RouteStroke, [(0.0, 0.0), (100.0, 0.0)], 6.0),
        _item(JunctionCurve, [(100.0, 0.0), (130.0, 1.5)], w_up),
        _item(RouteStroke, [(130.0, 1.5), (400.0, 15.0)], w_up),
        _item(JunctionCurve, [(100.0, 0.0), (130.0, -1.5)], w_dn),
        _item(RouteStroke, [(130.0, -1.5), (400.0, -15.0)], w_dn),
    ]


def _drawn_edges(items, x: float) -> tuple[float, float]:
    """Return the lowest and highest y drawn at *x* by *items*."""
    cut = LineString([(x, -100.0), (x, 100.0)])
    spans = []
    for item in items:
        hit = item.geometry.intersection(cut)
        if not hit.is_empty:
            y = hit.centroid.y
            half = 0.5 * item.stroke_width * _PX
            spans.append((y - half, y + half))
    return min(lo for lo, _ in spans), max(hi for _, hi in spans)


def test_two_way_split_draws_only_a_gentle_waist():
    """A forking line splits in two: each outer edge draws in at most half of the way."""
    result = apply_width_tapers(_fork(3.0, 3.0), _make_config({}))
    step = (6.0 - 3.0) / (TAPER_PIECE_COUNT + 1) * _PX
    # Halfway between the trunk's edge (6 m) and an unbiased 3 px branch's (3 m).
    for x in np.arange(100.5, 190.0, 1.0):
        lo, hi = _drawn_edges(result, float(x))
        assert lo <= -4.5 + step
        assert hi >= 4.5 - step
    assert _drawn_edges(result, 120.0)[1] < 6.0 - step
    # Once apart, both branches are back on their own centrelines.
    lo, hi = _drawn_edges(result, 300.0)
    assert (lo, hi) == pytest.approx((-10.0 - 3.0, 10.0 + 3.0), abs=0.05 * _PX)
    # Each branch stays in one piece.
    ends = [pt for item in result for pt in (item.geometry.coords[0], item.geometry.coords[-1])]
    for point in ends:
        if 100.0 < point[0] < 400.0:
            assert sum(Point(point).distance(Point(other)) < 1e-6 for other in ends) == 2


def test_split_with_one_full_width_branch_is_not_shifted():
    """A full-width branch already covers the trunk, so the thinner one stays where it was."""
    items = _fork(6.0, 3.0)
    result = apply_width_tapers(items, _make_config({}))
    for item in result:
        x, y = item.geometry.coords[-1]
        assert abs(y) == pytest.approx(abs(x - 100.0) * 0.05, abs=1e-6)


def test_two_routes_meeting_at_a_point_are_not_a_fork():
    """Thinner branches of different routes sharing an end are left on their own lines."""
    items = _fork(3.0, 3.0)
    for item in items[3:]:
        item.route = "52"
    items.append(
        RouteStroke(
            route="52",
            geometry=LineString([(0.0, 0.0), (100.0, 0.0)]),
            stroke_color="#00857c",
            stroke_width=6.0,
        )
    )
    for item in apply_width_tapers(items, _make_config({})):
        x, y = item.geometry.coords[-1]
        assert abs(y) == pytest.approx(max(x - 100.0, 0.0) * 0.05, abs=1e-6)


def test_fork_shift_eases_back_when_a_branch_ends_early():
    """A branch too short for the full return still comes back no faster than 1 in 3."""
    items = _fork(3.0, 3.0)
    items[2].geometry = LineString([(130.0, 1.5), (161.0, 3.05)])
    result = apply_width_tapers(items, _make_config({}))
    upper = [i for i in result if i.geometry.coords[-1][1] > 0.0]
    for item in upper:
        points = np.array(item.geometry.coords)
        shift = points[:, 1] - (points[:, 0] - 100.0) * 0.05
        if len(points) > 1:
            slope = np.abs(np.diff(shift)) / np.abs(np.diff(points[:, 0]))
            falling = np.diff(shift) < 0.0
            assert np.all(slope[falling] <= 1.0 / 3.0 + 0.02)
    end = max((i.geometry.coords[-1] for i in upper), key=lambda p: p[0])
    assert end == pytest.approx((161.0, 3.05), abs=1e-6)


def test_branches_that_never_part_are_not_shifted():
    """A pair that stays within the search distance has no side to be biased towards."""
    items = _fork(3.0, 3.0)
    for item, sign in ((items[2], 1.0), (items[4], -1.0)):
        item.geometry = LineString([(130.0, sign * 1.5), (400.0, sign * 1.5)])
    for item in apply_width_tapers(items, _make_config({})):
        assert abs(item.geometry.coords[-1][1]) <= 1.5 + 1e-6
