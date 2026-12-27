"""Unit tests for GeoJSON anomaly auditing in jarret.audit."""

from __future__ import annotations

import json
from pathlib import Path

from ..audit import audit_geojson_data, audit_geojson_file


def test_audit_detects_severe_and_zero_chord_anomalies(tmp_path):
    geojson = {
        "type": "FeatureCollection",
        "features": [
            # Clean straight route
            {
                "type": "Feature",
                "properties": {"route": "1"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4500], [-80.4990, 43.4500]],
                },
            },
            # Self-intersecting bowtie junction
            {
                "type": "Feature",
                "properties": {"angles": "x"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [-80.4990, 43.4530],
                        [-80.4985, 43.4533],
                        [-80.4985, 43.4530],
                        [-80.4990, 43.4533],
                    ],
                },
            },
            # Zero-chord stub loop
            {
                "type": "Feature",
                "properties": {"angles": "x"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [-80.4900, 43.4500],
                        [-80.48999, 43.45001],
                        [-80.4900, 43.4500],
                    ],
                },
            },
        ],
    }

    report = audit_geojson_data(geojson)
    assert report["total_features"] == 3
    assert report["counts"]["self_intersect"] == 1
    assert report["counts"]["zero_chord_loop"] == 1
    assert report["severe_count"] == 1
    assert len(report["clusters"]) == 1

    out = tmp_path / "map.geojson"
    out.write_text(json.dumps(geojson), encoding="utf-8")
    file_report = audit_geojson_file(out)
    assert file_report["severe_count"] == 1


def test_audit_detects_endpoint_reversal():
    geojson = {
        "type": "FeatureCollection",
        "features": [
            # Route arriving eastbound at -80.4990, 43.4530
            {
                "type": "Feature",
                "properties": {"route": "1"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4530], [-80.4990, 43.4530]],
                },
            },
            # Route continuing eastbound from -80.4988, 43.4530
            {
                "type": "Feature",
                "properties": {"route": "1"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4988, 43.4530], [-80.4980, 43.4530]],
                },
            },
            # Clean forward connector: should NOT trigger endpoint_reversal
            {
                "type": "Feature",
                "properties": {"angles": "x"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4990, 43.4530], [-80.4988, 43.4530]],
                },
            },
            # Route arriving eastbound at -80.4990, 43.4540
            {
                "type": "Feature",
                "properties": {"route": "2"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4540], [-80.4990, 43.4540]],
                },
            },
            # Reversing straight 2-point connector doubling back westward onto route "2"
            {
                "type": "Feature",
                "properties": {"angles": "x"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4990, 43.4540], [-80.4994, 43.4541]],
                },
            },
        ],
    }

    report = audit_geojson_data(geojson)
    assert report["counts"]["endpoint_reversal"] == 1
    assert report["severe_count"] == 1
    assert len(report["anomalies"]) == 1
    assert report["anomalies"][0]["index"] == 4
    assert any(r.startswith("endpoint_reversal") for r in report["anomalies"][0]["reasons"])


def test_audit_handles_junction_features_with_route_metadata():
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"route": "2", "sides": "[]"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4540], [-80.4990, 43.4540]],
                },
            },
            # Junction curve carrying route + junction=True that doubles back over route "2"
            {
                "type": "Feature",
                "properties": {"route": "2", "junction": True, "angles": ""},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4990, 43.4540], [-80.4994, 43.4541]],
                },
            },
        ],
    }

    report = audit_geojson_data(geojson)
    assert report["counts"]["endpoint_reversal"] == 1
    assert report["severe_count"] == 1
    assert report["anomalies"][0]["is_junction"] is True
    assert report["anomalies"][0]["route"] == "2"


def test_audit_ignores_station_polygon_features():
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"route": "301", "sides": "[]"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4500], [-80.4990, 43.4500]],
                },
            },
            {
                "type": "Feature",
                "properties": {"station": True, "name": "Central Station", "routes": ["301", "7"]},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-80.4996, 43.4499],
                        [-80.4994, 43.4499],
                        [-80.4994, 43.4501],
                        [-80.4996, 43.4501],
                        [-80.4996, 43.4499],
                    ]],
                },
            },
        ],
    }

    report = audit_geojson_data(geojson)
    assert report["total_features"] == 2
    assert report["severe_count"] == 0
    assert report["anomalies"] == []


def test_audit_detects_asymmetric_y_merge_radius():
    """Same-route Y-merge arcs sharing an endpoint with wildly different radii are flagged."""
    import math

    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.41)

    def _arc_feature(cx, cy, r, ang0, ang1, tail_pt, route="10"):
        pts = [
            (cx + r * math.cos(a), cy + r * math.sin(a))
            for a in [ang0 + (ang1 - ang0) * i / 8 for i in range(9)]
        ] + [tail_pt]
        coords = [list(utm(x, y, inverse=True)) for x, y in pts]
        return {
            "type": "Feature",
            "properties": {"route": route, "junction": True, "angles": ""},
            "geometry": {"type": "LineString", "coordinates": coords},
        }

    # Shared east-arm endpoint at (547770, 4804200):
    # Small 10m radius turn from south vs oversized 60m radius turn from north.
    shared_ep = (547770.0, 4804200.0)
    small_turn = _arc_feature(547670.0, 4804190.0, 10.0, math.pi, math.pi / 2, shared_ep)
    big_turn = _arc_feature(547720.0, 4804260.0, 60.0, math.pi, 1.5 * math.pi, shared_ep)
    matching_turn = _arc_feature(547670.0, 4804210.0, 10.0, math.pi, 1.5 * math.pi, shared_ep)

    bad_report = audit_geojson_data(
        {"type": "FeatureCollection", "features": [small_turn, big_turn]}
    )
    assert bad_report["counts"]["asymmetric_y_radius"] == 1
    assert bad_report["severe_count"] == 1
    assert bad_report["anomalies"][0]["index"] == 1
    assert any(r.startswith("asymmetric_y_radius") for r in bad_report["anomalies"][0]["reasons"])

    good_report = audit_geojson_data(
        {"type": "FeatureCollection", "features": [small_turn, matching_turn]}
    )
    assert good_report["counts"]["asymmetric_y_radius"] == 0
    assert good_report["severe_count"] == 0


def test_audit_detects_unshifted_station_interline():
    """An interline handoff left just outside a station served by one of its routes is flagged."""
    from shapely.geometry import Point

    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.49)

    def _to_lonlat(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    st_poly = Point(541485.0, 4810855.0).buffer(10.0)
    station_feat = {
        "type": "Feature",
        "properties": {"station": True, "name": "Frederick Station", "routes": ["3", "301"]},
        "geometry": {
            "type": "Polygon",
            "coordinates": [_to_lonlat(list(st_poly.exterior.coords))],
        },
    }

    # Unshifted: 3<->4 handoff happens 20m north of Frederick Station.
    bad_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"route": "3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810820.0), (541485.0, 4810885.0)])},
            },
            {
                "type": "Feature",
                "properties": {"route": "3", "junction": True, "angles": "bezier", "interline": "4<->3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810885.0), (541485.0, 4810888.0)])},
            },
            {
                "type": "Feature",
                "properties": {"route": "4", "junction": True, "angles": "bezier", "interline": "4<->3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810888.0), (541485.0, 4810891.0)])},
            },
            station_feat,
        ],
    }
    bad_report = audit_geojson_data(bad_geojson)
    assert bad_report["counts"]["unshifted_station_interline"] == 1
    assert bad_report["severe_count"] == 1
    assert any(
        r.startswith("unshifted_station_interline(3<->4")
        for r in bad_report["anomalies"][0]["reasons"]
    )

    # Shifted: 3<->4 handoff happens inside Frederick Station, while the old junction curves outside both carry route 4.
    good_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"route": "3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810820.0), (541485.0, 4810855.0)])},
            },
            {
                "type": "Feature",
                "properties": {"route": "4"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810855.0), (541485.0, 4810885.0)])},
            },
            {
                "type": "Feature",
                "properties": {"route": "4", "junction": True, "angles": "bezier", "interline": "4<->3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810885.0), (541485.0, 4810888.0)])},
            },
            {
                "type": "Feature",
                "properties": {"route": "4", "junction": True, "angles": "bezier", "interline": "4<->3"},
                "geometry": {"type": "LineString", "coordinates": _to_lonlat([(541485.0, 4810888.0), (541485.0, 4810891.0)])},
            },
            station_feat,
        ],
    }
    good_report = audit_geojson_data(good_geojson)
    assert good_report["counts"]["unshifted_station_interline"] == 0
    assert good_report["severe_count"] == 0


def test_audit_scales_thresholds_from_jarrett_pixel_size_metadata():
    """GeoJSON top-level jarrett.pixel_size scales drawing-distance thresholds relative to 3.47 m/px."""
    import math

    from shapely.geometry import Point

    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.49)

    def _ll(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    # 1. 250 m long junction (flagged at 1x = 150 m, clean at 4x = 600 m).
    long_junc = {
        "type": "Feature",
        "properties": {"route": "1", "junction": True, "angles": ""},
        "geometry": {"type": "LineString", "coordinates": _ll([(541000.0, 4810000.0), (541250.0, 4810000.0)])},
    }

    # 2. Asymmetric Y-merge with 40 m vs 10 m radii (flagged at 1x > 25 m, clean at 4x <= 100 m).
    def _arc(cx, cy, r, ang0, ang1, tail_pt):
        pts = [
            (cx + r * math.cos(a), cy + r * math.sin(a))
            for a in [ang0 + (ang1 - ang0) * i / 8 for i in range(9)]
        ] + [tail_pt]
        return {
            "type": "Feature",
            "properties": {"route": "10", "junction": True, "angles": ""},
            "geometry": {"type": "LineString", "coordinates": _ll(pts)},
        }

    shared_ep = (542000.0, 4810000.0)
    y_small = _arc(541900.0, 4809990.0, 10.0, math.pi, math.pi / 2, shared_ep)
    y_big = _arc(541960.0, 4810040.0, 40.0, math.pi, 1.5 * math.pi, shared_ep)

    # 3. Two self-intersecting bowties 300 m apart (2 clusters at 1x = 150 m, 1 cluster at 4x = 600 m).
    def _bowtie(x0, y0):
        return {
            "type": "Feature",
            "properties": {"route": "2", "junction": True, "angles": "x"},
            "geometry": {
                "type": "LineString",
                "coordinates": _ll([(x0, y0), (x0 + 40, y0 + 30), (x0 + 40, y0), (x0, y0 + 30)]),
            },
        }

    bt1 = _bowtie(543000.0, 4810000.0)
    bt2 = _bowtie(543300.0, 4810000.0)

    # 4. Unshifted interline 300 m from station (clean at 1x = 120 m, flagged at 4x = 480 m).
    st_poly = Point(544000.0, 4810000.0).buffer(10.0)
    st_feat = {
        "type": "Feature",
        "properties": {"station": True, "name": "Coarse Hub", "routes": ["3"]},
        "geometry": {"type": "Polygon", "coordinates": [_ll(list(st_poly.exterior.coords))]},
    }
    il_a = {
        "type": "Feature",
        "properties": {"route": "3", "junction": True, "angles": "bezier", "interline": "3<->4"},
        "geometry": {"type": "LineString", "coordinates": _ll([(544000.0, 4810310.0), (544000.0, 4810315.0)])},
    }
    il_b = {
        "type": "Feature",
        "properties": {"route": "4", "junction": True, "angles": "bezier", "interline": "3<->4"},
        "geometry": {"type": "LineString", "coordinates": _ll([(544000.0, 4810315.0), (544000.0, 4810320.0)])},
    }

    features = [long_junc, y_small, y_big, bt1, bt2, st_feat, il_a, il_b]
    street_report = audit_geojson_data({"type": "FeatureCollection", "features": features})
    assert street_report["counts"]["long_junction"] == 1
    assert street_report["counts"]["asymmetric_y_radius"] == 1
    assert street_report["counts"]["unshifted_station_interline"] == 0
    assert len(street_report["clusters"]) == 3

    coarse_report = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "features": features,
            "jarrett": {"version": 1, "band": "regional", "reference_zoom": 12.0, "pixel_size": 13.88},
        }
    )
    assert coarse_report["counts"]["long_junction"] == 0
    assert coarse_report["counts"]["asymmetric_y_radius"] == 0
    assert coarse_report["counts"]["unshifted_station_interline"] == 1
    # bt1 + bt2 collapse into 1 cluster (300 m <= 600 m); il_a forms its own cluster (~1000 m away).
    assert len(coarse_report["clusters"]) == 2


def test_audit_cli_reference_zoom_overrides_metadata(tmp_path, capsys):
    """CLI --reference-zoom scales audit thresholds and overrides jarrett.pixel_size metadata."""
    from ..audit import main
    from ..corridors import pixel_size_for_zoom
    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.49)
    geojson = {
        "type": "FeatureCollection",
        "jarrett": {"version": 1, "band": "street", "reference_zoom": 14.0, "pixel_size": 3.47},
        "features": [
            {
                "type": "Feature",
                "properties": {"route": "1", "junction": True, "angles": ""},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        list(utm(541000.0, 4810000.0, inverse=True)),
                        list(utm(541250.0, 4810000.0, inverse=True)),
                    ],
                },
            }
        ],
    }
    path = tmp_path / "map.geojson"
    path.write_text(json.dumps(geojson), encoding="utf-8")

    main([str(path), "--reference-zoom", "12", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["long_junction"] == 0
    sample_lat = geojson["features"][0]["geometry"]["coordinates"][0][1]
    assert abs(report["pixel_size"] - pixel_size_for_zoom(sample_lat, 12.0)) < 1e-3


def test_audit_ignores_shield_linestrings_and_point_labels():
    """kind=='shield' LineStrings and Point labels are excluded from route/junction anomaly checks."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "kind": "shield",
                    "route": "7",
                    "label": "7",
                    "color": "#0055aa",
                    "text_color": "#ffffff",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [-80.4990, 43.4530],
                        [-80.4985, 43.4533],
                        [-80.4985, 43.4530],
                        [-80.4990, 43.4533],
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"kind": "station", "name": "Central Station"},
                "geometry": {"type": "Point", "coordinates": [-80.4990, 43.4530]},
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0
    assert report["anomalies"] == []


def test_audit_flags_missing_shield_and_label_metadata():
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"kind": "shield", "route": "7", "label": "7"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4990, 43.4530], [-80.4980, 43.4530]],
                },
            },
            {
                "type": "Feature",
                "properties": {"kind": "shield", "route": "8", "color": "#00aa44", "text_color": "#000000"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4990, 43.4540], [-80.4980, 43.4540]],
                },
            },
            {
                "type": "Feature",
                "properties": {"kind": "station", "name": "   "},
                "geometry": {"type": "Point", "coordinates": [-80.4990, 43.4530]},
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["severe_count"] == 0
    assert report["counts"]["invalid_shield_metadata"] == 2
    assert report["counts"]["invalid_label_metadata"] == 1
    assert len(report["anomalies"]) == 3
    assert report["anomalies"][0]["reasons"] == ("invalid_shield_metadata(color,text_color)",)
    assert report["anomalies"][1]["reasons"] == ("invalid_shield_metadata(label)",)
    assert report["anomalies"][2]["reasons"] == ("invalid_label_metadata(name)",)


def test_audit_shrinks_thresholds_below_z14_and_caps_unshifted_interline_distance():
    from shapely.geometry import Point

    from ..audit import MAX_UNSHIFTED_INTERLINE_DIST_M, REFERENCE_PIXEL_SIZE_M
    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.49)

    def _ll(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    # 1. Finer-than-z14 (0.5x): 90 m junction & 12 m tortuous bend (chord 6 m, path 12 m)
    # are below z14 thresholds (150 m, 20 m) but exceed z15 thresholds (75 m, 10 m).
    junc_90m = {
        "type": "Feature",
        "properties": {"route": "1", "junction": True, "angles": ""},
        "geometry": {
            "type": "LineString",
            "coordinates": _ll([(541000.0, 4810000.0), (541090.0, 4810000.0)]),
        },
    }
    tortuous_12m = {
        "type": "Feature",
        "properties": {"route": "1", "junction": True, "angles": "x"},
        "geometry": {
            "type": "LineString",
            "coordinates": _ll(
                [(541200.0, 4810000.0), (541203.0, 4810005.0), (541206.0, 4810000.0)]
            ),
        },
    }
    z14_report = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"version": 1, "band": "urban", "reference_zoom": 14.0, "pixel_size": REFERENCE_PIXEL_SIZE_M},
            "features": [junc_90m, tortuous_12m],
        }
    )
    assert z14_report["scale"] == 1.0
    assert z14_report["counts"]["long_junction"] == 0
    assert z14_report["counts"]["tortuous"] == 0

    z15_report = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"version": 1, "band": "detail", "reference_zoom": 15.0, "pixel_size": REFERENCE_PIXEL_SIZE_M * 0.5},
            "features": [junc_90m, tortuous_12m],
        }
    )
    assert abs(z15_report["scale"] - 0.5) < 1e-4
    assert z15_report["counts"]["long_junction"] == 1
    assert z15_report["counts"]["tortuous"] == 1

    # 2. Coarse band (z8, px=222 m/px): interline 600 m away exceeds 500 m cap -> not flagged.
    st_poly = Point(544000.0, 4810000.0).buffer(10.0)
    st_feat = {
        "type": "Feature",
        "properties": {"station": True, "name": "Far Hub", "routes": ["3"]},
        "geometry": {"type": "Polygon", "coordinates": [_ll(list(st_poly.exterior.coords))]},
    }
    dist_m = MAX_UNSHIFTED_INTERLINE_DIST_M + 100.0
    il_a = {
        "type": "Feature",
        "properties": {"route": "3", "junction": True, "angles": "bezier", "interline": "3<->4"},
        "geometry": {
            "type": "LineString",
            "coordinates": _ll([(544000.0, 4810000.0 + dist_m), (544000.0, 4810005.0 + dist_m)]),
        },
    }
    il_b = {
        "type": "Feature",
        "properties": {"route": "4", "junction": True, "angles": "bezier", "interline": "3<->4"},
        "geometry": {
            "type": "LineString",
            "coordinates": _ll([(544000.0, 4810005.0 + dist_m), (544000.0, 4810010.0 + dist_m)]),
        },
    }
    coarse_report = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"version": 1, "band": "regional", "reference_zoom": 8.0, "pixel_size": 222.0},
            "features": [st_feat, il_a, il_b],
        }
    )
    assert coarse_report["counts"]["unshifted_station_interline"] == 0


def test_audit_detects_crammed_and_skewed_station_approaches():
    """Parallel overlapping non-interlining routes at a pill are severe; skewed crossings are informational."""
    from shapely.geometry import LineString

    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.44)

    def _ll(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    # Vertical pill centered at (545000, 4807820), half-width 15 m, straight section y=4807760..4807880.
    pill_poly = LineString([(545000.0, 4807760.0), (545000.0, 4807880.0)]).buffer(15.0)
    pill_feat = {
        "type": "Feature",
        "properties": {"station": True, "name": "Fairway Station", "routes": ["1", "23", "301", "302", "8"]},
        "geometry": {"type": "Polygon", "coordinates": [_ll(list(pill_poly.exterior.coords))]},
    }
    px = 3.5

    def _line(route, pts, sw=3.5, *, interline=None):
        props = {"kind": "stroke", "route": route, "stroke-width": sw}
        if interline:
            props["interline"] = interline
        return {
            "type": "Feature",
            "properties": props,
            "geometry": {"type": "LineString", "coordinates": _ll(pts)},
        }

    # 1. Clean perpendicular spaced routes on west side -> zero anomalies.
    clean_west = [
        _line("10", [(544920.0, 4807790.0), (545000.0, 4807790.0)], sw=6.0),
        _line("12", [(544920.0, 4807815.0), (545000.0, 4807815.0)], sw=6.0),
    ]
    clean_rep = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"pixel_size": px},
            "features": [pill_feat, *clean_west],
        }
    )
    assert clean_rep["counts"]["crammed_station_approach"] == 0
    assert clean_rep["counts"]["skewed_station_approach"] == 0
    assert clean_rep["severe_count"] == 0

    # 2. Crammed parallel routes on east side (1 and 23 exit 1 m apart with combined half-widths 12.25 m).
    crammed_east = [
        _line("1", [(545000.0, 4807820.0), (545090.0, 4807820.0)], sw=3.5),
        _line("23", [(545000.0, 4807821.0), (545090.0, 4807810.0)], sw=3.5),
    ]
    crammed_rep = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"pixel_size": px},
            "features": [pill_feat, *crammed_east],
        }
    )
    assert crammed_rep["counts"]["crammed_station_approach"] == 1
    assert crammed_rep["severe_count"] == 1
    assert any(
        r.startswith("crammed_station_approach(1,23 ") for r in crammed_rep["anomalies"][0]["reasons"]
    )

    # 3. Same geometry at 20x finer pixel size (0.175 m/px -> combined half-widths 0.61 m,
    #    boundary gap ~0.83 m >= 0.7 * 0.61 m) is NOT crammed (verifies scale-awareness).
    fine_rep = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"pixel_size": px * 0.05},
            "features": [pill_feat, *crammed_east],
        }
    )
    assert fine_rep["counts"]["crammed_station_approach"] == 0

    # 4. Interlining pair sharing an endpoint is excluded; angled crossing (> 32 deg apart) is excluded.
    interline_pair = [
        _line("301", [(545000.0, 4807840.0), (545090.0, 4807840.0)], sw=9.0, interline="301<->302"),
        _line("302", [(545000.0, 4807841.0), (545090.0, 4807841.0)], sw=9.0, interline="301<->302"),
    ]
    il_rep = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"pixel_size": px},
            "features": [pill_feat, *interline_pair],
        }
    )
    assert il_rep["counts"]["crammed_station_approach"] == 0

    crossing_pair = [
        _line("8", [(545000.0, 4807820.0), (545090.0, 4807820.0)], sw=6.0),
        # 55 deg diagonal Route Stroke crossing the pill's flat edge -> skewed info, NOT crammed.
        _line("206", [(545000.0, 4807822.0), (545050.0, 4807893.0)], sw=3.5),
    ]
    cross_rep = audit_geojson_data(
        {
            "type": "FeatureCollection",
            "jarrett": {"pixel_size": px},
            "features": [pill_feat, *crossing_pair],
        }
    )
    assert cross_rep["counts"]["crammed_station_approach"] == 0
    assert cross_rep["counts"]["skewed_station_approach"] == 1
    assert cross_rep["severe_count"] == 0


def _audit_two_routes_at_pill(pts_a, pts_b, *, px=3.5, stroke_width=6.0):
    """Audit two routes at a horizontal pill spanning x = -60..0 (rounded ends beyond)."""
    from shapely.geometry import LineString

    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.44)
    x0, y0 = 545000.0, 4807820.0

    def _ll(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    pill = LineString([(x0 - 60.0, y0), (x0, y0)]).buffer(15.0)
    features = [
        {
            "type": "Feature",
            "properties": {"station": True, "name": "Hub", "routes": ["1", "2"]},
            "geometry": {"type": "Polygon", "coordinates": [_ll(pill.exterior.coords)]},
        }
    ]
    for route, pts in (("1", pts_a), ("2", pts_b)):
        features.append(
            {
                "type": "Feature",
                "properties": {"kind": "stroke", "route": route, "stroke-width": stroke_width},
                "geometry": {
                    "type": "LineString",
                    "coordinates": _ll([(x0 + x, y0 + y) for x, y in pts]),
                },
            }
        )
    return audit_geojson_data(
        {"type": "FeatureCollection", "jarrett": {"pixel_size": px}, "features": features}
    )


def test_audit_detects_crammed_routes_either_side_of_a_pill_end():
    """Routes leaving the rounded end on either side of the pill's axis are still compared."""
    report = _audit_two_routes_at_pill([(0, 0.5), (200, 0.5)], [(0, -0.5), (200, -0.5)])
    assert report["counts"]["crammed_station_approach"] == 1
    assert report["severe_count"] == 1


def test_audit_detects_routes_that_merge_just_outside_a_marker():
    """Entry points 40 m apart are fine, but the routes run on top of each other beyond them."""
    report = _audit_two_routes_at_pill(
        [(-45, 0), (-45, 20), (-25, 45), (150, 45)],
        [(-5, 0), (-5, 20), (0, 46), (150, 46)],
        px=2.0,
        stroke_width=4.0,
    )
    assert report["counts"]["crammed_station_approach"] == 1
    reasons = [r for a in report["anomalies"] for r in a["reasons"]]
    assert any(r.startswith("crammed_station_approach(1,2 merged for ") for r in reasons)


def test_audit_ignores_routes_that_only_cross_beside_a_marker():
    report = _audit_two_routes_at_pill(
        [(-30, 0), (-34, 17), (-10, 90)], [(-34, 0), (-30, 17), (-54, 90)], px=1.0
    )
    assert report["counts"]["crammed_station_approach"] == 0


def test_audit_crammed_threshold_catches_conestoga_ratio():
    """Two parallel 3.5 px routes at 4.99 m (0.823 * hw) fail; 0.94 * hw and 1.133 * hw pass."""
    px = 1.734
    sw = 3.5
    hw = 0.5 * (sw + sw) * px  # ~6.069 m

    # 4.99 m (~0.823 * hw) must be flagged under the 0.85 threshold.
    crammed = _audit_two_routes_at_pill(
        [(-30, 0), (-30, 60)], [(-30 + 4.99, 0), (-30 + 4.99, 60)], px=px, stroke_width=sw
    )
    assert crammed["counts"]["crammed_station_approach"] == 1

    # 0.94 * hw and 1.133 * hw must pass.
    for frac in (0.94, 1.133):
        gap = frac * hw
        clean = _audit_two_routes_at_pill(
            [(-30, 0), (-30, 60)], [(-30 + gap, 0), (-30 + gap, 60)], px=px, stroke_width=sw
        )
        assert clean["counts"]["crammed_station_approach"] == 0


def test_committed_grt_map_has_no_crammed_station_approaches():
    """The published GRT street map must stay free of routes piling up at stations."""
    path = Path(__file__).resolve().parents[2] / "test.geojson"
    report = audit_geojson_file(path)
    crammed = [
        reason
        for anomaly in report["anomalies"]
        for reason in anomaly["reasons"]
        if reason.startswith("crammed_station_approach")
    ]
    assert crammed == []


def test_audit_recognizes_taper_pieces_without_hiding_defects():
    """Audit counts taper pieces, flags faded tapers, and still reports severe defects on tapers."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            # Clean taper piece
            {
                "type": "Feature",
                "properties": {
                    "kind": "stroke",
                    "route": "51",
                    "taper": True,
                    "service_level": "all-day",
                    "stroke": "#c8102e",
                    "stroke-width": 4.75,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.5000, 43.4500], [-80.4999, 43.4500]],
                },
            },
            # Faded taper piece (must be flagged)
            {
                "type": "Feature",
                "properties": {
                    "kind": "stroke",
                    "route": "62",
                    "taper": True,
                    "service_level": "infrequent",
                    "stroke": "#aabbcc",
                    "stroke_dark": "#112233",
                    "stroke-width": 2.5,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.4980, 43.4500], [-80.4979, 43.4500]],
                },
            },
            # Self-intersecting taper piece (must still be flagged severe!)
            {
                "type": "Feature",
                "properties": {
                    "kind": "junction",
                    "junction": True,
                    "route": "10",
                    "taper": True,
                    "angles": "",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [-80.4990, 43.4530],
                        [-80.4985, 43.4533],
                        [-80.4985, 43.4530],
                        [-80.4990, 43.4533],
                    ],
                },
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["taper_pieces"] == 3
    assert report["counts"]["faded_taper"] == 1
    assert report["counts"]["self_intersect"] == 1
    assert report["severe_count"] == 1


def test_audit_ignores_straight_short_taper_slice_but_flags_looping_taper():
    """Straight short taper slices are not zero-chord loops, while genuine looping tapers still are."""
    from ..audit import REFERENCE_PIXEL_SIZE_M
    from ..util import utm_projector_for_lon

    utm = utm_projector_for_lon(-80.5)

    def _ll(pts):
        return [list(utm(x, y, inverse=True)) for x, y in pts]

    # At scale=4.0, min_chord_m=8.0m and min_zero_chord_path_m=2.0m.
    geojson = {
        "type": "FeatureCollection",
        "jarrett": {"version": 1, "pixel_size": REFERENCE_PIXEL_SIZE_M * 4.0},
        "features": [
            # Straight 7 m taper slice -> NOT a loop.
            {
                "type": "Feature",
                "properties": {"kind": "junction", "junction": True, "route": "202", "taper": True},
                "geometry": {"type": "LineString", "coordinates": _ll([(540000.0, 4810000.0), (540007.0, 4810000.0)])},
            },
            # Looping taper (chord 0, path 6 m) -> STILL flagged zero_chord_loop.
            {
                "type": "Feature",
                "properties": {"kind": "junction", "junction": True, "route": "202", "taper": True},
                "geometry": {
                    "type": "LineString",
                    "coordinates": _ll([(540100.0, 4810000.0), (540103.0, 4810000.0), (540100.0, 4810000.0)]),
                },
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["taper_pieces"] == 2
    assert report["counts"]["zero_chord_loop"] == 1


def test_audit_skips_stop_dot_features():
    """Stop Dot Point features are ignored by line checks and metadata validation."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "kind": "stop_dot",
                    "band": "street",
                    "route": "201",
                    "stop_name": "King / University",
                    "line_width": 6.0,
                    "stroke": "#c8102e",
                },
                "geometry": {"type": "Point", "coordinates": [-80.52, 43.47]},
            },
            {
                "type": "Feature",
                "properties": {
                    "kind": "stop_dot",
                    "band": "street",
                    "route": "203",
                    "stop_name": "Weber / Northfield",
                    "line_width": 1.5,
                    "stroke": "#b3b7bc",
                    "stroke_dark": "#454c57",
                },
                "geometry": {"type": "Point", "coordinates": [-80.53, 43.48]},
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["total_features"] == 2
    assert report["counts"] == {}
    assert report["severe_count"] == 0
    assert report["anomalies"] == []


def test_audit_ignores_stop_dot_linestring_mini_pills():
    """LineString Stop Dot mini-pills are excluded from route-stroke anomaly checks."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "kind": "stop_dot",
                    "band": "street",
                    "route": "203",
                    "routes_pipe": "|203|206|",
                    "routes_json": '["203","206"]',
                    "stop_name": "Gateway Park / Sportsworld",
                    "line_width": 3.5,
                    "stroke": "#00857c",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.38800, 43.40600], [-80.38805, 43.40605]],
                },
            },
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["total_features"] == 1
    assert report["counts"] == {}
    assert report["severe_count"] == 0
    assert report["anomalies"] == []


def test_audit_ignores_flush_straight_connector_in_zero_chord_loop():
    """A sub-2m straight 2-point connector (chord == path) is not a zero-chord loop."""
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"angles": "x", "route": "7"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-80.500000, 43.450000], [-80.499990, 43.450000]],
                },
            }
        ],
    }
    report = audit_geojson_data(geojson)
    assert report["counts"]["zero_chord_loop"] == 0
