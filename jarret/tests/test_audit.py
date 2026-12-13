"""Unit tests for GeoJSON anomaly auditing in jarret.audit."""

from __future__ import annotations

import json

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
