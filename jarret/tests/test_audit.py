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
