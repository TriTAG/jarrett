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
