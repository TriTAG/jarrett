import numpy as np
from shapely.geometry import LineString

from jarret.util import tangent_at_dist, tangents_at_dists


def test_tangents_at_dists_matches_tangent_at_dist():
    for geom in (
        LineString([(0, 0), (30, 0), (30, 40)]),
        LineString([(0, 0), (0.5, 0.5)]),
        LineString([(5, 5), (5, 5)]),
    ):
        dists = np.linspace(0.0, geom.length, 9)
        expected = [tangent_at_dist(geom, float(d)) for d in dists]
        np.testing.assert_allclose(tangents_at_dists(geom, dists), expected)
