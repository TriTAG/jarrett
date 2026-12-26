"""PROTOTYPE, throwaway. Add Stop Dots for Limited Stop Express routes to a map built by build.py.

usage: dots.py <captured.pickle> <map.json>
A dot is each express stop snapped onto its route's drawn line. Stops within 100 m of each other on one
route (the two directions) share a dot, and a stop inside a Station Marker gets none (issue #74).
"""
import json, pickle, sys

from shapely.geometry import LineString, Point, shape
from shapely.ops import transform, unary_union

from jarret import jarrett as J

EXPRESS = ["201", "202", "203", "204", "205", "206"]
d = pickle.load(open(sys.argv[1], "rb"))
s = d["tg"].schedule
utm = J.utm_projector_for_schedule(s)
fc = json.load(open(sys.argv[2]))
fwd = lambda x, y, z=None: utm(x, y)
stations = unary_union([transform(fwd, shape(f["geometry"])) for f in fc["features"]
                        if f["properties"]["k"] == "station"]).buffer(8)
names = {str(r.route_id): str(r.route_short_name) for r in s.routes.itertuples()}
trip_route = {str(t.trip_id): names[str(t.route_id)] for t in s.trips.itertuples()}
stops = {str(r.stop_id): (str(r.stop_name), Point(utm(r.stop_lon, r.stop_lat))) for r in s.stops.itertuples()}
served = {}
for t in s.stop_times[["trip_id", "stop_id"]].itertuples():
    n = trip_route.get(str(t.trip_id))
    if n in EXPRESS:
        served.setdefault(n, set()).add(str(t.stop_id))
dots, skipped, far = [], 0, []
for n in EXPRESS:
    lines = [(transform(fwd, shape(f["geometry"])), f["properties"]) for f in fc["features"]
             if f["properties"]["k"] == "line" and f["properties"]["n"] == n]
    kept = []
    for sid in sorted(served.get(n, ())):
        name, p = stops[sid]
        dist, line, props = min(((l.distance(p), l, pr) for l, pr in lines), key=lambda x: x[0])
        if dist > 90:
            far.append((n, name, round(dist)))
            continue
        q = line.interpolate(line.project(p))
        if stations.contains(q) or stations.contains(p):
            skipped += 1
        elif all(q.distance(o) > 100 for o in kept):
            kept.append(q)
            lon, lat = utm(q.x, q.y, inverse=True)
            dots.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                         "properties": {"k": "dot", "n": n, "name": name, "lv": props["lv"], "c": props["c"],
                                        "w": props["w"]}})
fc["features"] = [f for f in fc["features"] if f["properties"]["k"] != "dot"] + dots

# Places worth looking at, found from the dots themselves.
pts = [(Point(utm(*f["geometry"]["coordinates"])), f["properties"]) for f in dots]


def lonlat(p):
    return [round(v, 6) for v in utm(p.x, p.y, inverse=True)]


def bend(p, n):
    best = 0
    for f in fc["features"]:
        pr = f["properties"]
        if pr["k"] == "line" and pr["n"] == n:
            l = transform(fwd, shape(f["geometry"]))
            if l.distance(p) < 2:
                m = l.project(p)
                a, b, c, e = (l.interpolate(max(0, min(l.length, m + o))) for o in (-90, -40, 40, 90))
                import math
                h1 = math.atan2(b.y - a.y, b.x - a.x)
                h2 = math.atan2(e.y - c.y, e.x - c.x)
                best = max(best, abs(math.atan2(math.sin(h2 - h1), math.cos(h2 - h1))))
    return best


crowd = max(pts, key=lambda a: (len({b[1]["n"] for b in pts if a[0].distance(b[0]) < 250}),
                                sum(a[0].distance(b[0]) < 250 for b in pts)))
beside = min(pts, key=lambda a: stations.distance(a[0]))
turn = max(pts, key=lambda a: bend(a[0], a[1]["n"]))
fc["places"] = {"Side by side": lonlat(crowd[0]), "By a station": lonlat(beside[0]), "On a turn": lonlat(turn[0])}
json.dump(fc, open(sys.argv[2], "w"), separators=(",", ":"))
print("dots", len(dots), "in stations", skipped, "far", len(far), far[:8], fc["places"])
