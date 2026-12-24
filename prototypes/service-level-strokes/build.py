"""PROTOTYPE, throwaway. Lay out one captured map with one ladder of stroke widths.

usage: build.py <captured.pickle> <out.json> <boost> <frequent,all_day,peak_only,infrequent widths in px>
<boost> multiplies the widths of rail (GO, UP) or ION, like a width_multiplier Route Style Rule.
Writes GeoJSON lines carrying Service Level, joined into long lines so dashes run evenly.
"""
import collections
import json
import pickle
import sys

import jarret.corridors as C
import jarret.scene as S
from jarret.transitmap import SimpleMap
from jarret.util import fullEdge
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge

LEVELS = ["frequent", "all_day", "peak_only", "infrequent"]
EXPRESS = {"201", "202", "203", "204", "205", "206", "302"}

src, out, boost, widths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
TODAY = boost == "today"  # the width_multiplier = 2.0 rules in the configs as they are now
boost = 2.0 if TODAY else float(boost)
W = dict(zip(LEVELS, map(float, widths.split(","))))
d = pickle.load(open(src, "rb"))
tg, levels, summary = d["tg"], d["levels"], d["summary"]
real = C.resolve_route_styles
meta = {}


def is_boosted(r):
    m = meta[r]
    if TODAY and (r == "7" or (r.isdigit() and 200 <= int(r) < 300)):
        return True
    return m["route_type"] in (0, 2) or r == "302"


def styles(route_metadata, style, *, route_groups=None):
    meta.update(route_metadata)
    _, colors = real(route_metadata, style, route_groups=route_groups)
    best = {r: summary[r][0] if r in summary else "infrequent" for r in route_metadata}
    return {r: W[best[r]] * (boost if is_boosted(r) else 1) for r in route_metadata}, colors


C.resolve_route_styles = styles


class TaggedStroke(S.RouteStroke):
    """Remembers which Road Topology edge a stroke was drawn for."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        loc = sys._getframe(1).f_locals
        self.edge = fullEdge(loc["A"])[0][1] if "current_edge" in loc and "A" in loc else None


S.RouteStroke = TaggedStroke
M = SimpleMap(tg, **d["kw"])
scene = M.build_scene()

items = collections.defaultdict(list)
ends = collections.defaultdict(list)
miss = 0
for s in scene.strokes:
    lv = levels.get((s.route, getattr(s, "edge", None)))
    miss += lv is None
    lv = lv or summary[s.route][1]
    if s.geometry.length > 0:
        items[(s.route, lv)].append(s.geometry)
        ends[s.route] += [(Point(s.geometry.coords[0]), lv), (Point(s.geometry.coords[-1]), lv)]
for j in scene.junctions:
    near = []
    for c in (j.geometry.coords[0], j.geometry.coords[-1]):
        if ends[j.route]:
            near.append(min(ends[j.route], key=lambda e: e[0].distance(Point(c)))[1])
    if near and j.geometry.length > 0:
        items[(j.route, max(near, key=LEVELS.index))].append(j.geometry)


def snap(g):
    q = [(round(x, 1), round(y, 1)) for x, y in g.coords]
    q = [p for i, p in enumerate(q) if i == 0 or p != q[i - 1]]
    return LineString(q) if len(q) > 1 else None


def lonlat(cs):
    return [[round(v, 6) for v in M.utm(x, y, inverse=True)] for x, y in cs]


feats = []
raw = 0
for (r, lv), gs in items.items():
    if summary[r][1] == "infrequent":
        continue  # early/late-only routes stay hidden (issue #6)
    raw += len(gs)
    g = linemerge(MultiLineString([x for x in map(snap, gs) if x]))
    for ln in getattr(g, "geoms", [g]):
        k = is_boosted(r)
        feats.append({"type": "Feature", "properties": {
            "k": "line", "r": r, "n": str(meta[r]["route_short_name"]), "lv": lv, "whole": summary[r][1],
            "w": round(W[lv] * (boost if k else 1), 2), "c": M.config.route_hex_color(r),
            "x": int(r in EXPRESS), "m": int(k), "t": str(meta[r]["route_type"]), "len": round(ln.length)},
            "geometry": {"type": "LineString", "coordinates": lonlat(ln.simplify(0.5).coords)}})
for s in scene.stations:
    feats.append({"type": "Feature", "properties": {"k": "station", "name": s.name},
                  "geometry": {"type": "Polygon", "coordinates": [lonlat(s.polygon.exterior.coords)]}})
json.dump({"type": "FeatureCollection", "ref": M.reference_zoom, "features": feats},
          open(out, "w"), separators=(",", ":"))
print(out, "strokes", len(scene.strokes), "unmatched", miss, "pieces", raw, "-> lines",
      sum(f["properties"]["k"] == "line" for f in feats))
