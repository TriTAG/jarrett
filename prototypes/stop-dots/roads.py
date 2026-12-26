"""PROTOTYPE, throwaway. Faint street background for the GRT map: roads.py <roads.geojson> <out.json>"""
import collections, json, sys
from shapely.geometry import shape
d = json.load(open(sys.argv[1]))
print(collections.Counter(f["properties"]["CartoClass"] for f in d["features"]))
out = {"Highway": [], "Major": [], "Minor": []}
for f in d["features"]:
    c = str(f["properties"]["CartoClass"])
    k = "Highway" if any(w in c for w in ("Highway", "Freeway", "Expressway")) else "Major" if "Arterial" in c or "Collector" in c or "Major" in c else "Minor"
    g = shape(f["geometry"])
    if g.is_empty:
        continue
    g = g.simplify(0.00005)
    for l in getattr(g, "geoms", [g]):
        out[k].append([[round(x, 5), round(y, 5)] for x, y, *_ in l.coords])
json.dump({"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"k": k}, "geometry": {"type": "MultiLineString", "coordinates": v}} for k, v in out.items()]},
    open(sys.argv[2], "w"), separators=(",", ":"))
