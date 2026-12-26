"""PROTOTYPE, throwaway. Run the real pipeline up to layout, classify, and save the inputs.

usage: capture.py <config.toml> <band> <frequent threshold, minutes> <out.pickle>
"""
import pickle
import sys

import classify
from jarret import jarrett as J

cfg_path, band, T, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
real_TG = J.TransitGraph
last = {}


class TG(real_TG):
    def __init__(self, graph, paths, schedule, **kw):
        last.update(G=graph, paths=paths)
        super().__init__(graph, paths, schedule, **kw)


class Stop(Exception):
    pass


class Fake:
    surviving_station_names = None

    def __init__(self, tg, **kw):
        if kw["band_name"] != band:
            return
        kw.pop("order_priors")
        utm = J.utm_projector_for_schedule(tg.schedule)
        levels, summary = classify.classify(
            tg.schedule, last["G"], last["paths"], utm, T, tg.allowed_routes)
        tg.__class__ = real_TG  # so build.py can unpickle it
        with open(out, "wb") as fp:
            pickle.dump(dict(tg=tg, kw=kw, levels=levels, summary=summary), fp)
        by = {}
        for r, (_, whole, km) in sorted(summary.items()):
            by.setdefault(whole, []).append(r.split("-")[-1])
            if len(km) > 1:
                print("  varies", r, km)
        for k, v in by.items():
            print(k, len(v), v)
        raise Stop

    def record_fine_orders(self, *_):
        pass


J.TransitGraph, J.SimpleMap = TG, Fake
try:
    J.main(["--config", cfg_path, "--band", band, "--output", "/tmp/w/unused.geojson"])
except Stop:
    pass
