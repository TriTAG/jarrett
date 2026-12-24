#!/bin/sh
# PROTOTYPE, throwaway. Rebuild every layout into $1 (run from the repo root, 4 at a time).
set -e
P=prototypes/service-level-strokes; W=${1:-/tmp/w}; export PYTHONPATH=$PWD:$PWD/$P W P
mkdir -p $W/site
[ -f $W/grt.pickle ] || .venv/bin/python $P/capture.py jarrett.toml urban 15 $W/grt.pickle > $W/capture-grt.log 2>&1 &
[ -f $W/mx.pickle ] || .venv/bin/python $P/capture.py examples/metrolinx.toml corridor 30 $W/mx.pickle > $W/capture-mx.log 2>&1 &
wait
for v in "a 6,3.5,2.5,1.5" "b 5,4,3,2" "c 6,3.5,3.5,1.5"; do for b in "plain 1" "boost 1.5"; do for m in mx grt; do
  set -- $v $b; echo "$m $1 $2 $3 $4"
done; done; done | xargs -P4 -L1 sh -c '.venv/bin/python $P/build.py $W/$0.pickle $W/site/$0-$1-$3.json $4 $2 2>&1 | tail -n 1'
for m in mx grt; do .venv/bin/python $P/build.py $W/$m.pickle $W/site/$m-today-plain.json today 3,3,3,3 2>&1 | tail -n 1 & done; wait
.venv/bin/python $P/roads.py Roads.geojson.json $W/site/roads.json
cp $P/index.html $W/site/
# The page loads MapLibre from its own folder, because viewers may block outside scripts.
for f in js css; do curl -fsSL -o $W/site/maplibre-gl.$f https://cdn.jsdelivr.net/npm/maplibre-gl@5.24.2/dist/maplibre-gl.$f || echo "copy maplibre-gl.$f from npm into $W/site"; done
