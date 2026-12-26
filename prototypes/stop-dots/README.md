# PROTOTYPE: Stop Dots

Throwaway code for [Prototype how Stop Dots look](https://github.com/TriTAG/jarrett/issues/97). Not for merging.
It lays out the real GRT map, puts dots at the stops of routes 201 to 206, and shows three dot designs.

    export PYTHONPATH=$PWD:$PWD/prototypes/stop-dots; P=prototypes/stop-dots; W=/tmp/stopdots; mkdir -p $W/site
    python $P/capture.py jarrett.toml urban 15 $W/grt.pickle
    python $P/build.py $W/grt.pickle $W/site/grt.json 1.5 6,3.5,2.5,1.5
    python $P/dots.py $W/grt.pickle $W/site/grt.json
    python $P/roads.py Roads.geojson.json $W/site/roads.json
    cp $P/index.html $W/site/   # plus maplibre-gl.js and .css from maplibre-gl 5.24.2
    python -m http.server -d $W/site

`classify.py` only approximates the rules decided in issues 6 and 12. The express route list is hard-coded.
