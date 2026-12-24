# PROTOTYPE: Service Level on Route Strokes

Throwaway code for [Representing service frequency level in individual route strokes](https://github.com/TriTAG/jarrett/issues/10).
Not for merging. It lays out the real GRT and Metrolinx maps with three sets of stroke widths and
shows them in one page with a style switcher.

    sh prototypes/service-level-strokes/run.sh /tmp/strokes
    python -m http.server -d /tmp/strokes/site

`classify.py` only approximates the rules decided in issues 6 and 12.
