#!/usr/bin/env node
"use strict";

const assert = require("assert");
const path = require("path");

const OVERLAY_MODULE = path.join(__dirname, "static", "jarrett-overlay.js");
const JarrettOverlay = require(OVERLAY_MODULE);

function sampleVectorBasemap() {
  return {
    version: 8,
    glyphs: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
    sources: {
      openmaptiles: { type: "vector", url: "https://tiles.openfreemap.org/planet" },
    },
    layers: [
      { id: "background", type: "background" },
      { id: "railway", type: "line", "source-layer": "transportation" },
      { id: "railway_transit", type: "line", "source-layer": "transportation" },
      { id: "road_major_rail", type: "line", "source-layer": "transportation" },
      { id: "waterway_line_label", type: "symbol", "source-layer": "waterway" },
      { id: "water_name_point_label", type: "symbol", "source-layer": "water_name" },
      { id: "highway-name-major", type: "symbol", "source-layer": "transportation_name" },
      { id: "highway-shield-non-us", type: "symbol", "source-layer": "transportation_name" },
      { id: "highway-shield-us-interstate", type: "symbol", "source-layer": "transportation_name" },
      { id: "road_shield_us", type: "symbol", "source-layer": "transportation_name" },
      { id: "poi_transit", type: "symbol", "source-layer": "poi", layout: { visibility: "visible" } },
      { id: "bus_stop_circle", type: "circle", "source-layer": "transit" },
      { id: "place_city", type: "symbol", "source-layer": "place" },
    ],
  };
}

function sampleOverlaySpec() {
  return {
    version: 1,
    pmtiles: "network.pmtiles",
    bounds: [-80.6, 43.4, -80.4, 43.5],
    default_basemap: "https://tiles.openfreemap.org/styles/positron",
    glyphs_fallback: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
    interleave: {
      before_layer: null,
      hide_basemap_transit: true,
    },
    bands: [
      { name: "local", min_zoom: 13, max_zoom: 17, reference_zoom: 14, tile_min_zoom: 13, tile_max_zoom: 15, overzoom: true },
    ],
    routes: [{ route_id: "7", route_short_name: "7", color: "#2563eb" }],
    layers: {
      under_labels: [
        {
          id: "jarrett-routes-local",
          type: "line",
          source: "jarrett",
          "source-layer": "routes",
          paint: { "line-color": ["get", "stroke"], "line-width": ["get", "stroke-width"] },
          metadata: { "jarrett:kind": "routes", "jarrett:band": "local" },
        },
        {
          id: "jarrett-stations-fill-local",
          type: "fill",
          source: "jarrett",
          "source-layer": "stations",
          paint: { "fill-color": "#ffffff" },
          metadata: { "jarrett:kind": "stations-fill", "jarrett:band": "local" },
        },
        {
          id: "jarrett-stations-outline-local",
          type: "line",
          source: "jarrett",
          "source-layer": "stations",
          paint: { "line-color": "#1e293b" },
          metadata: { "jarrett:kind": "stations-outline", "jarrett:band": "local" },
        },
      ],
      over_labels: [
        {
          id: "jarrett-shields-local",
          type: "symbol",
          source: "jarrett",
          "source-layer": "shields",
          paint: { "text-color": "#ffffff" },
          metadata: { "jarrett:kind": "shields", "jarrett:band": "local" },
        },
        {
          id: "jarrett-labels-local",
          type: "symbol",
          source: "jarrett",
          "source-layer": "labels",
          paint: { "text-color": "#0f172a", "text-halo-color": "#ffffff" },
          metadata: { "jarrett:kind": "labels", "jarrett:band": "local" },
        },
      ],
    },
    theme_overrides: {
      light: {
        "stations-fill": { "fill-color": "#ffffff" },
        "stations-outline": { "line-color": "#1e293b" },
        labels: { "text-color": "#0f172a", "text-halo-color": "#ffffff" },
      },
      dark: {
        "stations-fill": { "fill-color": "#0f172a" },
        "stations-outline": { "line-color": "#e2e8f0" },
        labels: { "text-color": "#f1f5f9", "text-halo-color": "#0f172a" },
      },
    },
  };
}

function testInterleavingAndAnchorOrder() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();
  const composed = JarrettOverlay.composeStyle(basemap, overlay, {
    pmtilesUrl: "http://127.0.0.1:8000/api/pmtiles?v=1",
  });

  const ids = composed.layers.map((l) => l.id);
  assert.deepStrictEqual(ids, [
    "background",
    "railway",
    "railway_transit",
    "road_major_rail",
    "highway-name-major",
    "highway-shield-non-us",
    "highway-shield-us-interstate",
    "road_shield_us",
    "jarrett-routes-local",
    "jarrett-stations-fill-local",
    "jarrett-stations-outline-local",
    "waterway_line_label",
    "water_name_point_label",
    "poi_transit",
    "bus_stop_circle",
    "place_city",
    "jarrett-shields-local",
    "jarrett-labels-local",
  ]);
  assert.deepStrictEqual(composed.sources.jarrett, {
    type: "vector",
    url: "pmtiles://http://127.0.0.1:8000/api/pmtiles?v=1",
  });

  // Original inputs must not be mutated
  assert.strictEqual(basemap.layers.length, 13);
  assert.strictEqual(basemap.sources.jarrett, undefined);
  assert.strictEqual(basemap.layers.find((l) => l.id === "poi_transit").layout.visibility, "visible");
}

function testExplicitBeforeLayerOverride() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();
  const composed = JarrettOverlay.composeStyle(basemap, overlay, {
    beforeLayer: "place_city",
  });
  const ids = composed.layers.map((l) => l.id);
  assert.ok(ids.indexOf("jarrett-routes-local") < ids.indexOf("place_city"));
  assert.ok(ids.indexOf("jarrett-routes-local") > ids.indexOf("waterway_line_label"));
  assert.strictEqual(composed.sources.jarrett.url, "pmtiles://network.pmtiles");

  // Spec-level before_layer fallback when option omitted
  overlay.interleave.before_layer = "water_name_point_label";
  const fromSpec = JarrettOverlay.composeStyle(basemap, overlay, {
    pmtilesUrl: "pmtiles://https://example.org/map.pmtiles",
  });
  const specIds = fromSpec.layers.map((l) => l.id);
  assert.ok(specIds.indexOf("jarrett-stations-outline-local") < specIds.indexOf("water_name_point_label"));
  assert.ok(specIds.indexOf("jarrett-routes-local") > specIds.indexOf("waterway_line_label"));
  // Must not double-prefix pmtiles://
  assert.strictEqual(fromSpec.sources.jarrett.url, "pmtiles://https://example.org/map.pmtiles");
}

function testHideBasemapTransitPreservesRailLines() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();

  const hidden = JarrettOverlay.composeStyle(basemap, overlay, { hideBasemapTransit: true });
  const byId = Object.fromEntries(hidden.layers.map((l) => [l.id, l]));
  assert.strictEqual(byId.poi_transit.layout.visibility, "none");
  assert.strictEqual(byId.bus_stop_circle.layout.visibility, "none");
  assert.notStrictEqual(byId.railway.layout?.visibility, "none");
  assert.notStrictEqual(byId.railway_transit.layout?.visibility, "none");
  assert.notStrictEqual(byId.road_major_rail.layout?.visibility, "none");
  assert.notStrictEqual(byId.water_name_point_label.layout?.visibility, "none");
  assert.notStrictEqual(byId.place_city.layout?.visibility, "none");

  const visible = JarrettOverlay.composeStyle(basemap, overlay, { hideBasemapTransit: false });
  const visibleById = Object.fromEntries(visible.layers.map((l) => [l.id, l]));
  assert.strictEqual(visibleById.poi_transit.layout.visibility, "visible");
  assert.notStrictEqual(visibleById.bus_stop_circle.layout?.visibility, "none");
}

function testThemeOverrides() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();

  const dark = JarrettOverlay.composeStyle(basemap, overlay, { theme: "dark" });
  const darkById = Object.fromEntries(dark.layers.map((l) => [l.id, l]));
  assert.strictEqual(darkById["jarrett-stations-fill-local"].paint["fill-color"], "#0f172a");
  assert.strictEqual(darkById["jarrett-stations-outline-local"].paint["line-color"], "#e2e8f0");
  assert.strictEqual(darkById["jarrett-labels-local"].paint["text-color"], "#f1f5f9");
  assert.strictEqual(darkById["jarrett-labels-local"].paint["text-halo-color"], "#0f172a");

  // Input overlay spec must not be mutated
  assert.strictEqual(overlay.layers.under_labels[1].paint["fill-color"], "#ffffff");
  assert.strictEqual(overlay.layers.over_labels[1].paint["text-color"], "#0f172a");
}

function testBlankAndRasterBasemapsUseFlatStackAndFallbackGlyphs() {
  const overlay = sampleOverlaySpec();

  const blank = JarrettOverlay.composeStyle(null, overlay, { pmtilesUrl: "a.pmtiles" });
  assert.strictEqual(blank.version, 8);
  assert.strictEqual(blank.glyphs, overlay.glyphs_fallback);
  assert.deepStrictEqual(
    blank.layers.map((l) => l.id),
    [
      "jarrett-routes-local",
      "jarrett-stations-fill-local",
      "jarrett-stations-outline-local",
      "jarrett-shields-local",
      "jarrett-labels-local",
    ]
  );

  const raster = {
    version: 8,
    sources: { osm: { type: "raster", tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], tileSize: 256 } },
    layers: [{ id: "osm-layer", type: "raster", source: "osm" }],
  };
  const composedRaster = JarrettOverlay.composeStyle(raster, overlay);
  assert.strictEqual(composedRaster.glyphs, overlay.glyphs_fallback);
  assert.strictEqual(composedRaster.layers[0].id, "osm-layer");
  assert.strictEqual(composedRaster.layers[1].id, "jarrett-routes-local");
  assert.strictEqual(composedRaster.layers[composedRaster.layers.length - 1].id, "jarrett-labels-local");
}

function testGeojsonSourceUsesZeroTolerance() {
  const overlay = sampleOverlaySpec();
  const fc = { type: "FeatureCollection", features: [] };
  const composed = JarrettOverlay.composeStyle(null, overlay, { geojsonData: fc });
  assert.deepStrictEqual(composed.sources.jarrett, {
    type: "geojson",
    data: fc,
    tolerance: 0,
  });
}

function testRegisterPmtilesProtocolIdempotent() {
  const registered = [];
  const fakeMapLibre = {
    addProtocol(scheme, handler) {
      registered.push({ scheme, handler });
    },
  };
  let tileCalls = 0;
  class FakeProtocol {
    constructor(opts) {
      this.opts = opts;
      this.tiles = new Map();
    }
    tile(params, abortController) {
      tileCalls += 1;
      return { params, abortController, opts: this.opts };
    }
  }
  const fakePmtiles = { Protocol: FakeProtocol };

  const proto1 = JarrettOverlay.registerPmtilesProtocol(fakeMapLibre, fakePmtiles);
  const proto2 = JarrettOverlay.registerPmtilesProtocol(fakeMapLibre, fakePmtiles);
  assert.strictEqual(proto1, proto2);
  assert.strictEqual(registered.length, 1);
  assert.strictEqual(registered[0].scheme, "pmtiles");
  const result = registered[0].handler({ url: "pmtiles://x" }, {});
  assert.strictEqual(tileCalls, 1);
  assert.deepStrictEqual(result.opts, { metadata: true });
}

function testRegisterShieldSpriteCanvasSdf() {
  const added = [];
  const fakeMap = {
    images: new Set(),
    hasImage(id) {
      return this.images.has(id);
    },
    addImage(id, imageData, options) {
      this.images.add(id);
      added.push({ id, imageData, options });
    },
  };
  const fakeCanvasFactory = (w, h) => {
    let lastImageData = null;
    return {
      width: w,
      height: h,
      getContext() {
        return {
          createImageData: (cw, ch) => ({ width: cw, height: ch, data: new Uint8ClampedArray(cw * ch * 4) }),
          putImageData: (img) => {
            lastImageData = img;
          },
          getImageData: () => lastImageData,
        };
      },
    };
  };

  JarrettOverlay.registerShieldSprite(fakeMap, { createCanvas: fakeCanvasFactory });
  JarrettOverlay.registerShieldSprite(fakeMap, { createCanvas: fakeCanvasFactory });

  assert.strictEqual(added.length, 1);
  const { id, imageData, options } = added[0];
  assert.strictEqual(id, JarrettOverlay.SHIELD_SPRITE_ID);
  assert.strictEqual(imageData.width, 64);
  assert.strictEqual(imageData.height, 32);
  assert.strictEqual(options.sdf, true);
  assert.deepStrictEqual(options.stretchX, [[16, 48]]);
  assert.deepStrictEqual(options.stretchY, [[14, 18]]);
  assert.deepStrictEqual(options.content, [12, 7, 52, 25]);

  const alphaAt = (x, y) => imageData.data[(y * 64 + x) * 4 + 3];
  // Center is well inside the pill -> alpha near 255; corner is outside -> alpha 0; top edge ~191
  assert.strictEqual(alphaAt(32, 16), 255);
  assert.strictEqual(alphaAt(0, 0), 0);
  const edgeAlpha = alphaAt(32, 6);
  assert.ok(edgeAlpha >= 165 && edgeAlpha <= 215, `expected edge alpha near 191, got ${edgeAlpha}`);
}

const tests = [
  testInterleavingAndAnchorOrder,
  testExplicitBeforeLayerOverride,
  testHideBasemapTransitPreservesRailLines,
  testHideBasemapRoadShields,
  testStreetNamesBelowOverlayAndOptOut,
  testThemeOverrides,
  testBlankAndRasterBasemapsUseFlatStackAndFallbackGlyphs,
  testGeojsonSourceUsesZeroTolerance,
  testRegisterPmtilesProtocolIdempotent,
  testRegisterShieldSpriteCanvasSdf,
  testStaleBeforeLayerWarnsAndFallsBack,
  testHideBasemapTransitFalseAndPmtilesPrefixAndNoMutation,
  testSpecInterleaveSnakeCaseFields,
];

function testStaleBeforeLayerWarnsAndFallsBack() {
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (msg) => warnings.push(String(msg));
  try {
    const basemap = sampleVectorBasemap();
    const spec = sampleOverlaySpec();
    const composed = JarrettOverlay.composeStyle(basemap, spec, {
      beforeLayer: "missing-layer-id",
    });
    assert.strictEqual(warnings.length, 1);
    assert.ok(warnings[0].includes("missing-layer-id"));
    const ids = composed.layers.map((l) => l.id);
    assert.ok(ids.indexOf("jarrett-routes-local") < ids.indexOf("waterway_line_label"));
  } finally {
    console.warn = origWarn;
  }
}

function testHideBasemapTransitFalseAndPmtilesPrefixAndNoMutation() {
  const basemap = sampleVectorBasemap();
  const spec = sampleOverlaySpec();
  const basemapSnapshot = JSON.stringify(basemap);
  const specSnapshot = JSON.stringify(spec);

  const composed = JarrettOverlay.composeStyle(basemap, spec, {
    hideBasemapTransit: false,
    pmtilesUrl: "https://example.com/map.pmtiles",
  });

  const poiTransit = composed.layers.find((l) => l.id === "poi_transit");
  assert.notStrictEqual(poiTransit.layout && poiTransit.layout.visibility, "none");
  assert.strictEqual(composed.sources.jarrett.url, "pmtiles://https://example.com/map.pmtiles");
  assert.strictEqual(JSON.stringify(basemap), basemapSnapshot);
  assert.strictEqual(JSON.stringify(spec), specSnapshot);
}

function testHideBasemapRoadShields() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();

  const hidden = JarrettOverlay.composeStyle(basemap, overlay);
  const byId = Object.fromEntries(hidden.layers.map((l) => [l.id, l]));
  assert.strictEqual(byId["highway-shield-non-us"].layout.visibility, "none");
  assert.strictEqual(byId["highway-shield-us-interstate"].layout.visibility, "none");
  assert.strictEqual(byId.road_shield_us.layout.visibility, "none");
  assert.notStrictEqual(byId["highway-name-major"].layout?.visibility, "none");
  // Jarrett's own route shield layers must remain visible.
  assert.notStrictEqual(byId["jarrett-shields-local"]?.layout?.visibility, "none");

  const visible = JarrettOverlay.composeStyle(basemap, overlay, {
    hideBasemapRoadShields: false,
  });
  const visibleById = Object.fromEntries(visible.layers.map((l) => [l.id, l]));
  assert.notStrictEqual(visibleById["highway-shield-non-us"].layout?.visibility, "none");
  assert.notStrictEqual(visibleById.road_shield_us.layout?.visibility, "none");
}

function testStreetNamesBelowOverlayAndOptOut() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();

  const composed = JarrettOverlay.composeStyle(basemap, overlay);
  const ids = composed.layers.map((l) => l.id);
  assert.ok(ids.indexOf("highway-name-major") < ids.indexOf("jarrett-routes-local"));
  assert.ok(ids.indexOf("highway-name-major") < ids.indexOf("jarrett-stations-fill-local"));
  assert.ok(ids.indexOf("place_city") > ids.indexOf("jarrett-stations-outline-local"));
  assert.ok(ids.indexOf("highway-name-major") < ids.indexOf("waterway_line_label"));

  const optOut = JarrettOverlay.composeStyle(basemap, overlay, {
    streetNamesBelowOverlay: false,
  });
  const optOutIds = optOut.layers.map((l) => l.id);
  assert.ok(optOutIds.indexOf("highway-name-major") > optOutIds.indexOf("jarrett-stations-outline-local"));
}

function testSpecInterleaveSnakeCaseFields() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();
  overlay.interleave = Object.assign({}, overlay.interleave, {
    hide_basemap_road_shields: false,
    street_names_below_overlay: false,
  });

  const composed = JarrettOverlay.composeStyle(basemap, overlay);
  const byId = Object.fromEntries(composed.layers.map((l) => [l.id, l]));
  assert.notStrictEqual(byId["highway-shield-non-us"].layout?.visibility, "none");
  assert.notStrictEqual(byId.road_shield_us.layout?.visibility, "none");
  const ids = composed.layers.map((l) => l.id);
  assert.ok(ids.indexOf("highway-name-major") > ids.indexOf("jarrett-stations-outline-local"));
}

for (const fn of tests) {
  fn();
  console.log(`PASS ${fn.name}`);
}
console.log(`All ${tests.length} overlay composer tests passed.`);
