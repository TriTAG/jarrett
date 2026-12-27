#!/usr/bin/env node
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const OVERLAY_MODULE = path.join(__dirname, "static", "jarrett-overlay.js");
const APP_SCRIPT = path.join(__dirname, "static", "app.js");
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
  testAppLineWidthAndScaleExpressions,
  testDashedLayersAndDarkThemeRouteColorOverrides,
  testAppColorExpressionAndFilterPreservation,
  testStopDotsOverlayAndAppSupport,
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

function extractFunctionSource(source, name) {
  const marker = `function ${name}(`;
  const start = source.indexOf(marker);
  assert.ok(start !== -1, `Could not find ${marker} in app.js`);
  const bodyStart = source.indexOf("{", start);
  assert.ok(bodyStart !== -1, `Could not find body start for ${name}`);
  let depth = 0;
  for (let i = bodyStart; i < source.length; i += 1) {
    if (source[i] === "{") depth += 1;
    else if (source[i] === "}") {
      depth -= 1;
      if (depth === 0) {
        return source.slice(start, i + 1);
      }
    }
  }
  throw new Error(`Unterminated function ${name}`);
}

function loadAppLineWidthHelpers() {
  const src = fs.readFileSync(APP_SCRIPT, "utf8");
  const constMatch = src.match(/const ZOOM_SCALE_BASE = [^;]+;/);
  assert.ok(constMatch, "Could not find ZOOM_SCALE_BASE in app.js");
  const capMatch = src.match(/const WIDTH_GROWTH_MAX_ZOOM = [^;]+;/);
  assert.ok(capMatch, "Could not find WIDTH_GROWTH_MAX_ZOOM in app.js");
  const snippet = [
    constMatch[0],
    capMatch[0],
    extractFunctionSource(src, "scaledStrokeWidth"),
    extractFunctionSource(src, "buildLineWidthExpression"),
    extractFunctionSource(src, "scaleWidthExpression"),
    "({ buildLineWidthExpression, scaleWidthExpression, ZOOM_SCALE_BASE })",
  ].join("\n");
  const helpers = vm.runInNewContext(snippet);
  const toPlain = (v) => JSON.parse(JSON.stringify(v));
  return {
    ZOOM_SCALE_BASE: helpers.ZOOM_SCALE_BASE,
    buildLineWidthExpression: (...args) => toPlain(helpers.buildLineWidthExpression(...args)),
    scaleWidthExpression: (...args) => toPlain(helpers.scaleWidthExpression(...args)),
  };
}

function evalWidthExpr(expr, zoom, strokeWidth) {
  if (Array.isArray(expr) && expr[0] === "coalesce") {
    return strokeWidth === undefined || strokeWidth === null ? expr[2] : strokeWidth;
  }
  if (Array.isArray(expr) && expr[0] === "*") {
    return evalWidthExpr(expr[1], zoom, strokeWidth) * expr[2];
  }
  if (Array.isArray(expr) && expr[0] === "max") {
    return Math.max(expr[1], evalWidthExpr(expr[2], zoom, strokeWidth));
  }
  assert.strictEqual(expr[0], "interpolate");
  assert.deepStrictEqual(expr[1], ["exponential", 2]);
  assert.deepStrictEqual(expr[2], ["zoom"]);
  const [, , , z0, out0, z1, out1] = expr;
  assert.ok(z0 < z1, `Zoom stops must be strictly ascending, got ${z0} >= ${z1}`);
  const v0 = evalWidthExpr(out0, z0, strokeWidth);
  const v1 = evalWidthExpr(out1, z1, strokeWidth);
  if (zoom <= z0) return v0;
  if (zoom >= z1) return v1;
  const t = (Math.pow(2, zoom - z0) - 1) / (Math.pow(2, z1 - z0) - 1);
  return v0 + t * (v1 - v0);
}

function assertClose(actual, expected, eps = 1e-9) {
  assert.ok(Math.abs(actual - expected) <= eps, `Expected ${actual} to be close to ${expected}`);
}

function testAppLineWidthAndScaleExpressions() {
  const { buildLineWidthExpression, scaleWidthExpression, ZOOM_SCALE_BASE } = loadAppLineWidthHelpers();
  assert.strictEqual(ZOOM_SCALE_BASE, 2);
  const baseWidth = ["coalesce", ["get", "stroke-width"], 3];

  // Top band doubles up to zoom 17 and holds above it.
  const topExpr = buildLineWidthExpression(15, 15, 18, true);
  assert.deepStrictEqual(topExpr, [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    15,
    baseWidth,
    17,
    ["*", baseWidth, 4],
  ]);
  assertClose(evalWidthExpr(topExpr, 15, 3), 3);
  assertClose(evalWidthExpr(topExpr, 16, 3), 6);
  assertClose(evalWidthExpr(topExpr, 17, 3), 12);
  assertClose(evalWidthExpr(topExpr, 18, 3), 12);

  // A top band ending below zoom 17 stops at its maxZoom; a later referenceZoom still counts.
  const lowTop = buildLineWidthExpression(7, 8, 9, true);
  assertClose(evalWidthExpr(lowTop, 9, 4), 8);
  assertClose(evalWidthExpr(lowTop, 12, 4), 8);
  const highTop = buildLineWidthExpression(15, 18, 19, true);
  assertClose(evalWidthExpr(highTop, 18, 4), 4);

  // A top band starting at or above the stop zoom has one flat width.
  assert.deepStrictEqual(buildLineWidthExpression(17, 17, 19, true), baseWidth);
  assert.deepStrictEqual(buildLineWidthExpression(18, 15, 20, true), ["*", baseWidth, 4]);

  // Non-top band doubles across [minZoom, maxZoom].
  const midExpr = buildLineWidthExpression(9, 10, 11, false);
  assert.deepStrictEqual(midExpr, [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    9,
    ["*", baseWidth, 0.5],
    11,
    ["*", baseWidth, 2],
  ]);
  assertClose(evalWidthExpr(midExpr, 9, 4), 2);
  assertClose(evalWidthExpr(midExpr, 10, 4), 4);
  assertClose(evalWidthExpr(midExpr, 11, 4), 8);

  // Non-top edge cases: referenceZoom == minZoom and referenceZoom == maxZoom.
  const midAtMin = buildLineWidthExpression(9, 9, 11, false);
  assert.deepStrictEqual(midAtMin, [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    9,
    baseWidth,
    11,
    ["*", baseWidth, 4],
  ]);
  assertClose(evalWidthExpr(midAtMin, 9, 3), 3);
  assertClose(evalWidthExpr(midAtMin, 10, 3), 6);
  assertClose(evalWidthExpr(midAtMin, 11, 3), 12);

  const midAtMax = buildLineWidthExpression(9, 11, 11, false);
  assert.deepStrictEqual(midAtMax, [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    9,
    ["*", baseWidth, 0.25],
    11,
    baseWidth,
  ]);
  assertClose(evalWidthExpr(midAtMax, 9, 4), 1);
  assertClose(evalWidthExpr(midAtMax, 10, 4), 2);
  assertClose(evalWidthExpr(midAtMax, 11, 4), 4);

  // Non-top single-zoom bands.
  assert.deepStrictEqual(buildLineWidthExpression(10, 10, 10, false), baseWidth);
  assert.deepStrictEqual(buildLineWidthExpression(9, 10, 9, false), ["*", baseWidth, 0.5]);

  // Missing or non-finite referenceZoom / minZoom falls back to flat baseWidth.
  for (const badZoom of [null, undefined, NaN]) {
    assert.deepStrictEqual(buildLineWidthExpression(13, badZoom, 17, true), baseWidth);
    assert.deepStrictEqual(buildLineWidthExpression(9, badZoom, 11, false), baseWidth);
    assert.deepStrictEqual(buildLineWidthExpression(badZoom, 14, 17, true), baseWidth);
    assert.deepStrictEqual(buildLineWidthExpression(badZoom, 10, 11, false), baseWidth);
  }

  // Non-finite maxZoom is treated as null (top-style growth to zoom 17).
  assert.deepStrictEqual(buildLineWidthExpression(15, 15, NaN, false), topExpr);
  assert.deepStrictEqual(buildLineWidthExpression(15, 15, undefined, false), topExpr);

  // Width slider scaling applies to every stop output (top, non-top, flat, single-zoom).
  const scaledMid = scaleWidthExpression(midExpr, 1.5);
  assertClose(evalWidthExpr(scaledMid, 9, 4), 3);
  assertClose(evalWidthExpr(scaledMid, 10, 4), 6);
  assertClose(evalWidthExpr(scaledMid, 11, 4), 12);

  const scaledTop = scaleWidthExpression(topExpr, 1.5);
  assertClose(evalWidthExpr(scaledTop, 15, 4), 6);
  assertClose(evalWidthExpr(scaledTop, 17, 4), 24);
  assertClose(evalWidthExpr(scaledTop, 18, 4), 24);

  const scaledFlat = scaleWidthExpression(baseWidth, 2);
  assertClose(evalWidthExpr(scaledFlat, 14, 4), 8);

  const scaledTiny = scaleWidthExpression(buildLineWidthExpression(9, 10, 9, false), 0.1);
  assertClose(evalWidthExpr(scaledTiny, 9, 2), 0.5);
}

function testDashedLayersAndDarkThemeRouteColorOverrides() {
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();
  overlay.layers.under_labels = [
    {
      id: "jarrett-routes-local-peak-only",
      type: "line",
      source: "jarrett",
      "source-layer": "routes",
      filter: [
        "all",
        ["==", ["get", "band"], "local"],
        ["==", ["get", "service_level"], "peak-only"],
      ],
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: {
        "line-color": ["get", "stroke"],
        "line-width": ["get", "stroke-width"],
        "line-opacity": ["get", "stroke-opacity"],
        "line-dasharray": [2.6, 1.4],
      },
      metadata: { "jarrett:kind": "routes", "jarrett:band": "local" },
    },
    {
      id: "jarrett-routes-local",
      type: "line",
      source: "jarrett",
      "source-layer": "routes",
      filter: [
        "all",
        ["==", ["get", "band"], "local"],
        ["!", ["in", ["coalesce", ["get", "service_level"], ""], ["literal", ["peak-only"]]]],
      ],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": ["get", "stroke"],
        "line-width": ["get", "stroke-width"],
        "line-opacity": ["get", "stroke-opacity"],
      },
      metadata: { "jarrett:kind": "routes", "jarrett:band": "local" },
    },
  ];
  overlay.theme_overrides.light.routes = { "line-color": ["get", "stroke"] };
  overlay.theme_overrides.dark.routes = {
    "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
  };

  const dark = JarrettOverlay.composeStyle(basemap, overlay, { theme: "dark" });
  const darkIds = dark.layers.map((l) => l.id);
  const darkDashedIdx = darkIds.indexOf("jarrett-routes-local-peak-only");
  const darkSolidIdx = darkIds.indexOf("jarrett-routes-local");
  assert.ok(darkDashedIdx >= 0 && darkSolidIdx >= 0 && darkDashedIdx < darkSolidIdx);
  const darkById = Object.fromEntries(dark.layers.map((l) => [l.id, l]));
  const solidDark = darkById["jarrett-routes-local"];
  const dashedDark = darkById["jarrett-routes-local-peak-only"];
  assert.deepStrictEqual(solidDark.paint["line-color"], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
  ]);
  assert.deepStrictEqual(dashedDark.paint["line-color"], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
  ]);
  assert.strictEqual(dashedDark.layout["line-cap"], "butt");
  assert.deepStrictEqual(dashedDark.paint["line-dasharray"], [2.6, 1.4]);
  assert.strictEqual(dashedDark.metadata["jarrett:kind"], "routes");

  // Mutating composed expression arrays must not affect input spec or sibling layers.
  solidDark.paint["line-color"][0] = "MUTATED";
  assert.strictEqual(dashedDark.paint["line-color"][0], "coalesce");
  assert.strictEqual(overlay.theme_overrides.dark.routes["line-color"][0], "coalesce");

  const light = JarrettOverlay.composeStyle(basemap, overlay, { theme: "light" });
  const lightIds = light.layers.map((l) => l.id);
  const lightDashedIdx = lightIds.indexOf("jarrett-routes-local-peak-only");
  const lightSolidIdx = lightIds.indexOf("jarrett-routes-local");
  assert.ok(lightDashedIdx >= 0 && lightSolidIdx >= 0 && lightDashedIdx < lightSolidIdx);
  const lightById = Object.fromEntries(light.layers.map((l) => [l.id, l]));
  assert.deepStrictEqual(lightById["jarrett-routes-local"].paint["line-color"], ["get", "stroke"]);
  assert.deepStrictEqual(lightById["jarrett-routes-local-peak-only"].paint["line-color"], [
    "get",
    "stroke",
  ]);
}

function loadAppColorAndFilterHelpers(state) {
  const src = fs.readFileSync(APP_SCRIPT, "utf8");
  const snippet = [
    extractFunctionSource(src, "buildColorExpression"),
    extractFunctionSource(src, "combineFilters"),
    extractFunctionSource(src, "buildRouteMatchFilter"),
    "({ buildColorExpression, combineFilters, buildRouteMatchFilter })",
  ].join("\n");
  const helpers = vm.runInNewContext(snippet, { state });
  const toPlain = (v) => JSON.parse(JSON.stringify(v));
  return {
    buildColorExpression: (...args) => toPlain(helpers.buildColorExpression(...args)),
    combineFilters: (...args) => toPlain(helpers.combineFilters(...args)),
    buildRouteMatchFilter: (...args) => toPlain(helpers.buildRouteMatchFilter(...args)),
  };
}

function testAppColorExpressionAndFilterPreservation() {
  const state = {
    theme: "light",
    colorMode: "original",
    legacyJunctionColors: false,
    routeColorMap: new Map([["7", "#dc2626"]]),
    mode: "pmtiles",
    showJunctions: true,
    routes: [{ id: "7" }, { id: "8" }],
    enabledRoutes: new Set(["7"]),
  };
  const { buildColorExpression, combineFilters, buildRouteMatchFilter } =
    loadAppColorAndFilterHelpers(state);

  assert.deepStrictEqual(buildColorExpression(), ["coalesce", ["get", "stroke"], "#2563eb"]);

  state.theme = "dark";
  assert.deepStrictEqual(buildColorExpression(), [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
    "#2563eb",
  ]);

  state.legacyJunctionColors = true;
  const legacyDark = buildColorExpression();
  assert.strictEqual(legacyDark[0], "case");
  assert.deepStrictEqual(legacyDark[2][3], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
    "#94a3b8",
  ]);
  assert.deepStrictEqual(legacyDark[3], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
    "#2563eb",
  ]);

  state.legacyJunctionColors = false;
  state.colorMode = "route";
  const byRouteDark = buildColorExpression();
  assert.strictEqual(byRouteDark[0], "match");
  assert.deepStrictEqual(byRouteDark[byRouteDark.length - 1], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
    "#2563eb",
  ]);

  // Filtering routes must preserve each solid/dashed layer's base service_level filter.
  const dashedBaseFilter = [
    "all",
    ["==", ["get", "band"], "urban"],
    ["==", ["get", "service_level"], "peak-only"],
  ];
  const extraRouteFilter = buildRouteMatchFilter("routes");
  const combined = combineFilters(dashedBaseFilter, extraRouteFilter);
  assert.deepStrictEqual(combined, ["all", dashedBaseFilter, extraRouteFilter]);
}

function testStopDotsOverlayAndAppSupport() {
  // 1. composeStyle preserves z-order (above dashed & solid routes, below stations) and theme overrides.
  const basemap = sampleVectorBasemap();
  const overlay = sampleOverlaySpec();
  overlay.layers.under_labels.unshift({
    id: "jarrett-routes-local-peak-only",
    type: "line",
    source: "jarrett",
    "source-layer": "routes",
    paint: {
      "line-color": ["get", "stroke"],
      "line-width": ["get", "stroke-width"],
      "line-dasharray": [2.6, 1.4],
    },
    metadata: { "jarrett:kind": "routes", "jarrett:band": "local" },
  });
  overlay.layers.under_labels.splice(
    2,
    0,
    {
      id: "jarrett-stop-dots-local",
      type: "circle",
      source: "jarrett",
      "source-layer": "stop_dots",
      filter: ["all", ["==", ["get", "band"], "local"], ["==", ["geometry-type"], "Point"]],
      paint: {
        "circle-radius": ["+", ["/", ["get", "line_width"], 2], 1.3],
        "circle-color": "#ffffff",
        "circle-stroke-width": 1.4,
        "circle-stroke-color": ["get", "stroke"],
      },
      metadata: { "jarrett:kind": "stop_dots", "jarrett:band": "local" },
    },
    {
      id: "jarrett-stop-dots-pills-outline-local",
      type: "line",
      source: "jarrett",
      "source-layer": "stop_dots",
      filter: ["all", ["==", ["get", "band"], "local"], ["==", ["geometry-type"], "LineString"]],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": ["get", "stroke"],
        "line-width": ["+", ["get", "line_width"], 4.0],
      },
      metadata: { "jarrett:kind": "stop_dots-outline", "jarrett:band": "local" },
    },
    {
      id: "jarrett-stop-dots-pills-fill-local",
      type: "line",
      source: "jarrett",
      "source-layer": "stop_dots",
      filter: ["all", ["==", ["get", "band"], "local"], ["==", ["geometry-type"], "LineString"]],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#ffffff",
        "line-width": ["+", ["get", "line_width"], 1.2],
      },
      metadata: { "jarrett:kind": "stop_dots-fill", "jarrett:band": "local" },
    }
  );
  overlay.theme_overrides.light.stop_dots = {
    "circle-color": "#ffffff",
    "circle-stroke-color": ["get", "stroke"],
  };
  overlay.theme_overrides.light["stop_dots-outline"] = {
    "line-color": ["get", "stroke"],
  };
  overlay.theme_overrides.light["stop_dots-fill"] = {
    "line-color": "#ffffff",
  };
  overlay.theme_overrides.dark.stop_dots = {
    "circle-color": "#0f172a",
    "circle-stroke-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
  };
  overlay.theme_overrides.dark["stop_dots-outline"] = {
    "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"]],
  };
  overlay.theme_overrides.dark["stop_dots-fill"] = {
    "line-color": "#0f172a",
  };

  const lightComposed = JarrettOverlay.composeStyle(basemap, overlay, { theme: "light" });
  const lightIds = lightComposed.layers.map((l) => l.id);
  assert.ok(lightIds.indexOf("jarrett-routes-local-peak-only") < lightIds.indexOf("jarrett-stop-dots-local"));
  assert.ok(lightIds.indexOf("jarrett-routes-local") < lightIds.indexOf("jarrett-stop-dots-local"));
  assert.ok(
    lightIds.indexOf("jarrett-stop-dots-local") <
      lightIds.indexOf("jarrett-stop-dots-pills-outline-local")
  );
  assert.ok(
    lightIds.indexOf("jarrett-stop-dots-pills-outline-local") <
      lightIds.indexOf("jarrett-stop-dots-pills-fill-local")
  );
  assert.ok(
    lightIds.indexOf("jarrett-stop-dots-pills-fill-local") <
      lightIds.indexOf("jarrett-stations-fill-local")
  );
  const lightDot = lightComposed.layers.find((l) => l.id === "jarrett-stop-dots-local");
  assert.strictEqual(lightDot.paint["circle-color"], "#ffffff");
  assert.deepStrictEqual(lightDot.paint["circle-stroke-color"], ["get", "stroke"]);
  const lightPillFill = lightComposed.layers.find((l) => l.id === "jarrett-stop-dots-pills-fill-local");
  assert.strictEqual(lightPillFill.paint["line-color"], "#ffffff");

  const darkComposed = JarrettOverlay.composeStyle(basemap, overlay, { theme: "dark" });
  const darkDot = darkComposed.layers.find((l) => l.id === "jarrett-stop-dots-local");
  assert.strictEqual(darkDot.paint["circle-color"], "#0f172a");
  assert.deepStrictEqual(darkDot.paint["circle-stroke-color"], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
  ]);
  const darkPillOutline = darkComposed.layers.find(
    (l) => l.id === "jarrett-stop-dots-pills-outline-local"
  );
  const darkPillFill = darkComposed.layers.find((l) => l.id === "jarrett-stop-dots-pills-fill-local");
  assert.deepStrictEqual(darkPillOutline.paint["line-color"], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
  ]);
  assert.strictEqual(darkPillFill.paint["line-color"], "#0f172a");

  // 2. app.js helpers: inferFeatureKind, route filter, width slider, theme, dedup, and inspector display.
  const src = fs.readFileSync(APP_SCRIPT, "utf8");
  const paintCalls = [];
  const filterCalls = [];
  const stopDotLayer = {
    id: "jarrett-stop-dots-street",
    type: "circle",
    "source-layer": "stop_dots",
    paint: {
      "circle-radius": [
        "interpolate",
        ["exponential", 2],
        ["zoom"],
        15,
        ["+", ["/", ["get", "line_width"], 2], 1.3],
        17,
        ["*", ["+", ["/", ["get", "line_width"], 2], 1.3], 4],
      ],
      "circle-stroke-width": ["interpolate", ["exponential", 2], ["zoom"], 15, 1.4, 17, 5.6],
    },
    metadata: { "jarrett:kind": "stop_dots", "jarrett:band": "street" },
  };
  const pillOutlineLayer = {
    id: "jarrett-stop-dots-pills-outline-street",
    type: "line",
    "source-layer": "stop_dots",
    paint: { "line-width": ["+", ["get", "line_width"], 4.0] },
    metadata: { "jarrett:kind": "stop_dots-outline", "jarrett:band": "street" },
  };
  const pillFillLayer = {
    id: "jarrett-stop-dots-pills-fill-street",
    type: "line",
    "source-layer": "stop_dots",
    paint: { "line-width": ["+", ["get", "line_width"], 1.2] },
    metadata: { "jarrett:kind": "stop_dots-fill", "jarrett:band": "street" },
  };
  const state = {
    theme: "dark",
    colorMode: "original",
    legacyJunctionColors: false,
    routeColorMap: new Map(),
    mode: "pmtiles",
    showJunctions: true,
    widthScale: 2.0,
    opacityScale: 1.0,
    showStations: true,
    showLabels: true,
    showShields: true,
    routes: [{ id: "201" }, { id: "202" }],
    enabledRoutes: new Set(["201"]),
    overlayLayers: [stopDotLayer, pillOutlineLayer, pillFillLayer],
  };
  const fakeMap = {
    isStyleLoaded: () => true,
    getLayer: (id) =>
      id === stopDotLayer.id || id === pillOutlineLayer.id || id === pillFillLayer.id,
    setFilter: (id, filter) => filterCalls.push([id, JSON.parse(JSON.stringify(filter))]),
    setPaintProperty: (id, prop, val) => paintCalls.push([id, prop, JSON.parse(JSON.stringify(val))]),
    setLayoutProperty: () => {},
  };
  const snippet = [
    "const ZOOM_SCALE_BASE = 2;",
    "const WIDTH_GROWTH_MAX_ZOOM = 17;",
    "const STOP_DOT_OUTER_PADDING_PX = 4.0;",
    "const STOP_DOT_RING_WIDTH_PX = 1.4;",
    "const STOP_DOT_RADIUS_OFFSET_PX = (STOP_DOT_OUTER_PADDING_PX - STOP_DOT_RING_WIDTH_PX) / 2;",
    "const STOP_DOT_PILL_INNER_PADDING_PX = Math.round((STOP_DOT_OUTER_PADDING_PX - 2 * STOP_DOT_RING_WIDTH_PX) * 100) / 100;",
    'const STOP_DOT_LIGHT_FILL_COLOR = "#ffffff";',
    'const STOP_DOT_DARK_FILL_COLOR = "#0f172a";',
    "const HEX_COLOR_RE = /^#?([0-9a-fA-F]{6})$/;",
    "const WCAG_LUMINANCE_THRESHOLD = 0.179;",
    extractFunctionSource(src, "inferFeatureKind"),
    extractFunctionSource(src, "getLayerKind"),
    extractFunctionSource(src, "buildColorExpression"),
    extractFunctionSource(src, "wcagTextColor"),
    extractFunctionSource(src, "buildShieldColorExpressions"),
    extractFunctionSource(src, "buildStopDotBaseRadiusExpression"),
    extractFunctionSource(src, "buildStopDotPillOuterWidthExpression"),
    extractFunctionSource(src, "buildStopDotPillInnerWidthExpression"),
    extractFunctionSource(src, "scaleWidthExpression"),
    extractFunctionSource(src, "combineFilters"),
    extractFunctionSource(src, "buildRouteMatchFilter"),
    extractFunctionSource(src, "buildStopDotColorExpression"),
    extractFunctionSource(src, "applyDynamicLayerState"),
    extractFunctionSource(src, "getMatchDisplayInfo"),
    extractFunctionSource(src, "deduplicateMatches"),
    "({ inferFeatureKind, buildRouteMatchFilter, applyDynamicLayerState, getMatchDisplayInfo, deduplicateMatches })",
  ].join("\n");
  const app = vm.runInNewContext(snippet, { state, map: fakeMap, console });

  // inferFeatureKind must return stop_dot, not label, for Point features.
  assert.strictEqual(
    app.inferFeatureKind({
      type: "Feature",
      geometry: { type: "Point", coordinates: [-80.5, 43.45] },
      properties: { kind: "stop_dot", route: "201", stop_name: "King / University" },
    }),
    "stop_dot"
  );
  assert.strictEqual(
    app.inferFeatureKind({
      type: "Feature",
      geometry: { type: "LineString", coordinates: [[-80.5, 43.45], [-80.5001, 43.45]] },
      properties: { kind: "stop_dot", route: "203", routes_pipe: "|203|206|", stop_name: "Gateway" },
    }),
    "stop_dot"
  );
  assert.strictEqual(
    app.inferFeatureKind({
      type: "Feature",
      geometry: { type: "Point", coordinates: [-80.5, 43.45] },
      properties: { kind: "station", name: "Fairway" },
    }),
    "label"
  );

  // Route filter matches multi-route routes_pipe with scalar route fallback in PMTiles & GeoJSON modes.
  assert.deepStrictEqual(JSON.parse(JSON.stringify(app.buildRouteMatchFilter("stop_dots"))), [
    "any",
    ["in", "|201|", ["coalesce", ["get", "routes_pipe"], ""]],
    ["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", ["201"]]],
  ]);
  assert.deepStrictEqual(
    JSON.parse(JSON.stringify(app.buildRouteMatchFilter("stop_dots-outline"))),
    JSON.parse(JSON.stringify(app.buildRouteMatchFilter("stop_dots")))
  );
  state.mode = "geojson";
  assert.deepStrictEqual(JSON.parse(JSON.stringify(app.buildRouteMatchFilter("stop_dots-fill"))), [
    "all",
    ["==", ["get", "kind"], "stop_dot"],
    [
      "any",
      ["in", "|201|", ["coalesce", ["get", "routes_pipe"], ""]],
      ["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", ["201"]]],
    ],
  ]);
  state.mode = "pmtiles";

  // applyDynamicLayerState scales circle and mini-pill layers proportionally and switches theme.
  app.applyDynamicLayerState();
  assert.strictEqual(filterCalls.length, 3);
  const circlePaint = Object.fromEntries(
    paintCalls.filter(([id]) => id === stopDotLayer.id).map(([, prop, val]) => [prop, val])
  );
  assert.strictEqual(circlePaint["circle-color"], "#0f172a");
  assert.deepStrictEqual(circlePaint["circle-stroke-color"], [
    "coalesce",
    ["get", "stroke_dark"],
    ["get", "stroke"],
    "#2563eb",
  ]);
  assert.deepStrictEqual(circlePaint["circle-radius"], [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    15,
    ["max", 0.5, ["*", ["+", ["/", ["get", "line_width"], 2], 1.3], 2]],
    17,
    ["max", 0.5, ["*", ["*", ["+", ["/", ["get", "line_width"], 2], 1.3], 4], 2]],
  ]);
  assert.deepStrictEqual(circlePaint["circle-stroke-width"], [
    "interpolate",
    ["exponential", 2],
    ["zoom"],
    15,
    ["max", 0.5, ["*", 1.4, 2]],
    17,
    ["max", 0.5, ["*", 5.6, 2]],
  ]);
  const pillOutPaint = Object.fromEntries(
    paintCalls.filter(([id]) => id === pillOutlineLayer.id).map(([, prop, val]) => [prop, val])
  );
  const pillFillPaint = Object.fromEntries(
    paintCalls.filter(([id]) => id === pillFillLayer.id).map(([, prop, val]) => [prop, val])
  );
  assert.deepStrictEqual(pillOutPaint["line-width"], [
    "max",
    0.5,
    ["*", ["+", ["get", "line_width"], 4], 2],
  ]);
  assert.deepStrictEqual(pillFillPaint["line-width"], [
    "max",
    0.5,
    ["*", ["+", ["get", "line_width"], 1.2], 2],
  ]);
  assert.strictEqual(pillFillPaint["line-color"], "#0f172a");

  // deduplicateMatches collapses stop_dots-outline and stop_dots-fill hits into one inspector item.
  const deduped = app.deduplicateMatches([
    {
      layer: { metadata: { "jarrett:kind": "stop_dots-outline" } },
      geometry: { type: "LineString", coordinates: [[-80.5, 43.45], [-80.5001, 43.45]] },
      properties: { kind: "stop_dot", band: "street", route: "203", routes_pipe: "|203|206|", stop_name: "Gateway" },
    },
    {
      layer: { metadata: { "jarrett:kind": "stop_dots-fill" } },
      geometry: { type: "LineString", coordinates: [[-80.5, 43.45], [-80.5001, 43.45]] },
      properties: { kind: "stop_dot", band: "street", route: "203", routes_pipe: "|203|206|", stop_name: "Gateway" },
    },
  ]);
  assert.strictEqual(deduped.length, 1);
  assert.strictEqual(deduped[0].sourceLayer, "stop_dots");

  // Inspector displays stop_name in both PMTiles and GeoJSON modes.
  const pmtilesInfo = app.getMatchDisplayInfo({
    sourceLayer: "stop_dots",
    properties: { kind: "stop_dot", route: "201", stop_name: "King / University" },
  });
  assert.strictEqual(pmtilesInfo.title, "King / University");
  assert.strictEqual(pmtilesInfo.kind, "stop_dot");

  const geojsonInfo = app.getMatchDisplayInfo({
    sourceLayer: "stop_dots",
    properties: { kind: "stop_dot", route: "202", stop_name: "University / Weber" },
  });
  assert.strictEqual(geojsonInfo.title, "University / Weber");
  assert.strictEqual(geojsonInfo.route, "202");

  // With the primary route filtered off, a merged dot takes a shown route's color.
  state.routes = [
    { id: "201", originalColor: "#c8102e" },
    { id: "202", originalColor: "#7a5195" },
  ];
  state.enabledRoutes = new Set(["202"]);
  paintCalls.length = 0;
  app.applyDynamicLayerState();
  for (const [layer, prop] of [
    [stopDotLayer, "circle-stroke-color"],
    [pillOutlineLayer, "line-color"],
  ]) {
    const [, , color] = paintCalls.find(([id, p]) => id === layer.id && p === prop);
    assert.strictEqual(color[0], "case");
    assert.deepStrictEqual(color[3], ["in", "|202|", ["coalesce", ["get", "routes_pipe"], ""]]);
    assert.strictEqual(color[4], "#7a5195");
  }
}

for (const fn of tests) {
  fn();
  console.log(`PASS ${fn.name}`);
}
console.log(`All ${tests.length} overlay composer tests passed.`);
