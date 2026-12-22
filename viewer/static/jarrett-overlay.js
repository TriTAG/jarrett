/**
 * Zero-dependency MapLibre GL JS overlay composer for Jarrett multi-zoom transit maps.
 *
 * Usable as a plain browser script (`window.JarrettOverlay`), CommonJS module
 * (`require("./jarrett-overlay.js")`), or AMD module for static hosts.
 */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module && typeof module.exports === "object") {
    module.exports = api;
  }
  if (typeof define === "function" && define.amd) {
    define([], function () {
      return api;
    });
  }
  if (root) {
    root.JarrettOverlay = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const DEFAULT_SOURCE_ID = "jarrett";
  const DEFAULT_GLYPHS_FALLBACK = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
  const SHIELD_SPRITE_ID = "jarrett-shield-pill";
  const SHIELD_WIDTH = 64;
  const SHIELD_HEIGHT = 32;

  const TRANSIT_LAYER_ID_RE =
    /(?:^|[-_])(?:transit|poi[-_]?transit|bus[-_]?stop|bus[-_]?station|rail[-_]?station|railway[-_]?station|train[-_]?station|subway|metro|tram|station|stop|ferry[-_]?terminal)(?:[-_]|$)/i;
  const TRANSIT_SOURCE_LAYERS = new Set([
    "transit",
    "transit_stop",
    "transit_label",
    "poi_transit",
    "rail_station",
  ]);

  const protocolRegistry = new WeakMap();

  function cloneJson(value) {
    if (value === null || typeof value !== "object") return value;
    if (Array.isArray(value)) return value.map(cloneJson);
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = cloneJson(v);
    }
    return out;
  }

  /**
   * Register the `pmtiles://` protocol once per MapLibre GL JS instance.
   * Returns the `pmtiles.Protocol` instance so callers can attach local `FileSource` archives.
   */
  function registerPmtilesProtocol(maplibregl, pmtilesLib) {
    if (!maplibregl || typeof maplibregl.addProtocol !== "function") {
      throw new TypeError("maplibregl with addProtocol() is required.");
    }
    if (!pmtilesLib || typeof pmtilesLib.Protocol !== "function") {
      throw new TypeError("pmtilesLib with Protocol constructor is required.");
    }
    if (protocolRegistry.has(maplibregl)) {
      return protocolRegistry.get(maplibregl);
    }
    const protocol = new pmtilesLib.Protocol({ metadata: true });
    maplibregl.addProtocol("pmtiles", function (params, abortController) {
      return protocol.tile(params, abortController);
    });
    protocolRegistry.set(maplibregl, protocol);
    return protocol;
  }

  /**
   * Procedurally generate and register a 9-slice SDF rounded-pill sprite (`64x32`)
   * onto an offscreen `<canvas>` with zero external image assets.
   */
  function registerShieldSprite(map, options) {
    const opts = options || {};
    const spriteId = opts.spriteId || SHIELD_SPRITE_ID;
    if (!map || typeof map.addImage !== "function") {
      throw new TypeError("A MapLibre Map instance with addImage() is required.");
    }
    if (typeof map.hasImage === "function" && map.hasImage(spriteId)) {
      return spriteId;
    }

    const createCanvas =
      opts.createCanvas ||
      function (w, h) {
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        return c;
      };

    const width = SHIELD_WIDTH;
    const height = SHIELD_HEIGHT;
    const canvas = createCanvas(width, height);
    const ctx = canvas.getContext("2d");
    const imageData = ctx.createImageData(width, height);
    const data = imageData.data;

    // Rounded pill box [6..58] x [6..26], corner radius 10; MapLibre SDF edge sits at alpha = 0.75.
    const cx = width / 2;
    const cy = height / 2;
    const radius = 10;
    const halfW = 26 - radius; // 16 -> flat horizontal span [16, 48]
    const halfH = 10 - radius; // 0  -> full semicircular left/right caps
    const sdfSpread = 8;
    const sdfEdge = 0.75;

    for (let y = 0; y < height; y += 1) {
      const py = y + 0.5;
      const dy = Math.abs(py - cy) - halfH;
      for (let x = 0; x < width; x += 1) {
        const px = x + 0.5;
        const dx = Math.abs(px - cx) - halfW;
        const outside = Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
        const inside = Math.min(Math.max(dx, dy), 0);
        const signedDist = outside + inside - radius;
        const norm = Math.max(0, Math.min(1, sdfEdge - signedDist / sdfSpread));
        const offset = (y * width + x) * 4;
        data[offset] = 255;
        data[offset + 1] = 255;
        data[offset + 2] = 255;
        data[offset + 3] = Math.round(norm * 255);
      }
    }

    ctx.putImageData(imageData, 0, 0);
    const rendered = ctx.getImageData(0, 0, width, height);

    map.addImage(spriteId, rendered, {
      sdf: true,
      pixelRatio: 1,
      stretchX: [[16, 48]],
      stretchY: [[14, 18]],
      content: [12, 7, 52, 25],
    });
    return spriteId;
  }

  /**
   * Return true for redundant basemap transit stop/POI/label layers while preserving
   * basemap railway line layers for geographic context.
   */
  function isBasemapTransitLayer(layer) {
    if (!layer || typeof layer !== "object") return false;
    // Keep basemap rail and transit line geometry visible for context.
    if (layer.type === "line") return false;
    const id = typeof layer.id === "string" ? layer.id : "";
    const sourceLayer = typeof layer["source-layer"] === "string" ? layer["source-layer"] : "";
    if (TRANSIT_SOURCE_LAYERS.has(sourceLayer)) return true;
    return TRANSIT_LAYER_ID_RE.test(id);
  }

  /**
   * Find the anchor layer ID before which `routes` and `stations` are spliced.
   * Returns `null` when no symbol layer exists (raster or blank basemaps).
   */
  function findBeforeLayer(basemapStyle, explicitBeforeLayer) {
    const layers = Array.isArray(basemapStyle && basemapStyle.layers) ? basemapStyle.layers : [];
    if (explicitBeforeLayer) {
      if (layers.some(function (l) { return l && l.id === explicitBeforeLayer; })) {
        return explicitBeforeLayer;
      }
      if (typeof console !== "undefined" && typeof console.warn === "function") {
        console.warn(
          'Explicit beforeLayer "' +
            explicitBeforeLayer +
            '" not found in basemap style; falling back to first symbol layer.'
        );
      }
    }
    const firstSymbol = layers.find(function (l) {
      return l && l.type === "symbol" && typeof l.id === "string";
    });
    return firstSymbol ? firstSymbol.id : null;
  }

  function applyThemeOverride(layer, themeOverrides, theme) {
    if (!themeOverrides || !theme) return layer;
    const bucket = themeOverrides[theme];
    if (!bucket || typeof bucket !== "object") return layer;
    const kind =
      (layer.metadata && layer.metadata["jarrett:kind"]) ||
      layer["source-layer"] ||
      "";
    const overrides = bucket[kind];
    if (!overrides || typeof overrides !== "object") return layer;
    const nextPaint = Object.assign({}, layer.paint || {}, cloneJson(overrides));
    return Object.assign({}, layer, { paint: nextPaint });
  }

  function normalizePmtilesUrl(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") return null;
    return rawUrl.startsWith("pmtiles://") ? rawUrl : "pmtiles://" + rawUrl;
  }

  /**
   * Compose a basemap style and Jarrett overlay spec without mutating either input.
   */
  function composeStyle(basemapStyle, overlaySpec, options) {
    const opts = options || {};
    const spec = overlaySpec || {};
    const sourceId = opts.sourceId || DEFAULT_SOURCE_ID;
    const theme = opts.theme === "dark" ? "dark" : "light";
    const interleave = spec.interleave || {};
    const hideBasemapTransit =
      opts.hideBasemapTransit !== undefined
        ? Boolean(opts.hideBasemapTransit)
        : interleave.hide_basemap_transit !== undefined
          ? Boolean(interleave.hide_basemap_transit)
          : true;
    const explicitBeforeLayer =
      opts.beforeLayer !== undefined ? opts.beforeLayer : interleave.before_layer;

    const style = basemapStyle
      ? cloneJson(basemapStyle)
      : { version: 8, sources: {}, layers: [] };

    if (typeof style.version !== "number") style.version = 8;
    if (!style.sources || typeof style.sources !== "object") style.sources = {};
    if (!Array.isArray(style.layers)) style.layers = [];
    if (!style.glyphs) {
      style.glyphs = spec.glyphs_fallback || DEFAULT_GLYPHS_FALLBACK;
    }

    if (opts.geojsonData !== undefined) {
      style.sources[sourceId] = {
        type: "geojson",
        data: opts.geojsonData,
        tolerance: 0,
      };
    } else {
      const pmtilesUrl = normalizePmtilesUrl(opts.pmtilesUrl || spec.pmtiles);
      if (pmtilesUrl) {
        style.sources[sourceId] = {
          type: "vector",
          url: pmtilesUrl,
        };
      }
    }

    const baseLayers = style.layers.map(function (layer) {
      if (hideBasemapTransit && isBasemapTransitLayer(layer)) {
        const layout = Object.assign({}, layer.layout || {}, { visibility: "none" });
        return Object.assign({}, layer, { layout: layout });
      }
      return layer;
    });

    const layerGroups = spec.layers || {};
    const prepareOverlayLayer = function (rawLayer) {
      const cloned = cloneJson(rawLayer);
      cloned.source = sourceId;
      return applyThemeOverride(cloned, spec.theme_overrides, theme);
    };

    const underLabels = (Array.isArray(layerGroups.under_labels) ? layerGroups.under_labels : []).map(
      prepareOverlayLayer
    );
    const overLabels = (Array.isArray(layerGroups.over_labels) ? layerGroups.over_labels : []).map(
      prepareOverlayLayer
    );

    const anchorId = findBeforeLayer({ layers: baseLayers }, explicitBeforeLayer);
    const anchorIdx = anchorId
      ? baseLayers.findIndex(function (l) {
          return l && l.id === anchorId;
        })
      : -1;
    let mergedLayers;
    if (anchorIdx >= 0) {
      mergedLayers = baseLayers
        .slice(0, anchorIdx)
        .concat(underLabels, baseLayers.slice(anchorIdx), overLabels);
    } else {
      mergedLayers = baseLayers.concat(underLabels, overLabels);
    }

    style.layers = mergedLayers;
    return style;
  }

  return {
    DEFAULT_SOURCE_ID,
    DEFAULT_GLYPHS_FALLBACK,
    SHIELD_SPRITE_ID,
    registerPmtilesProtocol,
    registerShieldSprite,
    isBasemapTransitLayer,
    findBeforeLayer,
    composeStyle,
  };
});
