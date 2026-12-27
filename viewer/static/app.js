(() => {
  "use strict";

  const BASEMAPS = {
    positron: {
      label: "OpenFreeMap Positron",
      type: "vector",
      theme: "light",
      url: "https://tiles.openfreemap.org/styles/positron",
      requiresCartoKey: false,
    },
    dark: {
      label: "OpenFreeMap Dark",
      type: "vector",
      theme: "dark",
      url: "https://tiles.openfreemap.org/styles/dark",
      requiresCartoKey: false,
    },
    liberty: {
      label: "OpenFreeMap Liberty",
      type: "vector",
      theme: "light",
      url: "https://tiles.openfreemap.org/styles/liberty",
      requiresCartoKey: false,
    },
    osm: {
      label: "OpenStreetMap (Raster)",
      type: "raster",
      theme: "light",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
      requiresCartoKey: false,
    },
    "carto-positron": {
      label: "CARTO Positron (Proxy)",
      type: "raster",
      theme: "light",
      tiles: ["/api/tiles/carto/positron/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 20,
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
      requiresCartoKey: true,
    },
    "carto-voyager": {
      label: "CARTO Voyager (Proxy)",
      type: "raster",
      theme: "light",
      tiles: ["/api/tiles/carto/voyager/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 20,
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
      requiresCartoKey: true,
    },
    "carto-dark": {
      label: "CARTO Dark Matter (Proxy)",
      type: "raster",
      theme: "dark",
      tiles: ["/api/tiles/carto/dark/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 20,
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
      requiresCartoKey: true,
    },
    none: {
      label: "None (Blank Canvas)",
      type: "blank",
      theme: "light",
      requiresCartoKey: false,
    },
  };

  // High-contrast palette suited for transit maps (Distinct Color by Route mode)
  const ROUTE_PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
    "#0d9488", "#be123c", "#ca8a04", "#9333ea", "#0284c7",
    "#15803d", "#b45309", "#c026d3", "#1d4ed8", "#e11d48",
    "#047857", "#a16207", "#6d28d9", "#0369a1", "#b91c1c",
  ];

  const ISSUE_STATUS_COLORS = {
    new: "#dc2626",
    classified: "#7c3aed",
    "in-progress": "#d97706",
    "in review": "#0284c7",
    accepted: "#16a34a",
  };

  const RUNTIME_SOURCES = {
    issues: "jarrett-issues",
    selectedIssue: "jarrett-selected-issue",
    draftBbox: "jarrett-draft-bbox",
    highlight: "jarrett-highlight",
  };

  // Web Mercator tile scale doubles per zoom level (2^(z - reference_zoom)).
  const ZOOM_SCALE_BASE = 2;
  // Top-band widths stop growing here (mirrors jarret/overlay.py _WIDTH_GROWTH_MAX_ZOOM).
  const WIDTH_GROWTH_MAX_ZOOM = 17;
  // Stop Dot sizing at Reference Zoom (px) mirroring jarret/overlay.py:
  // outer_diameter = 2 * circle-radius + circle-stroke-width = line_width + 4.0 px with 1.4 px ring.
  const STOP_DOT_OUTER_PADDING_PX = 4.0;
  const STOP_DOT_RING_WIDTH_PX = 1.4;
  const STOP_DOT_RADIUS_OFFSET_PX = (STOP_DOT_OUTER_PADDING_PX - STOP_DOT_RING_WIDTH_PX) / 2;
  const STOP_DOT_PILL_INNER_PADDING_PX =
    Math.round((STOP_DOT_OUTER_PADDING_PX - 2 * STOP_DOT_RING_WIDTH_PX) * 100) / 100;
  const STOP_DOT_LIGHT_FILL_COLOR = "#ffffff";
  const STOP_DOT_DARK_FILL_COLOR = "#0f172a";
  const DEFAULT_GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
  const CLICK_TOLERANCE_PX = 6;
  const DEFAULT_SHIELD_SPACING_PX = 800;
  const WCAG_LUMINANCE_THRESHOLD = 0.17912878;
  const HEX_COLOR_RE = /^#?([0-9a-fA-F]{6})$/;
  const LABEL_DIAG = 0.70710678;
  const LABEL_BASE_FONT_SIZE = 11;
  const LABEL_HUB_FONT_SIZE = 13;
  // Screen gap between a Station Marker's edge and its label (mirrors jarret/labels.py).
  const LABEL_GAP_PX = 3;
  // Anchors tried for each label_side (mirrors jarret/overlay.py _SIDE_ANCHORS).
  const LABEL_SIDE_ANCHORS = {
    n: ["bottom", "bottom-left", "bottom-right"],
    s: ["top", "top-left", "top-right"],
    e: ["left", "bottom-left", "top-left"],
    w: ["right", "bottom-right", "top-right"],
    ne: ["bottom-left", "bottom", "left"],
    nw: ["bottom-right", "bottom", "right"],
    se: ["top-left", "top", "left"],
    sw: ["top-right", "top", "right"],
  };
  // Unit [x, y] direction, in MapLibre's +y-down ems, that moves each anchor off its point.
  const LABEL_ANCHOR_DIRS = {
    bottom: [0, -1],
    top: [0, 1],
    left: [1, 0],
    right: [-1, 0],
    "bottom-left": [LABEL_DIAG, -LABEL_DIAG],
    "bottom-right": [-LABEL_DIAG, -LABEL_DIAG],
    "top-left": [LABEL_DIAG, LABEL_DIAG],
    "top-right": [-LABEL_DIAG, LABEL_DIAG],
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
    expandSidebarBtn: document.getElementById("expand-sidebar-btn"),
    fileTitle: document.getElementById("file-title"),
    fileMeta: document.getElementById("file-meta"),
    fitBtn: document.getElementById("fit-btn"),
    reloadBtn: document.getElementById("reload-btn"),
    flagIssueBtn: document.getElementById("flag-issue-btn"),
    autoReloadCheckbox: document.getElementById("auto-reload-checkbox"),
    localOverrideBanner: document.getElementById("local-override-banner"),
    resetServerFileBtn: document.getElementById("reset-server-file-btn"),
    tabBtnMap: document.getElementById("tab-btn-map"),
    tabBtnIssues: document.getElementById("tab-btn-issues"),
    tabMap: document.getElementById("tab-map"),
    tabIssues: document.getElementById("tab-issues"),
    issuesTabCount: document.getElementById("issues-tab-count"),
    basemapSelect: document.getElementById("basemap-select"),
    colorModeSelect: document.getElementById("color-mode-select"),
    legacyJunctionColorsCheckbox: document.getElementById("legacy-junction-colors-checkbox"),
    showBasemapTransitCheckbox: document.getElementById("show-basemap-transit-checkbox"),
    widthScaleInput: document.getElementById("width-scale-input"),
    widthScaleValue: document.getElementById("width-scale-value"),
    opacityInput: document.getElementById("opacity-input"),
    opacityValue: document.getElementById("opacity-value"),
    routeSummary: document.getElementById("route-summary"),
    selectAllBtn: document.getElementById("select-all-btn"),
    selectNoneBtn: document.getElementById("select-none-btn"),
    routeSearchInput: document.getElementById("route-search-input"),
    showJunctionsCheckbox: document.getElementById("show-junctions-checkbox"),
    junctionCountWrap: document.getElementById("junction-count-wrap"),
    junctionCount: document.getElementById("junction-count"),
    showStationsCheckbox: document.getElementById("show-stations-checkbox"),
    stationCountWrap: document.getElementById("station-count-wrap"),
    stationCount: document.getElementById("station-count"),
    showLabelsCheckbox: document.getElementById("show-labels-checkbox"),
    showShieldsCheckbox: document.getElementById("show-shields-checkbox"),
    routeList: document.getElementById("route-list"),
    showIssuesCheckbox: document.getElementById("show-issues-checkbox"),
    refreshIssuesBtn: document.getElementById("refresh-issues-btn"),
    issueSearchInput: document.getElementById("issue-search-input"),
    issueStatusFilter: document.getElementById("issue-status-filter"),
    showAcceptedCheckbox: document.getElementById("show-accepted-checkbox"),
    issueMapFilter: document.getElementById("issue-map-filter"),
    issueClassificationFilter: document.getElementById("issue-classification-filter"),
    issueGithubFilter: document.getElementById("issue-github-filter"),
    issueFilterSummary: document.getElementById("issue-filter-summary"),
    clearIssueFiltersBtn: document.getElementById("clear-issue-filters-btn"),
    issueList: document.getElementById("issue-list"),
    zoomHud: document.getElementById("zoom-hud"),
    hudZoom: document.getElementById("hud-zoom"),
    hudBand: document.getElementById("hud-band"),
    hudOverzoom: document.getElementById("hud-overzoom"),
    mapTooltip: document.getElementById("map-tooltip"),
    drawBboxBanner: document.getElementById("draw-bbox-banner"),
    drawUseViewBtn: document.getElementById("draw-use-view-btn"),
    drawCancelBtn: document.getElementById("draw-cancel-btn"),
    issueFormPanel: document.getElementById("issue-form-panel"),
    closeIssueFormBtn: document.getElementById("close-issue-form-btn"),
    issueCreateForm: document.getElementById("issue-create-form"),
    issueFormMap: document.getElementById("issue-form-map"),
    issueFormBbox: document.getElementById("issue-form-bbox"),
    issueFormRedrawBtn: document.getElementById("issue-form-redraw-btn"),
    issueFormUseViewBtn: document.getElementById("issue-form-use-view-btn"),
    issueFormZoomContext: document.getElementById("issue-form-zoom-context"),
    issueFormDescription: document.getElementById("issue-form-description"),
    issueFormComments: document.getElementById("issue-form-comments"),
    issueFormCancelBtn: document.getElementById("issue-form-cancel-btn"),
    issueFormSubmitBtn: document.getElementById("issue-form-submit-btn"),
    issueDetailPanel: document.getElementById("issue-detail-panel"),
    detailTitle: document.getElementById("detail-title"),
    detailZoomBtn: document.getElementById("detail-zoom-btn"),
    closeDetailBtn: document.getElementById("close-detail-btn"),
    detailMeta: document.getElementById("detail-meta"),
    detailBbox: document.getElementById("detail-bbox"),
    detailZoomBand: document.getElementById("detail-zoom-band"),
    detailDescription: document.getElementById("detail-description"),
    detailStatus: document.getElementById("detail-status"),
    detailClassification: document.getElementById("detail-classification"),
    detailGithubIssue: document.getElementById("detail-github-issue"),
    detailDeleteBtn: document.getElementById("detail-delete-btn"),
    detailSaveBtn: document.getElementById("detail-save-btn"),
    detailCommentsCount: document.getElementById("detail-comments-count"),
    detailCommentsList: document.getElementById("detail-comments-list"),
    detailNewComment: document.getElementById("detail-new-comment"),
    detailAddCommentBtn: document.getElementById("detail-add-comment-btn"),
    statusToast: document.getElementById("status-toast"),
    inspector: document.getElementById("inspector"),
    inspectorTitle: document.getElementById("inspector-title"),
    inspectorPicker: document.getElementById("inspector-picker"),
    inspectorBody: document.getElementById("inspector-body"),
    closeInspectorBtn: document.getElementById("close-inspector-btn"),
    dropOverlay: document.getElementById("drop-overlay"),
    mapEl: document.getElementById("map"),
  };

  function showFatal(msg) {
    els.statusToast.textContent = msg;
    els.statusToast.classList.add("error");
    els.statusToast.classList.remove("hidden");
  }

  if (typeof window.maplibregl === "undefined") {
    showFatal("MapLibre GL JS failed to load (check internet connection to unpkg.com).");
    return;
  }
  if (typeof window.pmtiles === "undefined") {
    showFatal("pmtiles failed to load (check internet connection to unpkg.com).");
    return;
  }
  if (typeof window.JarrettOverlay === "undefined") {
    showFatal("jarrett-overlay.js failed to load.");
    return;
  }

  const pmtilesProtocol = window.JarrettOverlay.registerPmtilesProtocol(
    window.maplibregl,
    window.pmtiles
  );

  const map = new window.maplibregl.Map({
    container: "map",
    style: { version: 8, sources: {}, layers: [] },
    center: [-80.49, 43.45],
    zoom: 12,
    attributionControl: { compact: true },
  });
  map.addControl(new window.maplibregl.NavigationControl({ showCompass: true }), "bottom-left");

  const basemapStyleCache = new Map();

  const state = {
    mode: "geojson", // "pmtiles" | "geojson"
    cartoKeyConfigured: false,
    basemapKey: els.basemapSelect.value || "positron",
    theme: "light",
    hideBasemapTransit: !els.showBasemapTransitCheckbox.checked,
    colorMode: els.colorModeSelect.value || "original",
    legacyJunctionColors: Boolean(els.legacyJunctionColorsCheckbox.checked),
    widthScale: parseFloat(els.widthScaleInput.value),
    opacityScale: parseFloat(els.opacityInput.value),
    showJunctions: Boolean(els.showJunctionsCheckbox.checked),
    showStations: Boolean(els.showStationsCheckbox.checked),
    showLabels: Boolean(els.showLabelsCheckbox.checked),
    showShields: Boolean(els.showShieldsCheckbox.checked),
    overlaySpec: null,
    overlayLayers: [],
    pmtilesUrl: null,
    pmtilesMaxZoom: null,
    dataBounds: null, // [west, south, east, north]
    bands: [],
    geojsonBand: null,
    geojsonNormalized: null,
    geojsonFeaturesByUid: new Map(),
    routes: [], // [{ id, shortName, color, originalColor, count }]
    routeColorMap: new Map(),
    enabledRoutes: new Set(),
    routesFromFallbackQuery: false,
    junctionCount: 0,
    stationCount: 0,
    hasLabeledJunctions: true,
    lastRevision: null,
    autoReloadTimer: null,
    usingLocalDrop: false,
    localDropCounter: 0,
    styleGen: 0,
    toastTimer: null,
    currentMapId: "",
    currentConfig: null,
    currentGeojson: null,
    inspectedMatches: [],
    inspectedIndex: 0,
    highlightFeature: null,
    issues: [],
    showIssuesOnMap: Boolean(els.showIssuesCheckbox.checked),
    selectedIssueId: null,
    isDrawingBbox: false,
    drawStartLngLat: null,
    draftBbox: null,
  };

  function showToast(message, isError = false, durationMs = 2600) {
    clearTimeout(state.toastTimer);
    els.statusToast.textContent = message;
    els.statusToast.classList.toggle("error", isError);
    els.statusToast.classList.remove("hidden");
    if (durationMs > 0) {
      state.toastTimer = setTimeout(() => {
        els.statusToast.classList.add("hidden");
      }, durationMs);
    }
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let idx = 0;
    let val = bytes;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
  }

  function naturalSort(a, b) {
    return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
  }

  function roundCoord(n) {
    return Math.round(Number(n) * 1e6) / 1e6;
  }

  function roundZoom(z) {
    return Math.round(Number(z) * 100) / 100;
  }

  function pipeList(values) {
    if (!Array.isArray(values) || !values.length) return "";
    return `|${values.map((v) => String(v)).join("|")}|`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getActiveBand(zoom = map.getZoom()) {
    if (!Array.isArray(state.bands) || !state.bands.length) return null;
    for (let i = 0; i < state.bands.length; i += 1) {
      const band = state.bands[i];
      const isLast = i === state.bands.length - 1;
      const minZ = Number(band.min_zoom);
      const maxZ = Number(band.max_zoom);
      if (zoom >= minZ && (isLast || zoom < maxZ)) {
        return band;
      }
    }
    return zoom < Number(state.bands[0].min_zoom) ? state.bands[0] : state.bands[state.bands.length - 1];
  }

  function getActiveBandName(zoom = map.getZoom()) {
    const active = getActiveBand(zoom);
    if (active && active.name) return String(active.name);
    if (state.geojsonBand) return String(state.geojsonBand);
    return null;
  }

  function updateZoomHud() {
    const z = map.getZoom();
    els.hudZoom.textContent = `z ${z.toFixed(2)}`;
    const active = getActiveBand(z);
    const bandName = getActiveBandName(z);

    if (bandName) {
      const refSuffix = active && Number.isFinite(Number(active.reference_zoom))
        ? ` · ref z${Number(active.reference_zoom)}`
        : "";
      els.hudBand.textContent = `${bandName}${refSuffix}`;
      els.hudBand.classList.remove("hidden");
    } else {
      els.hudBand.classList.add("hidden");
    }

    const tileMax =
      active && Number.isFinite(Number(active.tile_max_zoom))
        ? Number(active.tile_max_zoom)
        : Number.isFinite(Number(state.pmtilesMaxZoom))
          ? Number(state.pmtilesMaxZoom)
          : null;
    const isOverzoom = state.mode === "pmtiles" && tileMax !== null && z > tileMax + 0.001;
    els.hudOverzoom.classList.toggle("hidden", !isOverzoom);
  }

  function updateBasemapOptions() {
    for (const option of els.basemapSelect.options) {
      const spec = BASEMAPS[option.value];
      if (!spec) continue;
      if (spec.requiresCartoKey) {
        option.disabled = !state.cartoKeyConfigured;
        option.textContent = state.cartoKeyConfigured
          ? spec.label
          : `${spec.label} (needs CARTO_API_KEY)`;
      } else {
        option.disabled = false;
        option.textContent = spec.label;
      }
    }
    if (!state.cartoKeyConfigured && BASEMAPS[state.basemapKey]?.requiresCartoKey) {
      state.basemapKey = "positron";
      els.basemapSelect.value = "positron";
    }
  }

  async function resolveBasemapStyle(key) {
    const spec = BASEMAPS[key] || BASEMAPS.positron;
    if (spec.type === "blank") {
      return { style: null, theme: spec.theme || "light" };
    }
    if (spec.type === "raster") {
      if (spec.requiresCartoKey && !state.cartoKeyConfigured) {
        showToast(
          "CARTO basemap needs CARTO_API_KEY; falling back to blank canvas.",
          true,
          4500
        );
        return { style: null, theme: "light" };
      }
      return {
        style: {
          version: 8,
          glyphs: (state.overlaySpec && state.overlaySpec.glyphs_fallback) || DEFAULT_GLYPHS,
          sources: {
            "jarrett-basemap-raster": {
              type: "raster",
              tiles: spec.tiles,
              tileSize: spec.tileSize || 256,
              maxzoom: spec.maxzoom || 19,
              attribution: spec.attribution || "",
            },
          },
          layers: [
            {
              id: "jarrett-basemap-raster-layer",
              type: "raster",
              source: "jarrett-basemap-raster",
            },
          ],
        },
        theme: spec.theme || "light",
      };
    }

    if (basemapStyleCache.has(spec.url)) {
      return { style: basemapStyleCache.get(spec.url), theme: spec.theme || "light" };
    }

    try {
      const res = await fetch(spec.url, { cache: "force-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      basemapStyleCache.set(spec.url, json);
      return { style: json, theme: spec.theme || "light" };
    } catch (err) {
      console.warn(`Failed to fetch basemap ${spec.url}:`, err);
      showToast(`Could not load basemap (${spec.label}); rendering overlay on blank canvas.`, true, 4500);
      return { style: null, theme: spec.theme || "light" };
    }
  }

  function scaledStrokeWidth(zoomLevel, referenceZoom, baseWidth) {
    const z = Number(zoomLevel);
    const refZ = Number(referenceZoom);
    if (z === refZ) {
      return baseWidth;
    }
    return ["*", baseWidth, Math.pow(ZOOM_SCALE_BASE, z - refZ)];
  }

  function buildLineWidthExpression(
    minZoom,
    referenceZoom,
    maxZoom = null,
    isTop = true,
    baseWidth = ["coalesce", ["get", "stroke-width"], 3]
  ) {
    if (
      referenceZoom === null ||
      referenceZoom === undefined ||
      !Number.isFinite(Number(referenceZoom)) ||
      minZoom === null ||
      minZoom === undefined ||
      !Number.isFinite(Number(minZoom))
    ) {
      return baseWidth;
    }
    const minZ = Number(minZoom);
    const refZ = Number(referenceZoom);
    const hasMaxZ = maxZoom !== null && maxZoom !== undefined && Number.isFinite(Number(maxZoom));
    if (isTop || !hasMaxZ) {
      const growthCap = hasMaxZ ? Math.min(Number(maxZoom), WIDTH_GROWTH_MAX_ZOOM) : WIDTH_GROWTH_MAX_ZOOM;
      const holdZ = Math.max(refZ, growthCap);
      if (minZ < holdZ) {
        return [
          "interpolate",
          ["exponential", ZOOM_SCALE_BASE],
          ["zoom"],
          minZ,
          scaledStrokeWidth(minZ, refZ, baseWidth),
          holdZ,
          scaledStrokeWidth(holdZ, refZ, baseWidth),
        ];
      }
      return scaledStrokeWidth(holdZ, refZ, baseWidth);
    }
    const maxZ = Number(maxZoom);
    if (minZ < maxZ) {
      return [
        "interpolate",
        ["exponential", ZOOM_SCALE_BASE],
        ["zoom"],
        minZ,
        scaledStrokeWidth(minZ, refZ, baseWidth),
        maxZ,
        scaledStrokeWidth(maxZ, refZ, baseWidth),
      ];
    }
    return scaledStrokeWidth(minZ, refZ, baseWidth);
  }

  function buildStopDotBaseRadiusExpression() {
    return ["+", ["/", ["coalesce", ["get", "line_width"], 3], 2], STOP_DOT_RADIUS_OFFSET_PX];
  }

  function buildStopDotPillOuterWidthExpression() {
    return ["+", ["coalesce", ["get", "line_width"], 3], STOP_DOT_OUTER_PADDING_PX];
  }

  function buildStopDotPillInnerWidthExpression() {
    return ["+", ["coalesce", ["get", "line_width"], 3], STOP_DOT_PILL_INNER_PADDING_PX];
  }

  function buildStopDotCirclePaint(radiusExpr, strokeWidthExpr) {
    return {
      "circle-radius": radiusExpr,
      "circle-color": STOP_DOT_LIGHT_FILL_COLOR,
      "circle-opacity": 1,
      "circle-stroke-width": strokeWidthExpr,
      "circle-stroke-color": ["coalesce", ["get", "stroke"], "#2563eb"],
      "circle-stroke-opacity": 1,
    };
  }

  function scaleWidthExpression(baseExpr, factor) {
    if (Array.isArray(baseExpr) && baseExpr[0] === "interpolate") {
      const out = baseExpr.slice(0, 3);
      for (let i = 3; i < baseExpr.length; i += 2) {
        out.push(baseExpr[i]);
        out.push(["max", 0.5, ["*", baseExpr[i + 1], factor]]);
      }
      return out;
    }
    return ["max", 0.5, ["*", baseExpr, factor]];
  }

  // A label's point is on its Station Marker's edge, so the gap is a fixed number of pixels.
  function buildLabelAnchorOffsetExpression(fontSize) {
    const offsets = (side) => [
      "literal",
      LABEL_SIDE_ANCHORS[side].flatMap((anchor) => [
        anchor,
        LABEL_ANCHOR_DIRS[anchor].map((d) => (d * LABEL_GAP_PX) / fontSize),
      ]),
    ];
    return [
      "match",
      ["get", "label_side"],
      ...Object.keys(LABEL_SIDE_ANCHORS).filter((s) => s !== "n").flatMap((s) => [s, offsets(s)]),
      offsets("n"),
    ];
  }

  function makeLabelLayers(idPrefix, bandName, textSize, baseFilter, zoomBounds, sourceLayer = "labels") {
    // One layer per tier: MapLibre needs one offset collection per font size.
    return [false, true].map((isHub) => {
      const tierFilter = [isHub ? "==" : "!=", ["get", "is_hub"], true];
      const filter = baseFilter ? ["all", baseFilter, tierFilter] : tierFilter;
      return Object.assign(
        {
          id: isHub ? `${idPrefix}-hub` : idPrefix,
          type: "symbol",
          source: "jarrett",
          filter,
          layout: {
            "symbol-placement": "point",
            "symbol-sort-key": ["coalesce", ["get", "sort_key"], 0],
            "text-field": ["coalesce", ["get", "name"], ""],
            "text-font": [
              "case",
              ["==", ["get", "is_hub"], true],
              ["literal", ["Noto Sans Bold"]],
              ["literal", ["Noto Sans Regular"]],
            ],
            "text-size": textSize,
            "text-max-width": 10,
            "text-justify": "auto",
            "text-variable-anchor-offset": buildLabelAnchorOffsetExpression(
              isHub ? LABEL_HUB_FONT_SIZE : LABEL_BASE_FONT_SIZE
            ),
            "text-allow-overlap": false,
            "text-ignore-placement": false,
            "text-padding": 2,
          },
          paint: {
            "text-color": "#1e293b",
            "text-halo-color": "#ffffff",
            "text-halo-width": 1.5,
            "text-halo-blur": 0.5,
          },
          metadata: { "jarrett:kind": "labels", "jarrett:band": bandName },
        },
        sourceLayer ? { "source-layer": sourceLayer } : null,
        zoomBounds
      );
    });
  }

  function synthesizeOverlaySpecFromBands(bands, routeCatalog, bounds, pmtilesRef) {
    const bandList = Array.isArray(bands) && bands.length ? bands : [];
    const underLabels = [];
    const overLabels = [];
    const routeLayers = [];
    const stopDotLayers = [];
    const stationLayers = [];
    const shieldLayers = [];
    const labelLayers = [];

    function makeShieldLayer(id, bandName, textSize, filter, zoomBounds) {
      return Object.assign(
        {
          id,
          type: "symbol",
          source: "jarrett",
          "source-layer": "shields",
          layout: {
            "symbol-placement": "line",
            "symbol-spacing": DEFAULT_SHIELD_SPACING_PX,
            "symbol-sort-key": ["coalesce", ["get", "sort_key"], 0],
            "icon-image": window.JarrettOverlay.SHIELD_SPRITE_ID,
            "icon-text-fit": "both",
            "icon-text-fit-padding": [2, 4, 2, 4],
            "icon-rotation-alignment": "map",
            "icon-keep-upright": true,
            "icon-pitch-alignment": "viewport",
            "icon-allow-overlap": false,
            "icon-ignore-placement": false,
            "icon-padding": 2,
            "text-field": ["coalesce", ["get", "label"], ["get", "route"], ""],
            "text-font": ["Noto Sans Bold"],
            "text-size": textSize,
            "text-rotation-alignment": "map",
            "text-pitch-alignment": "viewport",
            "text-allow-overlap": false,
            "text-ignore-placement": false,
            "text-keep-upright": true,
          },
          paint: {
            "icon-color": ["coalesce", ["get", "color"], "#2563eb"],
            "icon-halo-color": "#ffffff",
            "icon-halo-width": 1,
            "text-color": ["coalesce", ["get", "text_color"], "#ffffff"],
          },
          metadata: { "jarrett:kind": "shields", "jarrett:band": bandName },
        },
        filter ? { filter } : null,
        zoomBounds
      );
    }

    if (bandList.length) {
      bandList.forEach((band, idx) => {
        const isTop = idx === bandList.length - 1;
        const minZ = Number(band.min_zoom);
        const hasMaxZ = band.max_zoom != null;
        const maxZ = hasMaxZ ? Number(band.max_zoom) : minZ;
        const filter = ["==", ["get", "band"], band.name];
        const lineWidth = buildLineWidthExpression(
          minZ,
          band.reference_zoom,
          hasMaxZ ? maxZ : null,
          isTop || !hasMaxZ
        );
        const zoomBounds = isTop || !hasMaxZ ? { minzoom: minZ } : { minzoom: minZ, maxzoom: maxZ };
        const shieldTextSize =
          hasMaxZ && maxZ > minZ ? ["interpolate", ["linear"], ["zoom"], minZ, 8.5, maxZ, 10] : 10;
        const labelTextSize =
          hasMaxZ && maxZ > minZ
            ? [
                "interpolate",
                ["linear"],
                ["zoom"],
                minZ,
                ["case", ["==", ["get", "is_hub"], true], 11.7, 9.9],
                maxZ,
                ["case", ["==", ["get", "is_hub"], true], 13, 11],
              ]
            : ["case", ["==", ["get", "is_hub"], true], 13, 11];

        routeLayers.push(
          Object.assign(
            {
              id: `jarrett-routes-${band.name}`,
              type: "line",
              source: "jarrett",
              "source-layer": "routes",
              filter,
              layout: {
                "line-cap": "round",
                "line-join": "round",
                "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
              },
              paint: {
                "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
                "line-width": lineWidth,
                "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
              },
              metadata: { "jarrett:kind": "routes", "jarrett:band": band.name },
            },
            zoomBounds
          )
        );
        stopDotLayers.push(
          Object.assign(
            {
              id: `jarrett-stop-dots-${band.name}`,
              type: "circle",
              source: "jarrett",
              "source-layer": "stop_dots",
              filter: ["all", filter, ["==", ["geometry-type"], "Point"]],
              paint: buildStopDotCirclePaint(
                buildLineWidthExpression(
                  minZ,
                  band.reference_zoom,
                  hasMaxZ ? maxZ : null,
                  isTop || !hasMaxZ,
                  buildStopDotBaseRadiusExpression()
                ),
                buildLineWidthExpression(
                  minZ,
                  band.reference_zoom,
                  hasMaxZ ? maxZ : null,
                  isTop || !hasMaxZ,
                  STOP_DOT_RING_WIDTH_PX
                )
              ),
              metadata: { "jarrett:kind": "stop_dots", "jarrett:band": band.name },
            },
            zoomBounds
          ),
          Object.assign(
            {
              id: `jarrett-stop-dots-pills-outline-${band.name}`,
              type: "line",
              source: "jarrett",
              "source-layer": "stop_dots",
              filter: ["all", filter, ["==", ["geometry-type"], "LineString"]],
              layout: { "line-cap": "round", "line-join": "round" },
              paint: {
                "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
                "line-width": buildLineWidthExpression(
                  minZ,
                  band.reference_zoom,
                  hasMaxZ ? maxZ : null,
                  isTop || !hasMaxZ,
                  buildStopDotPillOuterWidthExpression()
                ),
                "line-opacity": 1,
              },
              metadata: { "jarrett:kind": "stop_dots-outline", "jarrett:band": band.name },
            },
            zoomBounds
          ),
          Object.assign(
            {
              id: `jarrett-stop-dots-pills-fill-${band.name}`,
              type: "line",
              source: "jarrett",
              "source-layer": "stop_dots",
              filter: ["all", filter, ["==", ["geometry-type"], "LineString"]],
              layout: { "line-cap": "round", "line-join": "round" },
              paint: {
                "line-color": STOP_DOT_LIGHT_FILL_COLOR,
                "line-width": buildLineWidthExpression(
                  minZ,
                  band.reference_zoom,
                  hasMaxZ ? maxZ : null,
                  isTop || !hasMaxZ,
                  buildStopDotPillInnerWidthExpression()
                ),
                "line-opacity": 1,
              },
              metadata: { "jarrett:kind": "stop_dots-fill", "jarrett:band": band.name },
            },
            zoomBounds
          )
        );
        stationLayers.push(
          Object.assign(
            {
              id: `jarrett-stations-fill-${band.name}`,
              type: "fill",
              source: "jarrett",
              "source-layer": "stations",
              filter,
              paint: {
                "fill-color": ["coalesce", ["get", "fill"], "#ffffff"],
                "fill-opacity": ["coalesce", ["get", "fill-opacity"], 1],
              },
              metadata: { "jarrett:kind": "stations-fill", "jarrett:band": band.name },
            },
            zoomBounds
          )
        );
        stationLayers.push(
          Object.assign(
            {
              id: `jarrett-stations-outline-${band.name}`,
              type: "line",
              source: "jarrett",
              "source-layer": "stations",
              filter,
              layout: { "line-join": "round" },
              paint: {
                "line-color": ["coalesce", ["get", "stroke"], "#1e293b"],
                "line-width": lineWidth,
                "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
              },
              metadata: { "jarrett:kind": "stations-outline", "jarrett:band": band.name },
            },
            zoomBounds
          )
        );
        shieldLayers.push(
          makeShieldLayer(`jarrett-shields-${band.name}`, band.name, shieldTextSize, filter, zoomBounds)
        );
        labelLayers.push(
          ...makeLabelLayers(
            `jarrett-labels-${band.name}`,
            band.name,
            labelTextSize,
            filter,
            zoomBounds
          )
        );
      });
      underLabels.push(...routeLayers, ...stopDotLayers, ...stationLayers);
      // Station labels render after shields so station names always win collision checks.
      overLabels.push(...shieldLayers, ...labelLayers);
    } else {
      underLabels.push(
        {
          id: "jarrett-routes-all",
          type: "line",
          source: "jarrett",
          "source-layer": "routes",
          layout: {
            "line-cap": "round",
            "line-join": "round",
            "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
          },
          paint: {
            "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
            "line-width": ["coalesce", ["get", "stroke-width"], 3],
            "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
          },
          metadata: { "jarrett:kind": "routes", "jarrett:band": null },
        },
        {
          id: "jarrett-stop-dots-all",
          type: "circle",
          source: "jarrett",
          "source-layer": "stop_dots",
          filter: ["==", ["geometry-type"], "Point"],
          paint: buildStopDotCirclePaint(
            buildStopDotBaseRadiusExpression(),
            STOP_DOT_RING_WIDTH_PX
          ),
          metadata: { "jarrett:kind": "stop_dots", "jarrett:band": null },
        },
        {
          id: "jarrett-stop-dots-pills-outline-all",
          type: "line",
          source: "jarrett",
          "source-layer": "stop_dots",
          filter: ["==", ["geometry-type"], "LineString"],
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
            "line-width": buildStopDotPillOuterWidthExpression(),
            "line-opacity": 1,
          },
          metadata: { "jarrett:kind": "stop_dots-outline", "jarrett:band": null },
        },
        {
          id: "jarrett-stop-dots-pills-fill-all",
          type: "line",
          source: "jarrett",
          "source-layer": "stop_dots",
          filter: ["==", ["geometry-type"], "LineString"],
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": STOP_DOT_LIGHT_FILL_COLOR,
            "line-width": buildStopDotPillInnerWidthExpression(),
            "line-opacity": 1,
          },
          metadata: { "jarrett:kind": "stop_dots-fill", "jarrett:band": null },
        },
        {
          id: "jarrett-stations-fill-all",
          type: "fill",
          source: "jarrett",
          "source-layer": "stations",
          paint: {
            "fill-color": ["coalesce", ["get", "fill"], "#ffffff"],
            "fill-opacity": ["coalesce", ["get", "fill-opacity"], 1],
          },
          metadata: { "jarrett:kind": "stations-fill", "jarrett:band": null },
        },
        {
          id: "jarrett-stations-outline-all",
          type: "line",
          source: "jarrett",
          "source-layer": "stations",
          layout: { "line-join": "round" },
          paint: {
            "line-color": ["coalesce", ["get", "stroke"], "#1e293b"],
            "line-width": ["coalesce", ["get", "stroke-width"], 2],
            "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
          },
          metadata: { "jarrett:kind": "stations-outline", "jarrett:band": null },
        }
      );
      overLabels.push(
        makeShieldLayer("jarrett-shields-all", null, 10, null, null),
        ...makeLabelLayers(
          "jarrett-labels-all",
          null,
          ["case", ["==", ["get", "is_hub"], true], LABEL_HUB_FONT_SIZE, LABEL_BASE_FONT_SIZE],
          null
        )
      );
    }

    return {
      version: 1,
      pmtiles: pmtilesRef,
      bounds: bounds || null,
      glyphs_fallback: DEFAULT_GLYPHS,
      interleave: { before_layer: null, hide_basemap_transit: true },
      bands: bandList,
      routes: routeCatalog || [],
      layers: { under_labels: underLabels, over_labels: overLabels },
      theme_overrides: {
        light: {
          routes: { "line-color": ["coalesce", ["get", "stroke"], "#2563eb"] },
          stop_dots: {
            "circle-color": STOP_DOT_LIGHT_FILL_COLOR,
            "circle-stroke-color": ["coalesce", ["get", "stroke"], "#2563eb"],
          },
          "stop_dots-outline": {
            "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
          },
          "stop_dots-fill": { "line-color": STOP_DOT_LIGHT_FILL_COLOR },
          "stations-fill": { "fill-color": "#ffffff" },
          "stations-outline": { "line-color": "#1e293b" },
          labels: { "text-color": "#0f172a", "text-halo-color": "#ffffff" },
        },
        dark: {
          routes: {
            "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#2563eb"],
          },
          stop_dots: {
            "circle-color": STOP_DOT_DARK_FILL_COLOR,
            "circle-stroke-color": [
              "coalesce",
              ["get", "stroke_dark"],
              ["get", "stroke"],
              "#2563eb",
            ],
          },
          "stop_dots-outline": {
            "line-color": [
              "coalesce",
              ["get", "stroke_dark"],
              ["get", "stroke"],
              "#2563eb",
            ],
          },
          "stop_dots-fill": { "line-color": STOP_DOT_DARK_FILL_COLOR },
          "stations-fill": { "fill-color": "#0f172a" },
          "stations-outline": { "line-color": "#e2e8f0" },
          labels: { "text-color": "#f1f5f9", "text-halo-color": "#0f172a" },
        },
      },
    };
  }

  function buildGeojsonOverlaySpec(bandName, bounds, referenceZoom = null, rotateShields = true) {
    const shieldAlignment = rotateShields ? "map" : "viewport";
    const refZoom = Number.isFinite(Number(referenceZoom)) && referenceZoom !== null
      ? Number(referenceZoom)
      : null;
    return {
      version: 1,
      bounds: bounds || null,
      glyphs_fallback: DEFAULT_GLYPHS,
      interleave: { before_layer: null, hide_basemap_transit: true },
      bands: bandName
        ? [{ name: bandName, min_zoom: 0, max_zoom: 24, reference_zoom: refZoom }]
        : [],
      routes: [],
      layers: {
        under_labels: [
          {
            id: "jarrett-routes-geojson",
            type: "line",
            source: "jarrett",
            layout: {
              "line-cap": "round",
              "line-join": "round",
              "line-sort-key": ["coalesce", ["get", "sort_key"], 0],
            },
            paint: {
              "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
              "line-width": ["coalesce", ["get", "stroke-width"], 3],
              "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
            },
            metadata: { "jarrett:kind": "routes", "jarrett:band": bandName || null },
          },
          {
            id: "jarrett-stop-dots-geojson",
            type: "circle",
            source: "jarrett",
            filter: ["all", ["==", ["get", "kind"], "stop_dot"], ["==", ["geometry-type"], "Point"]],
            paint: buildStopDotCirclePaint(
              buildStopDotBaseRadiusExpression(),
              STOP_DOT_RING_WIDTH_PX
            ),
            metadata: { "jarrett:kind": "stop_dots", "jarrett:band": bandName || null },
          },
          {
            id: "jarrett-stop-dots-pills-outline-geojson",
            type: "line",
            source: "jarrett",
            filter: [
              "all",
              ["==", ["get", "kind"], "stop_dot"],
              ["==", ["geometry-type"], "LineString"],
            ],
            layout: { "line-cap": "round", "line-join": "round" },
            paint: {
              "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
              "line-width": buildStopDotPillOuterWidthExpression(),
              "line-opacity": 1,
            },
            metadata: { "jarrett:kind": "stop_dots-outline", "jarrett:band": bandName || null },
          },
          {
            id: "jarrett-stop-dots-pills-fill-geojson",
            type: "line",
            source: "jarrett",
            filter: [
              "all",
              ["==", ["get", "kind"], "stop_dot"],
              ["==", ["geometry-type"], "LineString"],
            ],
            layout: { "line-cap": "round", "line-join": "round" },
            paint: {
              "line-color": STOP_DOT_LIGHT_FILL_COLOR,
              "line-width": buildStopDotPillInnerWidthExpression(),
              "line-opacity": 1,
            },
            metadata: { "jarrett:kind": "stop_dots-fill", "jarrett:band": bandName || null },
          },
          {
            id: "jarrett-stations-fill-geojson",
            type: "fill",
            source: "jarrett",
            paint: {
              "fill-color": ["coalesce", ["get", "fill"], "#ffffff"],
              "fill-opacity": ["coalesce", ["get", "fill-opacity"], 1],
            },
            metadata: { "jarrett:kind": "stations-fill", "jarrett:band": bandName || null },
          },
          {
            id: "jarrett-stations-outline-geojson",
            type: "line",
            source: "jarrett",
            layout: { "line-join": "round" },
            paint: {
              "line-color": ["coalesce", ["get", "stroke"], "#1e293b"],
              "line-width": ["coalesce", ["get", "stroke-width"], 2],
              "line-opacity": ["coalesce", ["get", "stroke-opacity"], 1],
            },
            metadata: { "jarrett:kind": "stations-outline", "jarrett:band": bandName || null },
          },
        ],
        over_labels: [
          {
            id: "jarrett-shields-geojson",
            type: "symbol",
            source: "jarrett",
            layout: {
              "symbol-placement": "line",
              "symbol-spacing": DEFAULT_SHIELD_SPACING_PX,
              "symbol-sort-key": ["coalesce", ["get", "sort_key"], 0],
              "icon-image": window.JarrettOverlay.SHIELD_SPRITE_ID,
              "icon-text-fit": "both",
              "icon-text-fit-padding": [2, 4, 2, 4],
              "icon-rotation-alignment": shieldAlignment,
              "icon-keep-upright": rotateShields,
              "icon-pitch-alignment": "viewport",
              "icon-allow-overlap": false,
              "icon-ignore-placement": false,
              "icon-padding": 2,
              "text-field": ["coalesce", ["get", "label"], ["get", "route"], ""],
              "text-font": ["Noto Sans Bold"],
              "text-size": 10,
              "text-rotation-alignment": shieldAlignment,
              "text-pitch-alignment": "viewport",
              "text-allow-overlap": false,
              "text-ignore-placement": false,
              "text-keep-upright": true,
            },
            paint: {
              "icon-color": ["coalesce", ["get", "color"], "#2563eb"],
              "icon-halo-color": "#ffffff",
              "icon-halo-width": 1,
              "text-color": ["coalesce", ["get", "text_color"], "#ffffff"],
            },
            metadata: { "jarrett:kind": "shields", "jarrett:band": bandName || null },
          },
          ...makeLabelLayers(
            "jarrett-labels-geojson",
            bandName || null,
            ["case", ["==", ["get", "is_hub"], true], LABEL_HUB_FONT_SIZE, LABEL_BASE_FONT_SIZE],
            null,
            null,
            null
          ),
        ],
      },
      theme_overrides: {
        light: {
          routes: { "line-color": ["coalesce", ["get", "stroke"], "#2563eb"] },
          stop_dots: {
            "circle-color": STOP_DOT_LIGHT_FILL_COLOR,
            "circle-stroke-color": ["coalesce", ["get", "stroke"], "#2563eb"],
          },
          "stop_dots-outline": {
            "line-color": ["coalesce", ["get", "stroke"], "#2563eb"],
          },
          "stop_dots-fill": { "line-color": STOP_DOT_LIGHT_FILL_COLOR },
          "stations-fill": { "fill-color": "#ffffff" },
          "stations-outline": { "line-color": "#1e293b" },
          labels: { "text-color": "#0f172a", "text-halo-color": "#ffffff" },
        },
        dark: {
          routes: {
            "line-color": ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#2563eb"],
          },
          stop_dots: {
            "circle-color": STOP_DOT_DARK_FILL_COLOR,
            "circle-stroke-color": [
              "coalesce",
              ["get", "stroke_dark"],
              ["get", "stroke"],
              "#2563eb",
            ],
          },
          "stop_dots-outline": {
            "line-color": [
              "coalesce",
              ["get", "stroke_dark"],
              ["get", "stroke"],
              "#2563eb",
            ],
          },
          "stop_dots-fill": { "line-color": STOP_DOT_DARK_FILL_COLOR },
          "stations-fill": { "fill-color": "#0f172a" },
          "stations-outline": { "line-color": "#e2e8f0" },
          labels: { "text-color": "#f1f5f9", "text-halo-color": "#0f172a" },
        },
      },
    };
  }

  function inferFeatureKind(feature) {
    const props = (feature && feature.properties) || {};
    const geomType = feature && feature.geometry ? feature.geometry.type : "";
    if (props.kind === "stop_dot") return "stop_dot";
    if (props.kind === "shield") return "shield";
    if (props.kind === "label" || (geomType === "Point" && props.station !== true)) return "label";
    if (props.kind === "station" || props.station === true) return "station";
    if (props.kind === "junction") return "junction";
    if (props.kind === "stroke") return "stroke";
    if (geomType === "Polygon" || geomType === "MultiPolygon") return "station";
    if (typeof props.junction === "boolean") return props.junction ? "junction" : "stroke";
    if ("angles" in props) return "junction";
    if (props.route === undefined || props.route === null || props.route === "") return "junction";
    return "stroke";
  }

  function getFeatureRoutesArray(props) {
    if (Array.isArray(props.routes)) return props.routes.map((r) => String(r));
    if (Array.isArray(props.station_routes)) return props.station_routes.map((r) => String(r));
    if (typeof props.routes_json === "string" && props.routes_json) {
      try {
        const parsed = JSON.parse(props.routes_json);
        if (Array.isArray(parsed)) return parsed.map((r) => String(r));
      } catch (_err) {
        // Ignore malformed JSON
      }
    }
    if (typeof props.routes_pipe === "string" && props.routes_pipe) {
      return props.routes_pipe.split("|").filter(Boolean);
    }
    return [];
  }

  function computeGeojsonBounds(fc) {
    let minLon = Infinity;
    let minLat = Infinity;
    let maxLon = -Infinity;
    let maxLat = -Infinity;

    function visit(coords) {
      if (!Array.isArray(coords) || !coords.length) return;
      if (typeof coords[0] === "number" && typeof coords[1] === "number") {
        const lon = coords[0];
        const lat = coords[1];
        if (Number.isFinite(lon) && Number.isFinite(lat)) {
          if (lon < minLon) minLon = lon;
          if (lat < minLat) minLat = lat;
          if (lon > maxLon) maxLon = lon;
          if (lat > maxLat) maxLat = lat;
        }
        return;
      }
      for (const child of coords) visit(child);
    }

    for (const f of fc.features || []) {
      if (f && f.geometry) visit(f.geometry.coordinates);
    }
    if (!Number.isFinite(minLon)) return null;
    return [minLon, minLat, maxLon, maxLat];
  }

  function normalizeGeojsonForMap(data) {
    const features = Array.isArray(data.features) ? data.features : [];
    const byUid = new Map();
    const outFeatures = [];
    const counts = new Map();
    const origColors = new Map();
    let junctionCount = 0;
    let stationCount = 0;
    let hasLabeledJunctions = false;

    features.forEach((origFeature, idx) => {
      if (!origFeature || !origFeature.geometry) return;
      const uid = `f${idx}`;
      const origProps = origFeature.properties || {};
      const kind = inferFeatureKind(origFeature);
      const isJunction = kind === "junction";
      const routeId =
        origProps.route !== undefined && origProps.route !== null && origProps.route !== ""
          ? String(origProps.route)
          : null;

      byUid.set(uid, {
        feature: origFeature,
        sourceLayer:
          kind === "station"
            ? "stations"
            : kind === "stop_dot"
              ? "stop_dots"
              : kind === "shield"
                ? "shields"
                : kind === "label"
                  ? "labels"
                  : "routes",
        kind,
      });

      const normProps = Object.assign({}, origProps, {
        _jarrett_uid: uid,
        kind,
        junction: isJunction,
      });

      if (kind === "station" || kind === "label") {
        if (kind === "station") stationCount += 1;
        normProps.routes_pipe = normProps.routes_pipe || pipeList(getFeatureRoutesArray(origProps));
      } else if (kind === "stop_dot") {
        const dotRoutes = getFeatureRoutesArray(origProps);
        normProps.routes_pipe =
          normProps.routes_pipe ||
          pipeList(dotRoutes.length ? dotRoutes : routeId !== null ? [routeId] : []);
      } else if (kind === "stroke" || kind === "junction") {
        if (isJunction) {
          junctionCount += 1;
          if (routeId !== null) hasLabeledJunctions = true;
        }
        if (routeId !== null) {
          counts.set(routeId, (counts.get(routeId) || 0) + 1);
          if (!origColors.has(routeId) && origProps.stroke) {
            origColors.set(routeId, String(origProps.stroke));
          }
        }
      }

      outFeatures.push({
        type: "Feature",
        geometry: origFeature.geometry,
        properties: normProps,
      });
    });


    const sortedIds = Array.from(counts.keys()).sort(naturalSort);
    const catalog = sortedIds.map((id) => ({
      route_id: id,
      route_short_name: id,
      color: origColors.get(id) || "#2563eb",
      count: counts.get(id) || 0,
    }));

    return {
      normalized: { type: "FeatureCollection", features: outFeatures },
      byUid,
      catalog,
      junctionCount,
      stationCount,
      hasLabeledJunctions,
      bounds: computeGeojsonBounds(data),
    };
  }

  function applyRouteCatalog(catalog, { preserveFilters = false } = {}) {
    const prevEnabled = new Set(state.enabledRoutes);
    const prevKnown = new Set(state.routes.map((r) => r.id));

    const entries = Array.isArray(catalog) ? catalog.slice() : [];
    entries.sort((a, b) => naturalSort(a.route_short_name || a.route_id, b.route_short_name || b.route_id));

    state.routeColorMap.clear();
    state.routes = entries.map((entry, idx) => {
      const id = String(entry.route_id);
      const shortName = String(entry.route_short_name || id);
      const distinctColor = ROUTE_PALETTE[idx % ROUTE_PALETTE.length];
      state.routeColorMap.set(id, distinctColor);
      return {
        id,
        shortName,
        color: distinctColor,
        originalColor: entry.color || distinctColor,
        count: Number.isFinite(Number(entry.count)) ? Number(entry.count) : null,
      };
    });

    if (preserveFilters && prevKnown.size > 0) {
      const nextEnabled = new Set();
      for (const r of state.routes) {
        if (!prevKnown.has(r.id) || prevEnabled.has(r.id)) {
          nextEnabled.add(r.id);
        }
      }
      state.enabledRoutes = nextEnabled;
    } else {
      state.enabledRoutes = new Set(state.routes.map((r) => r.id));
    }

    els.routeSummary.textContent = String(state.routes.length);
    renderRouteList();
  }

  function populateRoutesFromViewportFallback() {
    if (state.mode !== "pmtiles" || state.routes.length > 0 && !state.routesFromFallbackQuery) return;
    if (!map.getSource("jarrett")) return;

    let features = [];
    try {
      features = map.querySourceFeatures("jarrett", { sourceLayer: "routes" });
    } catch (_err) {
      return;
    }
    if (!features.length) return;

    const existing = new Map(
      state.routes.map((r) => [
        r.id,
        { route_id: r.id, route_short_name: r.shortName, color: r.originalColor },
      ])
    );
    let added = false;
    for (const f of features) {
      const props = f.properties || {};
      if (props.route === undefined || props.route === null || props.route === "") continue;
      const rid = String(props.route);
      if (!existing.has(rid)) {
        existing.set(rid, {
          route_id: rid,
          route_short_name: rid,
          color: props.stroke || "#2563eb",
        });
        added = true;
      }
    }
    if (added) {
      state.routesFromFallbackQuery = true;
      applyRouteCatalog(Array.from(existing.values()), { preserveFilters: true });
      applyDynamicLayerState();
    }
  }

  function getLayerKind(layer) {
    if (!layer) return "";
    return (layer.metadata && layer.metadata["jarrett:kind"]) || layer["source-layer"] || "";
  }

  function getTransitLayerIds() {
    return state.overlayLayers
      .map((l) => l.id)
      .filter((id) => Boolean(map.getLayer(id)));
  }

  function buildColorExpression(theme = state.theme) {
    const originalExpr =
      theme === "dark"
        ? ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#2563eb"]
        : ["coalesce", ["get", "stroke"], "#2563eb"];
    const junctionFallbackExpr =
      theme === "dark"
        ? ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#94a3b8"]
        : ["coalesce", ["get", "stroke"], "#94a3b8"];
    let baseExpr = originalExpr;

    if (state.colorMode === "route" && state.routeColorMap.size > 0) {
      const expr = ["match", ["to-string", ["coalesce", ["get", "route"], ""]]];
      for (const [rid, color] of state.routeColorMap.entries()) {
        expr.push(rid, color);
      }
      expr.push(originalExpr);
      baseExpr = expr;
    } else if (state.colorMode === "width") {
      baseExpr = [
        "step",
        ["coalesce", ["get", "stroke-width"], 3],
        "#64748b",
        3,
        "#2563eb",
        4,
        "#ea580c",
        6,
        "#dc2626",
      ];
    }

    if (state.legacyJunctionColors) {
      return [
        "case",
        ["==", ["get", "junction"], true],
        [
          "case",
          ["==", ["downcase", ["coalesce", ["get", "stroke"], ""]], "#666666"],
          "#94a3b8",
          junctionFallbackExpr,
        ],
        baseExpr,
      ];
    }
    return baseExpr;
  }

  function wcagTextColor(hexColor) {
    const match = String(hexColor || "").trim().match(HEX_COLOR_RE);
    if (!match) return "#ffffff";
    const raw = match[1];
    const channels = [0, 2, 4].map((i) => parseInt(raw.slice(i, i + 2), 16) / 255);
    const lin = channels.map((c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
    const luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    return luminance > WCAG_LUMINANCE_THRESHOLD ? "#000000" : "#ffffff";
  }

  function buildShieldColorExpressions() {
    const fallbackIcon = ["coalesce", ["get", "color"], "#2563eb"];
    const fallbackText = ["coalesce", ["get", "text_color"], "#ffffff"];

    if (state.colorMode === "route" && state.routeColorMap.size > 0) {
      const iconExpr = ["match", ["to-string", ["coalesce", ["get", "route"], ""]]];
      const textExpr = ["match", ["to-string", ["coalesce", ["get", "route"], ""]]];
      for (const [rid, color] of state.routeColorMap.entries()) {
        iconExpr.push(rid, color);
        textExpr.push(rid, wcagTextColor(color));
      }
      iconExpr.push(fallbackIcon);
      textExpr.push(fallbackText);
      return { iconColor: iconExpr, textColor: textExpr };
    }

    return { iconColor: fallbackIcon, textColor: fallbackText };
  }

  function combineFilters(...clauses) {
    const active = clauses.filter(Boolean);
    if (!active.length) return null;
    if (active.length === 1) return active[0];
    return ["all", ...active];
  }

  function buildRouteMatchFilter(kind) {
    const total = state.routes.length;
    const enabled = Array.from(state.enabledRoutes);
    const allEnabled = total === 0 || enabled.length === total;

    if (kind === "routes") {
      const clauses = [];
      if (state.mode === "geojson") {
        clauses.push(["==", ["geometry-type"], "LineString"]);
        clauses.push(["!=", ["get", "kind"], "shield"]);
      }
      if (!state.showJunctions) {
        clauses.push(["!=", ["get", "junction"], true]);
        clauses.push(["!=", ["get", "kind"], "junction"]);
      }
      if (!allEnabled) {
        if (!enabled.length) {
          clauses.push(["==", ["coalesce", ["get", "route"], ""], ""]);
        } else {
          const matchRoute = ["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", enabled]];
          if (state.showJunctions) {
            clauses.push(["any", matchRoute, ["==", ["coalesce", ["get", "route"], ""], ""]]);
          } else {
            clauses.push(matchRoute);
          }
        }
      }
      return combineFilters(...clauses);
    }

    if (kind === "stations-fill" || kind === "stations-outline" || kind === "labels") {
      const clauses = [];
      if (state.mode === "geojson") {
        if (kind === "labels") {
          clauses.push([
            "all",
            ["==", ["geometry-type"], "Point"],
            ["any", ["==", ["get", "kind"], "label"], ["==", ["get", "kind"], "station"]],
          ]);
        } else {
          clauses.push([
            "all",
            ["==", ["geometry-type"], "Polygon"],
            ["any", ["==", ["get", "kind"], "station"], ["==", ["get", "station"], true]],
          ]);
        }
      }
      if (!allEnabled) {
        const emptyRoutes = ["==", ["coalesce", ["get", "routes_pipe"], ""], ""];
        if (!enabled.length) {
          clauses.push(emptyRoutes);
        } else {
          const matchers = enabled.map((rid) => [
            "in",
            `|${rid}|`,
            ["coalesce", ["get", "routes_pipe"], ""],
          ]);
          clauses.push(["any", emptyRoutes, ...matchers]);
        }
      }
      return combineFilters(...clauses);
    }

    if (kind === "stop_dots" || kind === "stop_dots-outline" || kind === "stop_dots-fill") {
      const clauses = [];
      if (state.mode === "geojson") {
        clauses.push(["==", ["get", "kind"], "stop_dot"]);
      }
      if (!allEnabled) {
        if (!enabled.length) {
          clauses.push(["==", 1, 0]);
        } else {
          const pipeMatchers = enabled.map((rid) => [
            "in",
            `|${rid}|`,
            ["coalesce", ["get", "routes_pipe"], ""],
          ]);
          clauses.push([
            "any",
            ...pipeMatchers,
            ["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", enabled]],
          ]);
        }
      }
      return combineFilters(...clauses);
    }

    if (kind === "shields") {
      const clauses = [];
      if (state.mode === "geojson") {
        clauses.push(["==", ["get", "kind"], "shield"]);
      }
      if (!allEnabled) {
        if (!enabled.length) {
          clauses.push(["==", 1, 0]);
        } else {
          clauses.push(["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", enabled]]);
        }
      }
      return combineFilters(...clauses);
    }

    return null;
  }

  // A merged Stop Dot takes its primary route's color. When the route filter hides that route,
  // use the color of a route that is still shown.
  function buildStopDotColorExpression(baseColor) {
    const byRoute = state.colorMode === "route" && state.routeColorMap.size > 0;
    let color = baseColor;
    if (byRoute) {
      color = ["match", ["to-string", ["coalesce", ["get", "route"], ""]]];
      for (const [rid, routeColor] of state.routeColorMap.entries()) {
        color.push(rid, routeColor);
      }
      color.push(baseColor);
    }
    const enabled = state.routes.filter((r) => state.enabledRoutes.has(r.id));
    if (!enabled.length || enabled.length === state.routes.length) return color;
    const expr = [
      "case",
      ["in", ["to-string", ["coalesce", ["get", "route"], ""]], ["literal", enabled.map((r) => r.id)]],
      color,
    ];
    for (const r of enabled) {
      const routeColor = byRoute ? r.color : r.originalColor;
      if (routeColor) {
        expr.push(["in", `|${r.id}|`, ["coalesce", ["get", "routes_pipe"], ""]], routeColor);
      }
    }
    // No shown route has a color of its own to fall back to.
    if (expr.length === 3) return color;
    expr.push(color);
    return expr;
  }

  function applyDynamicLayerState() {
    if (!map.isStyleLoaded() && !state.overlayLayers.length) return;
    const colorExpr = buildColorExpression();
    const shieldColors = buildShieldColorExpressions();

    for (const layer of state.overlayLayers) {
      if (!map.getLayer(layer.id)) continue;
      const kind = getLayerKind(layer);
      const baseFilter = layer.filter || null;
      const extraFilter = buildRouteMatchFilter(kind);
      const combined = combineFilters(baseFilter, extraFilter);
      try {
        map.setFilter(layer.id, combined);
      } catch (err) {
        console.warn(`setFilter failed on ${layer.id}:`, err);
      }

      if (kind === "routes") {
        const baseWidth = (layer.paint && layer.paint["line-width"]) || ["coalesce", ["get", "stroke-width"], 3];
        map.setPaintProperty(layer.id, "line-color", colorExpr);
        map.setPaintProperty(layer.id, "line-width", scaleWidthExpression(baseWidth, state.widthScale));
        map.setPaintProperty(layer.id, "line-opacity", [
          "max",
          0.05,
          ["min", 1, ["*", ["coalesce", ["get", "stroke-opacity"], 1], state.opacityScale]],
        ]);
      } else if (kind === "stop_dots") {
        const baseRadius = (layer.paint && layer.paint["circle-radius"]) || buildStopDotBaseRadiusExpression();
        const baseStrokeWidth = (layer.paint && layer.paint["circle-stroke-width"]) || STOP_DOT_RING_WIDTH_PX;
        const fillColor = state.theme === "dark" ? STOP_DOT_DARK_FILL_COLOR : STOP_DOT_LIGHT_FILL_COLOR;
        const baseStrokeColor =
          state.theme === "dark"
            ? ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#2563eb"]
            : ["coalesce", ["get", "stroke"], "#2563eb"];
        const strokeColor = buildStopDotColorExpression(baseStrokeColor);
        map.setPaintProperty(layer.id, "circle-color", fillColor);
        map.setPaintProperty(layer.id, "circle-stroke-color", strokeColor);
        map.setPaintProperty(layer.id, "circle-radius", scaleWidthExpression(baseRadius, state.widthScale));
        map.setPaintProperty(layer.id, "circle-stroke-width", scaleWidthExpression(baseStrokeWidth, state.widthScale));
        map.setPaintProperty(layer.id, "circle-opacity", state.opacityScale);
        map.setPaintProperty(layer.id, "circle-stroke-opacity", state.opacityScale);
      } else if (kind === "stop_dots-outline") {
        const baseWidth =
          (layer.paint && layer.paint["line-width"]) || buildStopDotPillOuterWidthExpression();
        const baseStrokeColor =
          state.theme === "dark"
            ? ["coalesce", ["get", "stroke_dark"], ["get", "stroke"], "#2563eb"]
            : ["coalesce", ["get", "stroke"], "#2563eb"];
        const strokeColor = buildStopDotColorExpression(baseStrokeColor);
        map.setPaintProperty(layer.id, "line-color", strokeColor);
        map.setPaintProperty(layer.id, "line-width", scaleWidthExpression(baseWidth, state.widthScale));
        map.setPaintProperty(layer.id, "line-opacity", state.opacityScale);
      } else if (kind === "stop_dots-fill") {
        const baseWidth =
          (layer.paint && layer.paint["line-width"]) || buildStopDotPillInnerWidthExpression();
        const fillColor = state.theme === "dark" ? STOP_DOT_DARK_FILL_COLOR : STOP_DOT_LIGHT_FILL_COLOR;
        map.setPaintProperty(layer.id, "line-color", fillColor);
        map.setPaintProperty(layer.id, "line-width", scaleWidthExpression(baseWidth, state.widthScale));
        map.setPaintProperty(layer.id, "line-opacity", state.opacityScale);
      } else if (kind === "stations-fill") {
        map.setLayoutProperty(layer.id, "visibility", state.showStations ? "visible" : "none");
        map.setPaintProperty(layer.id, "fill-opacity", [
          "max",
          0.05,
          ["min", 1, ["*", ["coalesce", ["get", "fill-opacity"], 1], state.opacityScale]],
        ]);
      } else if (kind === "stations-outline") {
        const baseWidth = (layer.paint && layer.paint["line-width"]) || ["coalesce", ["get", "stroke-width"], 2];
        map.setLayoutProperty(layer.id, "visibility", state.showStations ? "visible" : "none");
        map.setPaintProperty(layer.id, "line-width", scaleWidthExpression(baseWidth, Math.sqrt(state.widthScale)));
        map.setPaintProperty(layer.id, "line-opacity", [
          "max",
          0.05,
          ["min", 1, ["*", ["coalesce", ["get", "stroke-opacity"], 1], state.opacityScale]],
        ]);
      } else if (kind === "labels") {
        map.setLayoutProperty(layer.id, "visibility", state.showLabels ? "visible" : "none");
        map.setPaintProperty(layer.id, "text-opacity", state.opacityScale);
      } else if (kind === "shields") {
        map.setLayoutProperty(layer.id, "visibility", state.showShields ? "visible" : "none");
        map.setPaintProperty(layer.id, "icon-color", shieldColors.iconColor);
        map.setPaintProperty(layer.id, "text-color", shieldColors.textColor);
        map.setPaintProperty(layer.id, "icon-opacity", state.opacityScale);
        map.setPaintProperty(layer.id, "text-opacity", state.opacityScale);
      }
    }
  }

  function ensureRuntimeLayers() {
    const emptyFC = { type: "FeatureCollection", features: [] };

    if (!map.getSource(RUNTIME_SOURCES.issues)) {
      map.addSource(RUNTIME_SOURCES.issues, { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "jarrett-issues-fill",
        type: "fill",
        source: RUNTIME_SOURCES.issues,
        paint: {
          "fill-color": ["get", "color"],
          "fill-opacity": 0.1,
        },
      });
      map.addLayer({
        id: "jarrett-issues-outline",
        type: "line",
        source: RUNTIME_SOURCES.issues,
        filter: ["!=", ["get", "status"], "accepted"],
        paint: {
          "line-color": ["get", "color"],
          "line-width": 2,
        },
      });
      map.addLayer({
        id: "jarrett-issues-outline-accepted",
        type: "line",
        source: RUNTIME_SOURCES.issues,
        filter: ["==", ["get", "status"], "accepted"],
        paint: {
          "line-color": ["get", "color"],
          "line-width": 2,
          "line-dasharray": [4, 4],
        },
      });
    }

    if (!map.getSource(RUNTIME_SOURCES.selectedIssue)) {
      map.addSource(RUNTIME_SOURCES.selectedIssue, { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "jarrett-selected-issue-fill",
        type: "fill",
        source: RUNTIME_SOURCES.selectedIssue,
        paint: {
          "fill-color": ["get", "color"],
          "fill-opacity": 0.16,
        },
      });
      map.addLayer({
        id: "jarrett-selected-issue-outline",
        type: "line",
        source: RUNTIME_SOURCES.selectedIssue,
        paint: {
          "line-color": ["get", "color"],
          "line-width": 3.5,
        },
      });
    }

    if (!map.getSource(RUNTIME_SOURCES.draftBbox)) {
      map.addSource(RUNTIME_SOURCES.draftBbox, { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "jarrett-draft-bbox-fill",
        type: "fill",
        source: RUNTIME_SOURCES.draftBbox,
        paint: { "fill-color": "#fb923c", "fill-opacity": 0.16 },
      });
      map.addLayer({
        id: "jarrett-draft-bbox-outline",
        type: "line",
        source: RUNTIME_SOURCES.draftBbox,
        paint: { "line-color": "#ea580c", "line-width": 2.5, "line-dasharray": [6, 4] },
      });
    }

    if (!map.getSource(RUNTIME_SOURCES.highlight)) {
      map.addSource(RUNTIME_SOURCES.highlight, { type: "geojson", data: emptyFC });
      map.addLayer({
        id: "jarrett-highlight-line",
        type: "line",
        source: RUNTIME_SOURCES.highlight,
        filter: ["in", ["geometry-type"], ["literal", ["LineString", "MultiLineString"]]],
        layout: { "line-cap": "round", "line-join": "round" },
        paint: {
          "line-color": "#facc15",
          "line-width": 8,
          "line-opacity": 0.92,
        },
      });
      map.addLayer({
        id: "jarrett-highlight-polygon",
        type: "line",
        source: RUNTIME_SOURCES.highlight,
        filter: ["in", ["geometry-type"], ["literal", ["Polygon", "MultiPolygon"]]],
        paint: {
          "line-color": "#facc15",
          "line-width": 4.5,
          "line-opacity": 0.95,
        },
      });
      map.addLayer({
        id: "jarrett-highlight-point",
        type: "circle",
        source: RUNTIME_SOURCES.highlight,
        filter: ["in", ["geometry-type"], ["literal", ["Point", "MultiPoint"]]],
        paint: {
          "circle-radius": 9,
          "circle-color": "#2563eb",
          "circle-stroke-color": "#facc15",
          "circle-stroke-width": 3,
        },
      });
    }
  }

  function bboxToPolygonFeature(bbox, props = {}) {
    if (!Array.isArray(bbox) || bbox.length !== 4) return null;
    const [w, s, e, n] = bbox.map(Number);
    if (![w, s, e, n].every(Number.isFinite)) return null;
    return {
      type: "Feature",
      properties: props,
      geometry: {
        type: "Polygon",
        coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
      },
    };
  }

  function setGeojsonSourceData(sourceId, data) {
    const src = map.getSource(sourceId);
    if (src && typeof src.setData === "function") {
      src.setData(data);
    }
  }

  function updateHighlightSource() {
    const fc = state.highlightFeature
      ? { type: "FeatureCollection", features: [state.highlightFeature] }
      : { type: "FeatureCollection", features: [] };
    setGeojsonSourceData(RUNTIME_SOURCES.highlight, fc);
  }

  async function rebuildComposedStyle({ fitBounds = false } = {}) {
    if (!state.overlaySpec) return;
    const gen = ++state.styleGen;
    const { style: basemapStyle, theme } = await resolveBasemapStyle(state.basemapKey);
    if (gen !== state.styleGen) return;
    state.theme = theme;

    const composeOpts = {
      theme,
      hideBasemapTransit: state.hideBasemapTransit,
    };
    if (state.mode === "geojson") {
      composeOpts.geojsonData = state.geojsonNormalized || { type: "FeatureCollection", features: [] };
    } else {
      composeOpts.pmtilesUrl = state.pmtilesUrl;
    }

    const composed = window.JarrettOverlay.composeStyle(
      basemapStyle,
      state.overlaySpec,
      composeOpts
    );

    const groups = state.overlaySpec.layers || {};
    state.overlayLayers = [
      ...(Array.isArray(groups.under_labels) ? groups.under_labels : []),
      ...(Array.isArray(groups.over_labels) ? groups.over_labels : []),
    ];

    els.mapEl.style.background =
      theme === "dark" ? "#0f172a" : state.basemapKey === "none" ? "#ffffff" : "#eef2f6";

    map.once("style.load", () => {
      if (gen !== state.styleGen) return;
      try {
        window.JarrettOverlay.registerShieldSprite(map);
      } catch (err) {
        console.warn("Could not register shield sprite:", err);
      }
      ensureRuntimeLayers();
      applyDynamicLayerState();
      renderIssuesLayer();
      highlightSelectedIssue(state.issues.find((i) => i.id === state.selectedIssueId) || null);
      setDraftBbox(state.draftBbox);
      updateHighlightSource();
      updateZoomHud();
      if (fitBounds) {
        fitToData();
      }
    });

    map.setStyle(composed, { diff: false });
  }

  function fitToData() {
    const b = state.dataBounds;
    if (!Array.isArray(b) || b.length !== 4 || !b.every(Number.isFinite)) return;
    map.fitBounds(
      [[b[0], b[1]], [b[2], b[3]]],
      { padding: 28, maxZoom: 16, duration: 250 }
    );
  }

  function renderRouteList() {
    const query = els.routeSearchInput.value.trim().toLowerCase();
    const frag = document.createDocumentFragment();

    for (const route of state.routes) {
      const displayLabel =
        route.shortName && route.shortName !== route.id
          ? `Route ${route.shortName} (${route.id})`
          : `Route ${route.shortName || route.id}`;
      if (
        query &&
        !route.id.toLowerCase().includes(query) &&
        !(route.shortName || "").toLowerCase().includes(query)
      ) {
        continue;
      }

      const item = document.createElement("div");
      item.className = "route-item";
      item.setAttribute("role", "listitem");

      const left = document.createElement("label");
      left.className = "route-item-left";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = state.enabledRoutes.has(route.id);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          state.enabledRoutes.add(route.id);
        } else {
          state.enabledRoutes.delete(route.id);
        }
        applyDynamicLayerState();
      });

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.backgroundColor =
        state.colorMode === "route" ? route.color : route.originalColor;

      const name = document.createElement("span");
      name.className = "route-name";
      name.textContent = displayLabel;

      left.append(checkbox, swatch, name);

      if (route.count !== null) {
        const count = document.createElement("span");
        count.className = "route-count";
        count.textContent = String(route.count);
        left.append(count);
      }

      const soloBtn = document.createElement("button");
      soloBtn.type = "button";
      soloBtn.className = "solo-btn";
      soloBtn.title = `Show only ${displayLabel}`;
      soloBtn.textContent = "only";
      soloBtn.addEventListener("click", () => {
        state.enabledRoutes = new Set([route.id]);
        if (!state.hasLabeledJunctions) {
          state.showJunctions = false;
          els.showJunctionsCheckbox.checked = false;
        }
        renderRouteList();
        applyDynamicLayerState();
      });

      item.append(left, soloBtn);
      frag.appendChild(item);
    }

    els.routeList.innerHTML = "";
    if (!frag.childNodes.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.style.padding = "8px";
      empty.textContent = state.routes.length
        ? "No routes match filter."
        : state.mode === "pmtiles"
          ? "Zoom/pan to discover routes (no embedded catalog)."
          : "No route properties found.";
      els.routeList.appendChild(empty);
    } else {
      els.routeList.appendChild(frag);
    }
  }

  function updateSidebarCounts() {
    if (state.mode === "geojson") {
      els.junctionCount.textContent = String(state.junctionCount);
      els.stationCount.textContent = String(state.stationCount);
      els.junctionCountWrap.classList.remove("hidden");
      els.stationCountWrap.classList.remove("hidden");
    } else {
      els.junctionCountWrap.classList.add("hidden");
      els.stationCountWrap.classList.add("hidden");
    }
  }

  function countVertices(geometry) {
    if (!geometry || !geometry.coordinates) return 0;
    const coords = geometry.coordinates;
    switch (geometry.type) {
      case "Point":
        return 1;
      case "MultiPoint":
      case "LineString":
        return coords.length;
      case "MultiLineString":
      case "Polygon":
        return coords.reduce((sum, part) => sum + part.length, 0);
      case "MultiPolygon":
        return coords.reduce(
          (sum, poly) => sum + poly.reduce((s, ring) => s + ring.length, 0),
          0
        );
      default:
        return 0;
    }
  }

  function getMatchDisplayInfo(match) {
    const props = match.properties || {};
    const sourceLayer = match.sourceLayer || "unknown";
    const kind =
      sourceLayer === "labels"
        ? "label"
        : sourceLayer === "stop_dots"
          ? "stop_dot"
          : props.kind ||
            (sourceLayer === "stations"
              ? "station"
              : sourceLayer === "shields"
                ? "shield"
                : props.junction
                  ? "junction"
                  : "stroke");
    const route = props.route !== undefined && props.route !== null && props.route !== "" ? String(props.route) : null;

    let title;
    if (sourceLayer === "labels" || kind === "label") {
      title = props.name || "Station Label";
    } else if (sourceLayer === "stop_dots" || kind === "stop_dot") {
      title = props.stop_name || "Stop Dot";
    } else if (sourceLayer === "stations" || kind === "station") {
      title = props.name || "Station";
    } else if (sourceLayer === "shields" || kind === "shield") {
      title = `Shield ${props.label || route || ""}`.trim();
    } else if (route !== null) {
      title = kind === "junction" || props.junction === true ? `Route ${route} (Curve)` : `Route ${route}`;
    } else {
      title = props.name || match.geometry?.type || "Feature";
    }
    return { title, sourceLayer, kind, route };
  }

  function deduplicateMatches(rawFeatures) {
    const seen = new Set();
    const results = [];

    for (const f of rawFeatures) {
      const props = f.properties || {};
      let resolvedFeature = f;
      let sourceLayer = f.sourceLayer || (f.layer && f.layer["source-layer"]) || "";

      if (state.mode === "geojson" && props._jarrett_uid && state.geojsonFeaturesByUid.has(props._jarrett_uid)) {
        const stored = state.geojsonFeaturesByUid.get(props._jarrett_uid);
        resolvedFeature = stored.feature;
        sourceLayer = stored.sourceLayer;
      } else if (!sourceLayer && f.layer && f.layer.metadata) {
        const k = f.layer.metadata["jarrett:kind"] || "";
        sourceLayer = k.startsWith("stations")
          ? "stations"
          : k.startsWith("stop_dots")
            ? "stop_dots"
            : k;
      }

      const rProps = resolvedFeature.properties || {};
      const dedupKey =
        state.mode === "geojson" && props._jarrett_uid
          ? props._jarrett_uid
          : [
              sourceLayer,
              rProps.kind || "",
              rProps.band || "",
              rProps.route || "",
              rProps.routes_pipe || "",
              rProps.name || "",
              rProps.stop_name || "",
              rProps.label || "",
              rProps.angles || "",
              rProps.interline || "",
            ].join("|");

      if (seen.has(dedupKey)) continue;
      seen.add(dedupKey);
      results.push({
        sourceLayer: sourceLayer || "routes",
        geometry: resolvedFeature.geometry,
        properties: rProps,
      });
    }
    return results;
  }

  function renderInspectorDetail(index) {
    const match = state.inspectedMatches[index];
    if (!match) return;
    state.inspectedIndex = index;

    const info = getMatchDisplayInfo(match);
    els.inspectorTitle.textContent = info.title;
    state.highlightFeature = {
      type: "Feature",
      geometry: match.geometry,
      properties: {},
    };
    updateHighlightSource();

    // Overlapping-feature picker
    if (state.inspectedMatches.length > 1) {
      els.inspectorPicker.innerHTML = "";
      const label = document.createElement("div");
      label.className = "inspector-picker-label";
      label.textContent = `${state.inspectedMatches.length} overlapping features`;
      els.inspectorPicker.appendChild(label);

      state.inspectedMatches.forEach((candidate, idx) => {
        const cInfo = getMatchDisplayInfo(candidate);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "inspector-picker-btn";
        btn.setAttribute("role", "option");
        btn.setAttribute("aria-selected", String(idx === index));
        if (idx === index) btn.classList.add("active");

        const titleSpan = document.createElement("span");
        titleSpan.textContent = cInfo.title;
        const layerSpan = document.createElement("span");
        layerSpan.className = "inspector-picker-layer";
        layerSpan.textContent = cInfo.sourceLayer;
        btn.append(titleSpan, layerSpan);
        btn.addEventListener("click", () => renderInspectorDetail(idx));
        els.inspectorPicker.appendChild(btn);
      });
      els.inspectorPicker.classList.remove("hidden");
    } else {
      els.inspectorPicker.classList.add("hidden");
    }

    const props = match.properties || {};
    const rows = [
      ["Source Layer", info.sourceLayer],
      ["Band", props.band ? String(props.band) : getActiveBandName() || "(single-scale)"],
      ["Geometry", match.geometry?.type || "Unknown"],
    ];
    if (state.mode === "geojson") {
      rows.push(["Vertices", String(countVertices(match.geometry))]);
    }

    for (const [key, value] of Object.entries(props)) {
      if (key === "_jarrett_uid") continue;
      let displayVal;
      if (typeof value === "object" && value !== null) {
        displayVal = JSON.stringify(value);
      } else if (typeof value === "string" && key.endsWith("_json")) {
        try {
          displayVal = JSON.stringify(JSON.parse(value));
        } catch (_err) {
          displayVal = value;
        }
      } else {
        displayVal = String(value);
      }
      rows.push([key, displayVal]);
    }

    const table = document.createElement("table");
    table.className = "prop-table";
    const tbody = document.createElement("tbody");
    for (const [k, v] of rows) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = k;
      const td = document.createElement("td");
      td.textContent = v;
      tr.append(th, td);
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    els.inspectorBody.innerHTML = "";
    els.inspectorBody.appendChild(table);
    els.inspector.classList.remove("hidden");
  }

  function hideInspector() {
    state.inspectedMatches = [];
    state.highlightFeature = null;
    updateHighlightSource();
    els.inspector.classList.add("hidden");
  }

  function queryTransitFeaturesAt(point, tol = CLICK_TOLERANCE_PX) {
    const layers = getTransitLayerIds();
    if (!layers.length) return [];
    const bbox = [
      [point.x - tol, point.y - tol],
      [point.x + tol, point.y + tol],
    ];
    try {
      return deduplicateMatches(map.queryRenderedFeatures(bbox, { layers }));
    } catch (_err) {
      return [];
    }
  }

  function hideTooltip() {
    els.mapTooltip.classList.add("hidden");
  }

  function updateTooltip(point, match) {
    const info = getMatchDisplayInfo(match);
    const props = match.properties || {};
    let sub = "";
    if (info.sourceLayer === "stations" || info.sourceLayer === "labels") {
      const routes = getFeatureRoutesArray(props);
      if (routes.length) sub = `Routes: ${routes.join(", ")}`;
    } else if (info.sourceLayer === "stop_dots" || info.kind === "stop_dot") {
      const routes = getFeatureRoutesArray(props);
      if (routes.length > 1) {
        sub = `Routes: ${routes.join(", ")}`;
      } else if (routes.length === 1) {
        sub = `Route: ${routes[0]}`;
      } else if (info.route !== null) {
        sub = `Route: ${info.route}`;
      }
    } else if (props.route_long_name) {
      sub = String(props.route_long_name);
    } else if (props.band) {
      sub = `Band: ${props.band}`;
    }
    els.mapTooltip.innerHTML =
      `<div class="map-tooltip-title">${escapeHtml(info.title)}</div>` +
      (sub ? `<div class="map-tooltip-sub">${escapeHtml(sub)}</div>` : "");
    els.mapTooltip.style.left = `${point.x}px`;
    els.mapTooltip.style.top = `${point.y}px`;
    els.mapTooltip.classList.remove("hidden");
  }

  async function applyLoadedPmtiles({
    pmtilesUrl,
    pmtilesArchive,
    overlaySpec,
    label,
    sizeBytes,
    fitBounds,
    preserveFilters,
  }) {
    state.mode = "pmtiles";
    state.geojsonNormalized = null;
    state.geojsonFeaturesByUid.clear();
    state.geojsonBand = null;
    state.pmtilesUrl = pmtilesUrl;

    let archiveMeta = null;
    let header = null;
    try {
      [archiveMeta, header] = await Promise.all([
        pmtilesArchive.getMetadata().catch(() => null),
        pmtilesArchive.getHeader().catch(() => null),
      ]);
    } catch (_err) {
      // Non-fatal fallback
    }

    const jarrettMeta = archiveMeta && archiveMeta.jarrett ? archiveMeta.jarrett : {};
    const headerBounds =
      header &&
      [header.minLon, header.minLat, header.maxLon, header.maxLat].every(Number.isFinite) &&
      header.maxLon > header.minLon
        ? [header.minLon, header.minLat, header.maxLon, header.maxLat]
        : null;

    state.pmtilesMaxZoom =
      header && Number.isFinite(Number(header.maxZoom)) ? Number(header.maxZoom) : null;

    const bands =
      (Array.isArray(jarrettMeta.bands) && jarrettMeta.bands.length && jarrettMeta.bands) ||
      (overlaySpec && Array.isArray(overlaySpec.bands) && overlaySpec.bands.length && overlaySpec.bands) ||
      [];
    state.bands = bands;

    const catalog =
      (Array.isArray(jarrettMeta.routes) && jarrettMeta.routes.length && jarrettMeta.routes) ||
      (overlaySpec && Array.isArray(overlaySpec.routes) && overlaySpec.routes.length && overlaySpec.routes) ||
      [];

    state.dataBounds = (overlaySpec && overlaySpec.bounds) || headerBounds || null;
    state.overlaySpec = overlaySpec || synthesizeOverlaySpecFromBands(bands, catalog, state.dataBounds, pmtilesUrl);
    state.hasLabeledJunctions = true;
    state.routesFromFallbackQuery = false;

    hideInspector();
    updateSidebarCounts();
    applyRouteCatalog(catalog, { preserveFilters });

    const metaParts = ["PMTiles"];
    if (bands.length) metaParts.push(`${bands.length} bands`);
    if (catalog.length) metaParts.push(`${catalog.length} routes`);
    if (sizeBytes) metaParts.push(formatBytes(sizeBytes));
    els.fileTitle.textContent = label;
    els.fileMeta.textContent = metaParts.join(" · ");

    await rebuildComposedStyle({ fitBounds });
  }

  async function applyLoadedGeoJSON(data, label, sizeBytes, fitBounds, preserveFilters = false) {
    if (!data || (data.type !== "FeatureCollection" && data.type !== "Feature")) {
      throw new Error("File is not a valid GeoJSON FeatureCollection or Feature.");
    }
    const fc = data.type === "Feature" ? { type: "FeatureCollection", features: [data] } : data;
    const processed = normalizeGeojsonForMap(fc);

    state.mode = "geojson";
    state.pmtilesUrl = null;
    state.pmtilesMaxZoom = null;
    state.geojsonNormalized = processed.normalized;
    state.geojsonFeaturesByUid = processed.byUid;
    state.junctionCount = processed.junctionCount;
    state.stationCount = processed.stationCount;
    state.hasLabeledJunctions = processed.hasLabeledJunctions;
    state.dataBounds = processed.bounds;

    const jarrettMeta = fc.jarrett || {};
    state.geojsonBand = jarrettMeta.band || null;
    state.bands = jarrettMeta.band
      ? [
          {
            name: String(jarrettMeta.band),
            min_zoom: 0,
            max_zoom: 24,
            reference_zoom: jarrettMeta.reference_zoom ?? null,
          },
        ]
      : [];

    state.overlaySpec = buildGeojsonOverlaySpec(
      state.geojsonBand,
      processed.bounds,
      jarrettMeta.reference_zoom ?? null,
      jarrettMeta.shield_rotate !== false
    );
    state.routesFromFallbackQuery = false;

    hideInspector();
    updateSidebarCounts();
    applyRouteCatalog(processed.catalog, { preserveFilters });

    const featureCount = processed.normalized.features.length;
    els.fileTitle.textContent = label;
    els.fileMeta.textContent = `${featureCount.toLocaleString()} features${sizeBytes ? ` · ${formatBytes(sizeBytes)}` : ""}`;

    await rebuildComposedStyle({ fitBounds });
  }

  async function loadFromServer({ fitBounds = true, silent = false, preserveFilters = false } = {}) {
    state.usingLocalDrop = false;
    els.localOverrideBanner.classList.add("hidden");
    if (!silent) {
      showToast("Loading map…", false, 0);
    }

    try {
      const metaRes = await fetch("/api/meta", { cache: "no-store" });
      const meta = await metaRes.json();

      state.cartoKeyConfigured = Boolean(meta.carto_key_configured);
      state.currentMapId = meta.map_id || meta.name || "";
      state.currentConfig = meta.config || null;
      state.currentGeojson = meta.geojson || (meta.mode === "geojson" ? meta.name : null);
      updateBasemapOptions();

      if (!meta.exists) {
        els.fileTitle.textContent = meta.name || "Missing file";
        els.fileMeta.textContent = meta.path || "File not found";
        showToast(`File not found: ${meta.path}`, true, 6000);
        return;
      }

      const revision = meta.etag || String(meta.mtime || Date.now());
      state.lastRevision = revision;

      if (meta.mode === "pmtiles") {
        const pmtilesUrl = `${window.location.origin}${meta.pmtiles_url || "/api/pmtiles"}?v=${encodeURIComponent(revision)}`;
        let overlaySpec = null;
        if (meta.overlay_exists && meta.overlay_url) {
          const ovRes = await fetch(`${meta.overlay_url}?v=${encodeURIComponent(revision)}`, {
            cache: "no-store",
          });
          if (ovRes.ok) {
            overlaySpec = await ovRes.json();
          }
        }
        const archive = new window.pmtiles.PMTiles(pmtilesUrl);
        pmtilesProtocol.add(archive);

        await applyLoadedPmtiles({
          pmtilesUrl,
          pmtilesArchive: archive,
          overlaySpec,
          label: meta.name,
          sizeBytes: meta.size_bytes,
          fitBounds,
          preserveFilters,
        });
        if (!silent) {
          showToast(`Loaded ${meta.name}`);
        }
      } else {
        const geoRes = await fetch("/api/geojson", { cache: "no-store" });
        if (!geoRes.ok) {
          const err = await geoRes.json().catch(() => ({ error: geoRes.statusText }));
          throw new Error(err.error || `HTTP ${geoRes.status}`);
        }
        const data = await geoRes.json();
        await applyLoadedGeoJSON(data, meta.name, meta.size_bytes, fitBounds, preserveFilters);
        if (!silent) {
          showToast(`Loaded ${meta.name} (${(data.features || []).length.toLocaleString()} features)`);
        }
      }

      if (state.issues.length) {
        renderIssueList();
        renderIssuesLayer();
      }
    } catch (err) {
      console.error(err);
      showToast(`Failed to load map: ${err.message}`, true, 6000);
    }
  }

  async function pollForChanges() {
    if (state.usingLocalDrop) return;
    try {
      const res = await fetch("/api/meta", { cache: "no-store" });
      if (!res.ok) return;
      const meta = await res.json();
      const revision = meta.etag || String(meta.mtime || "");
      if (meta.exists && revision && revision !== state.lastRevision) {
        await loadFromServer({ fitBounds: false, silent: false, preserveFilters: true });
      }
    } catch (_err) {
      // Ignore transient polling errors
    }
  }

  // Event wiring: display controls
  els.basemapSelect.addEventListener("change", () => {
    state.basemapKey = els.basemapSelect.value;
    rebuildComposedStyle({ fitBounds: false });
  });

  els.colorModeSelect.addEventListener("change", () => {
    state.colorMode = els.colorModeSelect.value;
    renderRouteList();
    applyDynamicLayerState();
  });

  els.legacyJunctionColorsCheckbox.addEventListener("change", () => {
    state.legacyJunctionColors = els.legacyJunctionColorsCheckbox.checked;
    applyDynamicLayerState();
  });

  els.showBasemapTransitCheckbox.addEventListener("change", () => {
    state.hideBasemapTransit = !els.showBasemapTransitCheckbox.checked;
    rebuildComposedStyle({ fitBounds: false });
  });

  els.widthScaleInput.addEventListener("input", () => {
    state.widthScale = parseFloat(els.widthScaleInput.value);
    els.widthScaleValue.textContent = `${state.widthScale.toFixed(1)}×`;
    applyDynamicLayerState();
  });

  els.opacityInput.addEventListener("input", () => {
    state.opacityScale = parseFloat(els.opacityInput.value);
    els.opacityValue.textContent = `${Math.round(state.opacityScale * 100)}%`;
    applyDynamicLayerState();
  });

  els.fitBtn.addEventListener("click", fitToData);
  els.reloadBtn.addEventListener("click", () =>
    loadFromServer({ fitBounds: false, preserveFilters: true })
  );
  els.resetServerFileBtn.addEventListener("click", () =>
    loadFromServer({ fitBounds: true, preserveFilters: false })
  );

  els.autoReloadCheckbox.addEventListener("change", () => {
    clearInterval(state.autoReloadTimer);
    if (els.autoReloadCheckbox.checked) {
      state.autoReloadTimer = setInterval(pollForChanges, 2000);
      showToast("Auto-reload enabled (polling every 2s)");
    } else {
      state.autoReloadTimer = null;
    }
  });

  els.selectAllBtn.addEventListener("click", () => {
    state.enabledRoutes = new Set(state.routes.map((r) => r.id));
    state.showJunctions = true;
    els.showJunctionsCheckbox.checked = true;
    renderRouteList();
    applyDynamicLayerState();
  });

  els.selectNoneBtn.addEventListener("click", () => {
    state.enabledRoutes.clear();
    state.showJunctions = false;
    els.showJunctionsCheckbox.checked = false;
    renderRouteList();
    applyDynamicLayerState();
  });

  els.showJunctionsCheckbox.addEventListener("change", () => {
    state.showJunctions = els.showJunctionsCheckbox.checked;
    applyDynamicLayerState();
  });

  els.showStationsCheckbox.addEventListener("change", () => {
    state.showStations = els.showStationsCheckbox.checked;
    applyDynamicLayerState();
  });

  els.showLabelsCheckbox.addEventListener("change", () => {
    state.showLabels = els.showLabelsCheckbox.checked;
    applyDynamicLayerState();
  });

  els.showShieldsCheckbox.addEventListener("change", () => {
    state.showShields = els.showShieldsCheckbox.checked;
    applyDynamicLayerState();
  });

  els.routeSearchInput.addEventListener("input", renderRouteList);
  els.closeInspectorBtn.addEventListener("click", hideInspector);

  els.toggleSidebarBtn.addEventListener("click", () => {
    els.sidebar.classList.add("collapsed");
    els.expandSidebarBtn.classList.remove("hidden");
    els.zoomHud.classList.add("sidebar-collapsed");
    setTimeout(() => map.resize(), 50);
  });

  els.expandSidebarBtn.addEventListener("click", () => {
    els.sidebar.classList.remove("collapsed");
    els.expandSidebarBtn.classList.add("hidden");
    els.zoomHud.classList.remove("sidebar-collapsed");
    setTimeout(() => map.resize(), 50);
  });

  // Map viewport & interaction events
  map.on("zoom", updateZoomHud);
  map.on("moveend", () => {
    updateZoomHud();
    populateRoutesFromViewportFallback();
  });
  map.on("idle", populateRoutesFromViewportFallback);

  map.on("mousemove", (ev) => {
    if (state.isDrawingBbox) {
      hideTooltip();
      updateDraftBboxDrag(ev.lngLat);
      return;
    }
    const matches = queryTransitFeaturesAt(ev.point, 5);
    if (matches.length) {
      map.getCanvas().style.cursor = "pointer";
      updateTooltip(ev.point, matches[0]);
    } else {
      map.getCanvas().style.cursor = "";
      hideTooltip();
    }
  });

  map.on("mouseout", hideTooltip);

  map.on("click", (ev) => {
    if (state.isDrawingBbox) return;
    hideTooltip();

    const matches = queryTransitFeaturesAt(ev.point, CLICK_TOLERANCE_PX);
    if (matches.length) {
      state.inspectedMatches = matches;
      renderInspectorDetail(0);
      return;
    }

    // Check issue rectangles if no transit feature hit
    if (state.showIssuesOnMap && map.getLayer("jarrett-issues-fill")) {
      const issueHits = map.queryRenderedFeatures(ev.point, {
        layers: ["jarrett-issues-fill"],
      });
      if (issueHits.length && issueHits[0].properties?.id) {
        const hitIssue = state.issues.find((i) => i.id === issueHits[0].properties.id);
        if (hitIssue) {
          openIssueDetail(hitIssue, { zoomTo: false });
          return;
        }
      }
    }

    hideInspector();
  });

  // Drag & drop support for both .pmtiles and .geojson
  let dragDepth = 0;
  window.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    dragDepth += 1;
    els.dropOverlay.classList.remove("hidden");
  });

  window.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });

  window.addEventListener("dragleave", (ev) => {
    ev.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      els.dropOverlay.classList.add("hidden");
    }
  });

  window.addEventListener("drop", async (ev) => {
    ev.preventDefault();
    dragDepth = 0;
    els.dropOverlay.classList.add("hidden");

    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (!file) return;

    try {
      state.usingLocalDrop = true;
      state.currentMapId = file.name;
      state.currentConfig = null;
      els.localOverrideBanner.classList.remove("hidden");

      if (file.name.toLowerCase().endsWith(".pmtiles")) {
        state.localDropCounter += 1;
        state.currentGeojson = null;
        const baseSource = new window.pmtiles.FileSource(file);
        const uniqueKey = `local-${state.localDropCounter}-${file.name}`;
        const keyedSource = {
          getKey: () => uniqueKey,
          getBytes: (offset, length, signal, etag) =>
            baseSource.getBytes(offset, length, signal, etag),
        };
        const archive = new window.pmtiles.PMTiles(keyedSource);
        pmtilesProtocol.add(archive);

        await applyLoadedPmtiles({
          pmtilesUrl: `pmtiles://${uniqueKey}`,
          pmtilesArchive: archive,
          overlaySpec: null,
          label: file.name,
          sizeBytes: file.size,
          fitBounds: true,
          preserveFilters: false,
        });
        showToast(`Loaded dropped archive: ${file.name}`);
      } else {
        const text = await file.text();
        const parsed = JSON.parse(text);
        state.currentGeojson = file.name;
        await applyLoadedGeoJSON(parsed, file.name, file.size, true, false);
        showToast(`Loaded dropped file: ${file.name}`);
      }

      renderIssueList();
      renderIssuesLayer();
    } catch (err) {
      showToast(`Could not load ${file.name}: ${err.message}`, true, 5000);
    }
  });

  // ---------------------------------------------------------------------------
  // Map Issues: flagging, listing, filtering, map overlay, zoom/band restore
  // ---------------------------------------------------------------------------

  function switchSidebarTab(tabName) {
    const isIssues = tabName === "issues";
    els.tabBtnMap.classList.toggle("active", !isIssues);
    els.tabBtnMap.setAttribute("aria-selected", String(!isIssues));
    els.tabBtnIssues.classList.toggle("active", isIssues);
    els.tabBtnIssues.setAttribute("aria-selected", String(isIssues));
    els.tabMap.classList.toggle("hidden", isIssues);
    els.tabIssues.classList.toggle("hidden", !isIssues);
  }

  function statusClassName(status) {
    return `status-${String(status || "new").toLowerCase().replace(/\s+/g, "-")}`;
  }

  function statusColor(status) {
    return ISSUE_STATUS_COLORS[String(status || "new").toLowerCase()] || "#dc2626";
  }

  function lngLatBoundsToBbox(bounds) {
    return [
      roundCoord(bounds.getWest()),
      roundCoord(bounds.getSouth()),
      roundCoord(bounds.getEast()),
      roundCoord(bounds.getNorth()),
    ];
  }

  function twoPointsToBbox(a, b) {
    return [
      roundCoord(Math.min(a.lng, b.lng)),
      roundCoord(Math.min(a.lat, b.lat)),
      roundCoord(Math.max(a.lng, b.lng)),
      roundCoord(Math.max(a.lat, b.lat)),
    ];
  }

  function formatBbox(bbox) {
    if (!Array.isArray(bbox) || bbox.length !== 4) return "Not selected";
    return `[${bbox.map((v) => Number(v).toFixed(5)).join(", ")}]`;
  }

  function formatTimestamp(isoStr) {
    if (!isoStr) return "";
    const date = new Date(isoStr);
    if (Number.isNaN(date.getTime())) return String(isoStr);
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function formatZoomBandContext(zoom, band) {
    const parts = [];
    if (Number.isFinite(Number(zoom)) && zoom !== null) {
      parts.push(`Zoom: z ${Number(zoom).toFixed(2)}`);
    }
    if (band) {
      parts.push(`Band: ${band}`);
    }
    return parts.join(" · ");
  }

  function setDraftBbox(bbox) {
    state.draftBbox = bbox;
    els.issueFormBbox.textContent = formatBbox(bbox);
    const poly = bboxToPolygonFeature(bbox);
    setGeojsonSourceData(
      RUNTIME_SOURCES.draftBbox,
      { type: "FeatureCollection", features: poly ? [poly] : [] }
    );
  }

  function updateDraftBboxDrag(lngLat) {
    if (!state.drawStartLngLat) return;
    const bbox = twoPointsToBbox(state.drawStartLngLat, lngLat);
    const poly = bboxToPolygonFeature(bbox);
    setGeojsonSourceData(
      RUNTIME_SOURCES.draftBbox,
      { type: "FeatureCollection", features: poly ? [poly] : [] }
    );
  }

  function stopDrawBboxMode() {
    state.isDrawingBbox = false;
    state.drawStartLngLat = null;
    map.dragPan.enable();
    els.mapEl.classList.remove("draw-bbox-mode");
    els.drawBboxBanner.classList.add("hidden");
    els.flagIssueBtn.classList.remove("active");
  }

  function startDrawBboxMode({ keepFormData = false } = {}) {
    hideInspector();
    hideTooltip();
    closeIssueDetail();
    if (!keepFormData) {
      els.issueFormDescription.value = "";
      els.issueFormComments.value = "";
      els.issueFormMap.value = state.currentMapId || "";
      setDraftBbox(null);
    }
    els.issueFormPanel.classList.add("hidden");
    state.isDrawingBbox = true;
    state.drawStartLngLat = null;
    map.dragPan.disable();
    els.mapEl.classList.add("draw-bbox-mode");
    els.drawBboxBanner.classList.remove("hidden");
    els.flagIssueBtn.classList.add("active");
  }

  function openIssueFormWithBbox(bbox) {
    stopDrawBboxMode();
    if (!els.issueFormMap.value.trim()) {
      els.issueFormMap.value = state.currentMapId || "";
    }
    setDraftBbox(bbox);
    const z = roundZoom(map.getZoom());
    const band = getActiveBandName(z);
    els.issueFormZoomContext.textContent = formatZoomBandContext(z, band) || `Zoom: z ${z.toFixed(2)}`;
    els.issueFormPanel.classList.remove("hidden");
    els.issueFormDescription.focus();
  }

  function closeIssueForm() {
    stopDrawBboxMode();
    setDraftBbox(null);
    els.issueFormPanel.classList.add("hidden");
  }

  function highlightSelectedIssue(issue) {
    const poly = issue ? bboxToPolygonFeature(issue.bbox, { color: statusColor(issue.status) }) : null;
    setGeojsonSourceData(
      RUNTIME_SOURCES.selectedIssue,
      { type: "FeatureCollection", features: poly ? [poly] : [] }
    );
  }

  function zoomToIssue(issue) {
    if (!issue || !Array.isArray(issue.bbox) || issue.bbox.length !== 4) return;
    const [w, s, e, n] = issue.bbox.map(Number);
    if (![w, s, e, n].every(Number.isFinite)) return;
    if (issue.zoom !== null && issue.zoom !== undefined && Number.isFinite(Number(issue.zoom))) {
      map.easeTo({
        center: [(w + e) / 2, (s + n) / 2],
        zoom: Number(issue.zoom),
        duration: 280,
      });
    } else {
      map.fitBounds([[w, s], [e, n]], { padding: 48, maxZoom: 17, duration: 280 });
    }
  }

  function closeIssueDetail() {
    state.selectedIssueId = null;
    highlightSelectedIssue(null);
    els.issueDetailPanel.classList.add("hidden");
    renderIssueList();
  }

  function openIssueDetail(issue, { zoomTo = false } = {}) {
    if (!issue) return;
    hideInspector();
    closeIssueForm();

    state.selectedIssueId = issue.id;
    els.detailTitle.textContent = `Issue ${issue.id}`;
    const metaParts = [issue.map || "(unknown map)"];
    if (issue.created_at) metaParts.push(`Created ${formatTimestamp(issue.created_at)}`);
    els.detailMeta.textContent = metaParts.join(" · ");
    els.detailBbox.textContent = `BBox: ${formatBbox(issue.bbox)}`;

    const zText = formatZoomBandContext(issue.zoom, issue.band);
    if (zText) {
      els.detailZoomBand.textContent = zText;
      els.detailZoomBand.classList.remove("hidden");
    } else {
      els.detailZoomBand.classList.add("hidden");
    }

    els.detailDescription.value = issue.description || "";
    els.detailStatus.value = issue.status || "new";
    els.detailClassification.value = issue.classification || "";
    els.detailGithubIssue.value = issue.github_issue || "";
    els.detailNewComment.value = "";

    const comments = Array.isArray(issue.comments) ? issue.comments : [];
    els.detailCommentsCount.textContent = String(comments.length);
    els.detailCommentsList.innerHTML = "";
    if (!comments.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "No comments yet.";
      els.detailCommentsList.appendChild(empty);
    } else {
      for (const c of comments) {
        const item = document.createElement("div");
        item.className = "comment-item";
        const body = document.createElement("div");
        body.textContent = typeof c === "string" ? c : c.text || "";
        item.appendChild(body);
        if (c && typeof c === "object" && c.created_at) {
          const ts = document.createElement("div");
          ts.className = "comment-time";
          ts.textContent = formatTimestamp(c.created_at);
          item.appendChild(ts);
        }
        els.detailCommentsList.appendChild(item);
      }
    }

    els.issueDetailPanel.classList.remove("hidden");
    highlightSelectedIssue(issue);
    renderIssueList();

    if (zoomTo) {
      zoomToIssue(issue);
    }
  }

  function issueMatchesCurrentMap(issue) {
    const currentKeys = new Set(
      [state.currentMapId, state.currentConfig, state.currentGeojson].filter(Boolean)
    );
    if (!currentKeys.size) return true;
    const issueKeys = [issue.map, issue.config, issue.geojson].filter(Boolean);
    return issueKeys.some((k) => currentKeys.has(k));
  }

  function hasActiveIssueFilters() {
    return Boolean(
      els.issueSearchInput.value.trim() ||
      els.issueStatusFilter.value ||
      els.showAcceptedCheckbox.checked ||
      (els.issueMapFilter.value && els.issueMapFilter.value !== "__current__") ||
      els.issueMapFilter.value === "" ||
      els.issueClassificationFilter.value ||
      els.issueGithubFilter.value
    );
  }

  function getFilteredIssues() {
    const query = els.issueSearchInput.value.trim().toLowerCase();
    const statusFilter = els.issueStatusFilter.value;
    const mapFilter = els.issueMapFilter.value;
    const clsFilter = els.issueClassificationFilter.value;
    const ghFilter = els.issueGithubFilter.value;
    const showAccepted = els.showAcceptedCheckbox.checked;

    return state.issues.filter((issue) => {
      if (
        !showAccepted &&
        statusFilter !== "accepted" &&
        String(issue.status || "").toLowerCase() === "accepted"
      ) {
        return false;
      }
      if (statusFilter && String(issue.status || "").toLowerCase() !== statusFilter) {
        return false;
      }
      if (mapFilter === "__current__") {
        if (!issueMatchesCurrentMap(issue)) return false;
      } else if (mapFilter && issue.map !== mapFilter) {
        return false;
      }
      if (clsFilter === "__null__") {
        if (issue.classification) return false;
      } else if (clsFilter && String(issue.classification || "").toLowerCase() !== clsFilter.toLowerCase()) {
        return false;
      }
      if (ghFilter === "linked" && !issue.github_issue) return false;
      if (ghFilter === "unlinked" && issue.github_issue) return false;

      if (query) {
        const commentsText = (Array.isArray(issue.comments) ? issue.comments : [])
          .map((c) => (typeof c === "string" ? c : c.text || ""))
          .join(" ");
        const haystack = [
          issue.id,
          issue.map,
          issue.band,
          issue.description,
          issue.classification,
          issue.github_issue,
          issue.status,
          commentsText,
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        if (!haystack.includes(query)) return false;
      }
      return true;
    });
  }

  function populateIssueFilterOptions() {
    const prevMap = els.issueMapFilter.value;
    const mapValues = Array.from(
      new Set(state.issues.map((i) => i.map).filter(Boolean))
    ).sort(naturalSort);

    els.issueMapFilter.innerHTML = "";
    const optCurrentMap = document.createElement("option");
    optCurrentMap.value = "__current__";
    optCurrentMap.textContent = "Current map";
    const optAllMaps = document.createElement("option");
    optAllMaps.value = "";
    optAllMaps.textContent = "All maps";
    els.issueMapFilter.append(optCurrentMap, optAllMaps);

    for (const m of mapValues) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      els.issueMapFilter.appendChild(opt);
    }
    if ([...els.issueMapFilter.options].some((o) => o.value === prevMap)) {
      els.issueMapFilter.value = prevMap;
    } else {
      els.issueMapFilter.value = "__current__";
    }

    const prevCls = els.issueClassificationFilter.value;
    const clsValues = Array.from(
      new Set(state.issues.map((i) => i.classification).filter(Boolean))
    ).sort(naturalSort);

    els.issueClassificationFilter.innerHTML = "";
    const optAllCls = document.createElement("option");
    optAllCls.value = "";
    optAllCls.textContent = "All classifications";
    const optNullCls = document.createElement("option");
    optNullCls.value = "__null__";
    optNullCls.textContent = "Unclassified (null)";
    els.issueClassificationFilter.append(optAllCls, optNullCls);

    for (const c of clsValues) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      els.issueClassificationFilter.appendChild(opt);
    }
    if ([...els.issueClassificationFilter.options].some((o) => o.value === prevCls)) {
      els.issueClassificationFilter.value = prevCls;
    }
  }

  function renderIssuesLayer() {
    if (!state.showIssuesOnMap) {
      setGeojsonSourceData(RUNTIME_SOURCES.issues, { type: "FeatureCollection", features: [] });
      return;
    }
    const features = [];
    for (const issue of getFilteredIssues()) {
      const poly = bboxToPolygonFeature(issue.bbox, {
        id: issue.id,
        status: issue.status || "new",
        color: statusColor(issue.status),
      });
      if (poly) features.push(poly);
    }
    setGeojsonSourceData(RUNTIME_SOURCES.issues, { type: "FeatureCollection", features });
  }

  function renderIssueList() {
    const filtered = getFilteredIssues();
    const total = state.issues.length;
    els.issuesTabCount.textContent = String(filtered.length);
    els.issueFilterSummary.textContent =
      filtered.length === total
        ? `${total} ${total === 1 ? "issue" : "issues"}`
        : `${filtered.length} of ${total} issues`;
    els.clearIssueFiltersBtn.classList.toggle("hidden", !hasActiveIssueFilters());

    const frag = document.createDocumentFragment();
    for (const issue of filtered) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "issue-card";
      card.setAttribute("role", "listitem");
      if (issue.id === state.selectedIssueId) {
        card.classList.add("selected");
      }

      const top = document.createElement("div");
      top.className = "issue-card-top";

      const pill = document.createElement("span");
      pill.className = `status-pill ${statusClassName(issue.status)}`;
      pill.textContent = issue.status || "new";

      const mapLabel = document.createElement("span");
      mapLabel.className = "muted";
      mapLabel.textContent = issue.map || "";

      top.append(pill, mapLabel);

      const desc = document.createElement("div");
      desc.className = "issue-card-desc";
      desc.textContent = issue.description || "(no description)";

      const meta = document.createElement("div");
      meta.className = "issue-card-meta";
      if (issue.zoom !== null && issue.zoom !== undefined && Number.isFinite(Number(issue.zoom))) {
        const zTag = document.createElement("span");
        zTag.textContent = `z ${Number(issue.zoom).toFixed(1)}`;
        meta.appendChild(zTag);
      }
      if (issue.band) {
        const bTag = document.createElement("span");
        bTag.textContent = issue.band;
        meta.appendChild(bTag);
      }
      if (issue.classification) {
        const clsTag = document.createElement("span");
        clsTag.textContent = `class: ${issue.classification}`;
        meta.appendChild(clsTag);
      }
      if (issue.github_issue) {
        const ghTag = document.createElement("span");
        ghTag.textContent = `GH: ${issue.github_issue}`;
        meta.appendChild(ghTag);
      }
      const commentCount = Array.isArray(issue.comments) ? issue.comments.length : 0;
      if (commentCount > 0) {
        const cTag = document.createElement("span");
        cTag.textContent = `${commentCount} ${commentCount === 1 ? "comment" : "comments"}`;
        meta.appendChild(cTag);
      }

      card.append(top, desc);
      if (meta.childNodes.length > 0) {
        card.appendChild(meta);
      }

      card.addEventListener("click", () => openIssueDetail(issue, { zoomTo: true }));
      frag.appendChild(card);
    }

    els.issueList.innerHTML = "";
    if (!frag.childNodes.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.style.padding = "10px 8px";
      empty.textContent = total
        ? "No issues match the current filters."
        : "No flagged issues yet. Click '+ Flag Map Issue' to add one.";
      els.issueList.appendChild(empty);
    } else {
      els.issueList.appendChild(frag);
    }
  }

  async function loadIssues({ silent = true } = {}) {
    try {
      const res = await fetch("/api/issues", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const payload = await res.json();
      state.issues = Array.isArray(payload.issues) ? payload.issues : [];
      populateIssueFilterOptions();
      renderIssueList();
      renderIssuesLayer();

      if (state.selectedIssueId) {
        const refreshed = state.issues.find((i) => i.id === state.selectedIssueId);
        if (refreshed) {
          openIssueDetail(refreshed, { zoomTo: false });
        } else {
          closeIssueDetail();
        }
      }
      if (!silent) {
        showToast(`Loaded ${state.issues.length} flagged issues`);
      }
    } catch (err) {
      console.error(err);
      if (!silent) {
        showToast(`Failed to load issues: ${err.message}`, true, 4000);
      }
    }
  }

  // Bounding box drawing handlers
  map.on("mousedown", (ev) => {
    if (!state.isDrawingBbox) return;
    if (ev.originalEvent && ev.originalEvent.button !== 0) return;
    state.drawStartLngLat = ev.lngLat;
    updateDraftBboxDrag(ev.lngLat);
  });

  map.on("mouseup", (ev) => {
    if (!state.isDrawingBbox || !state.drawStartLngLat) return;
    const start = state.drawStartLngLat;
    state.drawStartLngLat = null;
    const bbox = twoPointsToBbox(start, ev.lngLat);
    if (Math.abs(bbox[2] - bbox[0]) < 1e-6 && Math.abs(bbox[3] - bbox[1]) < 1e-6) {
      setDraftBbox(null);
      showToast("Drag across the map to draw a box, or click 'Use Current View'.", false, 3000);
      return;
    }
    openIssueFormWithBbox(bbox);
  });

  // Issue UI wiring
  els.tabBtnMap.addEventListener("click", () => switchSidebarTab("map"));
  els.tabBtnIssues.addEventListener("click", () => switchSidebarTab("issues"));

  els.flagIssueBtn.addEventListener("click", () => {
    if (state.isDrawingBbox) {
      stopDrawBboxMode();
    } else {
      startDrawBboxMode();
    }
  });

  els.drawUseViewBtn.addEventListener("click", () => {
    openIssueFormWithBbox(lngLatBoundsToBbox(map.getBounds()));
  });

  els.drawCancelBtn.addEventListener("click", () => {
    stopDrawBboxMode();
    setDraftBbox(null);
  });

  els.issueFormRedrawBtn.addEventListener("click", () => {
    startDrawBboxMode({ keepFormData: true });
  });

  els.issueFormUseViewBtn.addEventListener("click", () => {
    setDraftBbox(lngLatBoundsToBbox(map.getBounds()));
  });

  els.closeIssueFormBtn.addEventListener("click", closeIssueForm);
  els.issueFormCancelBtn.addEventListener("click", closeIssueForm);

  els.issueCreateForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!state.draftBbox) {
      showToast("Please select a bounding box first.", true, 3500);
      return;
    }
    const description = els.issueFormDescription.value.trim();
    if (!description) {
      showToast("Description is required.", true, 3500);
      return;
    }

    const currentZoom = roundZoom(map.getZoom());
    const currentBand = getActiveBandName(currentZoom);
    const payload = {
      map: els.issueFormMap.value.trim() || state.currentMapId || "unknown",
      config: state.currentConfig,
      geojson: state.currentGeojson,
      description,
      bbox: state.draftBbox,
      zoom: currentZoom,
      band: currentBand,
      comments: els.issueFormComments.value.trim() || [],
      classification: null,
      github_issue: null,
      status: "new",
    };

    els.issueFormSubmitBtn.disabled = true;
    try {
      const res = await fetch("/api/issues", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      closeIssueForm();
      await loadIssues({ silent: true });
      switchSidebarTab("issues");
      openIssueDetail(data, { zoomTo: false });
      showToast(`Saved issue ${data.id}`);
    } catch (err) {
      showToast(`Failed to save issue: ${err.message}`, true, 5000);
    } finally {
      els.issueFormSubmitBtn.disabled = false;
    }
  });

  els.showIssuesCheckbox.addEventListener("change", () => {
    state.showIssuesOnMap = els.showIssuesCheckbox.checked;
    renderIssuesLayer();
  });

  els.refreshIssuesBtn.addEventListener("click", () => loadIssues({ silent: false }));

  const onIssueFilterChange = () => {
    renderIssueList();
    renderIssuesLayer();
  };
  els.issueSearchInput.addEventListener("input", onIssueFilterChange);
  els.issueStatusFilter.addEventListener("change", onIssueFilterChange);
  els.showAcceptedCheckbox.addEventListener("change", onIssueFilterChange);
  els.issueMapFilter.addEventListener("change", onIssueFilterChange);
  els.issueClassificationFilter.addEventListener("change", onIssueFilterChange);
  els.issueGithubFilter.addEventListener("change", onIssueFilterChange);

  els.clearIssueFiltersBtn.addEventListener("click", () => {
    els.issueSearchInput.value = "";
    els.issueStatusFilter.value = "";
    els.showAcceptedCheckbox.checked = false;
    els.issueMapFilter.value = "__current__";
    els.issueClassificationFilter.value = "";
    els.issueGithubFilter.value = "";
    onIssueFilterChange();
  });

  els.closeDetailBtn.addEventListener("click", closeIssueDetail);
  els.detailZoomBtn.addEventListener("click", () => {
    const issue = state.issues.find((i) => i.id === state.selectedIssueId);
    zoomToIssue(issue);
  });

  els.detailSaveBtn.addEventListener("click", async () => {
    if (!state.selectedIssueId) return;
    const description = els.detailDescription.value.trim();
    if (!description) {
      showToast("Description cannot be empty.", true, 3500);
      return;
    }
    const payload = {
      description,
      status: els.detailStatus.value,
      classification: els.detailClassification.value.trim() || null,
      github_issue: els.detailGithubIssue.value.trim() || null,
    };

    els.detailSaveBtn.disabled = true;
    try {
      const res = await fetch(`/api/issues/${encodeURIComponent(state.selectedIssueId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      await loadIssues({ silent: true });
      showToast("Issue updated");
    } catch (err) {
      showToast(`Failed to update issue: ${err.message}`, true, 5000);
    } finally {
      els.detailSaveBtn.disabled = false;
    }
  });

  els.detailAddCommentBtn.addEventListener("click", async () => {
    if (!state.selectedIssueId) return;
    const text = els.detailNewComment.value.trim();
    if (!text) return;

    els.detailAddCommentBtn.disabled = true;
    try {
      const res = await fetch(`/api/issues/${encodeURIComponent(state.selectedIssueId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ add_comment: text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      els.detailNewComment.value = "";
      await loadIssues({ silent: true });
      showToast("Comment added");
    } catch (err) {
      showToast(`Failed to add comment: ${err.message}`, true, 5000);
    } finally {
      els.detailAddCommentBtn.disabled = false;
    }
  });

  els.detailDeleteBtn.addEventListener("click", async () => {
    if (!state.selectedIssueId) return;
    if (!window.confirm(`Delete issue ${state.selectedIssueId}?`)) return;

    try {
      const res = await fetch(`/api/issues/${encodeURIComponent(state.selectedIssueId)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      closeIssueDetail();
      await loadIssues({ silent: true });
      showToast("Issue deleted");
    } catch (err) {
      showToast(`Failed to delete issue: ${err.message}`, true, 5000);
    }
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    if (state.isDrawingBbox) {
      stopDrawBboxMode();
      setDraftBbox(null);
    } else if (!els.issueFormPanel.classList.contains("hidden")) {
      closeIssueForm();
    } else if (!els.issueDetailPanel.classList.contains("hidden")) {
      closeIssueDetail();
    }
  });

  // Initialize
  updateZoomHud();
  loadFromServer({ fitBounds: true }).then(() => loadIssues({ silent: true }));
})();
