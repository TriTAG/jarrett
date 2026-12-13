(() => {
  "use strict";

  const BASEMAPS = {
    positron: {
      label: "Light (CartoDB Positron)",
      requiresCartoKey: true,
      url: "/api/tiles/carto/positron/{z}/{x}/{y}{r}.png",
      options: {
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        maxZoom: 20,
      },
    },
    voyager: {
      label: "Voyager (CartoDB)",
      requiresCartoKey: true,
      url: "/api/tiles/carto/voyager/{z}/{x}/{y}{r}.png",
      options: {
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        maxZoom: 20,
      },
    },
    dark: {
      label: "Dark (CartoDB Dark Matter)",
      requiresCartoKey: true,
      url: "/api/tiles/carto/dark/{z}/{x}/{y}{r}.png",
      options: {
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        maxZoom: 20,
      },
    },
    osm: {
      label: "OpenStreetMap",
      requiresCartoKey: false,
      url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      options: {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 19,
      },
    },
    none: null,
  };

  // High-contrast palette suited for transit maps
  const ROUTE_PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
    "#0d9488", "#be123c", "#ca8a04", "#9333ea", "#0284c7",
    "#15803d", "#b45309", "#c026d3", "#1d4ed8", "#e11d48",
    "#047857", "#a16207", "#6d28d9", "#0369a1", "#b91c1c",
  ];

  const WIDTH_COLORS = [
    { min: 6, color: "#dc2626" },
    { min: 4, color: "#ea580c" },
    { min: 3, color: "#2563eb" },
    { min: 0, color: "#64748b" },
  ];

  const ISSUE_STATUS_COLORS = {
    new: "#dc2626",
    classified: "#7c3aed",
    "in-progress": "#d97706",
    "in review": "#0284c7",
    accepted: "#16a34a",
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
    widthScaleInput: document.getElementById("width-scale-input"),
    widthScaleValue: document.getElementById("width-scale-value"),
    opacityInput: document.getElementById("opacity-input"),
    opacityValue: document.getElementById("opacity-value"),
    routeSummary: document.getElementById("route-summary"),
    selectAllBtn: document.getElementById("select-all-btn"),
    selectNoneBtn: document.getElementById("select-none-btn"),
    routeSearchInput: document.getElementById("route-search-input"),
    showJunctionsCheckbox: document.getElementById("show-junctions-checkbox"),
    junctionCount: document.getElementById("junction-count"),
    showStationsCheckbox: document.getElementById("show-stations-checkbox"),
    stationCount: document.getElementById("station-count"),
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
    inspectorBody: document.getElementById("inspector-body"),
    closeInspectorBtn: document.getElementById("close-inspector-btn"),
    dropOverlay: document.getElementById("drop-overlay"),
    mapContainer: document.getElementById("map-container"),
  };

  if (typeof window.L === "undefined") {
    els.statusToast.textContent = "Leaflet failed to load (check internet connection to unpkg.com).";
    els.statusToast.classList.add("error");
    els.statusToast.classList.remove("hidden");
    return;
  }

  const canvasRenderer = L.canvas({ padding: 0.5, tolerance: 8 });

  const map = L.map("map", {
    center: [43.45, -80.49],
    zoom: 12,
    preferCanvas: true,
    renderer: canvasRenderer,
    zoomControl: true,
  });

  const state = {
    basemapLayer: null,
    basemapInitialized: false,
    cartoKeyConfigured: false,
    geojsonLayer: null,
    highlightLayer: null,
    rawData: null,
    routes: [], // [{ id, count, color }]
    routeColorMap: new Map(),
    enabledRoutes: new Set(),
    junctionCount: 0,
    hasLabeledJunctions: false,
    showJunctions: true,
    stationCount: 0,
    showStations: true,
    legacyJunctionColors: Boolean(els.legacyJunctionColorsCheckbox?.checked),
    colorMode: els.colorModeSelect.value,
    widthScale: parseFloat(els.widthScaleInput.value),
    opacityScale: parseFloat(els.opacityInput.value),
    lastMtime: null,
    autoReloadTimer: null,
    usingLocalDrop: false,
    toastTimer: null,
    currentMapId: "",
    currentConfig: null,
    currentGeojson: null,
    issues: [],
    showIssuesOnMap: Boolean(els.showIssuesCheckbox ? els.showIssuesCheckbox.checked : true),
    issuesLayer: null,
    selectedIssueId: null,
    selectedIssueLayer: null,
    isDrawingBbox: false,
    drawStartLatLng: null,
    draftBbox: null,
    draftBboxLayer: null,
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
    return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
  }

  function updateBasemapLabels() {
    for (const option of els.basemapSelect.options) {
      const spec = BASEMAPS[option.value];
      if (spec && spec.requiresCartoKey) {
        option.textContent = state.cartoKeyConfigured
          ? spec.label
          : `${spec.label} (needs CARTO_API_KEY)`;
      }
    }
  }

  function setBasemap(key) {
    if (state.basemapLayer) {
      map.removeLayer(state.basemapLayer);
      state.basemapLayer = null;
    }
    const spec = BASEMAPS[key];
    if (spec && spec.requiresCartoKey && !state.cartoKeyConfigured) {
      showToast(
        "CARTO basemap needs a key: set CARTO_API_KEY, viewer/.env, or --carto-key-file and restart.",
        true,
        5000
      );
    } else if (spec) {
      state.basemapLayer = L.tileLayer(spec.url, spec.options).addTo(map);
    }
    const mapEl = document.getElementById("map");
    mapEl.style.background = key === "dark" ? "#0f172a" : key === "none" ? "#ffffff" : "#eef2f6";
  }

  function getRouteId(feature) {
    const props = feature && feature.properties ? feature.properties : {};
    if (props.route === undefined || props.route === null || props.route === "") {
      return null;
    }
    return String(props.route);
  }

  function isStationFeature(feature) {
    const props = (feature && feature.properties) || {};
    return Boolean(props.station);
  }

  function getStationRoutes(feature) {
    const props = (feature && feature.properties) || {};
    const list = Array.isArray(props.routes)
      ? props.routes
      : Array.isArray(props.station_routes)
        ? props.station_routes
        : [];
    return list.map((r) => String(r));
  }

  function isJunctionFeature(feature) {
    if (isStationFeature(feature)) {
      return false;
    }
    const props = (feature && feature.properties) || {};
    if (typeof props.junction === "boolean") {
      return props.junction;
    }
    if ("angles" in props) {
      return true;
    }
    return getRouteId(feature) === null;
  }

  function getOriginalColor(props) {
    return props.stroke || props["stroke-color"] || props.fill || "#2563eb";
  }

  function getLegacyJunctionColor(props) {
    const orig = getOriginalColor(props);
    return orig && orig.toLowerCase() !== "#666666" ? orig : "#94a3b8";
  }

  function getFeatureColor(feature) {
    const props = (feature && feature.properties) || {};
    const routeId = getRouteId(feature);

    if (state.legacyJunctionColors && isJunctionFeature(feature)) {
      return getLegacyJunctionColor(props);
    }

    if (state.colorMode === "route") {
      if (routeId !== null && state.routeColorMap.has(routeId)) {
        return state.routeColorMap.get(routeId);
      }
      return getLegacyJunctionColor(props);
    }

    if (state.colorMode === "width") {
      const w = Number(props["stroke-width"] ?? 3);
      for (const tier of WIDTH_COLORS) {
        if (w >= tier.min) return tier.color;
      }
    }

    return getOriginalColor(props);
  }

  function styleFeature(feature) {
    const props = (feature && feature.properties) || {};
    if (isStationFeature(feature)) {
      const baseWidth = Number(props["stroke-width"] ?? 2);
      const baseOpacity = Number(props["stroke-opacity"] ?? 1);
      const fillOpacity = Number(props["fill-opacity"] ?? 1);
      return {
        color: props.stroke || "#1e293b",
        weight: Math.max(1, baseWidth * Math.sqrt(state.widthScale)),
        opacity: Math.max(0.05, Math.min(1, baseOpacity * state.opacityScale)),
        fillColor: props.fill || "#ffffff",
        fillOpacity: Math.max(0.05, Math.min(1, fillOpacity * state.opacityScale)),
        lineCap: "round",
        lineJoin: "round",
      };
    }

    const baseWidth = Number(props["stroke-width"] ?? 3);
    const baseOpacity = Number(props["stroke-opacity"] ?? 1);
    const fillOpacity = Number(props["fill-opacity"] ?? 0.25);
    const color = getFeatureColor(feature);

    return {
      color,
      weight: Math.max(0.75, baseWidth * state.widthScale),
      opacity: Math.max(0.05, Math.min(1, baseOpacity * state.opacityScale)),
      fillColor: props.fill || color,
      fillOpacity: Math.max(0.05, Math.min(1, fillOpacity * state.opacityScale)),
      lineCap: "round",
      lineJoin: "round",
    };
  }

  function clearHighlight() {
    if (state.highlightLayer) {
      map.removeLayer(state.highlightLayer);
      state.highlightLayer = null;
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

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getFeatureTooltipHtml(feature) {
    const props = (feature && feature.properties) || {};
    if (isStationFeature(feature)) {
      const stationName = props.name || "Station";
      const routes = getStationRoutes(feature);
      const routesLine = routes.length
        ? `<div class="map-tooltip-sub">Routes: ${escapeHtml(routes.join(", "))}</div>`
        : "";
      return `<div class="map-tooltip-title">${escapeHtml(stationName)}</div>${routesLine}`;
    }

    const routeId = getRouteId(feature);
    const isJunction = isJunctionFeature(feature);
    if (routeId !== null) {
      const label = isJunction ? `Route ${routeId} (Curve)` : `Route ${routeId}`;
      const extraName = props.route_long_name || props.name;
      const subLine = extraName
        ? `<div class="map-tooltip-sub">${escapeHtml(extraName)}</div>`
        : "";
      return `<div class="map-tooltip-title">${escapeHtml(label)}</div>${subLine}`;
    }

    const fallback = props.name || (isJunction ? "Curve / Junction" : feature.geometry?.type || "Feature");
    return `<div class="map-tooltip-title">${escapeHtml(fallback)}</div>`;
  }

  function showInspector(feature) {
    clearHighlight();

    state.highlightLayer = L.geoJSON(feature, {
      renderer: canvasRenderer,
      interactive: false,
      style: () => ({
        color: "#facc15",
        weight: Math.max(6, Number((feature.properties && feature.properties["stroke-width"]) || 3) * state.widthScale + 4),
        opacity: 0.95,
        lineCap: "round",
      }),
      pointToLayer: (_f, latlng) =>
        L.circleMarker(latlng, {
          renderer: canvasRenderer,
          interactive: false,
          radius: 8,
          color: "#facc15",
          weight: 3,
          fillColor: "#2563eb",
          fillOpacity: 0.9,
        }),
    }).addTo(map);

    const props = feature.properties || {};
    const routeId = getRouteId(feature);
    const isJunction = isJunctionFeature(feature);
    if (isStationFeature(feature)) {
      els.inspectorTitle.textContent = props.name || "Station";
    } else if (routeId !== null) {
      els.inspectorTitle.textContent = isJunction ? `Route ${routeId} (Curve)` : `Route ${routeId}`;
    } else {
      els.inspectorTitle.textContent = feature.geometry?.type || "Feature";
    }

    const rows = [];
    rows.push(["Geometry", feature.geometry?.type || "Unknown"]);
    rows.push(["Vertices", String(countVertices(feature.geometry))]);

    for (const [key, value] of Object.entries(props)) {
      const displayVal = typeof value === "object" && value !== null ? JSON.stringify(value) : String(value);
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
      tr.appendChild(th);
      tr.appendChild(td);
      tbody.appendChild(tr);
    }

    table.appendChild(tbody);
    els.inspectorBody.innerHTML = "";
    els.inspectorBody.appendChild(table);
    els.inspector.classList.remove("hidden");
  }

  function hideInspector() {
    clearHighlight();
    els.inspector.classList.add("hidden");
  }

  function buildRouteIndex(geojson) {
    const features = Array.isArray(geojson?.features) ? geojson.features : [];
    const counts = new Map();
    let junctionCount = 0;
    let stationCount = 0;
    let hasLabeledJunctions = false;

    for (const feature of features) {
      if (isStationFeature(feature)) {
        stationCount += 1;
        continue;
      }
      const routeId = getRouteId(feature);
      const isJunction = isJunctionFeature(feature);
      if (isJunction) {
        junctionCount += 1;
        if (routeId !== null) {
          hasLabeledJunctions = true;
        }
      }
      if (routeId !== null) {
        counts.set(routeId, (counts.get(routeId) || 0) + 1);
      }
    }

    const sortedIds = Array.from(counts.keys()).sort(naturalSort);
    state.routeColorMap.clear();
    state.routes = sortedIds.map((id, idx) => {
      const color = ROUTE_PALETTE[idx % ROUTE_PALETTE.length];
      state.routeColorMap.set(id, color);
      return { id, count: counts.get(id), color };
    });

    state.junctionCount = junctionCount;
    state.stationCount = stationCount;
    state.hasLabeledJunctions = hasLabeledJunctions;
    state.enabledRoutes = new Set(sortedIds);
    els.junctionCount.textContent = String(junctionCount);
    if (els.stationCount) {
      els.stationCount.textContent = String(stationCount);
    }
    els.routeSummary.textContent = String(sortedIds.length);
  }

  function renderRouteList() {
    const query = els.routeSearchInput.value.trim().toLowerCase();
    const frag = document.createDocumentFragment();

    for (const route of state.routes) {
      if (query && !route.id.toLowerCase().includes(query)) {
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
        renderGeoJSONLayer(false);
      });

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.backgroundColor = route.color;

      const name = document.createElement("span");
      name.className = "route-name";
      name.textContent = `Route ${route.id}`;

      const count = document.createElement("span");
      count.className = "route-count";
      count.textContent = String(route.count);

      left.append(checkbox, swatch, name, count);

      const soloBtn = document.createElement("button");
      soloBtn.type = "button";
      soloBtn.className = "solo-btn";
      soloBtn.title = `Show only Route ${route.id}`;
      soloBtn.textContent = "only";
      soloBtn.addEventListener("click", () => {
        state.enabledRoutes = new Set([route.id]);
        if (!state.hasLabeledJunctions) {
          state.showJunctions = false;
          els.showJunctionsCheckbox.checked = false;
        }
        renderRouteList();
        renderGeoJSONLayer(true);
      });

      item.append(left, soloBtn);
      frag.appendChild(item);
    }

    els.routeList.innerHTML = "";
    if (!frag.childNodes.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.style.padding = "8px";
      empty.textContent = state.routes.length ? "No routes match filter." : "No route properties found.";
      els.routeList.appendChild(empty);
    } else {
      els.routeList.appendChild(frag);
    }
  }

  function renderGeoJSONLayer(fitToBounds) {
    if (!state.rawData) return;

    if (state.geojsonLayer) {
      map.removeLayer(state.geojsonLayer);
      state.geojsonLayer = null;
    }

    const filteredFeatures = (state.rawData.features || []).filter((feature) => {
      if (isStationFeature(feature)) {
        if (!state.showStations) return false;
        const routes = getStationRoutes(feature);
        if (!routes.length) return true;
        return routes.some((r) => state.enabledRoutes.has(r));
      }
      const isJunction = isJunctionFeature(feature);
      if (isJunction && !state.showJunctions) return false;
      const routeId = getRouteId(feature);
      if (routeId === null) return state.showJunctions;
      return state.enabledRoutes.has(routeId);
    });

    const filteredCollection = {
      type: "FeatureCollection",
      features: filteredFeatures,
    };

    state.geojsonLayer = L.geoJSON(filteredCollection, {
      renderer: canvasRenderer,
      style: styleFeature,
      pointToLayer: (feature, latlng) => {
        const style = styleFeature(feature);
        return L.circleMarker(latlng, {
          renderer: canvasRenderer,
          radius: 5,
          color: style.color,
          weight: 1.5,
          opacity: style.opacity,
          fillColor: style.fillColor,
          fillOpacity: Math.min(1, style.fillOpacity + 0.35),
        });
      },
      onEachFeature: (feature, layer) => {
        layer.bindTooltip(getFeatureTooltipHtml(feature), {
          sticky: true,
          direction: "top",
          offset: [0, -8],
          className: "map-tooltip",
        });
        layer.on("mouseover", () => {
          if (state.isDrawingBbox) {
            layer.closeTooltip();
          }
        });
        layer.on("click", (ev) => {
          if (state.isDrawingBbox) return;
          L.DomEvent.stopPropagation(ev);
          showInspector(feature);
        });
      },
    }).addTo(map);

    if (state.issuesLayer) {
      state.issuesLayer.eachLayer((layer) => {
        if (typeof layer.bringToBack === "function") {
          layer.bringToBack();
        }
      });
    }

    if (fitToBounds) {
      fitToData();
    }
  }

  function fitToData() {
    if (!state.geojsonLayer) return;
    const bounds = state.geojsonLayer.getBounds();
    if (bounds && bounds.isValid()) {
      map.fitBounds(bounds, { padding: [24, 24], maxZoom: 16 });
    }
  }

  function applyLoadedGeoJSON(data, label, sizeBytes, fitBounds) {
    if (!data || (data.type !== "FeatureCollection" && data.type !== "Feature")) {
      throw new Error("File is not a valid GeoJSON FeatureCollection or Feature.");
    }
    const normalized =
      data.type === "Feature" ? { type: "FeatureCollection", features: [data] } : data;

    state.rawData = normalized;
    hideInspector();
    buildRouteIndex(normalized);
    renderRouteList();
    renderGeoJSONLayer(fitBounds);

    const featureCount = normalized.features.length;
    els.fileTitle.textContent = label;
    els.fileMeta.textContent = `${featureCount.toLocaleString()} features${sizeBytes ? ` · ${formatBytes(sizeBytes)}` : ""}`;
  }

  async function loadFromServer({ fitBounds = true, silent = false } = {}) {
    state.usingLocalDrop = false;
    els.localOverrideBanner.classList.add("hidden");

    if (!silent) {
      showToast("Loading GeoJSON…", false, 0);
    }

    try {
      const metaRes = await fetch("/api/meta", { cache: "no-store" });
      const meta = await metaRes.json();

      state.cartoKeyConfigured = Boolean(meta.carto_key_configured);
      state.currentMapId = meta.map_id || meta.name || "";
      state.currentConfig = meta.config || null;
      state.currentGeojson = meta.geojson || meta.name || null;
      updateBasemapLabels();
      if (!state.basemapInitialized) {
        state.basemapInitialized = true;
        const initialBasemap = state.cartoKeyConfigured ? "positron" : "osm";
        els.basemapSelect.value = initialBasemap;
        setBasemap(initialBasemap);
      }

      if (!meta.exists) {
        els.fileTitle.textContent = meta.name || "Missing file";
        els.fileMeta.textContent = meta.path || "File not found";
        showToast(`File not found: ${meta.path}`, true, 6000);
        return;
      }

      const geoRes = await fetch("/api/geojson", { cache: "no-store" });
      if (!geoRes.ok) {
        const err = await geoRes.json().catch(() => ({ error: geoRes.statusText }));
        throw new Error(err.error || `HTTP ${geoRes.status}`);
      }

      const data = await geoRes.json();
      state.lastMtime = meta.mtime;
      applyLoadedGeoJSON(data, meta.name, meta.size_bytes, fitBounds);
      if (state.issues.length) {
        renderIssueList();
        renderIssuesLayer();
      }

      if (!silent) {
        showToast(`Loaded ${meta.name} (${data.features.length.toLocaleString()} features)`);
      }
    } catch (err) {
      console.error(err);
      showToast(`Failed to load GeoJSON: ${err.message}`, true, 6000);
    }
  }

  async function pollForChanges() {
    if (state.usingLocalDrop) return;
    try {
      const res = await fetch("/api/meta", { cache: "no-store" });
      if (!res.ok) return;
      const meta = await res.json();
      if (meta.exists && meta.mtime !== null && meta.mtime !== state.lastMtime) {
        await loadFromServer({ fitBounds: false, silent: false });
      }
    } catch (_err) {
      // Ignore transient polling errors
    }
  }

  // Event wiring
  els.basemapSelect.addEventListener("change", () => setBasemap(els.basemapSelect.value));

  els.colorModeSelect.addEventListener("change", () => {
    state.colorMode = els.colorModeSelect.value;
    if (state.geojsonLayer) state.geojsonLayer.setStyle(styleFeature);
  });

  if (els.legacyJunctionColorsCheckbox) {
    els.legacyJunctionColorsCheckbox.addEventListener("change", () => {
      state.legacyJunctionColors = els.legacyJunctionColorsCheckbox.checked;
      if (state.geojsonLayer) state.geojsonLayer.setStyle(styleFeature);
    });
  }

  els.widthScaleInput.addEventListener("input", () => {
    state.widthScale = parseFloat(els.widthScaleInput.value);
    els.widthScaleValue.textContent = `${state.widthScale.toFixed(1)}×`;
    if (state.geojsonLayer) state.geojsonLayer.setStyle(styleFeature);
  });

  els.opacityInput.addEventListener("input", () => {
    state.opacityScale = parseFloat(els.opacityInput.value);
    els.opacityValue.textContent = `${Math.round(state.opacityScale * 100)}%`;
    if (state.geojsonLayer) state.geojsonLayer.setStyle(styleFeature);
  });

  els.fitBtn.addEventListener("click", fitToData);
  els.reloadBtn.addEventListener("click", () => loadFromServer({ fitBounds: false }));
  els.resetServerFileBtn.addEventListener("click", () => loadFromServer({ fitBounds: true }));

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
    renderGeoJSONLayer(false);
  });

  els.selectNoneBtn.addEventListener("click", () => {
    state.enabledRoutes.clear();
    state.showJunctions = false;
    els.showJunctionsCheckbox.checked = false;
    renderRouteList();
    renderGeoJSONLayer(false);
  });

  els.showJunctionsCheckbox.addEventListener("change", () => {
    state.showJunctions = els.showJunctionsCheckbox.checked;
    renderGeoJSONLayer(false);
  });

  if (els.showStationsCheckbox) {
    els.showStationsCheckbox.addEventListener("change", () => {
      state.showStations = els.showStationsCheckbox.checked;
      renderGeoJSONLayer(false);
    });
  }

  els.routeSearchInput.addEventListener("input", renderRouteList);

  els.closeInspectorBtn.addEventListener("click", hideInspector);
  map.on("click", (ev) => {
    if (ev.propagatedFrom) return;
    hideInspector();
  });

  els.toggleSidebarBtn.addEventListener("click", () => {
    els.sidebar.classList.add("collapsed");
    els.expandSidebarBtn.classList.remove("hidden");
    setTimeout(() => map.invalidateSize(), 50);
  });

  els.expandSidebarBtn.addEventListener("click", () => {
    els.sidebar.classList.remove("collapsed");
    els.expandSidebarBtn.classList.add("hidden");
    setTimeout(() => map.invalidateSize(), 50);
  });

  // Drag & drop local GeoJSON support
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
      const text = await file.text();
      const parsed = JSON.parse(text);
      state.usingLocalDrop = true;
      state.currentMapId = file.name;
      state.currentConfig = null;
      state.currentGeojson = file.name;
      els.localOverrideBanner.classList.remove("hidden");
      applyLoadedGeoJSON(parsed, file.name, file.size, true);
      renderIssueList();
      renderIssuesLayer();
      showToast(`Loaded dropped file: ${file.name}`);
    } catch (err) {
      showToast(`Could not parse ${file.name}: ${err.message}`, true, 5000);
    }
  });

  // ---------------------------------------------------------------------------
  // Map Issues: flagging, listing, filtering, map overlay, and detail editing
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

  function roundCoord(n) {
    return Math.round(Number(n) * 1e6) / 1e6;
  }

  function boundsToBbox(bounds) {
    return [
      roundCoord(bounds.getWest()),
      roundCoord(bounds.getSouth()),
      roundCoord(bounds.getEast()),
      roundCoord(bounds.getNorth()),
    ];
  }

  function bboxToLatLngBounds(bbox) {
    if (!Array.isArray(bbox) || bbox.length !== 4) return null;
    const [west, south, east, north] = bbox.map(Number);
    if (![west, south, east, north].every(Number.isFinite)) return null;
    return L.latLngBounds([south, west], [north, east]);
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

  function clearDraftBboxLayer() {
    if (state.draftBboxLayer) {
      map.removeLayer(state.draftBboxLayer);
      state.draftBboxLayer = null;
    }
  }

  function setDraftBbox(bbox) {
    state.draftBbox = bbox;
    els.issueFormBbox.textContent = formatBbox(bbox);
    clearDraftBboxLayer();
    const bounds = bboxToLatLngBounds(bbox);
    if (bounds) {
      state.draftBboxLayer = L.rectangle(bounds, {
        renderer: canvasRenderer,
        color: "#ea580c",
        weight: 2.5,
        dashArray: "6 4",
        fillColor: "#fb923c",
        fillOpacity: 0.16,
        interactive: false,
      }).addTo(map);
    }
  }

  function stopDrawBboxMode() {
    state.isDrawingBbox = false;
    state.drawStartLatLng = null;
    map.dragging.enable();
    document.getElementById("map").classList.remove("draw-bbox-mode");
    els.drawBboxBanner.classList.add("hidden");
    els.flagIssueBtn.classList.remove("active");
  }

  function startDrawBboxMode({ keepFormData = false } = {}) {
    hideInspector();
    closeIssueDetail();
    if (!keepFormData) {
      els.issueFormDescription.value = "";
      els.issueFormComments.value = "";
      els.issueFormMap.value = state.currentMapId || "";
      state.draftBbox = null;
      clearDraftBboxLayer();
    }
    els.issueFormPanel.classList.add("hidden");
    state.isDrawingBbox = true;
    state.drawStartLatLng = null;
    map.dragging.disable();
    document.getElementById("map").classList.add("draw-bbox-mode");
    els.drawBboxBanner.classList.remove("hidden");
    els.flagIssueBtn.classList.add("active");
  }

  function openIssueFormWithBbox(bbox) {
    stopDrawBboxMode();
    if (!els.issueFormMap.value.trim()) {
      els.issueFormMap.value = state.currentMapId || "";
    }
    setDraftBbox(bbox);
    els.issueFormPanel.classList.remove("hidden");
    els.issueFormDescription.focus();
  }

  function closeIssueForm() {
    stopDrawBboxMode();
    clearDraftBboxLayer();
    state.draftBbox = null;
    els.issueFormPanel.classList.add("hidden");
  }

  function clearSelectedIssueLayer() {
    if (state.selectedIssueLayer) {
      map.removeLayer(state.selectedIssueLayer);
      state.selectedIssueLayer = null;
    }
  }

  function highlightSelectedIssue(issue) {
    clearSelectedIssueLayer();
    if (!issue) return;
    const bounds = bboxToLatLngBounds(issue.bbox);
    if (!bounds) return;
    const color = statusColor(issue.status);
    state.selectedIssueLayer = L.rectangle(bounds, {
      renderer: canvasRenderer,
      color,
      weight: 3.5,
      fillColor: color,
      fillOpacity: 0.14,
      interactive: false,
    }).addTo(map);
  }

  function closeIssueDetail() {
    state.selectedIssueId = null;
    clearSelectedIssueLayer();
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
      const bounds = bboxToLatLngBounds(issue.bbox);
      if (bounds && bounds.isValid()) {
        map.fitBounds(bounds, { padding: [48, 48], maxZoom: 17 });
      }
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
    if (state.issuesLayer) {
      map.removeLayer(state.issuesLayer);
      state.issuesLayer = null;
    }
    if (!state.showIssuesOnMap) return;

    const filtered = getFilteredIssues();
    const group = L.layerGroup();

    for (const issue of filtered) {
      const bounds = bboxToLatLngBounds(issue.bbox);
      if (!bounds) continue;
      const color = statusColor(issue.status);
      const rect = L.rectangle(bounds, {
        renderer: canvasRenderer,
        color,
        weight: issue.id === state.selectedIssueId ? 3 : 2,
        dashArray: issue.status === "accepted" ? "4 4" : null,
        fillColor: color,
        fillOpacity: 0.1,
      });

      const shortDesc =
        issue.description && issue.description.length > 70
          ? `${issue.description.slice(0, 67)}…`
          : issue.description || issue.id;
      rect.bindTooltip(`[${issue.status}] ${shortDesc}`, { sticky: true });
      rect.on("click", (ev) => {
        if (state.isDrawingBbox) return;
        L.DomEvent.stopPropagation(ev);
        openIssueDetail(issue, { zoomTo: false });
      });
      group.addLayer(rect);
    }

    state.issuesLayer = group.addTo(map);
    state.issuesLayer.eachLayer((layer) => {
      if (typeof layer.bringToBack === "function") {
        layer.bringToBack();
      }
    });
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

      card.addEventListener("click", () => {
        openIssueDetail(issue, { zoomTo: true });
      });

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
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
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

  // Draw bounding box mouse handlers
  map.on("mousedown", (ev) => {
    if (!state.isDrawingBbox) return;
    if (ev.originalEvent && ev.originalEvent.button !== 0) return;
    state.drawStartLatLng = ev.latlng;
    clearDraftBboxLayer();
    state.draftBboxLayer = L.rectangle(L.latLngBounds(ev.latlng, ev.latlng), {
      renderer: canvasRenderer,
      color: "#ea580c",
      weight: 2.5,
      dashArray: "6 4",
      fillColor: "#fb923c",
      fillOpacity: 0.16,
      interactive: false,
    }).addTo(map);
  });

  map.on("mousemove", (ev) => {
    if (!state.isDrawingBbox || !state.drawStartLatLng || !state.draftBboxLayer) return;
    state.draftBboxLayer.setBounds(L.latLngBounds(state.drawStartLatLng, ev.latlng));
  });

  function finishDrawBbox(endLatLng) {
    if (!state.isDrawingBbox || !state.drawStartLatLng) return;
    const start = state.drawStartLatLng;
    state.drawStartLatLng = null;
    const bounds = L.latLngBounds(start, endLatLng);
    const bbox = boundsToBbox(bounds);
    const width = Math.abs(bbox[2] - bbox[0]);
    const height = Math.abs(bbox[3] - bbox[1]);
    if (width < 1e-6 && height < 1e-6) {
      clearDraftBboxLayer();
      showToast("Drag across the map to draw a box, or click 'Use Current View'.", false, 3000);
      return;
    }
    openIssueFormWithBbox(bbox);
  }

  map.on("mouseup", (ev) => {
    if (!state.isDrawingBbox || !state.drawStartLatLng) return;
    finishDrawBbox(ev.latlng);
  });

  // Issue UI event wiring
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
    openIssueFormWithBbox(boundsToBbox(map.getBounds()));
  });

  els.drawCancelBtn.addEventListener("click", () => {
    stopDrawBboxMode();
    clearDraftBboxLayer();
  });

  els.issueFormRedrawBtn.addEventListener("click", () => {
    startDrawBboxMode({ keepFormData: true });
  });

  els.issueFormUseViewBtn.addEventListener("click", () => {
    setDraftBbox(boundsToBbox(map.getBounds()));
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

    const payload = {
      map: els.issueFormMap.value.trim() || state.currentMapId || "unknown",
      config: state.currentConfig,
      geojson: state.currentGeojson,
      description,
      bbox: state.draftBbox,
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
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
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
    if (!issue) return;
    const bounds = bboxToLatLngBounds(issue.bbox);
    if (bounds && bounds.isValid()) {
      map.fitBounds(bounds, { padding: [48, 48], maxZoom: 17 });
    }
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
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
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
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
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
      clearDraftBboxLayer();
    } else if (!els.issueFormPanel.classList.contains("hidden")) {
      closeIssueForm();
    } else if (!els.issueDetailPanel.classList.contains("hidden")) {
      closeIssueDetail();
    }
  });

  // Initialize (basemap is chosen after /api/meta reports CARTO key availability)
  loadFromServer({ fitBounds: true }).then(() => loadIssues({ silent: true }));
})();
