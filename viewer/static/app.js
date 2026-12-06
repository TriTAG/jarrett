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

  const els = {
    sidebar: document.getElementById("sidebar"),
    toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
    expandSidebarBtn: document.getElementById("expand-sidebar-btn"),
    fileTitle: document.getElementById("file-title"),
    fileMeta: document.getElementById("file-meta"),
    fitBtn: document.getElementById("fit-btn"),
    reloadBtn: document.getElementById("reload-btn"),
    autoReloadCheckbox: document.getElementById("auto-reload-checkbox"),
    localOverrideBanner: document.getElementById("local-override-banner"),
    resetServerFileBtn: document.getElementById("reset-server-file-btn"),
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

  const canvasRenderer = L.canvas({ padding: 0.5, tolerance: 6 });

  const map = L.map("map", {
    center: [43.45, -80.49],
    zoom: 12,
    preferCanvas: true,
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

  function showInspector(feature) {
    clearHighlight();

    state.highlightLayer = L.geoJSON(feature, {
      renderer: canvasRenderer,
      style: () => ({
        color: "#facc15",
        weight: Math.max(6, Number((feature.properties && feature.properties["stroke-width"]) || 3) * state.widthScale + 4),
        opacity: 0.95,
        lineCap: "round",
      }),
      pointToLayer: (_f, latlng) =>
        L.circleMarker(latlng, {
          renderer: canvasRenderer,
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
        layer.on("click", (ev) => {
          L.DomEvent.stopPropagation(ev);
          showInspector(feature);
        });
      },
    }).addTo(map);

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
  map.on("click", hideInspector);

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
      els.localOverrideBanner.classList.remove("hidden");
      applyLoadedGeoJSON(parsed, file.name, file.size, true);
      showToast(`Loaded dropped file: ${file.name}`);
    } catch (err) {
      showToast(`Could not parse ${file.name}: ${err.message}`, true, 5000);
    }
  });

  // Initialize (basemap is chosen after /api/meta reports CARTO key availability)
  loadFromServer({ fitBounds: true });
})();
