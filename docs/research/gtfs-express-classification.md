# GTFS Heuristics and Cartographic Conventions for Limited-Stop / Express Routes

*Research for [TriTAG/jarrett#23](https://github.com/TriTAG/jarrett/issues/23) (parent map [#21](https://github.com/TriTAG/jarrett/issues/21): Automatic service frequency and express classification).*

## Executive Summary

1. **No single GTFS heuristic reliably detects limited-stop / express routes across both urban and regional networks.**
   - **Extended GTFS `route_type`** (`702` Express Bus, `100`-series rail codes) has near-zero adoption in North American feeds—neither GRT nor Metrolinx uses it.
   - **Absolute stop spacing** and **scheduled commercial speed** suffer severe false positives on rural/industrial local routes (in GRT, infrequent rural local routes `77 Wilmot` at 1,076 m / 39.8 km/h and `78 Fountain` at 1,290 m / 28.4 km/h exceed *every* urban `iXpress` route on both metrics) and do not transfer across urban vs. regional scales (Metrolinx's *densest* GO Bus route has 1,000 m spacing, wider than all six GRT `iXpress` routes).
   - **Corridor-relative stop-skipping** (comparing a route's stops against all stops served by other routes along the same **Corridor**) cleanly eliminates rural/highway false positives in GRT, but misses express routes on corridors with no parallel local service (e.g., GRT `203 iXpress Maple Grove`, only 14.1% skip ratio) and cannot separate trip-level express variants that share a `route_id` with all-stops trains (Metrolinx GO `KI` and `LW` rail lines).
2. **Limited-stop / express is orthogonal to Service Level (frequency + span) and should be opt-in / hybrid, not a universal automatic classifier.** A route can be Frequent + Express (GRT `201 iXpress`, `302 ION bus`), Infrequent/Peak-Only + Express (commuter express buses), or Frequent + Local (GRT `7 King`). Automatic detection is best treated as an **opt-in, corridor-relative heuristic** (or high-precision `route_type` / name hint) that agencies can override or declare explicitly via **Route Style Rules** in `jarrett.toml`.
3. **Cartographically, frequency and span should own stroke weight and dashing; express/limited-stop should use casing/hollow-core styling (or dedicated mode color) only when an agency opts in.** Reserving stroke weight for **Service Level** (frequency) and dashed strokes for limited-time / peak-only span aligns with Jarrett Walker's frequency-mapping hierarchy and Cole Dev's *A new take on the frequent transit map*, while avoiding the "bowl of tangled noodles" failure mode when too many orthogonal dimensions compete on a single **Route Stroke**.

---

## 1. GTFS Detection Signals & Heuristics

### 1.1 GTFS `route_type` and Extended Route Types

The [GTFS Schedule Reference (`routes.txt`)](https://gtfs.org/documentation/schedule/reference/#routestxt) defines basic integer `route_type` values (`0` Tram/LRT, `1` Subway/Metro, `2` Rail, `3` Bus, `4` Ferry, `11` Trolleybus, `12` Monorail). None of the basic values distinguish local from limited-stop or express service within the same mode.

The [Google Transit Extended Route Types](https://developers.google.com/transit/gtfs/reference/extended-route-types) extension (derived from the European TPEG Hierarchical Vehicle Type / HVT standard) adds granular codes, notably:
- **`702`** — Express Bus Service (maps to basic `3`)
- **`701`** — Regional Bus Service; **`704`** — Local Bus Service
- **`100`-series Rail**: `101` High Speed Rail, `102` Long Distance Trains, `103` Inter Regional Rail, `106` Regional Rail, `109` Suburban Railway (all map to basic `2`)

**Reliability**: High precision, **very low recall** in North America. Major North American agencies—including GRT, Metrolinx (GO & UP Express), TTC, MTA, and TransLink—publish almost exclusively basic `route_type` codes (`0`, `1`, `2`, `3`). Extended codes (`702`, `101`–`103`) are useful as a high-confidence positive signal *when present* (especially in European feeds), but cannot be relied on as a primary detector.

### 1.2 Stop Spacing Thresholds

Planning standards establish typical urban stop-spacing bands:
- **Local urban bus**: ~200–300 m (600–1,000 ft) ([NACTO Transit Street Design Guide](https://nacto.org/publication/transit-street-design-guide/); [TCRP Report 165 / TCQSM](https://www.trb.org/Publications/Blurbs/169437.aspx)).
- **Limited-stop / rapid bus / BRT**: ~800–1,600 m (0.5–1.0 mi), approaching light rail spacing ([NACTO](https://nacto.org/publication/transit-street-design-guide/); FHWA / TCRP BRT guidance).

**Failure modes (empirically verified in §2)**:
1. **Rural / exurban / industrial local false positives**: A local bus running along a rural highway or industrial arterial has wide stop spacing simply because there are no destinations between towns or plants, not because it skips stops.
2. **Tight urban margin**: Urban limited-stop bus routes frequently average 600–800 m (below the textbook 800 m benchmark) once terminal approaches and hub clusters are included, overlapping with suburban local routes (550–600 m).
3. **Scale non-transferability**: Regional/commuter bus networks (e.g., GO Transit) operate at 1,000–10,700 m stop spacing even on all-stops regional routes; any urban threshold (e.g., > 600 m) flags 100% of a regional feed as "express."

### 1.3 Scheduled Commercial Speed

Scheduled average speed (`shape_length / (last_stop_time - first_stop_time)`) is even less reliable in isolation than stop spacing:
- **Urban congestion vs. rural speed limits**: An urban limited-stop bus on a congested 50 km/h arterial typically averages **23–27 km/h**, whereas an infrequent rural local bus on an 80 km/h country road averages **30–40 km/h**.
- **Relative speed on a shared Corridor** (ratio of route A's segment speed to parallel route B's segment speed on the same **Corridor**) avoids the speed-limit confound, but requires matching stop-time interpolation between corridor endpoints and still adds little beyond corridor stop-skipping.

### 1.4 Corridor-Relative Stop-Skipping

**Definition**: For a route $r$ traversing a **Corridor** (or its shape buffered to ~30 m in planar UTM), identify all GTFS stops served by *any* route along that corridor, and compute the fraction of those stops where $r$ has no served stop within a tolerance (e.g., 80 m to account for opposite-side or dedicated-platform stops).

**Strengths**:
- **Directly measures the operational definition of limited-stop service** ("passing local stops without stopping").
- **Eliminates rural/highway false positives**: A rural local route running alone on a country road has 0% stop-skipping regardless of whether its stops are 1 km or 10 km apart.
- **Scale-invariant**: Works conceptually for both urban bus corridors (iXpress skipping local GRT stops) and regional rail corridors (UP Express skipping local Kitchener GO stops, or peak express GO trains skipping local GO stations).

**Limitations / edge cases**:
- **Dedicated / unshared corridors (false negatives)**: If an express or rapid route runs along an arterial or busway with *no parallel local route*, there are no local stops to skip. (Seen empirically with GRT `203 iXpress Maple Grove`.)
- **Short shared trunks / cross-street stop bleed (false positives)**: A short route that shares a few blocks with a dense local trunk or passes near perpendicular-street stops can show an artificially high skip ratio if the denominator (`near_stops`) is small. Requiring a minimum number of skipped stops (e.g., ≥ 10) and/or matching only stops whose serving routes actually share the **Corridor** edge mitigates this.
- **Trip-level vs. route-level express**: On commuter rail (e.g., GO Transit `KI` and `LW`), express and all-stops trains share a single `route_id`. Corridor stop-skipping must be evaluated per trip pattern (or only flagged when a *majority* of trips skip stops, not just a handful of peak runs).

### 1.5 Naming Conventions (`route_short_name`, `route_long_name`, `route_desc`, `trip_headsign`)

Agencies encode express/rapid status inconsistently across text fields:
- **Keywords**: `Express`, `iXpress`, `Rapid`, `RapidBus`, `Select Bus Service` / `SBS`, `FX`, `BRT`, `Limited`, `Rocket`.
- **Numbering**: `X`-prefix/suffix (CTA `X9`, MTA `BxM`/`QM`/`SIM`), `200`-series (GRT iXpress), `900`-series (TTC Express), `R`-prefix (TransLink `R1`–`R6` RapidBus), `400`-series (STM Express).

**Reliability**: Keyword matching (`express`, `ixpress`, `rapid`, `limited`, `sbs`) has high precision for branded express buses, but **misses** routes whose brand omits those words (e.g., GRT `302 ION bus`, GO Transit's highway-407 coach routes `40`/`41`/`47`/`52`, or GO Rail express trips) and can **false-positive** on airport/shuttle routes or regional branding (e.g., `UP Express` is an airport rail link, whereas `GO` rail lines are not named "express"). Numbering conventions are strictly agency-specific and belong in `jarrett.toml` **Route Style Rules**, never hardcoded.

---

## 2. Empirical Data Availability in Real GTFS Feeds

### 2.1 Grand River Transit (GRT — Waterloo Region, Ontario)

Inspected directly from Jarrett's cached GRT feeds (`staticfeeds/1` bus network, 52 routes; `staticfeeds/2` ION light rail, 1 route):

- **`route_type`**: All 52 routes in Feed 1—including all six `iXpress` routes (`201`–`206`) and `302 ION bus`—use basic `route_type = 3`. `301 ION light rail` uses `route_type = 0`. `route_desc` is empty (`NaN`) for all 53 routes.
- **Stop spacing, scheduled speed, and corridor stop-skipping** (representative full-length trips; skip ratio = fraction of all feed stops within 30 m of the route's primary shape that are > 80 m from any stop served by that route):

| Route | Name | `route_type` | Len (km) | Stops | Avg Spacing (m) | Speed (km/h) | Near Stops | Skipped | Skip Ratio | Actual Classification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `302` | ION bus | `3` | 20.4 | 7 | **3,394** | 34.9 | 59 | 33 | **55.9%** | Rapid bus (BRT-lite) |
| `78` | Fountain | `3` | 7.7 | 7 | **1,290** | 28.4 | 24 | 9 | **37.5%** | **Local (industrial/airport, 80 trips)** — *false positive on spacing & naive skip* |
| `301` | ION light rail | `0` | 16.2 | 16 | **1,081** | 21.7 | 81 | 30 | **37.0%** | Light rail (LRT) |
| `77` | Wilmot | `3` | 19.9 | 20 | **1,076** | **39.8** | 42 | 4 | 9.5% | **Local (rural highway, 68 trips)** — *false positive on spacing & speed* |
| `206` | iXpress Coronation | `3` | 17.8 | 21 | **946** | 26.1 | 103 | 39 | **37.9%** | Limited-stop express |
| `203` | iXpress Maple Grove | `3` | 22.8 | 30 | **802** | 27.1 | 64 | 9 | 14.1% | Limited-stop express (*mostly unshared corridors*) |
| `201` | iXpress Fischer-Hallman | `3` | 26.7 | 35 | **790** | 25.6 | 122 | 31 | **25.4%** | Limited-stop express |
| `205` | iXpress Ottawa | `3` | 9.4 | 14 | **725** | 23.3 | 45 | 12 | **26.7%** | Limited-stop express |
| `202` | iXpress University | `3` | 17.9 | 26 | **718** | 26.9 | 96 | 25 | **26.0%** | Limited-stop express |
| `204` | iXpress Highland-Victoria | `3` | 16.6 | 28 | **615** | 24.0 | 83 | 19 | **22.9%** | Limited-stop express |
| `62` | Speedsville | `3` | 10.7 | 19 | **596** | **30.6** | 30 | 2 | 6.7% | **Local (industrial/suburban)** — *19 m below `204 iXpress`!* |
| `57` | Blair | `3` | 11.9 | 22 | **565** | **30.2** | — | — | — | Local (suburban/rural) |
| `21` | Elmira | `3` | 14.9 | 28 | **562** | **31.4** | 56 | 0 | 0.0% | Local (rural highway) |
| `7` | King (typical urban local) | `3` | 14.2 | 39 | 373 | 20.2 | — | — | ~0% | Frequent local bus |

**Key takeaways from GRT**:
- Only **19 m** separates `204 iXpress` (615 m) from local `62 Speedsville` (596 m).
- **Every single rural/industrial local route** (`77`, `21`, `62`, `57`, `78`) is **faster** in scheduled speed (28.4–39.8 km/h) than **every single `iXpress` route** (23.3–27.1 km/h).
- Corridor stop-skipping cleanly separates `302`, `206`, `205`, `202`, `201`, `204` (22.9–55.9%) from rural locals `77` (9.5%), `62` (6.7%), and `21` (0.0%), leaving only two edge cases: `203 iXpress Maple Grove` (14.1%, few parallel locals) and `78 Fountain` (37.5%, tiny 24-stop denominator).

### 2.2 Metrolinx (GO Transit & UP Express — Greater Golden Horseshoe, Ontario)

Inspected directly from Metrolinx's live GTFS feeds (`GO-GTFS.zip` and `UP-GTFS.zip` referenced in `examples/metrolinx.toml`):

- **`route_type`**:
  - `GO-GTFS.zip`: 7 rail routes (`ST`, `RH`, `MI`, `LW`, `LE`, `KI`, `BR`) all use basic `route_type = 2`; 37 bus routes all use basic `route_type = 3`. Zero extended route types.
  - `UP-GTFS.zip`: 1 route (`UP`, `"Union Pearson Express"`) uses basic `route_type = 2` (identical to GO Trains).
- **Naming**:
  - Only **3 of 37** GO Bus routes contain `"Express"` in `route_long_name` (`16 Hamilton / Toronto Express`, `36 Brampton / North York Express`, `96 Oshawa / Finch Express`), even though many other GO Bus routes (e.g., Hwy 407 routes `40`, `41`, `47`, `48`, `52`, `56`, and `30 Kitchener / Vaughan`) are fast highway coach routes.
  - **0 of 45,156** trips in `GO-GTFS.zip` contain `"Express"` in `trip_headsign`.
- **Trip-level express trains on shared `route_id`s**:
  - On `KI` (Kitchener) and `LW` (Lakeshore West), express trains and all-stops trains share the exact same `route_id` (`11260127-GT`, `11260127-LW`). For the exact same origin–destination pair:
    - `KI` Kitchener → Union: 7-stop (12 trips) and 8-stop (67 trips) express trains vs. 12-stop (61 trips) and 13-stop (61 trips) all-stops trains.
    - `LW` Aldershot → Union: 7-stop (24 trips) express trains vs. 11-stop (285 trips) all-stops trains.
    - `LW` West Harbour → Union: 8-stop (12 trips) express trains vs. 12-stop (405 trips) all-stops trains.
  - On a schematic network map, `KI` and `LW` are drawn as single rail lines, not split into separate "express" and "local" routes.
- **Stop spacing across GO Buses**: Ranges from **1,000 m** (`22 Milton / Oakville`) and **1,133 m** (`70 Uxbridge / Mount Joy`) up to **8,765 m** (`16 Hamilton / Toronto Express`) and **10,676 m** (`30 Kitchener / Vaughan`). Even the densest GO Bus route exceeds all six GRT `iXpress` routes in stop spacing.

### 2.3 Typical North American GTFS Feeds

Across major North American transit agencies (TTC, TransLink, MTA, TriMet, King County Metro, STM):
- **Basic `route_type` (`0`–`3`)** is overwhelmingly standard; extended `702` is rare.
- **Separate `route_id`s** are the norm for urban limited-stop/BRT bus overlays (TTC `900`-series, TransLink `R1`–`R6`, GRT `200`-series/`302`, MTA SBS, STM `400`-series, TriMet `FX2`), making route-level classification meaningful for urban bus networks.
- **Shared `route_id`s with trip-level stop-skipping** are common for commuter rail (GO Transit, Caltrain, LIRR, Metra) and some peak-express bus branches (e.g., MTA `<6>`/`<7>` diamond variants).

---

## 3. Cartographic Conventions for Express / Limited-Stop Alongside Frequency

### 3.1 Primary References

- **Jarrett Walker, *The Case for Frequency Mapping* ([humantransit.org](https://humantransit.org/basics/the-case-for-frequency-mapping))**:
  - Establishes a three-tier visual hierarchy based on **rider utility** (analogous to freeway / arterial / local street):
    1. **Frequent All-Day Network**: bold, visually strong solid line.
    2. **Infrequent All-Day Network**: thinner/lesser solid line.
    3. **Peak-Only / Commuter Express**: **dashed line** ("ephemeral" / "not always there"), visually de-emphasized so specialized rush-hour express routes do not drown out the all-day network.
  - Emphasizes that when agencies try to encode every operational distinction (local, limited, express, peak, night) with competing dashes, casings, and hollows on one map, the result degrades into a "bowl of tangled noodles."
  - Notes King County Metro's redesigned map (bold solid red for RapidRide BRT, bold solid black for frequent all-day local bus, thinner/lighter lines for infrequent, dashed for peak-only) and Santa Clara VTA's map (thick red for BRT + frequent local) as models where **frequency** drives line weight while **mode/rapid brand** is carried by color.

- **Cole Dev, *A new take on the frequent transit map* ([coledev.ca](https://coledev.ca/2025/01/a-new-take-on-the-frequent-transit-map/), Jan 2025)**:
  - Distinguishes **all-day frequent** vs. **peak-only frequent** using an **MBTA-inspired highlighted/cased line** (a soft outer highlight in operator color, or BRT green for center-running BRT like Montreal's Pie-IX SRB) for all-day frequent lines, paired with **outlined route-number boxes** for peak-only frequent lines.
  - Explicitly addresses **non-stop (closed-door / expressway) vs. limited-stop vs. regular-stop segments** along a single route—citing the **CTA (Chicago)** and **Seattle Transit Map** legends as U.S. benchmarks that use distinct stroke treatments so riders know where they *cannot* board/alight (e.g., highway segments) vs. where stops are limited.
  - Warns against using plain dashed lines for under-construction segments because riders intuitively read **dashed lines as limited/peak-only service** (using diagonally slashed stripes for under-construction instead).

### 3.2 Major Agency FTN Map Conventions

| Agency / Map | Frequent Local | Rapid / Limited-Stop / BRT | Peak-Only / Commuter Express | Non-Stop / Stop-Skipping |
| :--- | :--- | :--- | :--- | :--- |
| **King County Metro / Seattle Transit Map** | Thick solid dark line | Thick solid primary red (`RapidRide`) | Dashed / thin line | Legend distinguishes *"Express service making no or limited stops"* via distinct stroke / casing |
| **TransLink (Vancouver)** | Thick solid line (FTN) | Bold / **cased** (outlined) line (`RapidBus`) | Thin / dashed or omitted from FTN map | Station/stop markers only at served stops |
| **TTC (Toronto)** | Thick solid line (Ten-Minute Network) | Distinct color/branding (`900`-series Express, `route_short_name` badge) | Dashed / thin for peak-only variants | — |
| **TriMet (Portland)** | Bold solid line (Frequent Service) | Bold solid green (`FX` Frequent Express / BRT) | Thin / dashed | — |
| **GRT (Waterloo Region)** | Standard/bold solid | Distinct bold rapid tier (`ION` 301/302) & express tier (`iXpress` 200-series) | Thin / omitted | Station/major stop dots only on served routes |
| **MTA (NYC Subway)** | Solid trunk color | Same trunk color; **diamond bullet** (`<6>`, `<7>`) for peak express | Dashed / peak arrows | **White (hollow) circle** = express + local stop; **black (solid) circle** = local-only stop |

### 3.3 Visual Encoding Channels & Jarrett Renderer Compatibility

In Jarrett's current architecture (`jarret/scene.py`), every **Route Stroke** and **Junction Curve** carries `stroke_color`, `stroke_width`, and `stroke_opacity` (exported as GeoJSON `simplestyle-spec` properties and rendered in `viewer/` and future MapLibre GL JS tiles).

Mapping orthogonal dimensions cleanly to visual channels avoids clashes:

| Dimension | Recommended Primary Visual Channel | Why | Renderer Support |
| :--- | :--- | :--- | :--- |
| **Service Level (Frequency)** | **Stroke weight** (`stroke_width`) + optional opacity/desaturation | Universal road-map hierarchy (Walker); scales cleanly with `LayoutConfig.route_widths` and **Corridor** ILP offsets | Native in `simplestyle-spec`, `viewer/`, and MapLibre GL JS (`line-width`) |
| **Limited-Time / Peak-Only Span** | **Dash pattern** (`stroke_dasharray`) | Strongest rider intuition ("not always there" — Walker, Cole Dev) | MapLibre GL JS (`line-dasharray`) & SVG/Canvas `viewer/`; note `simplestyle-spec` lacks native dash arrays (custom property needed) |
| **Agency / Route Identity** | **Color hue** (`stroke_color` from GTFS `route_color` or `[[style.route_rules]]`) | Preserves agency branding (e.g., GO line colors, ION blue, RapidRide red) | Native everywhere |
| **Limited-Stop / Express (if enabled)** | **Cased / hollow-core line** (inner white/light core inside colored outer stroke) OR **express-only Station Markers** | Visually distinct from both thickness (frequency) and dashing (peak-only), so a route can be Frequent + Express (thick cased) or Peak-Only + Express (dashed) without ambiguity | MapLibre GL JS (2 stacked `line` layers: colored outer + narrow white inner); falls back gracefully to single solid stroke in plain `simplestyle-spec` |

*Caution on hollow/cased lines in dense corridors*: A hollow core requires a minimum stroke width (≥ 5–6 px) to remain legible without muddying on dense **Corridors**; on thin infrequent strokes (≤ 3 px), a hollow core collapses visually. Thus hollow/cased styling works well for **Frequent + Express / Rapid** lines (thick strokes), while **Station Marker** pass-through indicators (e.g., MTA's filled vs. hollow stop dot, or only spanning stopping routes in a **Station Marker** pill) communicate stop-skipping cleanly at any stroke width.

---

## 4. Recommendations for #24 and #10

### For [#24](https://github.com/TriTAG/jarrett/issues/24) (Express Classification Design)

1. **Model limited-stop / express as an orthogonal boolean/attribute (`express` or `limited_stop`) separate from `Service Level`**, never folded into the frequency tier enum. A route's frequency/span (Frequent, Infrequent, Peak-Only) and its stopping pattern (Local vs. Limited-Stop/Express) vary independently in both GRT and Metrolinx.
2. **Do NOT enable fully automatic express classification by default using stop spacing or speed.** Empirical testing on GRT and Metrolinx proves that stop spacing and scheduled speed produce unacceptable false positives on rural/industrial local routes (`77 Wilmot`, `78 Fountain`, `62 Speedsville`) and break across urban vs. regional scales (GO Transit).
3. **Use a hybrid, opt-in detection model with explicit `jarrett.toml` overrides**:
   - **High-precision automatic signals** (safe when present): extended GTFS `route_type` (`702`, `101`–`103`).
   - **Opt-in corridor-relative stop-skipping heuristic** (for urban feeds): flag a route as limited-stop when, across shared **Corridors** with ≥ $N$ total stops (e.g., ≥ 30) and a minimum skip ratio (e.g., ≥ 20% of corridor stops skipped), the route skips parallel local stops—paired with an explicit `express_routes` / `[[style.route_rules]]` include/exclude list in `jarrett.toml` to catch unshared-corridor express routes like GRT `203 iXpress` and exclude edge cases like `78 Fountain`.
   - **Explicit manual declaration via `[[style.route_rules]]`** remains the cleanest, most reliable mechanism for both GRT (`routes = ["200-299", "302"]`) and Metrolinx (`routes = ["UP"]` or specific GO express buses).
4. **Keep classification route-level first (not per-Corridor)** unless non-stop highway/closed-door segments become an explicit requirement later. Per-**Corridor** express classification adds significant complexity (and still cannot split Metrolinx's single-`route_id` express vs. all-stops GO trains without introducing trip-level sub-routes).

### For [#10](https://github.com/TriTAG/jarrett/issues/10) (Visual Representation on Route Strokes)

1. **Reserve `stroke_width` strictly for `Service Level` (frequency)** and **`stroke_dasharray` strictly for limited-time / peak-only span**, keeping GTFS `route_color` (and manual **Route Style Rules**) for route/mode identity.
2. **If express / limited-stop styling is rendered on **Route Strokes**, use a cased/hollow-core treatment only on thick (Frequent/Rapid) strokes** (rendered via a second inner line layer in MapLibre GL JS / `viewer/`, with a clean single-stroke fallback in `simplestyle-spec`)—and avoid introducing a fourth competing dash pattern.
3. **Prefer **Station Marker** stop-membership (deferring to the Station Markers fog item in #21) for communicating stop-skipping**, rather than overloading thin **Route Strokes** with complex multi-stroke patterns on dense corridors.

---

## Primary Sources

- **GTFS Schedule Reference (`routes.txt`)**, MobilityData: https://gtfs.org/documentation/schedule/reference/#routestxt
- **Google Transit Extended Route Types (TPEG HVT)**: https://developers.google.com/transit/gtfs/reference/extended-route-types
- **Jarrett Walker, *The Case for Frequency Mapping***, *Human Transit*: https://humantransit.org/basics/the-case-for-frequency-mapping
- **Cole Dev, *A new take on the frequent transit map*** (Jan 14, 2025): https://coledev.ca/2025/01/a-new-take-on-the-frequent-transit-map/
- **NACTO *Transit Street Design Guide*** (Stop Spacing & BRT/Rapid Bus): https://nacto.org/publication/transit-street-design-guide/
- **TCRP Report 165 — *Transit Capacity and Quality of Service Manual* (3rd Ed.)**, TRB: https://www.trb.org/Publications/Blurbs/169437.aspx
- **Grand River Transit (GRT) Static GTFS Feeds** (`staticfeeds/1`, `staticfeeds/2`), inspected from Jarrett's `.gtfs_cache/`.
- **Metrolinx Static GTFS Feeds** (`GO-GTFS.zip`, `UP-GTFS.zip`, `https://www.gotransit.com/en/partner-with-us/software-developers`), inspected directly.
