# GTFS Frequency-Classification Methodologies and Edge Cases

> **Ticket**: [TriTAG/jarrett#22](https://github.com/TriTAG/jarrett/issues/22) (Parent map: [#21](https://github.com/TriTAG/jarrett/issues/21))
> **Feeds #6 & #12**: Informs [TriTAG/jarrett#6](https://github.com/TriTAG/jarrett/issues/6) (canonical **Service Level** taxonomy & definitions) and [TriTAG/jarrett#12](https://github.com/TriTAG/jarrett/issues/12) (per-**Corridor** individual-route frequency computation).

---

## Executive Summary

Automatic frequency classification from GTFS requires evaluating **both headway and span of service** across explicit time windows—never a single aggregate statistic over the whole day. Empirical inspection of `gtfs-kit` 14.3.0, `jarret/graph.py`, and Grand River Transit's (GRT) live GTFS feeds exposes several subtle traps that break naive implementations:

1. **Median headway alone misclassifies peak-only routes as all-day**: In GRT's schedule, peak-only industrial routes (14, 26, 34, 35, 67, 76, 78) run every 30 min in AM/PM peaks with a 4.5–6 hour midday gap, yet yield a `30 min` median headway across `07:00–19:00`.
2. **`gtfs-kit`'s built-in `compute_route_stats_0` is insufficient as-is**: It measures headways solely from trip origin `start_time`, ignores boundary gaps inside the analysis window (two trips 10 min apart in a 12-hour window report `mean_headway = 10 min`), and does not auto-expand `frequencies.txt`.
3. **Multi-feed calendar mismatch**: GRT's bus feed spans 35 days (`20261130`–`20270103`) while the ION LRT feed spans 730 days (`20260705`–`20280703`), and both omit `calendar.txt` in favor of `calendar_dates.txt`. Calling `feed.get_first_week()` on the combined feed lands in July 2026 when **zero** bus routes are active.
4. **Mid-week blind spots**: Routes like GRT's 91 (*Late Night Loop*, Thu–Sat `24:00:00–26:34:00`) do not run on Wednesdays and require multi-day scanning across a representative week.
5. **Single-trip shape variants cause corridor noise**: Frequent routes like GRT 7, 51, and 206 carry 1–2 trip pull-out/pull-in shapes alongside 50–75 trip main patterns; without noise filtering, per-**Corridor** classification creates spurious "minimal" stub edges.

---

## 1. Frequency Mapping Frameworks & Agency Standards

### 1.1 Jarrett Walker & the Transit Capacity and Quality of Service Manual (TCQSM)

Jarrett Walker's *The Case for Frequency Mapping* ([Human Transit](https://humantransit.org/)) argues that maps treating all routes with equal line weight are like road maps that do not distinguish freeways from gravel roads. Because *"frequency is freedom"*—specifically, the threshold at which riders can arrive spontaneously without consulting a timetable—Walker groups mapped transit into three core visual tiers:

1. **Frequent Network (FTN)**: All-day service every **15 minutes or better** (boldest visual weight).
2. **Infrequent All-Day Service**: Reliable all-day coverage (typically every 20–60 min) requiring timetable planning (medium/thin solid lines).
3. **Peak-Only / Limited-Time Service**: Rush-hour commuter or specialized routes that add clutter if given equal weight (thin/dashed lines, muted, or omitted from base maps).

This aligns with the Transportation Research Board's *Transit Capacity and Quality of Service Manual* (TCQSM, 3rd ed.), which defines urban scheduled transit **Service Availability** along two orthogonal axes—**frequency (headway)** and **span of service** (hours/day and days/week):

| TCQSM LOS | Headway | Vehicles/hr | Passenger Experience |
| :--- | :--- | :--- | :--- |
| **A** | `< 10 min` | `> 6` | No schedule needed; spontaneous arrival |
| **B** | `10–14 min` | `5–6` | Frequent; short waits, riders may check schedule |
| **C** | `15–20 min` | `3–4` | Maximum desirable wait; missed connection noticeable |
| **D** | `21–30 min` | `2` | Riders must plan around timetable |
| **E** | `31–60 min` | `1–2` | Marginal availability; common on commuter/rural routes |
| **F** | `> 60 min` | `< 1` | Unattractive for general urban utility |

### 1.2 Major Agency FTN Definitions & Cole Dev's Methodology

| Agency / Framework | Frequent Threshold | Core Time Window (Weekday) | Weekend Requirement | Directionality & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **TransLink** (Metro Vancouver) [1] | `≤ 15 min` | `06:00–21:00` | Sat `07:00–21:00`, Sun/Hol `08:00–21:00` | **Both directions**, 7 days/week. Corridor-based (includes SkyTrain, RapidBus, SeaBus, bus). |
| **TriMet** (Portland) [2] | `≤ 15 min` (FX: `~12 min`) | "Most of the day" (early AM to evening) | **7 days/week** (Sat & Sun) | Both directions. Applied to MAX, Streetcar, and Frequent Service bus lines. |
| **TTC** (Toronto) *10-Minute Network* [3] | `≤ 10 min` | `06:00–01:00` (next day) | Sat `06:00–01:00`, Sun `08:00–01:00` | 7 days/week over all or portions of route/branches; outside `01:00–06:00` transitions to Blue Night Network. |
| **STM** (Montreal) *Réseau fréquent* [4] | `2–12 min` (historically *"10 min max"*) | All-day tier: `06:00–20:00`<br>Rush-hour tier: `06:30–09:30` & `15:00–18:00` | Weekday-only definition (Mon–Fri) | All-day tier is bidirectional; rush-hour tier is **peak direction only**. |
| **GRT** (Waterloo Region) FTN Standard [5] | Target `10 min` peak/daytime, `15 min` off-peak/weekends | `07:00–19:00` daytime core | Evenings & weekends `≤ 15 min` (aspirational target) | Current Dec 2026 GTFS: ION 301/302 & iXpress 201 run `10 min` weekday; 7, 8, 10, 12, 16, 51 (trunk), 61, 202, 204, 205 run `15 min` weekday. |
| **Cole Dev** (*A new take on the frequent transit map*) [6] | `≤ 15 min` | **All-day frequent**: `06:00–20:00` Mon–Fri<br>**Rush-hour frequent**: `06:00–09:00` & `15:30–18:30` Mon–Fri | Weekday focus; supporting `~30 min` off-peak routes noted separately | Data-driven GTFS extraction. All-day frequent requires **bidirectional** service; rush-hour frequent allows **unidirectional peak-direction** service. |
| **Metrolinx / GO Transit** (Regional) [7] | `≤ 15 min` (GO Expansion core), `30 min` (standard all-day rail), `60 min` (baseline) | All-day two-way vs. peak-only commuter rail/bus | All-day lines operate 7 days; Milton & Richmond Hill rail remain peak-only | Regional commuter networks shift the "frequent" and "standard all-day" bars relative to urban bus networks (e.g., 15–30 min all-day rail is high-tier regionally; 60 min all-day is still standard regional service). |

**Key takeaway**: Across North American urban agencies and Cole Dev's methodology, **`≤ 15 min` all-day bidirectional** is the universal Frequent Transit Network baseline (with **`≤ 10 min`** as an optional rapid/very-frequent tier), while **weekday `06:00–20:00` (or `07:00–19:00`)** is the most portable daytime evaluation span—with optional evening (`19:00–22:00`) and weekend checks for strict 7-day FTN standards like TransLink/TTC. Regional commuter feeds (Metrolinx) need configurable thresholds because `30 min` all-day two-way rail is a core backbone rather than "infrequent."

---

## 2. Headway & Span-of-Service Computation from GTFS

### 2.1 `stop_times.txt` vs. `frequencies.txt`

Per the [GTFS Schedule Reference](https://gtfs.org/documentation/schedule/reference/#frequenciestxt):
- **`stop_times.txt`** encodes individual scheduled departures (`departure_time`, falling back to `arrival_time` when null). Times past midnight are represented as `>= 24:00:00` (e.g., `25:15:00` for 1:15 AM on the same service day) and **must not** be wrapped modulo 24 before sorting.
- **`frequencies.txt`** defines repeating headway windows (`trip_id`, `start_time`, `end_time`, `headway_secs`, `exact_times`):
  - `exact_times = 0` (or empty): true frequency-based (unscheduled) service maintaining `headway_secs`.
  - `exact_times = 1`: schedule-based compact representation departing at `start_time + n * headway_secs < end_time`.

### 2.2 What `gtfs-kit` 14.3.0 Actually Provides (and Its Gaps)

Inspecting `gtfs-kit` 14.3.0 (currently installed in Jarrett's `.venv`):
- **`gk.expand_frequencies(feed)`** materializes `frequencies.txt` rows into ordinary trips and `stop_times` with IDs `<template_trip_id>-freq-<n>` at `start_time + n * headway_secs < end_time`. Calling this once at load/analysis time unifies `frequencies.txt` and `stop_times.txt` feeds cleanly—**provided** expanded trips also inherit their template's `shape_id` (which `expand_frequencies` preserves) so they map onto `TransitGraph`.
- **`gk.compute_route_stats_0` / `gk.compute_stop_stats_0` limitations**:
  1. `compute_route_stats_0` computes headways strictly from trip origin `start_time` (not intermediate corridor passage times) and reports only `min_headway`, `mean_headway`, `max_headway` (no median or percentile).
  2. Both functions compute `diffs = np.diff(dtimes)` strictly for departures *inside* `[headway_start, headway_end]`, **ignoring gaps between `headway_start` and the first departure, and between the last departure and `headway_end`**. A route with two trips at `07:00` and `07:10` in a `07:00–19:00` window yields `mean_headway = 10 min, max_headway = 10 min`!
  3. `compute_route_stats_0` does **not** automatically call `expand_frequencies`.
  4. `compute_stop_stats_0(..., split_directions=False)` pools all routes and both directions at a stop.

**Implication**: Jarrett should reuse `gk.expand_frequencies`, `gk.get_active_services`, and `gk.helpers.timestr_to_seconds`, but implement its own **windowed, boundary-aware headway & span calculator** rather than delegating classification to `compute_route_stats_0`.

### 2.3 Comparing Headway Metrics: Mean vs. Median vs. 90th Percentile vs. Max Gap

For a sorted sequence of passage times $t_1 \le t_2 \le \dots \le t_k$ within an evaluation window $[W_{\text{start}}, W_{\text{end}}]$ (length $L = W_{\text{end}} - W_{\text{start}}$):

- **Naive internal mean** ($\text{mean}(\Delta t)$) & **naive median** ($\text{median}(\Delta t)$):
  - *Failure mode*: Blind to large service holes if most trips cluster in peaks. In GRT's Dec 2, 2026 schedule, peak-only routes 14, 26, 34, 35, 67, 76, and 78 all have **`median = 30 min`** across `07:00–19:00` despite **270–360 min midday gaps**!
- **Window-effective mean headway** ($L / k$, i.e. window duration divided by trip count, as used by `tidytransit`'s `get_route_frequency` alongside median):
  - *Strength*: Automatically penalizes missing service (only 10 trips in 12 hours $\Rightarrow$ 72 min effective headway).
  - *Weakness*: A route running every 5 min at peak and every 30 min midday can average $\le 15$ min across `07:00–19:00` even though midday riders wait 30 min!
- **Max gap (boundary-aware)** ($\max(t_1 - W_{\text{start}}, \max_i (t_{i+1} - t_i), W_{\text{end}} - t_k)$):
  - *Strength*: Guarantees no hidden service holes.
  - *Weakness*: Brittle to a single scheduling quirk (e.g., GRT Route 205 runs every 15 min all day with a single 40-min gap in one direction due to a shift-change trip; GRT Route 16 has `med=15, p90=16, max=17`—a strict `max <= 15` rule would disqualify Route 16!).
- **90th-percentile headway ($P_{90}$) or Expected Wait Time (Headway-Weighted Mean) + Multi-Window Evaluation**:
  - Evaluating **separate sub-windows** (e.g., AM Peak `07:00–09:00`, Midday `09:00–15:00`, PM Peak `15:00–18:30`, Evening `19:00–22:00`) prevents peak frequency from masking midday gaps!
  - Within each sub-window, combining **window-effective headway** ($L / k$) or **median headway** with a **tolerant upper bound** (e.g., $P_{90} \le 1.25 \times H_{\text{tier}}$ and boundary-aware $\text{max\_gap} \le 2 \times H_{\text{tier}}$ or $\le 45\text{ min}$) cleanly handles 1–2 min schedule jitter (like GRT Route 16's 16–17 min gaps) while catching true service holes (like Route 14's 270 min midday gap).
  - Alternatively, the classic transit-engineering **random-arrival expected wait time** $E[W] = \frac{\sum \Delta t_i^2}{2 \sum \Delta t_i}$ (equivalent to $\frac{\bar{h}}{2}(1 + CV^2)$, so **effective headway** $h_{\text{eff}} = 2 E[W]$) naturally weights long gaps quadratically without being destroyed by a 1-minute jitter.

**Recommended formula per sub-window $[W_{\text{start}}, W_{\text{end}}]$**:
Include boundary gaps (clipped to the nearest adjacent departure outside the window if one exists within $H_{\max}$, so a departure at `08:58` doesn't create a fake gap at `09:00`), then compute:
- **Effective headway**: $h_{\text{eff}} = \frac{\sum g_i^2}{\sum g_i}$ (equals $h$ for uniform headways; penalizes uneven bunching and midday holes) **and**
- **Median headway** $h_{\text{med}}$ + **$P_{90}$ headway** (or window trip count $k \ge L / H_{\text{tier}} - 1$).

Requiring a route/segment to satisfy the headway threshold in **each** required sub-window (e.g., AM Peak, Midday, AND PM Peak for weekday all-day frequent) completely eliminates peak-averaging illusions.

---

## 3. Representative Date & Calendar Selection

### 3.1 GTFS Calendar Patterns Observed in Practice

Per the GTFS Schedule Reference, feeds encode active service dates via:
1. `calendar.txt` (weekly recurring bitmasks `monday..sunday` + `start_date..end_date`) plus `calendar_dates.txt` exceptions (`exception_type=1` add, `exception_type=2` remove), **or**
2. **`calendar_dates.txt`-only** (`calendar.txt` omitted completely, every active `(service_id, date)` listed with `exception_type=1`).

Both cached GRT feeds (`staticfeeds/1` bus and `staticfeeds/2` ION LRT) use **`calendar_dates.txt`-only** (`feed.calendar is None`).

### 3.2 Real-World Pitfalls Observed in GRT's Cached Feeds

Auditing the cached GRT feeds revealed four concrete failure modes that date selection must handle:

1. **Multi-feed date-range mismatch**:
   - GRT Bus (`staticfeeds/1`): `20261130`–`20270103` (35 days).
   - ION LRT (`staticfeeds/2`): `20260705`–`20280703` (730 days).
   - Combined via `load_feeds()`, `feed.get_first_week()` returns `20260706`–`20260712`, where **0 of 52 bus routes are active**!
   - **Fix**: When multiple feeds are loaded, intersect their valid date ranges first (or, if disjoint, compute date selection per source feed before merging, or pick the date range maximizing the number of active source feeds / routes).
2. **Holidays and reduced-service weeks**:
   - In GRT Bus's 35-day window, normal weekdays have `4,155–4,163` trips (51–52 routes), Dec 21–24 & Dec 28–31 drop to `4,046–4,081` trips (winter university break), and Dec 25 / Dec 26 / Jan 1 crash to `476` / `1,453` / `1,443` trips (19–30 routes).
   - **Fix**: Never pick an arbitrary fixed offset (like "today" or "last week of feed"). Instead, score candidate Mon–Sun weeks inside the overlapping date range and select a **representative full week**—specifically, a week with the **median or modal (most common) non-holiday weekday trip count** (or `busiest_week`, which picks full academic-term service when a feed straddles term + winter break, while avoiding single-day special-event spikes by checking Tuesday/Wednesday/Thursday consistency).
3. **Mid-week vs. late-week schedule differences (Thu–Sat routes)**:
   - On Mon–Wed (`20261130`–`20261202`), GRT runs 51 routes (`4,155` trips). On Thu–Fri (`20261203`–`20261204`), GRT runs 52 routes (`4,163` trips) because **Route 91 (Late Night Loop)** operates only Thu/Fri/Sat nights (`24:00:00–26:34:00`).
   - **Fix**: Select a **representative 7-day week** (Mon–Sun), not a single date:
     - Use **Wednesday** (or the modal Tue–Thu weekday) for standard weekday headway evaluation.
     - Inspect **all 7 days** of the representative week to detect Fri/Thu–Sat late-night routes, weekend-only routes, and 7-day FTN eligibility (Sat + Sun).
4. **Seasonal / university-term shifts**:
   - Between Dec 2 (university term) and Dec 21 (break), GRT Route 10 drops from 120 to 74 trips (`15 min` $\to$ `30 min`), Route 202 drops 141 $\to$ 117, and Route 61 drops 117 $\to$ 98.
   - **Fix**: Default to the highest-service typical week (the modal full-service week, avoiding holiday weeks), and expose an explicit config option in `jarrett.toml` (e.g., `[service] date = "YYYY-MM-DD"` or `week_of = "YYYY-MM-DD"`) so users can pin a specific date/term (e.g., summer vs. fall university term).

---

## 4. Limited-Time Services (Urban & Regional)

Analyzing both urban (GRT, TransLink, STM, TTC) and regional commuter (Metrolinx/GO) networks shows five distinct limited-time service patterns:

| Pattern | Typical Schedule Signature | Real Examples | Recommended Classification & Default Map Visibility |
| :--- | :--- | :--- | :--- |
| **Peak / Rush-Hour Only** | Active in AM (`06:00–09:30`) and/or PM (`15:00–19:00`) peaks; zero or sparse midday service (`midday gap > 120 min` or `< 2 trips/dir` in `10:00–14:30`). May be unidirectional peak-direction. | GRT 14, 26, 34, 35, 67, 76, 78 (industrial/business parks); GO Milton & Richmond Hill trains; STM peak-only express buses. | **`peak_only`** (or split `peak_frequent` vs `peak_only`). **Render by default** with distinct thin/dashed/muted styling via **Route Style Rules**, or allow hiding via config. (Hiding peak-only GO train lines on a Metrolinx map would erase Milton & Richmond Hill!) |
| **Late-Night / Owl** | Majority of trips depart between `23:00` and `05:00` (often `>= 24:00:00` GTFS times) and no daytime service (`07:00–19:00`). May only run Thu–Sat. | GRT 91 (*Late Night Loop*, Thu–Sat `24:00–26:34`); TTC Blue Night (300-series); TransLink N-routes. | **`late_night`** (or `owl`). **Hide by default** on standard daytime frequency maps (opt-in via config/style rule), because they duplicate daytime corridors visually and represent a separate nighttime network. |
| **School / Special / Minimal** | Very low daily trip count (e.g., `≤ 4` trips/direction/day) or isolated 1–2 trip school-bell / shift-change runs, or active `< 3` weekdays/week. | High-school specials, single-trip rural/industrial shuttles, event shuttles. | **`minimal`** (or `special`). **Hide by default** on frequency maps (opt-in via config), to prevent clutter from 1-trip-a-day lines. |
| **Weekend-Only** | Zero weekday trips (`Mon–Fri == 0`), active Saturday and/or Sunday only. | Seasonal park/beach shuttles, weekend-only tourist or GO Niagara excursions. | **`weekend_only`**. **Hide by default** on weekday-anchored maps (or render with distinct muted/dashed style if explicitly enabled). |
| **Evening-Only** | Active only after `18:00–19:00` (rare; usually replacement buses when rail closes early). | Late-evening GO bus replacements for off-peak train lines. | **`limited`** / **`late_night`** depending on start time (`>= 22:00` $\to$ `late_night`, else `limited`). |

**Important urban vs. regional distinction**:
- On **urban maps** (GRT), hiding `late_night`, `weekend_only`, and `minimal` by default while rendering `peak_only` as thin/dashed keeps the map clean and faithful to Jarrett Walker's philosophy.
- On **regional commuter maps** (Metrolinx), `peak_only` rail lines (Milton, Richmond Hill) are major corridors riders expect to see—confirming that **`peak_only` should remain visible by default** (styled distinctly from all-day service), while `late_night` and `minimal` can be hidden by default or styled minimally.

---

## 5. Branching, Short-Turns, and Directional Asymmetry (Per-Corridor Computation)

### 5.1 How `TransitGraph` Currently Stores Trips on Corridors

In [`jarret/graph.py`](../../jarret/graph.py) (`_mapTripsToGraph`, lines 62–99):
- Every non-junction **Corridor** edge `(A, B)` stores `edge['routes'][route_id] = [(trip_id, direction), ...]`, where `direction` is `+1` (`u == a`), `-1` (`u == b`), or `0` (traversal back-and-forth on the same edge).
- **Crucial detail**: `_mapTripsToGraph` maps **every trip in `feed.trips`**, across *all* service IDs (weekdays, weekends, holidays, and multiple schedule periods combined!). It does **not** filter by active `service_id` yet, nor does it store per-edge passage timestamps—only `(trip_id, direction)`.

### 5.2 Deriving Passage Times on a Corridor Edge Without Stop Timestamps

A **Corridor** edge in `TransitGraph` does not directly carry `stop_times` timestamps, because road topology segments lie *between* stops (and express routes pass through corridors without stopping). Three options exist to assign a passage timestamp to `(trip_id, edge)`:

1. **Trip origin `start_time` (simplest, fastest)**:
   - Every trip mapped to an edge is already associated with a single `route_id` and `direction` (`+1` or `-1`).
   - For headway differences *within the same route and direction*, if all trips on that route have similar running time from origin to that corridor (within ±3–5 min), `start_time` differences approximate corridor passage-time differences closely—**except** for **short-turn trips** that start mid-route!
   - *Short-turn trap*: If a full trip starts at terminus A at `08:00` and reaches mid-corridor M at `08:25`, while a short-turn trip starts at M at `08:17`, sorting by origin `start_time` puts them 17 min apart instead of 8 min apart (or even in the wrong order, causing false bunching/gaps!).
2. **Interpolated passage time along trip shape (recommended)**:
   - For each trip (or per `(shape_id, edge)` offset), compute the cumulative distance along `paths[shape_id]` to the midpoint of the corridor edge, divide by total path length to get fractional progress $f \in [0, 1]$, and interpolate linearly between the trip's `start_time` and `end_time`:
     $$t_{\text{edge}}(\text{trip}) = t_{\text{start}} + f \cdot (t_{\text{end}} - t_{\text{start}})$$
   - Even better: if `shape_dist_traveled` or stop projections along the shape are available, interpolate between the bracketing stops' `departure_time`s. Even simple linear `start_time + f * duration` fixes the short-turn alignment problem and shifts the evaluation window accurately (so a 45-minute trip starting at `06:40` and reaching downtown at `07:10` is counted in the `07:00` window at downtown!).
   - And for `frequencies.txt` feeds, calling `gk.expand_frequencies(feed)` before computing trip `start_time`/`end_time` handles frequency-based trips identically with zero special cases.

### 5.3 Branching, Short-Turns, and One-Way Loops

Real examples from GRT's cached feed show why per-**Corridor** evaluation matters:
- **Route 51 (Hespeler)**: 30 weekday trips on Branch 51A (`shape 510087`) + 29 trips on Branch 51B (`shape 510077`). On the shared Hespeler Rd trunk, both branches overlap $\Rightarrow$ **~15-min all-day frequent**; on each outer branch loop $\Rightarrow$ **~30-min standard all-day**.
- **Directional asymmetry & one-way segments**:
  - **Bidirectional corridors** (both `dir=+1` and `dir=-1` present on the edge): Evaluate headway/span **separately for each direction** (`+1` and `-1`), then take the **worse (higher-headway / lower-tier) direction** for all-day tiers (matching TransLink & Cole Dev's bidirectional FTN rule), while allowing **either direction** for `peak_only` (matching STM & Cole Dev's peak-direction rule).
  - **One-way corridors** (only `+1` or only `-1` present on the edge—e.g., one-way street couplets like King/Weber or Charles/Gaukel, terminal loops, or true one-way loop routes like GRT 30 and 62): Evaluate the single active direction directly! Do **not** require both directions on an edge that only carries one-way traffic, or every one-way couplet and loop route will be misclassified as zero-service.
  - **Split-couplet sanity check**: On a one-way couplet, outbound runs on Street A (`+1` only) and inbound runs on Street B (`-1` only). Evaluating each one-way edge on its single active direction naturally classifies both sides accurately, while a true peak-direction-only corridor (e.g., AM outbound only, zero PM service) is still caught as `peak_only` by the multi-window span check!

### 5.4 Noise & Fragmentation Control (Preventing Spurious Tier Flips)

In GRT's feed, Route 7 (`150` trips) has 1-trip variant shapes (`70115`, `70106`), and Route 206 (`108` trips) has three 1-trip shapes (`2060067`, `2060068`, `2060069`) representing garage pull-outs, detours, or slight terminal bay variations. In `TransitGraph`, those 1–2 trip variants create short edges carrying a frequent route at `minimal` frequency.

Three complementary smoothing/filtering controls prevent noisy visual flipping:
1. **Pull-out / stray-variant pruning**: Ignore or drop `(route, edge)` assignments whose active-day trip count is below a minimal threshold (e.g., `< 2` trips/day or `< 5%` of the route's max corridor trip count when the edge is a short spur `< 500 m` or dead-end garage lead).
2. **Short-bridge / hysteresis smoothing**: Along a contiguous chain of edges for a single route, if a short segment (e.g., `< 200–300 m` or 1–2 topology edges) drops to a lower tier between two edges of a higher tier (typically caused by a minor shape-matching divergence around a roundabout or terminal bay), promote it to the surrounding tier.
3. **Whole-route summary vs. per-Corridor level**:
   - Compute per-**Corridor** **Service Level** first (the ground truth for **Route Stroke** styling).
   - Derive a **whole-route Service Level summary** as the **length-weighted (or trip-weighted) dominant tier** (or best tier covering $\ge 25\%$ of route length / trunk length) for legends, route-level filtering, and zoom-band predicates. That way, Route 51 is summarized as `frequent` (its trunk) while its outer branches still render as `standard` on the map.

---

## 6. Concrete Recommendations for #6 and #12

### Recommendations for #6 (*Definitions for service frequency classification*)

1. **Canonical Service Level Taxonomy** (ordered from highest to lowest utility):
   - **`rapid`** *(optional / configurable, default `≤ 10 min`)*: All-day very-frequent service (`≤ 10 min` weekday daytime, bidirectional, spanning AM peak + midday + PM peak, e.g., `07:00–19:00`). Captures ION 301/302, iXpress 201, TTC 10-Minute Network, Montreal Metro.
   - **`frequent`** *(default `≤ 15 min`)*: All-day frequent service (`≤ 15 min` weekday daytime `07:00–19:00` across AM, midday, and PM windows, bidirectional; optional config flag to also require evening/weekend `≤ 15–20 min` for strict 7-day FTN).
   - **`standard`** *(default `≤ 30 min`)*: Standard all-day service (`≤ 30 min` weekday daytime across AM, midday, and PM windows, bidirectional).
   - **`infrequent`** *(default `> 30 min`, e.g., `≤ 60 min`)*: Low-frequency all-day service operating across midday as well as peaks (e.g., hourly rural/regional routes like GRT 77 or hourly GO trains).
   - **`peak_only`**: Rush-hour-only service (active in AM and/or PM peak windows, with a midday gap `> 120 min` or `< 2` trips in midday `10:00–14:30`). Includes both bidirectional peak-only (GRT 14/26/34/35/67/76/78) and unidirectional peak-direction commuter lines (GO Milton/Richmond Hill).
   - **`late_night`**: Overnight/owl service (majority of trips outside `06:00–22:00`, zero daytime service; e.g., GRT 91).
   - **`weekend_only`**: Active only on Saturday and/or Sunday (`0` Mon–Fri trips).
   - **`minimal`**: Very sparse / school-special / 1–2 trip-per-day services not meeting any window threshold above.

2. **Urban vs. Regional Presets**:
   - Ship an **urban default** (`rapid ≤ 10`, `frequent ≤ 15`, `standard ≤ 30`, `infrequent ≤ 60`) and allow overriding thresholds/windows in `jarrett.toml` (e.g., a regional preset or custom `[service]` thresholds for Metrolinx where `frequent ≤ 30` and `standard ≤ 60` may be preferred).

3. **Default Map Visibility Policy**:
   - **Show by default**: `rapid`, `frequent`, `standard`, `infrequent`, `peak_only` (with `peak_only` visually distinct—thin/dashed/muted).
   - **Hide by default (opt-in via config)**: `late_night`, `weekend_only`, `minimal`.

4. **Representative Date Selection**:
   - Intersect active date ranges across all loaded feeds (falling back to maximizing active feeds if disjoint).
   - Pick a **representative Mon–Sun week** (modal full-service week, avoiding holiday dips like Dec 25/Jan 1); evaluate weekday service on Wednesday (or modal Tue–Thu) and scan the full 7-day week for Thu–Sat late-night, weekend-only, and optional 7-day FTN checks.
   - Support explicit user override via config (`[service] date = "YYYY-MM-DD"`).

### Recommendations for #12 (*Per-Corridor individual-route frequency*)

1. **Preprocess GTFS before graph mapping**:
   - Call `gk.expand_frequencies(feed)` if `feed.frequencies` is non-empty.
   - Filter `TransitGraph` trip lists (or tag trips) by the representative week's active `service_id`s—do **not** pool all calendar periods together.
2. **Interpolated edge passage times**:
   - Estimate each trip's passage time at each **Corridor** edge via `start_time + frac_along_shape * (end_time - start_time)` so short-turns align accurately with full-length trips.
3. **Sub-window, boundary-aware headway calculation**:
   - Evaluate AM Peak (`07:00–09:00`), Midday (`09:00–15:00`), and PM Peak (`15:00–18:30`) separately per `(route_id, corridor_edge, direction)` using headway-weighted effective headway $h_{\text{eff}} = \sum g_i^2 / \sum g_i$ (or median + $P_{90}$ tolerance) with boundary gaps clipped to adjacent trips outside the window.
4. **Directional aggregation**:
   - On bidirectional edges (`+1` and `-1` present): take the **worst direction** for all-day tiers (`rapid`, `frequent`, `standard`, `infrequent`), and **best direction** for `peak_only`.
   - On one-way edges (only `+1` or `-1` present): evaluate the single present direction directly.
5. **Noise & fragmentation smoothing**:
   - Prune stray 1-trip pull-out/variant spurs (`< 2` trips/day) before classification or tag them `minimal` (hidden by default).
   - Apply short-bridge smoothing (`< 250 m` isolated lower-tier edge between two higher-tier edges of the same route) to avoid spurious visual flips at junctions/roundabouts.
   - Expose both per-**Corridor** `service_level` (for **Route Stroke** styling) and a length-weighted whole-route summary `service_level` (for legends and route-level **Route Style Rules**).

---

## Primary Sources

1. **TransLink** — *Frequent Transit Network (FTN) Standards*: 15 min or better in both directions until 9:00 PM daily (Mon–Fri from 6:00 AM, Sat from 7:00 AM, Sun/Holidays from 8:00 AM). [translink.ca](https://www.translink.ca/)
2. **TriMet** — *Frequent Service & FX Standards*: Every 15 minutes or less most of the day, 7 days a week (FX ~12 min). [trimet.org](https://trimet.org/)
3. **Toronto Transit Commission (TTC)** — *10-Minute Network*: Every 10 minutes or better, 7 days a week, Mon–Sat 6:00 AM–1:00 AM and Sun 8:00 AM–1:00 AM. [ttc.ca](https://www.ttc.ca/)
4. **Société de transport de Montréal (STM)** — *High-Frequency Bus Network ("Réseau fréquent")*: 2–12 min; All-day lines 6:00 AM–8:00 PM Mon–Fri; Rush-hour lines 6:30–9:30 AM & 3:00–6:00 PM peak direction. [stm.info](https://www.stm.info/)
5. **Grand River Transit (GRT)** — *Frequent Transit Network Service Standards* (10 min weekday daytime / 15 min off-peak & weekend target) and empirical audit of live GRT GTFS feeds (`staticfeeds/1` & `staticfeeds/2`, Dec 2026–Jan 2027). [grt.ca](https://www.grt.ca/)
6. **Cole Dev** — *A new take on the frequent transit map*: Data-driven GTFS methodology defining all-day frequent (`≤ 15 min` bidirectional `06:00–20:00` Mon–Fri) and rush-hour frequent (`≤ 15 min` peak-direction `06:00–09:00` & `15:30–18:30` Mon–Fri). [coledev.ca](https://coledev.ca/)
7. **Metrolinx / GO Transit** — *GO Expansion* all-day two-way 15-minute core rail vs. peak-only commuter rail/bus service tiers. [metrolinx.com](https://www.metrolinx.com/) / [gotransit.com](https://www.gotransit.com/)
8. **Jarrett Walker** — *Human Transit* & *The Case for Frequency Mapping*. [humantransit.org](https://humantransit.org/)
9. **Transportation Research Board (TRB)** — *Transit Capacity and Quality of Service Manual (TCQSM)*, Service Availability (Frequency LOS A–F & Span of Service).
10. **MobilityData / GTFS Schedule Reference** — `frequencies.txt` (`exact_times`), `calendar.txt`, `calendar_dates.txt`, `stop_times.txt`. [gtfs.org/documentation/schedule/reference](https://gtfs.org/documentation/schedule/reference/)
11. **`gtfs-kit` 14.3.0** — Source inspection of `compute_route_stats_0`, `compute_stop_stats_0`, `compute_trip_stats`, `expand_frequencies`, `get_first_week`, `compute_busiest_date`.
12. **`tidytransit` (R)** — `get_route_frequency` / `get_stop_frequency` headway statistics (`mean_headways`, `median_headways`). [r-transit.github.io/tidytransit](https://r-transit.github.io/tidytransit/)
