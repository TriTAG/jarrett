# Jarrett Transit Map

Schematic transit map generation from GTFS schedules and road network topology.

## Language

**Road Topology**:
The simplified directed road network graph and map-matched transit shape paths produced before constructing a transit graph.
_Avoid_: Raw graph, street network, matched shapes

**Corridor**:
A street segment carrying one or more parallel transit routes in a fixed transverse order.
_Avoid_: Bundle, edge, street link

**Route Slot**:
The sideways space reserved for one route within a **Corridor** (its line thickness plus the gap to its neighbour), fixed in ground distance when a **Zoom Band** is laid out.
_Avoid_: Lane, track, offset width

**Edge Trim**:
The setback distance shaved off a **Corridor** endpoint so turning **Junction Curves** clear each other without overlapping.
_Avoid_: Clip distance, corner margin, stub cut

**Map Scene**:
The planar (UTM) representation of a rendered transit map—containing its **Route Strokes**, **Junction Curves**, and **Station Markers**—before projection and export to GeoJSON.
_Avoid_: Rendered map, planar canvas, feature collection

**Route Stroke**:
A single offset polyline for one transit route along a street corridor segment in a **Map Scene**.
_Avoid_: Segment feature, route line, edge geometry

**Junction Curve**:
A connecting polyline in a **Map Scene** that bridges two corridor endpoints for a continuing route turn or an **Interline** handoff between routes.
_Avoid_: Connector, filler curve, turn feature

**Interline**:
A continuous handoff connecting two different transit routes at a shared terminus via a **Junction Curve**, either inferred from a shared vehicle block or configured manually.
_Avoid_: Route link, extension link, block transfer

**Route Group**:
A named, declarative set of transit routes matched by identifier or characteristic, optionally composed from other **Route Groups**; the built-in group `all` contains every route.
_Avoid_: Route filter, route selector, route tier, route class

**Service Level**:
How often and for how much of the weekday a transit route runs, judged for the whole route and on each **Corridor**. A map ranks its levels from highest to lowest: headway levels, which it can define and which require that headway all day (by default only Frequent), then All-day (less often, but all day), Peak-only (daytime service that does not last all day) and Infrequent (only early or late trips).
_Avoid_: Route tier, frequency class, infrequent all-day, limited

**Stopping Pattern**:
How a transit route spaces its stops relative to parallel routes: conventional, **Limited Stop Express** or **Inter-city**. Independent of how often the route runs.
_Avoid_: Express status, stop type, service type

**Limited Stop Express**:
The **Stopping Pattern** of a route that passes stops served by parallel routes and spaces its own stops more widely than conventional service.
_Avoid_: Express, limited, limited-stop, rapid

**Inter-city**:
The **Stopping Pattern** of a route that covers much of its distance in long gaps without stops, typically between towns.
_Avoid_: Regional, commuter, coach

**Route Style Rule**:
A declarative rule that applies visual styling to the **Route Strokes** and **Junction Curves** of the routes in one or more **Route Groups**.
_Avoid_: Thick route, style override, route tier

**Station Marker**:
A planar polygon (pill or circular hub) in a **Map Scene** that marks a configured transit station and spans its served and connecting routes.
_Avoid_: Station feature, station badge, stop polygon

**Stop Dot**:
A small mark on the **Route Strokes** of **Limited Stop Express** routes showing where they stop, lighter than a **Station Marker**. Routes stopping at the same crossing, or side by side with no other route between them, share one.
_Avoid_: Stop marker, express stop marker, minor station

**Station Catalog**:
The resolved set of configured transit stations and their nearby connecting-route stops in planar UTM, derived from a GTFS schedule.
_Avoid_: Stop index, station list, stop cache

**Couplet**:
A pair of one-way streets carrying opposite directions of the same transit route.
_Avoid_: Split pair, one-way pair

**Station Merge**:
Combining a **Couplet**'s paired directional stations into a single **Station Marker** in a **Zoom Band** whose **Road Topology** folds the **Couplet** into one **Corridor**.
_Avoid_: Station collapse, couplet join

**Station Thinning**:
Dropping lower-importance stations in a **Zoom Band** so that stations along a shared route keep a minimum on-screen spacing; each band's surviving stations are a subset of the next more-zoomed-in band's.
_Avoid_: Station culling, decluttering, station filtering

**Route Shield**:
A compact, route-colored badge displaying a route's short identifier placed along its **Corridors** to identify individual lines on the map.
_Avoid_: Line badge, route badge, route pill, route label

**Zoom Band**:
A contiguous MapLibre zoom range rendered from a single **Map Scene** laid out at its **Reference Zoom**.
_Avoid_: Zoom tier, zoom bucket, LOD level, scale level

**Reference Zoom**:
The per-band nominal MapLibre 512 px zoom level used to convert pixel stroke widths and lane spacing into ground metres when laying out a **Zoom Band**'s **Map Scene**.
_Avoid_: Base zoom, layout zoom, target zoom, nominal zoom
